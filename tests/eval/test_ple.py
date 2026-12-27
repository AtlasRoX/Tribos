"""The PLE entry (tribos/eval/ple): the loop, the checks of a hand-in, the tool search and the entry folder. A fake task
container and a scripted model; no network, no Docker."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import re
import shlex
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tribos.eval.ple import documents, entry, model
from tribos.eval.ple import agent as agent_module
from tribos.eval.ple.agent import Agent
from tribos.eval.ple.toolbox import Toolbox

TASK = "Check the footing. Write the memo to /app/output/memo.md. The loads are in /app/input/loads.csv."
NO_PROBLEMS = '{"problems": []}'


class Session:
    """The part of taskbridge.Session the agent uses, over files in memory."""

    def __init__(self, files: dict[str, bytes] | None = None, instruction: str = TASK, left: float | None = 20_000) -> None:
        self.files = {"/app/input/loads.csv": b"P,450\n", **(files or {})}
        self.instruction, self.workdir, self.left = instruction, "/app", left
        self.mcp_servers: list[dict[str, Any]] = []
        self.final_message, self.cancelled = "", asyncio.Event()
        self.logs: list[str] = []
        self.usages: list[tuple[Any, ...]] = []
        self.commands: list[str] = []
        self.read_limit = 10_000_000

    def time_left(self) -> float | None:
        return self.left

    async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
        self.commands.append(command)
        words = shlex.split(command)
        code, output = 0, ""
        if words[:2] == ["test", "-f"]:
            code, output = (0, f"{len(self.files[words[2]])} now") if words[2] in self.files else (1, "")
        elif words[:2] == ["test", "-L"]:
            code = 1
        elif words[0] == "mktemp":
            output = "/tmp/part.1\n"
        elif words[0] == "dd":
            o = dict(w.split("=", 1) for w in words[1:])
            size, n = int(o["bs"]), int(o["skip"])
            self.files[o["of"]] = self.files[o["if"]][n * size:(n + 1) * size]
        elif words[0] == "rm":
            self.files.pop(words[-1], None)
        else:
            output = f"ran {command}"
        return {"exit_code": code, "output": output, "timed_out": False}

    async def read_result(self, path: str) -> dict[str, Any]:
        if path not in self.files:
            return {"ok": False, "error": f"no such file: {path}"}
        data = self.files[path]
        return {"ok": True, "size": len(data), "truncated": len(data) > self.read_limit,
                "content_b64": base64.b64encode(data[:self.read_limit]).decode()}

    async def read_file(self, path: str) -> bytes:
        return self.files[path]

    async def write_file(self, path: str, data: bytes | str) -> int:
        self.files[path] = data.encode() if isinstance(data, str) else data
        return len(self.files[path])

    async def log(self, text: str) -> None:
        self.logs.append(text)

    async def usage(self, *args: Any) -> None:
        self.usages.append(args)


class Model:
    """Plays the given replies; an exception in the list is raised. Keeps what it was asked."""

    def __init__(self, *replies: Any) -> None:
        self.replies, self.asked = list(replies), []

    def bind_tools(self, tools: list[dict[str, Any]]) -> Model:
        assert {t["function"]["name"] for t in tools} >= {"bash", "finish"}
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.asked.append([m.model_copy(deep=True) for m in messages])
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return AIMessage(content=reply) if isinstance(reply, str) else reply


def call(name: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "c1", "type": "tool_call"}],
                     usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})


@pytest.fixture(scope="module")
def toolbox() -> Toolbox:
    return Toolbox()


def run(session: Session, llm: Model, toolbox: Toolbox) -> str:
    return asyncio.run(Agent(session, llm, "m", toolbox).run())


def test_a_task_from_the_first_command_to_the_final_message(toolbox: Toolbox) -> None:
    session = Session()
    llm = Model(call("read_file", path="/app/input/loads.csv"),
                call("write_file", path="/app/output/memo.md", content="q = 450 / 3.0 = 150 kPa"),
                call("finish", summary="The memo is in /app/output/memo.md.", files=["/app/output/memo.md"]),
                NO_PROBLEMS)  # the reviewer
    assert run(session, llm, toolbox) == "The memo is in /app/output/memo.md."
    assert session.files["/app/output/memo.md"] == b"q = 450 / 3.0 = 150 kPa"
    assert "P,450" in str(llm.asked[1])
    assert session.usages[0] == ("m", 100, 20, 0)
    assert "minutes left" in str(llm.asked[1][-1].content)


def test_a_hand_in_with_problems_comes_back(toolbox: Toolbox) -> None:
    session = Session({"/app/output/memo.md": b"q = 450 / 3.0 = 170 kPa. TODO: settlement"})
    review = json.dumps({"problems": [{"where": "memo", "what": "no soil bearing capacity", "fix": "state it"}]})
    files = ["/app/output/memo.md", "/app/output/calc.xlsx"]
    llm = Model(call("finish", summary="s", files=files), review,
                call("write_file", path="/app/output/memo.md", content="q = 450 / 3.0 = 150 kPa"),
                call("finish", summary="done", files=files[:1]), NO_PROBLEMS)
    assert run(session, llm, toolbox) == "done"
    returned = str(llm.asked[2][-1].content)
    assert "calc.xlsx does not exist" in returned
    assert "170" in returned and "does not hold" in returned
    assert "TODO" in returned
    assert "no soil bearing capacity" in returned


def test_what_stays_wrong_is_said_in_the_final_message(toolbox: Toolbox) -> None:
    session = Session()
    hand_in = call("finish", summary="all done", files=["/app/output/memo.md"])
    answer = run(session, Model(hand_in, NO_PROBLEMS, hand_in, NO_PROBLEMS, hand_in), toolbox)
    assert answer.startswith("all done") and "Known problems" in answer and "/app/output/memo.md does not exist" in answer


def test_the_task_names_a_file_that_was_forgotten(toolbox: Toolbox) -> None:
    agent = Agent(Session({"/app/other.md": b"x"}), Model(), "m", toolbox)
    wrong, _texts = asyncio.run(agent._check(["/app/other.md"]))
    assert len(wrong) == 1 and "The task names /app/output/memo.md" in wrong[0]  # the input file exists: no remark


def test_a_failed_review_holds_nothing_up(toolbox: Toolbox) -> None:
    session = Session({"/app/output/memo.md": b"fine"})
    llm = Model(call("finish", summary="done", files=["/app/output/memo.md"]), "I think it is good.")
    assert run(session, llm, toolbox) == "done"
    assert any(line.startswith("no review") for line in session.logs)


def test_the_time_ends_with_a_summary(toolbox: Toolbox) -> None:
    session = Session(left=200)
    assert run(session, Model("Wrote half of it."), toolbox) == "Wrote half of it."


def test_no_answer_at_the_end_keeps_the_last_text(toolbox: Toolbox) -> None:
    session = Session(left=200)
    session.final_message = "earlier summary"
    assert run(session, Model(RuntimeError("gone")), toolbox) == "earlier summary"


class ApiError(Exception):
    def __init__(self, status: int | None, text: str = "") -> None:
        super().__init__(text)
        self.status_code = status


def test_faults_of_the_provider(toolbox: Toolbox, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_module, "RETRY_WAITS_S", (0, 0))
    session = Session({"/app/output/memo.md": b"fine"})
    hand_in = call("finish", summary="done", files=["/app/output/memo.md"])
    assert run(session, Model(ApiError(503), ApiError(429), hand_in, NO_PROBLEMS), toolbox) == "done"
    with pytest.raises(ApiError):  # three in a row: more than the waits allow
        run(Session(), Model(ApiError(503), ApiError(503), ApiError(503)), toolbox)
    with pytest.raises(ApiError):  # a refused key is not tried again
        run(Session(), Model(ApiError(401)), toolbox)


def test_a_full_context_is_shortened_and_asked_again(toolbox: Toolbox) -> None:
    session = Session({"/app/big.txt": b"x" * 15_000, "/app/output/memo.md": b"fine"})
    llm = Model(*(call("read_file", path="/app/big.txt") for _ in range(4)),
                ApiError(400, "maximum context length is 131072 tokens"), "notes: read big.txt",
                call("finish", summary="done", files=["/app/output/memo.md"]), NO_PROBLEMS)
    assert run(session, llm, toolbox) == "done"
    again = llm.asked[6]
    assert TASK in str(again[1].content) and "notes: read big.txt" in str(again[2].content)
    assert len(str(again)) < len(str(llm.asked[4]))
    # every tool result still follows the call it belongs to
    kinds = [type(m) for m in again]
    assert all(kinds[n - 1] is AIMessage for n, k in enumerate(kinds) if k is ToolMessage)


def test_broken_calls_are_answered_not_raised(toolbox: Toolbox) -> None:
    broken = AIMessage(content="", invalid_tool_calls=[
        {"name": "bash", "args": '{"command": "ls', "id": "x", "error": "cut", "type": "invalid_tool_call"}])
    session = Session({"/app/output/memo.md": b"fine"})
    llm = Model(broken, call("no_such_tool"), call("read_file", path="/nowhere"),
                call("finish", summary="done", files=["/app/output/memo.md"]), NO_PROBLEMS)
    assert run(session, llm, toolbox) == "done"
    assert "wrong arguments for bash" in str(llm.asked[1][-1].content)
    assert llm.asked[1][-2].tool_calls[0]["args"] == {}
    assert "no tool named" in str(llm.asked[2][-1].content)
    assert "no such file" in str(llm.asked[3][-1].content)


def test_a_text_instead_of_a_call_is_nudged(toolbox: Toolbox) -> None:
    session = Session({"/app/output/memo.md": b"fine"})
    llm = Model("I will start.", call("finish", summary="done", files=["/app/output/memo.md"]), NO_PROBLEMS)
    assert run(session, llm, toolbox) == "done"
    assert isinstance(llm.asked[1][-1], HumanMessage) and "finish" in str(llm.asked[1][-1].content)


def test_a_file_larger_than_one_read(toolbox: Toolbox, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_module, "PART_BYTES", 7)
    session = Session({"/app/a b.txt": b"0123456789" * 3})
    session.read_limit = 10
    assert asyncio.run(Agent(session, Model(), "m", toolbox)._fetch("/app/a b.txt")) == b"0123456789" * 3
    assert "/tmp/part.1" not in session.files


def test_a_long_file_is_read_in_parts(toolbox: Toolbox) -> None:
    text = "".join(f"{n:06d}\n" for n in range(6000))
    agent = Agent(Session({"/app/long.txt": text.encode()}), Model(), "m", toolbox)

    async def read() -> str:
        out, start = "", 0
        while True:
            part = await agent._read_file("/app/long.txt", start)
            more = re.search(r"\n\[characters .* go on with start=(\d+)\]$", part)
            out += part[:more.start()] if more else part
            if not more:
                return out
            start = int(more[1])

    assert asyncio.run(read()) == text


# -- calculators and applications -----------------------------------------------------------------------------------------


class Server:
    """An MCP server of the task."""

    def __init__(self, *names: str) -> None:
        self.names, self.called = names, []

    async def initialize(self) -> None: ...

    async def list_tools(self) -> list[dict[str, Any]]:
        return [{"name": n, "description": f"{n.replace('_', ' ')} of the project mailbox",
                 "inputSchema": {"type": "object", "properties": {"folder": {"type": "string"}}}} for n in self.names]

    async def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.called.append((name, args))
        return {"content": [{"type": "text", "text": "2 mails"}, {"type": "image", "data": "QUJD", "mimeType": "image/png"}]}


def test_one_search_for_calculators_and_applications() -> None:
    box, server = Toolbox(), Server("list_emails", "physis_units")

    async def go() -> None:
        assert await box.add_server(server, "mail") == 2
        found = box.find("list the emails in the mailbox")
        assert '"list_emails"' in found and '"folder"' in found
        assert await box.call("list_emails", {"folder": "inbox"}) == ("2 mails", ["data:image/png;base64,QUJD"])
        await box.call("mail.physis_units", {})  # a name Tribos has already
        assert server.called == [("list_emails", {"folder": "inbox"}), ("physis_units", {})]
        text, _ = await box.call("physis_units", {"value": 1, "from_unit": "psi", "to_unit": "kPa"})
        assert "6.8947573" in text

    asyncio.run(go())


def test_a_calculator_gives_the_known_value(toolbox: Toolbox) -> None:
    # Simply supported beam under a uniform load: M = w L^2 / 8 = 10000 * 36 / 8 = 45000 N m
    text, _ = asyncio.run(toolbox.call("physis_engineering_calc", {"calculator": "beam", "inputs": {
        "support": "simply_supported", "load": "udl", "length": 6, "distributed_load": 10_000, "elastic_modulus": 2e11,
        "section": "rectangle", "width": 0.1, "height": 0.3}}))
    assert "45000" in text


@pytest.mark.parametrize("args", [
    {"args": {"value": 1, "from_unit": "psi", "to_unit": "kPa"}},
    {"args": '{"value": 1, "from_unit": "psi", "to_unit": "kPa"}'},
    {"value": 1, "from_unit": "psi", "to_unit": "kPa"}])
def test_arguments_in_the_forms_models_write_them(toolbox: Toolbox, args: dict[str, Any]) -> None:
    agent = Agent(Session(), Model(), "m", toolbox)
    assert "6.8947573" in asyncio.run(agent._run_tool("call_tool", {"name": "physis_units", **args}))


def test_an_object_as_text_beside_args(toolbox: Toolbox) -> None:  # as Nemotron 3.5 wrote it
    inputs = '{"support": "simply_supported", "load": "udl", "length": 6, "distributed_load": "10 kN/m", "section": "rectangle", "width": 0.1, "height": 0.2}'
    agent = Agent(Session(), Model(), "m", toolbox)
    assert "45000" in asyncio.run(agent._run_tool("call_tool", {"name": "physis_engineering_calc", "calculator": "beam", "inputs": inputs, "material": "s355"}))


def test_tools_that_run_code_or_need_the_internet_are_not_offered(toolbox: Toolbox) -> None:
    names = {e.name for e in toolbox.entries}
    assert not names & {"calcula_run_python", "analysis_run_python", "websurfer_search", "archivon_literature_search"}
    assert "error" in asyncio.run(toolbox.call("calcula_run_python", {"code": "1"}))[0]


# -- the files --------------------------------------------------------------------------------------------------------------


def workbook(*rows: list[Any]) -> bytes:
    from openpyxl import Workbook

    book, out = Workbook(), io.BytesIO()
    for row in rows:
        book.active.append(row)
    book.save(out)
    return out.getvalue()


def test_a_workbook_with_formulas_nobody_calculated() -> None:
    text, wrong = documents.problems("/x/calc.xlsx", workbook(["Load", 450], ["Twice", "=B1*2"]))
    assert "B1: 450" in text and "[=B1*2]" in text
    assert len(wrong) == 1 and "1 formula cell(s) without a stored value" in wrong[0]
    assert "#REF!" in documents.problems("/x/calc.xlsx", workbook(["#REF!"]))[1][0]
    assert documents.problems("/x/calc.xlsx", workbook(["Load", 450]))[1] == []


def test_a_word_file_with_a_table() -> None:
    from docx import Document

    document, out = Document(), io.BytesIO()
    document.add_heading("Basis")
    document.add_paragraph("Bearing pressure 150 kPa")
    document.add_table(rows=1, cols=2).rows[0].cells[0].text = "Clause"
    document.save(out)
    text, wrong = documents.problems("/x/memo.docx", out.getvalue())
    assert text.splitlines() == ["# Basis", "Bearing pressure 150 kPa", "| Clause |  |"] and wrong == []


def test_a_pdf_is_read_and_shown() -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(text="Footing F1")
    data = bytes(pdf.output())
    assert "Footing F1" in documents.text_of("/x/a.pdf", data)
    shown = documents.picture("/x/a.pdf", data)
    assert base64.b64decode(shown.removeprefix("data:image/jpeg;base64,")).startswith(b"\xff\xd8")
    with pytest.raises(ValueError, match="pages 1 to 1"):
        documents.picture("/x/a.pdf", data, 2)


def test_files_that_do_not_open() -> None:
    assert "does not open" in documents.problems("/x/a.docx", b"plain text")[1][0]
    assert "is empty" in documents.problems("/x/a.md", b"")[1][0]
    assert documents.problems("/x/a.dwg", b"AC10\0\0")[1] == []  # no reader: nothing to say about it


def test_right_sums_raise_nothing() -> None:
    memo = "q = 450 / 3.0 = 150 kPa\nM = 10 * 6^2 / 8 = 45 kNm\nSection 3.1 - 3.4, 2 x 4 studs at 16 in, rev. 2 (12/03/2026)"
    assert documents.problems("/x/memo.md", memo.encode())[1] == []


def test_the_paths_a_task_names() -> None:
    text = "Write `/app/out/memo.docx` and /app/out/calc.xlsx. See https://example.com/a/b.html, the folder /app/files/ and 1/2.5."
    assert documents.named_paths(text) == ["/app/out/memo.docx", "/app/out/calc.xlsx"]


# -- the model and the entry folder ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("base_url", "ref", "key_name"), [
    ("https://integrate.api.nvidia.com/v1", "nvidia:nvidia/nemotron-x", "NVIDIA_API_KEY"),
    ("http://host.docker.internal:4000/v1", "openai:nvidia/nemotron-x", "OPENAI_API_KEY")])
def test_the_model_the_kit_names(monkeypatch: pytest.MonkeyPatch, base_url: str, ref: str, key_name: str) -> None:
    for name in ("NVIDIA_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "TRIBOS_LLM_MODEL"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("MODEL_NAME", "nvidia/nemotron-x")
    monkeypatch.setenv("MODEL_BASE_URL", base_url)
    monkeypatch.setenv("MODEL_API_KEY", "k-123456")
    llm, name = model.connect()
    assert name == "nvidia/nemotron-x" and llm.model_name == "nvidia/nemotron-x"
    assert model.os.environ["TRIBOS_LLM_MODEL"] == ref and model.os.environ[key_name] == "k-123456"
    assert str(llm.root_async_client.base_url).rstrip("/") == base_url


def test_the_entry_folder(tmp_path: Path) -> None:
    import yaml

    kit, target = tmp_path / "kit", tmp_path / "entry"
    (kit / "sample_submissions").mkdir(parents=True)
    (kit / "sample_submissions" / "taskbridge.py").write_text("# bridge\n", encoding="utf-8")
    count = entry.build(target, kit)
    assert count > 100 and (target / "taskbridge.py").is_file() and (target / ".git").is_dir()
    assert (target / "tribos/eval/ple/serve.py").is_file() and (target / "tribos/evolve/harness_config.yaml").is_file()
    assert not (target / "tribos/evals").exists() and not (target / "tribos/eval/ablation").exists()
    settings = yaml.safe_load((target / "submission.yaml").read_text(encoding="utf-8"))
    assert settings["model_api"].startswith("openai-compatible/") and all(isinstance(v, str) for v in settings["env"].values())
    pins = (target / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "numpy==1.26.4" in pins and not any(p.startswith(("torch", "transformers")) for p in pins)
    locked = (target / "constraints.txt").read_text(encoding="utf-8").splitlines()
    assert "numpy==1.26.4" in locked and any(p.startswith("langsmith==") for p in locked)
    assert "-c {src}/constraints.txt" in settings["install"]
    assert b"\r" not in (target / "submission.yaml").read_bytes()
    (target / "artifacts").mkdir()
    (target / "tribos" / "stale.py").write_text("", encoding="utf-8")
    entry.build(target, kit)  # again: what it wrote is replaced, the rest stays
    assert (target / "artifacts").is_dir() and not (target / "tribos" / "stale.py").exists()


def test_the_entry_does_not_overwrite_a_foreign_folder(tmp_path: Path) -> None:
    (tmp_path / "sample_submissions").mkdir()
    (tmp_path / "sample_submissions" / "taskbridge.py").write_text("", encoding="utf-8")
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "mine.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="was not made by this command"):
        entry.build(foreign, tmp_path)
    with pytest.raises(SystemExit, match="outside this repository"):
        entry.build(entry.ROOT / "bench-entry", tmp_path)
    assert (foreign / "mine.txt").read_text(encoding="utf-8") == "x"
