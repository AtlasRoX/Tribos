"""The server, its tools and its memory: results that reach the page, keys, tool errors, files and standing rules."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from tribos.tools.policy import extract_tool_policy
from tribos.utils.memory.research_memory import (
    MemoryType,
    ResearchMemoryEngine,
    VerificationStatus,
    classify_instructions,
)

ALICE = {"Authorization": "Bearer alice-token"}


@pytest.fixture
def api(monkeypatch):
    from fastapi.testclient import TestClient

    from app.backend import main as backend_main

    monkeypatch.delenv("TRIBOS_AUTH_MODE", raising=False)
    monkeypatch.delenv("TRIBOS_JWT_SECRET", raising=False)
    monkeypatch.setenv("TRIBOS_API_TOKENS", "alice-token:alice")
    return TestClient(backend_main.app, raise_server_exceptions=False), backend_main


def _strict(text: str) -> Any:
    """Parsed as the browser does: NaN and Infinity are errors."""

    def refuse(word: str) -> None:
        raise AssertionError(f"{word} is not JSON")

    return json.loads(text, parse_constant=refuse)


# --- Results that hold values JSON does not have --------------------------------------------------------------------

ODD = {"nan": float("nan"), "inf": np.float64("inf"), "flag": np.bool_(True), "row": np.array([1.0, np.nan]),
       ("a", 1): 2, np.int64(3): "x"}


@pytest.mark.asyncio
async def test_done_event_with_nan_is_readable_by_the_browser():
    from app.backend.main import sse_frames

    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    queue.put_nowait({"type": "done", "result": ODD})
    frames = [f async for f in sse_frames(queue, 1.0)]
    result = _strict(frames[0].removeprefix("data: "))["result"]
    assert result["nan"] is None and result["inf"] is None
    assert result["flag"] is True and result["row"] == [1.0, None]
    assert result["3"] == "x"


def test_chat_answers_when_a_tool_result_holds_numpy_values(api, monkeypatch):
    client, backend_main = api

    async def execute_inquiry(**_kwargs: Any) -> Any:
        return SimpleNamespace(to_dict=lambda: {"answer": "42", "data": ODD})

    monkeypatch.setattr(backend_main, "get_authoritative_orchestrator", lambda: SimpleNamespace(execute_inquiry=execute_inquiry))
    resp = client.post("/api/chat", json={"message": "What is it?"}, headers=ALICE)
    assert resp.status_code == 200
    body = _strict(resp.text)
    assert body["answer"] == "42" and body["data"]["flag"] is True


def test_job_events_with_nan_are_replayed(api):
    from tribos.agentic.jobs import get_job_manager

    client, _ = api
    store = get_job_manager().store
    job = store.create("alice", {"message": "hi"})["job_id"]
    store.append_event(job, 1, {"type": "done", "result": {"x": float("nan")}})
    store.update(job, status="succeeded", result={"x": float("nan")})

    replay = client.get(f"/api/jobs/{job}/events?stream=false", headers=ALICE)
    assert replay.status_code == 200
    assert _strict(replay.text)["events"][0]["result"] == {"x": None}
    line = next(x for x in client.get(f"/api/jobs/{job}/events", headers=ALICE).text.splitlines() if x.startswith("data: "))
    assert _strict(line.removeprefix("data: "))["result"] == {"x": None}
    assert _strict(client.get(f"/api/jobs/{job}", headers=ALICE).text)["result"] == {"x": None}


# --- API keys that cannot be sent -----------------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["sk-abc\u2013def1234567890", "sk-abc\ndef1234567890", "\u201csk-abcdef1234567890\u201d"])
def test_key_with_a_foreign_character_is_named_as_the_problem(api, key):
    from app.backend.main import check_caller_api_key
    from tribos.utils.llm.llm_factory import LLMUnavailableError, get_llm

    client, _ = api
    resp = client.post("/api/providers/openai/models", json={"api_key": key}, headers=ALICE)
    assert resp.status_code == 400 and "Copy it again" in resp.json()["detail"]
    with pytest.raises(ValueError, match="does not belong in a key"):
        check_caller_api_key(key)
    with pytest.raises(LLMUnavailableError, match="does not belong in a key"):
        get_llm(model_name="openai:gpt-5", api_key=key)
    assert check_caller_api_key(" sk-abcdef1234567890 ") == "sk-abcdef1234567890"


# --- Tool errors ----------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_network_timeout_without_text_is_named_and_counts_as_transport():
    from tribos.tools.registry import AdapterType, ToolRegistry, ToolUniverseEntry
    from tribos.tools.reliability import _TRANSPORT_ERROR_RE
    from tribos.tools.tool_input import ToolInput

    class Empty(ToolInput):
        pass

    async def fail() -> Any:
        raise httpx.ReadTimeout("")

    registry = ToolRegistry()
    registry.register(ToolUniverseEntry(name="part_server_slow", description="slow", domain="test",
                                        adapter_type=AdapterType.LOCAL_COMPUTE, input_schema=Empty), executor=fail)
    result = await registry.execute("part_server_slow")
    assert not result.success and _TRANSPORT_ERROR_RE.search(result.error or "")


@pytest.mark.asyncio
async def test_a_page_that_timed_out_does_not_count_as_opened(monkeypatch):
    from tribos.tools import web_search

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("", request=request)

    async def allowed(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(web_search, "_check_public_url", allowed)
    tool = web_search.FreeWebSearchClient(transport=httpx.MockTransport(handler))
    page = await tool.surf_url("https://example.com/")
    assert page["error"] == "The page did not answer in time"


# --- Sandbox reports ------------------------------------------------------------------------------------------------

def test_refused_code_says_which_rule_it_broke(monkeypatch):
    from tribos.extensions.sandbox import run_calcula_python

    monkeypatch.setenv("TRIBOS_SANDBOX", "on")
    monkeypatch.setenv("TRIBOS_SANDBOX_BACKEND", "subprocess")
    result = run_calcula_python("import os\nresult = os.getcwd()")
    assert not result.success
    assert "line 1" in result.error and "'os'" in result.error


def test_figures_that_were_left_out_are_reported():
    from tribos.agentic.sandbox.runner import result_notes

    text = "Generated 9 figures; limit is 6. Figures beyond 6 were omitted."
    assert result_notes({"notes": [], "warnings": [text]}) == [{"line": 0, "text": text}]


def test_a_code_session_says_once_that_figures_were_left_out(monkeypatch):
    from tribos.agentic.sandbox import gateway
    from tribos.agentic.sandbox.session import PythonSession

    note = {"line": 0, "text": "Generated 9 figures; limit is 6."}
    monkeypatch.setattr(gateway, "execute", lambda source, **_: {"status": "ok", "stdout": "", "notes": [note]})
    session = PythonSession()
    assert session.run("draw()").notes == [note["text"]]
    assert session.run("x = 1").notes == []


# --- A table with units, a footer or infinite values ------------------------------------------------------------------

def test_a_fit_finds_the_columns_whose_names_carry_a_unit():
    import math

    from tribos.dynamis.fitting import fit_ode

    t = [0.0, 1.0, 2.0, 3.0, 4.0]
    for unit in ("s", "min"):
        out = fit_ode(rhs={"x": "-k*x"}, initial_state={"x": 2.0}, parameters={"k": 1.0}, model_name=None, param_names=["k"],
                      initial_guess=None, data={f"t ({unit})": t, "x (m)": [2 * math.exp(-0.5 * v) for v in t]}, data_path=None,
                      time_column=None, column_mapping=None, bounds=None, n_starts=1, loss="linear", fit_initial_state=False,
                      seed=0, max_nfev=100, method="RK45")
        assert out["parameters"]["k"] == pytest.approx(0.5, rel=1e-3)
        assert any("per min" in w for w in out["warnings"]) == (unit == "min")


def test_cells_a_fit_cannot_use_are_named_at_upload(tmp_path):
    from tribos.datasets.validators import validate_table

    path = tmp_path / "log.csv"
    path.write_text("t,x\n0,1\n1,inf\nend,3\n", encoding="utf-8")
    warnings = " | ".join(validate_table(path, ".csv")[0].warnings)
    assert "row 4 ('end')" in warnings and "1 infinite value" in warnings


def test_a_scanned_paper_is_read_within_the_tools_own_limit():
    from tribos.papers import extract
    from tribos.tools.registry import get_tool_registry

    entry = get_tool_registry().get_entry("archivon_read_paper")
    assert extract.OCR_SECONDS + 15 <= entry.timeout_seconds


# --- Formulas in an exported answer ------------------------------------------------------------------------------------

def test_a_row_spacing_is_not_the_start_of_a_formula():
    from tribos.export.math_text import normalize_math

    aligned = "\\begin{aligned} a &= b \\\\[4pt] c &= d \\end{aligned}"
    for first in (f"$${aligned}$$", aligned, f"\\[{aligned}\\]"):
        out = normalize_math(f"{first}\n\nthen text words here\n\n\\[ x = 1 \\]\n\nafter \\[1\\]")
        assert out.split() == f"$${aligned}$$ then text words here $$x = 1$$ after \\[1\\]".split()


# --- The description of an attached file ----------------------------------------------------------------------------

def _describe(path: Any, kind: str = "table", sep: str | None = None) -> dict[str, Any]:
    from tribos.extensions.sandbox import _describe_resolved_file

    return _describe_resolved_file(SimpleNamespace(path=str(path), kind=kind, dataset_id="ds_1", name=path.name, sep=sep))


def test_small_values_keep_their_statistics_and_empty_cells_are_null(tmp_path):
    path = tmp_path / "c.csv"
    path.write_text("C_F,V\n4.7e-9,1\n4.8e-9,\n1.0e-9,3\n", encoding="utf-8")
    out = _describe(path, sep=",")
    assert out["summary_statistics"]["C_F"]["max"] == pytest.approx(4.8e-9)
    assert out["summary_statistics"]["C_F"]["mean"] == pytest.approx(3.5e-9)
    assert _strict(json.dumps(out))["head"][1] == {"C_F": 4.8e-9, "V": None}


def test_other_sheets_and_cut_lists_are_named(tmp_path):
    book = tmp_path / "a.xlsx"
    with pd.ExcelWriter(book) as writer:
        pd.DataFrame({"note": ["see next"]}).to_excel(writer, sheet_name="Readme", index=False)
        pd.DataFrame({"t": [1, 2], "T": [20.0, 21.0]}).to_excel(writer, sheet_name="Data", index=False)
    assert "'Data'" in _describe(book)["note"]

    h5py = pytest.importorskip("h5py")
    store = tmp_path / "a.h5"
    with h5py.File(store, "w") as fh:
        for i in range(130):
            fh[f"d{i}"] = np.arange(3)
    assert "100 of 130" in _describe(store, "hdf5")["note"]


def test_semicolon_table_with_decimal_commas_is_read_as_columns(tmp_path):
    path = tmp_path / "eu.csv"
    path.write_text("t;x\n0,0;1,5\n0,5;2,5\n1,0;3,5\n", encoding="utf-8")
    out = _describe(path, sep=",")
    assert out["head"][0] == {"t": 0.0, "x": 1.5} and out["n_columns"] == 2
    assert "decimal=','" in out["note"]


def test_cut_page_text_of_a_paper_is_announced(monkeypatch):
    from tribos import papers as paper_reader
    from tribos.extensions import papers

    pages = [{"page": i, "text": "a" * (5000 if i == 2 else 10), "ocr": False} for i in range(1, 46)]
    monkeypatch.setattr(papers, "_paper_path", lambda *_a: ("paper.pdf", {}, None))
    monkeypatch.setattr(paper_reader, "extract_paper", lambda _path: {"text": list(pages), "notes": ["older"]})
    data, error = papers._read("ds_000000000000")
    assert error is None and data["notes"][1] == "older"
    assert "page 2" in data["notes"][0] and "after page 40" in data["notes"][0]


# --- Standing instructions ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Does Newton's method always give the root?",
    "Why must a transformer always show a phase shift?",
    "Engineers always use a safety factor of 2 for ropes.",
    "Find the error in all answers.", "Explain why, in all my questions, the result is zero.",
    "The results always show a peak at 3 Hz.",
])
def test_a_question_is_not_a_rule_for_every_conversation(text):
    assert "profile" not in dict(classify_instructions(text)).values()


@pytest.mark.parametrize("text", [
    "Always use SI units.", "Could you always use SI units?", "You must always show units.",
    "Solve this, and always report the Reynolds number.", "Use SI units in all my answers.",
    "In every answer, use SI units.", "For all future questions use kN.",
    "From now on always use SI units.", "In your answers always use SI units.", "Whenever possible always cite sources.",
    "Your answers should always include units.", "SI units in all answers please.",
    "When you answer always give the uncertainty.", "As a rule always use g = 9.81.", "Also always include units.",
    "I want answers to always include units.", "Kindly always show steps.",
])
def test_a_real_rule_is_still_kept(text):
    assert dict(classify_instructions(text))[text] == "profile"


def test_questions_stored_as_rules_earlier_are_not_recalled(tmp_path):
    engine = ResearchMemoryEngine(storage_dir=str(tmp_path / "mem"))
    with engine._connect() as conn:
        for i, text in enumerate(["Does Newton's method always give the root?", "Always use SI units.",
                                  "Round, and in the end always report two decimals."]):
            engine._insert_node(conn.cursor(), "mem_ins", "old_thread", "alice", MemoryType.USER_INSTRUCTION, text, [],
                                {"origin": "user_instruction", "scope": "profile", "turn_id": f"t{i}"},
                                VerificationStatus.PROVISIONAL, 1.0, 1000.0 + i)
        conn.commit()
    assert engine.get_context_package("new_thread", user_id="alice").user_instructions == [
        "Round, and in the end always report two decimals.", "Always use SI units."]


# --- Tools the user switched off ------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Simulate a pendulum released from 60 degrees. Do not linearise the ODE.",
    "Simulate it, but don't stop the simulation before t = 20 s.",
    "Do not neglect drag in the simulation.",
    "No simulation time is given, choose one.",
    "Do not violate the building code. Size the beam.",
    "A pressure vessel with no design code given. Compute the thickness.",
    "Do not change the mass or the ODE.", "Don't skip the simulation.", "Do not run the simulation past 20 s.",
    "Do not only write code, explain it too.", "No code is specified for the weld.",
])
def test_a_condition_of_the_problem_does_not_switch_a_tool_off(text):
    policy = extract_tool_policy(text)
    assert not policy.prohibit_simulation and not policy.prohibit_code


@pytest.mark.parametrize("text, field", [
    ("Do not run any simulations.", "prohibit_simulation"), ("No simulation please.", "prohibit_simulation"),
    ("Do not use the simulation tool.", "prohibit_simulation"), ("Answer without running code.", "prohibit_code"),
    ("Don't use python.", "prohibit_code"), ("Do not write a script.", "prohibit_code"),
    ("Do not use web search, formal provers, or code execution.", "prohibit_code"),
    ("No formal proof, no web search, no code, no simulation.", "prohibit_code"),
    ("No formal proof, no web search, no code, no simulation.", "prohibit_simulation"),
    ("Do not search the web and no code.", "prohibit_code"),
    ("Solve by hand, without the help of code.", "prohibit_code"),
    ("Solve it without resorting to simulation.", "prohibit_simulation"),
    ("Do not solve this by simulation.", "prohibit_simulation"),
    ("Answer without any kind of simulation.", "prohibit_simulation"),
    ("Without relying on simulation or code.", "prohibit_simulation"),
    ("Without relying on simulation or code.", "prohibit_code"),
    ("No MATLAB code.", "prohibit_code"), ("No external code please.", "prohibit_code"),
    ("No actual code, just the maths.", "prohibit_code"), ("No need for code.", "prohibit_code"),
    ("Please avoid Monte Carlo simulation.", "prohibit_simulation"),
    ("Avoid a lengthy simulation.", "prohibit_simulation"), ("Don't use tools like Python.", "prohibit_code"),
    ("Do not employ Python.", "prohibit_code"), ("Do not utilize code.", "prohibit_code"),
    ("Do not make use of code.", "prohibit_code"), ("Don\u2019t run any code.", "prohibit_code"),
    ("Do not neglect friction: no code.", "prohibit_code"),
])
def test_a_real_prohibition_still_holds(text, field):
    assert getattr(extract_tool_policy(text), field)
