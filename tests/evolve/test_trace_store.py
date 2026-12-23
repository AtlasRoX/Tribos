"""Raw traces: complete, redacted, write-once, and readable by the proposer only for the train split."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tribos.evolve.trace_store import (
    TRACE_FILES,
    TaskTrace,
    TraceAccessError,
    TraceReader,
    TraceStore,
    build_trace,
    read_json,
)

PAYLOAD: dict[str, Any] = {
    "response": "x = 2",
    "framework_used": "agentic-plan-execute",
    "query_context": {"scope": "research"},
    "verification_report": {"status": "failed", "defects": [{"severity": "CRITICAL", "category": "MATH_CONSISTENCY"}]},
    "run_manifest": {"tool_calls": [{"seq": 1, "tool_name": "axiom_solve", "success": False, "error": "could not solve"}]},
    "execution_artifacts": {
        "framework_routing": {"chosen": "agentic-plan-execute", "confidence": 0.4},
        "agent_run": {"budget": {"used": {"tokens": 900}}, "phases": [{"phase": "math_agent"}]},
        "math_agent": {"steps": [{"tool": "axiom_solve", "failure": "tool_cannot_solve"},
                                 {"tool": "axiom_nsolve", "failure": "none"}]},
        "formal_proof": {"status": "failed", "attempts": [{"attempt": 0, "error": "unsolved goals"}]},
    },
    "thoughts": [{"id": "synthesis", "status": "error", "title": "model", "text": "timeout"},
                 {"id": "context_gate", "status": "done", "extra": {"context_gate": {"admitted": 3}}}],
}


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_a_trace_keeps_every_failed_attempt(tmp_path: Path) -> None:
    trace = build_trace("Solve it.", PAYLOAD, tool_io=[{"tool_name": "axiom_solve", "output": None}])
    folder = TraceStore(tmp_path).write("cand_001", "train", "task_001", trace, {"outcome": "failed"})
    assert folder == tmp_path.resolve() / "candidates" / "cand_001" / "traces" / "task_001"
    assert {p.name for p in folder.iterdir()} == {*TRACE_FILES, "outcome.json"}
    calls = lines(folder / "tool_calls.jsonl")
    assert [c["source"] for c in calls] == ["registry", "tool_io", "math_agent", "math_agent", "lean", "activity"]
    assert calls[2]["failure"] == "tool_cannot_solve" and calls[4]["error"] == "unsolved goals"
    assert read_json(folder / "context_gate.json") == {"admitted": 3}
    assert read_json(folder / "router_plan.json")["routing"]["confidence"] == 0.4
    assert read_json(folder / "verify_report.json")["defects"][0]["severity"] == "CRITICAL"
    assert (folder / "question.txt").read_text(encoding="utf-8") == "Solve it.\n"


def test_a_crashed_run_still_leaves_a_trace() -> None:
    trace = build_trace("q", {}, error="ValueError: boom")
    assert trace.tool_calls == [{"source": "run", "status": "error", "error": "ValueError: boom"}]
    assert trace.final_answer == ""


def test_secrets_are_redacted_everywhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "zz-secret-value-123456"
    monkeypatch.setenv("META_API_KEY", secret)
    trace = TaskTrace(question=f"q {secret}", router_plan={"api_key": "abc", "n": secret},
                      tool_calls=[{"arguments": {"header": secret}}], final_answer=secret,
                      verify_report={"x": [secret]}, context_gate={"y": secret})
    folder = TraceStore(tmp_path).write("c", "train", "t", trace, {"reason": secret})
    for path in folder.iterdir():
        assert secret not in path.read_text(encoding="utf-8"), path.name
    assert read_json(folder / "router_plan.json")["api_key"] == "<redacted>"


def test_hidden_splits_are_stored_apart_and_traces_are_write_once(tmp_path: Path) -> None:
    store = TraceStore(tmp_path)
    for split in ("regression", "held_out"):
        folder = store.write("c", split, "t", TaskTrace(question="q"), {})
        assert folder == tmp_path.resolve() / "sealed" / "c" / split / "t"
    with pytest.raises(FileExistsError):
        store.write("c", "held_out", "t", TaskTrace(question="other"), {})
    for bad in ("../x", "", "a/b", "a.b", "-x"):
        with pytest.raises(ValueError):
            store.task_dir(bad, "train", "t")
    with pytest.raises(ValueError):
        store.task_dir("c", "test", "t")  # type: ignore[arg-type]


# -- the proposer's reader ------------------------------------------------------------------------------------------------

@pytest.fixture
def reader(tmp_path: Path) -> TraceReader:
    store = TraceStore(tmp_path)
    store.write("c", "train", "t1", build_trace("Solve it.", PAYLOAD), {"outcome": "failed"})
    store.write("c", "regression", "r1", TaskTrace(question="HIDDEN"), {})
    store.write("c", "held_out", "h1", TaskTrace(question="HIDDEN"), {})
    (tmp_path / "archive.json").write_text("HIDDEN", encoding="utf-8")
    (tmp_path / "candidates" / "c" / "gate.json").write_text("HIDDEN", encoding="utf-8")
    return TraceReader(tmp_path)


def test_the_reader_lists_reads_and_searches_train_traces(reader: TraceReader) -> None:
    assert reader.list_dir("candidates/c/traces") == ["t1/"]
    assert "tool_calls.jsonl" in reader.list_dir("candidates/c/traces/t1/")
    path = "candidates/c/traces/t1/tool_calls.jsonl"
    hits = reader.grep("UNSOLVED goals", "candidates/c/traces")
    assert len(hits) == 1 and hits[0].startswith(f"{path}:")
    assert reader.read_file(path, 0, 20).endswith("continue at offset 20]")
    assert reader.opened == {path}


@pytest.mark.parametrize("path", [
    "", ".", "archive.json", "sealed", "sealed/c/regression/r1/question.txt", "candidates", "candidates/c",
    "candidates/c/gate.json", "candidates/c/traces/../gate.json", "candidates/c/traces/../../../sealed/c/held_out",
    "candidates/../sealed/traces", "candidates\\c\\traces\\..\\gate.json", "C:/Windows/win.ini", "/etc/passwd",
])
def test_the_reader_opens_nothing_else(reader: TraceReader, path: str) -> None:
    for call in (lambda: reader.list_dir(path), lambda: reader.read_file(path), lambda: reader.grep("hidden", path)):
        with pytest.raises((TraceAccessError, FileNotFoundError)):
            call()
    assert reader.opened == set()


def test_a_link_inside_the_traces_cannot_step_out(reader: TraceReader) -> None:
    link = reader.root / "candidates" / "c" / "traces" / "out"
    target = reader.root / "sealed"
    if sys.platform == "win32":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
    else:
        link.symlink_to(target, target_is_directory=True)
    with pytest.raises(TraceAccessError):
        reader.read_file("candidates/c/traces/out/c/regression/r1/question.txt")
    try:
        hits = reader.grep("HIDDEN", "candidates/c/traces")
    except TraceAccessError:
        hits = []
    assert not hits


def test_searches_are_bounded(reader: TraceReader) -> None:
    folder = reader.root / "candidates" / "c" / "traces" / "t1"
    (folder / "big.txt").write_text("needle\n" * 500, encoding="utf-8")
    hits = reader.grep("needle", "candidates/c/traces")
    assert len(hits) == TraceReader.MAX_MATCHES + 1 and "stopped" in hits[-1]
    with pytest.raises(ValueError):
        reader.grep("  ", "candidates/c/traces")
