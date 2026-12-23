"""
Raw execution traces on the filesystem.

Raw traces beat summaries for an agent that has to find out why a run failed, so the full record of every rollout is
kept as plain files (docs/agentic/self-improving-outer-loop.md):

    <run>/candidates/<candidate>/traces/<task>/          train tasks: what the proposer may read
        question.txt  router_plan.json  tool_calls.jsonl  context_gate.json  verify_report.json  final_answer.md
        outcome.json
    <run>/sealed/<candidate>/<split>/<task>/             regression and held-out tasks, same files

The two trees are separate on purpose: `TraceReader`, the only thing a proposer gets, can open nothing outside
`candidates/*/traces`. Every value is passed through the secret redaction of the evaluation cassettes before it is
written, and a trace is written once: a second write to the same task is an error.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..evals.cassette import redact
from ..utils.files import replace_file

Split = Literal["train", "regression", "held_out"]
SPLITS: tuple[Split, ...] = ("train", "regression", "held_out")
TRACE_FILES = ("question.txt", "router_plan.json", "tool_calls.jsonl", "context_gate.json", "verify_report.json",
               "final_answer.md")
OUTCOME_FILE = "outcome.json"
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")


def check_id(value: str) -> str:
    """A run, candidate or task id that is safe as a folder name."""
    if not _ID_RE.match(value):
        raise ValueError(f"not a valid id: {value!r}")
    return value


def write_text(path: Path, text: str) -> None:
    """Write through a temporary file, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n", errors="replace")
    replace_file(tmp, path)


def write_json(path: Path, value: Any) -> None:
    write_text(path, json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class TaskTrace:
    """The full record of one rollout."""

    question: str
    router_plan: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    context_gate: dict[str, Any] = field(default_factory=dict)
    verify_report: dict[str, Any] = field(default_factory=dict)
    final_answer: str = ""


def _dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [dict(v) for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def build_trace(question: str, payload: dict[str, Any], *, tool_io: Iterable[dict[str, Any]] = (),
                error: str | None = None) -> TaskTrace:
    """The trace of one orchestrator result (`to_dict()`).

    tool_calls holds, in this order, one line per event with a `source`: `registry` (a call of the run manifest),
    `tool_io` (its full arguments and output), `math_agent` (each attempt of the mathematics agent with its verdict),
    `lean` (each formalisation attempt with the compiler's messages) and `activity` (a step that ended in an error)."""
    artifacts = _dict(payload.get("execution_artifacts"))
    manifest = _dict(payload.get("run_manifest"))
    math_agent, formal = _dict(artifacts.get("math_agent")), _dict(artifacts.get("formal_proof"))
    thoughts = _dicts(payload.get("thoughts"))
    calls: list[dict[str, Any]] = [{"source": "registry", **c} for c in _dicts(manifest.get("tool_calls"))]
    calls += [{"source": "tool_io", **c} for c in tool_io]
    calls += [{"source": "math_agent", **s} for s in _dicts(math_agent.get("steps"))]
    calls += [{"source": "lean", **a} for a in _dicts(formal.get("attempts"))]
    if formal and not formal.get("attempts"):
        calls.append({"source": "lean", "status": formal.get("status"), "error": formal.get("error")})
    calls += [{"source": "activity", **{k: t.get(k) for k in ("id", "stage", "title", "text", "status")}}
              for t in thoughts if t.get("status") == "error"]
    if error:
        calls.append({"source": "run", "status": "error", "error": error})
    gate = next((_dict(_dict(t.get("extra")).get("context_gate") or t.get("context_gate")) for t in thoughts
                 if t.get("id") == "context_gate"), {})
    run = _dict(artifacts.get("agent_run"))
    return TaskTrace(
        question=question,
        router_plan={
            "routing": _dict(artifacts.get("framework_routing")),
            "framework_used": payload.get("framework_used"),
            "agent_plan": artifacts.get("agent_plan"),
            "query_context": _dict(payload.get("query_context")),
            "phases": run.get("phases"),
            "decisions": run.get("decisions"),
            "budget": _dict(run.get("budget")),
        },
        tool_calls=calls,
        context_gate=gate,
        verify_report=_dict(payload.get("verification_report")),
        final_answer=str(payload.get("response") or ""),
    )


class TraceStore:
    """Writes the traces of one run, and tells where they are."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir.resolve()

    def candidate_dir(self, candidate: str) -> Path:
        return self.run_dir / "candidates" / check_id(candidate)

    def sealed_dir(self, candidate: str) -> Path:
        """Results on the splits the proposer must never see."""
        return self.run_dir / "sealed" / check_id(candidate)

    def task_dir(self, candidate: str, split: Split, task: str) -> Path:
        if split not in SPLITS:
            raise ValueError(f"unknown split: {split!r}")
        if split == "train":
            return self.candidate_dir(candidate) / "traces" / check_id(task)
        return self.sealed_dir(candidate) / split / check_id(task)

    def write(self, candidate: str, split: Split, task: str, trace: TaskTrace, outcome: dict[str, Any]) -> Path:
        folder = self.task_dir(candidate, split, task)
        if folder.exists():
            raise FileExistsError(f"the trace of {task} for {candidate} already exists")
        clean = {
            "question.txt": str(redact(trace.question)) + "\n",
            "router_plan.json": _json(redact(trace.router_plan)),
            "tool_calls.jsonl": "".join(json.dumps(redact(c), ensure_ascii=False, default=str) + "\n"
                                        for c in trace.tool_calls),
            "context_gate.json": _json(redact(trace.context_gate)),
            "verify_report.json": _json(redact(trace.verify_report)),
            "final_answer.md": str(redact(trace.final_answer)) + "\n",
            OUTCOME_FILE: _json(redact(outcome)),
        }
        for name, text in clean.items():
            write_text(folder / name, text)
        return folder

    def relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.run_dir).as_posix()


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n"


class TraceAccessError(PermissionError):
    """A read outside the train traces."""


class TraceReader:
    """Read-only inspection of the train traces: list_dir, read_file and grep, with paths relative to the run folder.

    Everything is refused except `candidates/<id>/traces/...`; links are resolved first, so a path cannot step out."""

    MAX_READ_CHARS = 20_000
    MAX_MATCHES = 60
    MAX_FILE_BYTES = 5_000_000

    def __init__(self, run_dir: Path) -> None:
        self.root = run_dir.resolve()
        self.opened: set[str] = set()  # every file the proposer looked at (a citation must be one of them)

    def _resolve(self, path: str) -> Path:
        raw = str(path).replace("\\", "/").strip().strip("/")
        if not raw or raw == ".":
            raise TraceAccessError("start at candidates/<id>/traces")
        parts = raw.split("/")
        if any(p in ("", ".", "..") or ":" in p or "\0" in p for p in parts):
            raise TraceAccessError(f"not a plain relative path: {path!r}")
        if len(parts) < 3 or parts[0] != "candidates" or parts[2] != "traces":
            raise TraceAccessError(f"{raw} is not under candidates/<id>/traces, the only folder that can be read")
        base = (self.root / parts[0] / parts[1] / "traces").resolve()
        target = (self.root / raw).resolve()
        if base != self.root / parts[0] / parts[1] / "traces" or not target.is_relative_to(base):
            raise TraceAccessError(f"{raw} leaves the trace folder")
        if not target.exists():
            raise FileNotFoundError(raw)
        return target

    def list_dir(self, path: str) -> list[str]:
        target = self._resolve(path)
        if not target.is_dir():
            raise NotADirectoryError(path)
        return sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())

    def _text(self, target: Path) -> str:
        if target.stat().st_size > self.MAX_FILE_BYTES:
            raise TraceAccessError(f"{target.name} is too large to read; use grep")
        self.opened.add(target.relative_to(self.root).as_posix())
        return target.read_text(encoding="utf-8", errors="replace")

    def read_file(self, path: str, offset: int = 0, limit: int = MAX_READ_CHARS) -> str:
        """A slice of a file by character; the result says when more follows."""
        target = self._resolve(path)
        if not target.is_file():
            raise IsADirectoryError(path)
        text = self._text(target)
        start = max(0, int(offset))
        end = start + max(1, min(int(limit), self.MAX_READ_CHARS))
        more = f"\n[... {len(text) - end} more characters, continue at offset {end}]" if end < len(text) else ""
        return text[start:end] + more

    def grep(self, text: str, path: str) -> list[str]:
        """Lines that contain `text` (plain, ignoring case), as "file:line: content". Plain text, not a pattern: a
        model-written regular expression could take exponential time."""
        needle = str(text).lower()
        if not needle.strip():
            raise ValueError("nothing to search for")
        target = self._resolve(path)
        files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        out: list[str] = []
        for f in files:
            f = self._resolve(f.relative_to(self.root).as_posix())
            if f.stat().st_size > self.MAX_FILE_BYTES:
                continue
            name = f.relative_to(self.root).as_posix()
            hits = [(i, line) for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1)
                    if needle in line.lower()]
            if hits:
                self.opened.add(name)
            for i, line in hits:
                out.append(f"{name}:{i}: {line.strip()[:300]}")
                if len(out) >= self.MAX_MATCHES:
                    return [*out, f"[stopped at {self.MAX_MATCHES} matches]"]
        return out
