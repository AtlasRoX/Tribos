"""
Weakness mining: group the failing and the costly train rollouts of one candidate by failure mode.

The miner reads the raw trace files, never a summary, and only the train split. Each cluster names the exact trace
files that show the failure, so that a proposal can cite them. It is deterministic: no model is asked.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .trace_store import OUTCOME_FILE, TraceStore, read_json

HIGH_COST_FACTOR = 1.5
_SEVERITY = {"critical_defect": 5, "run_error": 4, "wrong_answer": 4, "no_answer": 4, "defect": 3, "lean": 3,
             "math_agent": 3, "tool_error": 2, "budget": 2, "not_evaluated": 2, "partial": 1, "high_cost": 1}


class Cluster(BaseModel):
    mode: str  # e.g. "tool_error:axiom_solve:VALIDATION_ERROR"
    tasks: list[str]
    evidence: list[str] = Field(default_factory=list)  # trace files, relative to the run folder
    example: str = ""
    weight: int = 0


def _slug(text: Any, limit: int = 40) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(text or "unknown")).strip("_")[:limit] or "unknown"


def _calls(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def task_modes(folder: Path) -> list[tuple[str, str, str]]:
    """(mode, file that shows it, example) for one task's trace folder."""
    outcome = read_json(folder / OUTCOME_FILE)
    status = outcome.get("outcome")
    out: list[tuple[str, str, str]] = []
    if status != "verified":
        reasons = "; ".join(outcome.get("reasons") or [])
        if outcome.get("critical_defects"):
            out += [(f"critical_defect:{_slug(d.partition(']')[2].partition(':')[0])}", "verify_report.json", d)
                    for d in outcome.get("defects") or [] if d.startswith("[CRITICAL]")]
        out += [(f"defect:{_slug(d.partition(']')[2].partition(':')[0])}", "verify_report.json", d)
                for d in outcome.get("defects") or [] if not d.startswith("[CRITICAL]")]
        wrong = [c for c in outcome.get("failed_checks") or [] if not c.startswith("answer.verified")]
        if wrong:
            nothing = any("no number found" in c or "no expression found" in c for c in wrong)
            out.append(("no_answer" if nothing else "wrong_answer", "final_answer.md", wrong[0]))
        elif status == "failed" and not (folder / "final_answer.md").read_text(encoding="utf-8").strip():
            out.append(("no_answer", "final_answer.md", reasons or "the run returned no answer"))
        if status == "not_evaluated":
            out.append((f"not_evaluated:{outcome.get('engine')}", "verify_report.json",
                        reasons or "the verifier evaluated no claim of this answer"))
        if status == "partial":
            out.append(("partial:unchecked_claims", "verify_report.json", "some claims could not be checked"))
    for call in _calls(folder / "tool_calls.jsonl"):
        source = call.get("source")
        if source == "registry" and call.get("success") is False:
            out.append((f"tool_error:{_slug(call.get('tool_name'))}:{_slug(call.get('error_type'))}", "tool_calls.jsonl",
                        str(call.get("error") or "")))
        elif source == "math_agent" and call.get("failure") not in (None, "", "none"):
            out.append((f"math_agent:{_slug(call.get('failure'))}", "tool_calls.jsonl", str(call.get("error") or "")))
        elif source == "lean" and call.get("status") != "verified":
            out.append((f"lean:{_slug(call.get('status'))}", "tool_calls.jsonl", str(call.get("error") or "")))
        elif source == "run":
            out.append(("run_error", "tool_calls.jsonl", str(call.get("error") or "")))
    budget = (read_json(folder / "router_plan.json").get("budget") or {})
    stopped = budget.get("exhausted_reason") or (budget.get("reserve") or {}).get("optional_stopped_reason")
    if stopped:
        out.append(("budget:stopped", "router_plan.json", str(stopped)))
    return out


def mine(store: TraceStore, candidate: str) -> list[Cluster]:
    """The candidate's failure modes on the train split, the most severe and frequent first."""
    root = store.candidate_dir(candidate) / "traces"
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    found: dict[str, Cluster] = {}

    def add(mode: str, task: str, path: Path, example: str) -> None:
        cluster = found.setdefault(mode, Cluster(mode=mode, tasks=[]))
        if task not in cluster.tasks:
            cluster.tasks.append(task)
        name = store.relative(path)
        if name not in cluster.evidence:
            cluster.evidence.append(name)
        cluster.example = cluster.example or " ".join(example.split())[:300]

    tokens: dict[str, int] = {}
    for folder in folders:
        for mode, file, example in task_modes(folder):
            add(mode, folder.name, folder / file, example)
        used = read_json(folder / OUTCOME_FILE).get("tokens")
        if isinstance(used, int):
            tokens[folder.name] = used
    if tokens:
        median = statistics.median(tokens.values())
        for task, used in tokens.items():
            if median and used > HIGH_COST_FACTOR * median:
                add("high_cost:tokens", task, root / task / "router_plan.json",
                    f"{used} tokens against a median of {median:.0f}")
    for cluster in found.values():
        cluster.weight = _SEVERITY.get(cluster.mode.partition(":")[0], 1) * len(cluster.tasks)
    return sorted(found.values(), key=lambda c: (-c.weight, c.mode))
