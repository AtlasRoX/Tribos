"""
The stand-in model of a dry run: no network, no key, no intelligence.

It plans the tool calls a task names and copies the results it finds in the evidence into a short answer. It holds no
expected answers, so a dry run still shows whether the router, the tools, the mathematics agent and the verifier work
together on a task. It says nothing about how a real model would do, and every report of a dry run says so.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage

MODEL_NAME = "offline-stand-in"
NO_RESULT = "No tool returned a result for this question, so there is no answer to report."
_PHASE = re.compile(r"^\s*\[phase:([a-z0-9_]+)\]")
_NUMBER = r"(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
_FINAL_STATE = re.compile(rf'<final_state at_time="{_NUMBER}">([^<]*)</final_state>')
_SAMPLES = re.compile(r'<trajectory_samples columns="([^"]*)"[^>]*>([^<]*)</trajectory_samples>')


def _named_result(evidence: str, name: str) -> str | None:
    """The value of `<result name="..." value="...">`; the name may be given by its beginning."""
    m = re.search(rf'<result name="{re.escape(name)}[^"]*"[^>]*?\bvalue="{_NUMBER}"', evidence)
    return m.group(1) if m else None


def _state(evidence: str, name: str, at: float | None) -> str | None:
    """A state variable of a simulation: at the sampled time `at`, else at the end of the run."""
    final = _FINAL_STATE.search(evidence)
    if final and (at is None or abs(float(final.group(1)) - at) < 1e-9):
        value = json.loads(html.unescape(final.group(2))).get(name)
        return None if value is None else repr(value)
    samples = _SAMPLES.search(evidence)
    if samples and at is not None:
        columns = [c.strip() for c in samples.group(1).split(",")]
        for row in json.loads(samples.group(2)) if name in columns else []:
            if abs(float(row[0]) - at) < 1e-9:
                return repr(row[columns.index(name)])
    return None


class OfflineModel:
    """Chat-model stand-in: `ainvoke` only, which is what the pipeline falls back to when a model cannot stream."""

    temperature = 0.0

    def __init__(self, script: dict[str, Any] | None = None) -> None:
        self.script = script or {}

    def respond(self, system: str, user: str) -> str:
        phase = _PHASE.match(system)
        if phase:
            if phase.group(1) == "plan_execute" and "<observations>" not in user:
                nodes = self.script.get("plan_nodes") or []
                return json.dumps({"rationale": "the calculator named by the task", "nodes": nodes})
            return "{}"
        draft = re.search(r"<draft>\s*(.*?)\s*</draft>", user, re.S)
        if draft:  # an editing pass: nothing to improve
            return html.unescape(draft.group(1))
        return self._answer(user.partition("<tool_status>")[0])

    def _answer(self, evidence: str) -> str:
        lines: list[str] = []
        final = ""
        found = (re.search(r"<math_answer_latex>(.*?)</math_answer_latex>", evidence, re.S)
                 or re.search(r"<math_answer>(.*?)</math_answer>", evidence, re.S))
        if found and "<math_invalidated" not in evidence:
            final = html.unescape(found.group(1)).strip()
            asked = str(self.script.get("statement") or "")
            lines.append(f"$${asked} = {final}$$" if asked else f"The computed result is ${final}$.")
        for item in self.script.get("report") or []:
            name = str(item.get("field"))
            value = _named_result(evidence, name) or _state(evidence, name, item.get("at"))
            if value is not None:
                final = value
                lines.append(f"The {item.get('label')} is {value} {item.get('unit') or ''}".rstrip() + ".")
        if not lines:
            return NO_RESULT
        return "\n\n".join([*lines, f"\\boxed{{{final}}}"])

    async def ainvoke(self, messages: Any, *_args: Any, **_kwargs: Any) -> AIMessage:
        system = str(getattr(messages[0], "content", "")) if messages else ""
        user = str(getattr(messages[-1], "content", "")) if messages else ""
        return AIMessage(content=self.respond(system, user))


# The changes a dry run proposes, in this order. A fixed list: nobody derived them from the traces.
DRY_RUN_CHANGES: tuple[dict[str, Any], ...] = (
    {"router.llm_weight": 0.55},
    {"context_gate.budget_chars": 4000},
    {"tools.math_max_repairs": 2, "tools.math_time_budget_s": 60.0},
    {"budget.max_plan_nodes": 8},
    {"tools.lean_budget_s": 90.0},
)


def scripted_proposer(messages: Sequence[dict[str, str]]) -> str:
    """The proposer of a dry run: opens the trace files of the first failure cluster, then proposes the next change of
    the fixed list. It goes through the same conversation, checks and gate as a model."""
    brief = json.loads(messages[1]["content"].partition("Brief:\n")[2])
    clusters = brief["failure_clusters"]
    evidence = clusters[0]["evidence"][:2] if clusters else []
    turn = sum(1 for m in messages if m["role"] == "assistant")
    if turn < len(evidence):
        return json.dumps({"tool": "read_file", "path": evidence[turn]})
    return json.dumps({"proposal": {
        "failure_mode": clusters[0]["mode"] if clusters else "none found",
        "rationale": "Dry run: this change is the next entry of a fixed list and was not derived from the cited traces.",
        "expected_effect": "None claimed; the dry run exercises the loop.",
        "evidence": evidence,
        "changes": DRY_RUN_CHANGES[len(brief["earlier_attempts"]) % len(DRY_RUN_CHANGES)],
    }})
