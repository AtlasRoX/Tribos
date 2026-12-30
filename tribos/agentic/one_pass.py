"""
Solving and writing in one step (TRIBOS_ONE_PASS=auto; default off).

Off by default since the live runs of 2026-12-30 on the twelve engineering questions: with it, one run gave a wrong flight
distance (half the drag constant) and called it checked; without it, the same code had all 31 values right in the same time.

A question that is answered by calculation alone used to be worked twice: the engineering loop solved it, and a second
model call then wrote everything again (292 of 913 s on the twelve engineering questions of tests/quality). Here the last
step of the loop writes the answer next to its results, and that text becomes the first draft. Everything after the draft
stays: the audit of its mathematics, the verifier, the correction round, the clean-up and the notes.

The loop's answer is used only when nothing is in doubt. `refused_before` looks at the run before the loop starts (another
writer model, a fixed form, files, sources, ...), `refused_after` at what came out of it (a part left open, a step that
failed, a warning, a value that the text does not give). Any reason sends the run to the usual writer, which is given the
same evidence as before.
"""

from __future__ import annotations

import os
import re
from typing import Any

ASKED = "one_pass"  # in AgentState.bag: the loop is to write the answer
TEXT = "one_pass_answer"  # in AgentState.bag: what it wrote
MAX_OUTPUT_TOKENS = 8192  # for a turn that may hold the results and the whole answer
MIN_WORDS = 20

WRITE_THE_ANSWER = """You also write the answer that the researcher reads. When you finish, put it after the JSON object:
{"think": "...", "finish": {...}}
<answer>
the answer in Markdown, not JSON
</answer>
- Only a finish has an <answer>. When a finish is sent back, send the <answer> again only if its text has to change.
- Start with the result itself, in one sentence without a heading. Then answer the parts in the question's order under the question's own letters or numbers: the formula, the numbers put in, the value with its unit. End with any list the question asks for, in exactly the form it asks for.
- Every value is the one your steps computed, in the unit the question asks for, with 4 to 6 significant digits. Do not work anything out again by hand, and give no number that no step gave and the question does not state.
- Name each value or condition that you assumed. If the question leaves out a value that the answer needs, say so first.
- Mathematics is LaTeX: $...$ in a sentence, $$...$$ on its own line, units as \\text{...}. A symbol stands for one quantity only.
- Write to an engineer, in full sentences and briefly: no restated question, no list of the given values, no recap. Never mention steps, tools, scripts, runs or ids such as n1. Say that something was checked only when a step checked it, and say it as mathematics ("the reactions add up to the load")."""

_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?:\s*(?:[eE]|(?:\\times|\\cdot|×|·|x|\*)\s*10\s*\^?\s*\{?)\s*([-+−]?\d+))?")
_GROUPED = re.compile(r"(?<=\d)(?:\{,\}|,|\\,|\u202f|\u2009|\s)(?=\d{3}(?!\d))")
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_INTERNAL = re.compile(r"\b(?:r\d+_)?n\d{1,2}\b(?!\s*[=<>≤≥])|\b(?:calcula|dynamis|axiom|physis|substrate)_\w+|</?answer\b|\"finish\"", re.I)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_PREFIXES = (1.0, 1e3, 1e-3, 1e6, 1e-6, 100.0, 0.01)


def refused_before(run: Any) -> str:
    """Why the usual writer has to write this run's answer; "" when the engineering loop may."""
    from ..agents.question_text import typed_part
    from ..config.settings import get_str
    from ..files import requested_files

    if get_str("TRIBOS_ONE_PASS") == "off":
        return "switched off"
    state = run.agent_state
    if state is None:
        return "no working loop in this run"
    if os.getenv("TRIBOS_SYNTHESIS_MODEL", "").strip() not in ("", getattr(state.llm, "model_name", "")):
        return "another model is set for writing"
    if getattr(state.llm, "model_name", "") != run.model_name:
        return "the loop runs on another model than the one chosen for the answer"
    if state.effort_level not in ("low", "medium"):
        return f"{state.effort_level} effort asks for a separate reading of the results"
    need = getattr(run.ctx, "evidence_need", None)
    if need is None or need.level != "none" or need.kind not in ("self_contained", "closed_computation", "open"):
        return "the question may need sources"
    if getattr(run.output_contract, "strict_form", False):
        return "the question fixes the form of the answer"
    if run.requested_plan is not None or run.dataset_ids or getattr(run.ctx, "dataset_attachment", None) is not None:
        return "a requested simulation or a data set"
    question = run.clean_query or run.query or ""
    if requested_files(question):
        return "the question asks for files"
    if typed_part(question).strip() != question.strip():
        return "an attached file is part of the question"
    from ..agents.orchestration.plot_stage import PLOT_REQUEST_RE

    if PLOT_REQUEST_RE.search(question):
        return "the question asks for a plot"
    if (run.project_instructions or "").strip() or getattr(run.memory_pkg, "user_instructions", None):
        return "the user's own instructions apply to the answer"
    if run.resolved_query and run.resolved_query.strip() != question.strip():
        return "the question refers to an earlier one"
    if any(r is not None for r in run.tool_results.values()):
        return "other evidence was gathered"
    return ""


def numbers_of(text: str) -> list[tuple[float, float]]:
    """(value, half a unit of its last digit) of each number written in the text."""
    out = []
    for m in _NUMBER.finditer(_GROUPED.sub("", (text or "").translate(_SUPERSCRIPT))):
        power = int((m.group(2) or "0").replace("−", "-"))
        if abs(power) > 40:
            continue
        digits = len(m.group(1).partition(".")[2])
        out.append((float(m.group(1)) * 10.0**power, 0.5 * 10.0 ** (power - digits)))
    return out


def states(value: float, text_numbers: list[tuple[float, float]]) -> bool:
    """Whether the text gives this value: rounded to what it writes, with three digits or more, or in another prefix."""
    size = abs(value)
    if size == 0:
        return any(v == 0 for v, _half in text_numbers)
    for written, half in text_numbers:
        for factor in _PREFIXES:
            exact = size * factor
            if abs(exact - written) <= max(1.02 * half, 1e-9 * exact) and (half <= 0.006 * exact or abs(exact - written) <= 1e-9 * exact):
                return True
    return False


def refused_after(run: Any) -> str:
    """Why the answer that the loop wrote is not used; "" when it is."""
    from ..agents.orchestration.codeact_stage import failed_calculations_note, open_parts_note
    from ..writer.outline import task_outline
    from .engineering_loop import PHASE_KEY, SUMMARY_TOOL

    state = run.agent_state
    record = state.artifacts.get(PHASE_KEY)
    if not isinstance(record, dict) or not state.bag.get("engineering_loop_done"):
        return "the calculation did not finish"
    if not record.get("answered") or record.get("open_parts") or record.get("not_done") or open_parts_note(run):
        return "a part of the question is open"
    if record.get("stopped"):
        return f"the calculation was stopped: {record['stopped']}"
    handed = next((r.data for r in run.tool_results.values() if getattr(r, "tool_name", "") == SUMMARY_TOOL and r.success), {})
    for key, why in (("flags", "a warning has to be explained"), ("doubts", "a number may be misread"), ("lengths", "a length was read again"),
                     ("halved", "a length may be misread"),
                     ("constants", "a constant has two values")):
        if record.get(key):
            return why
    if handed.get("not_confirmed_by_any_step") or (record.get("reviews") and record["reviews"][-1]):
        return "a result is not confirmed"
    if any(not (n.get("status") == "done") for n in (state.artifacts.get("agent_plan") or {}).get("nodes") or []) or failed_calculations_note(run):
        return "a step failed"
    others = [k for k, r in run.tool_results.items() if r is not None and PHASE_KEY not in str(k)]
    if others:
        return "other evidence was gathered"
    if state.bag.get("steering"):
        return "the researcher steered the run"
    if any(str(n).startswith("TASK STATUS (") for n in run.scope_notes):
        return "the task is not complete"
    text = str(state.bag.get(TEXT) or "").strip()
    if not text:
        return "no complete answer came with the results"
    if len(text.split()) < MIN_WORDS or _CONTROL.search(text):
        return "the answer that came with the results is not usable"
    if found := _INTERNAL.search(text):
        return f"the answer names a step of the run ({found.group(0)})"
    results = [r for r in record.get("results") or [] if isinstance(r, dict)]
    if not results:
        return "no confirmed result"
    written = numbers_of(text)
    for row in results:
        try:
            value = float(row["value"])
        except (KeyError, TypeError, ValueError):
            return "a result is given in words"
        if not states(value, written):
            return f"the answer does not give {str(row.get('quantity') or 'a result')[:60]}"
    for said in record.get("assumptions") or []:
        if missing := [v for v, half in numbers_of(said) if not states(v, written)]:
            return f"an assumption is not stated in the answer ({missing[0]:g})"
    outline = task_outline(run.clean_query or run.query or "")
    for label, _asks in outline if len(outline) > 1 else []:
        name = re.escape(re.sub(r"[^\w]", "", label))
        if not re.search(rf"(?:^|[\s(*#])\(?{name}[).:]", text, re.I | re.M):
            return f"the answer has no part {label}"
    return ""


def answer_stands(run: Any) -> bool:
    """The loop computed every value, confirmed it and wrote the answer: nothing is left for another calculation."""
    state = run.agent_state
    if state is None or state.bag.get("one_pass_refused", "not asked"):
        return False
    try:
        return not refused_after(run)
    except Exception:  # noqa: BLE001 - what cannot be judged is worked again
        return False


def paragraphs(text: str) -> list[str]:
    """The answer in pieces for the page, which shows it as it arrives."""
    return [p for p in re.split(r"(?<=\n\n)", text) if p]


__all__ = ["ASKED", "MAX_OUTPUT_TOKENS", "TEXT", "WRITE_THE_ANSWER", "answer_stands", "numbers_of", "paragraphs", "refused_after", "refused_before", "states"]
