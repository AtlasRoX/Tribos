"""
An independent second solution, to check a final answer that no calculator computed.

The checks of tribos.verify look at the statements of an answer. A wrong method applied without a slip has none that is
false, and a chosen option often comes with no checkable statement at all. So the same model solves the question once
more, without seeing the answer, and the two final results are compared in code (tribos.verify.answer_match).

The second solution never replaces the answer: adjudicating a disagreement was tried and only overturned right answers
(docs/benchmarks/2026-11-06-failure-analysis.md). A disagreement is reported to the reader. Measured on 34 public STEM
questions answered twice (2026-12-25): where both agreed, the answer was right 28 times out of 28; they disagreed on 3,
and each time one of the two was wrong.

It starts together with the first draft, so it adds waiting time only when it takes longer than the draft and its
checks, and at most WAIT_S. An answer whose result a built-in calculator gave needs no second solution. Neither does a
result that a simulation or script of this run gave: the second solution has no tools, so it is the weaker of the two
(on 2026-12-25 it disagreed with both right simulation results of a live check).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .context import RunContext, logger

SOLVE_TIMEOUT_S = 180.0
WAIT_S = 60.0
CALCULATOR = "physis_engineering_calc"
SYSTEM = (
    "Solve the question independently and carefully. Work it out step by step, check the result once by another route, "
    "and keep the text short. End with one line that holds only the final result: \"Answer: <letter>\" for a "
    "multiple-choice question, otherwise \\boxed{<result with its unit>}."
)
_ASKS_RESULT = re.compile(
    r"\\boxed|\b(?:what (?:is|are|was|percentage|fraction|speed|angle|time|temperature|size)|how (?:far|long|high|fast|many|much|large)|"
    r"find|determine|calculate|compute|evaluate|estimate|solve|at what)\b", re.I)


def question_of(run: RunContext) -> str:
    return run.clean_query or run.resolved_query or run.query or ""


def option_letters(question: str) -> str:
    from ..question_text import is_choice_question, option_texts

    return "".join(chr(ord("A") + i) for i in range(len(option_texts(question)))) if is_choice_question(question) else ""


def has_one_result(run: RunContext) -> bool:
    """The question has a definite result to compare: an option to choose, or a value worked out from given numbers.
    Sources decide a literature question, and a proof has its own checks."""
    from ...verify.formal.prove import wants_proof
    from ...writer.outline import task_outline

    question = question_of(run)
    kind = str(getattr(getattr(run.ctx, "evidence_need", None), "kind", "") or "")
    if kind in ("literature", "current", "format") or getattr(run.ctx, "scope", "research") != "research" or wants_proof(question):
        return False
    if option_letters(question):
        return True
    return len(task_outline(question)) <= 1 and bool(_ASKS_RESULT.search(question)) and bool(re.search(r"\d", question))


def calculated(run: RunContext) -> bool:
    return any(getattr(r, "success", False) and getattr(r, "tool_name", "") == CALCULATOR for r in run.tool_results.values())


def start(run: RunContext) -> asyncio.Task[str] | None:
    """Begin the second solution in the background; None when it is switched off, not needed or not affordable."""
    from ...config.settings import get_bool
    from .llm_call import ask, budget_admits

    effort = str((run.agent_options or {}).get("effort_level") or "medium")
    if not get_bool("TRIBOS_SECOND_SOLVE") or effort == "low" or not run.llm_ok:
        return None
    if not has_one_result(run) or calculated(run) or not budget_admits(run, 1):
        return None
    return asyncio.create_task(ask(run, SYSTEM, question_of(run), phase="second_solve", timeout_s=SOLVE_TIMEOUT_S,
                                   model=run.synthesis_model))


@contextmanager
def alongside(run: RunContext) -> Iterator[asyncio.Task[str] | None]:
    """The second solution, running for as long as the block does; it never outlives a run that stops early."""
    task = start(run)
    try:
        yield task
    finally:
        if task is not None and not task.done():
            task.cancel()


async def finish(run: RunContext, task: asyncio.Task[str] | None) -> None:
    """Compare the finished answer with the second solution and keep the outcome in the verification report."""
    if run.verification_report is None or not has_one_result(run):
        if task is not None:
            task.cancel()
        return
    from ...verify.answer_match import final_result, same_answer
    from ...verify.run_claims import result_of_a_run

    record: dict[str, Any] = {"state": "not_confirmed", "detail": "No independent check of the final result finished."}
    if calculated(run) and any(str(c.claim_id).startswith("calc:") for c in run.verification_report.claims):
        record = {"state": "calculated", "detail": "A built-in calculator gave the result."}
    elif result_of_a_run(run.candidate_response or "", question_of(run), run.tool_results):
        record = {"state": "calculated", "detail": "A simulation or script made for this question gave the result."}
    elif task is not None:
        await run.emit("second_solve", "Solving the question a second time to check the result", status="running", agent="Verifier")
        text = ""
        try:
            text = await asyncio.wait_for(task, WAIT_S)
        except Exception as exc:  # noqa: BLE001 - without a second solution the result stays unconfirmed
            logger.info("second solution: %s: %s", type(exc).__name__, exc)
        if text:
            letters = option_letters(question_of(run))
            same = same_answer(run.candidate_response or "", text, letters)
            other = final_result(text, letters)[:160]
            record = {
                True: {"state": "agrees", "detail": "A second, independent solution reached the same result."},
                False: {"state": "differs", "detail": f"A second, independent solution reached another result: {other}"},
                None: {"state": "not_confirmed", "detail": "A second solution could not be compared with the answer."},
            }[same]
            record["second_result"] = other
        await run.emit("second_solve", {"agrees": "A second solution agrees", "differs": "A second solution disagrees"}.get(
            record["state"], "The final result was not confirmed"), record["detail"], agent="Verifier",
            status="error" if record["state"] == "differs" else "done")
    run.verification_report.final_answer = record


__all__ = ["alongside", "finish", "has_one_result", "start"]
