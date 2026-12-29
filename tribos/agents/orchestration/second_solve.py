"""
An independent second solution, to check a final answer that no calculator computed.

The checks of tribos.verify look at the statements of an answer. A wrong method applied without a slip has none that is
false, and a chosen option often comes with no checkable statement at all. So the same model solves the question once
more, without seeing the answer, and the two final results are compared in code (tribos.verify.answer_match).

Where Tribos may run code, the second solution is a program that the model writes from the question alone and Tribos runs:
its result is computed, not guessed, and it can also be compared with the result of a simulation or script. A question
with nothing to compute, or a server that runs no code, gets a solution in words.

An agreement is a hint, not proof: the same model may misread the question twice in the same way. The wording says so.

The second solution never replaces the answer: adjudicating a disagreement was tried and only overturned right answers
(docs/benchmarks/2026-11-06-failure-analysis.md). A disagreement is reported to the reader. Measured on 34 public STEM
questions answered twice (2026-12-25): where both agreed, the answer was right 28 times out of 28; they disagreed on 3,
and each time one of the two was wrong.

It starts together with the first draft, so it adds waiting time only when it takes longer than the draft and its
checks, and at most WAIT_S. An answer whose result a built-in calculator gave needs no second solution. A result that a
simulation or script of this run gave is compared only with a program: a solution in words is the weaker of the two (on
2026-12-25 it disagreed with both right simulation results of a live check).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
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
PROGRAM_SYSTEM = (
    "Solve the question independently with one Python program. The program is run for you; do not guess its output.\n"
    "First write a few short lines: what each number of the question stands for, exactly as it is worded (the whole or a half, a "
    "radius or a diameter, per side or in total, gauge or absolute, which unit), and the equations you use.\n"
    "Then write exactly one ```python block. It takes the numbers from the question, converts them to SI units and computes the "
    "result. numpy, scipy, sympy and mpmath are available; there is no input, file or network. Integrate a system that changes in "
    "time with scipy.integrate.solve_ivp (rtol 1e-9, atol 1e-11, and an event for the moment a condition is met). Its last output "
    "is one line print(\"RESULT:\", value, \"unit\") in the unit the question asks for, or print(\"RESULT:\", \"B\") with the letter "
    "of the option that the computed value picks. Print one such line per value when the question asks for several.\n"
    "Use the exact relation, not one that holds only for a dilute, small or slow case, unless the question asks for it. Stop with an "
    "error when a list of roots or terms that the result needs is empty.\n"
    "Only when there is nothing to compute, write no program: work it out in words and end with one line \"Answer: <letter>\" for a "
    "multiple-choice question, otherwise \\boxed{<result with its unit>}."
)
PROGRAM_TIMEOUT_S = 45.0
HINT = "This is a hint, not proof."
CONTRADICTED_SCORE = 0.5  # of 25 saved answers that a second solution contradicted, 8 were right (2026-12-26)
CLOSE = 0.1  # results this near to each other differ by an approximation more often than by a mistake
_CODE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S | re.I)
_RESULT = re.compile(r"^[ \t]*RESULT:[ \t]*(\S.*?)[ \t]*$", re.M)
_ASKS_RESULT = re.compile(
    r"\\boxed|\b(?:what (?:is|are|was|percentage|fraction|speed|angle|time|temperature|size)|how (?:far|long|high|fast|many|much|large)|"
    r"find|determine|calculate|compute|evaluate|estimate|solve|at what)\b", re.I)


@dataclass(frozen=True)
class Second:
    """A second solution: its final result as an answer would state it, and the program that computed it, if one did."""

    text: str
    program: str = ""
    problem: str = ""  # why no program gave a result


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


def run_program(code: str, letters: str = "") -> tuple[str, str]:
    """(the result the program printed, as an answer states it; what went wrong). One of the two is empty."""
    from ...agentic.sandbox.gateway import execute

    report = execute(code, timeout_s=PROGRAM_TIMEOUT_S)
    if report.get("status") != "ok":
        why = [report.get("error"), report.get("stderr"), *(report.get("violations") or [])]
        return "", "\n".join(str(w) for w in why if w)[-1500:] or "the program did not run"
    lines = _RESULT.findall(str(report.get("stdout") or "").replace("\r\n", "\n"))
    if not lines:
        return "", "the program ran and printed no RESULT line"
    if letters:
        picked = lines[-1].strip("() .").upper()
        return (f"Answer: {picked}", "") if len(picked) == 1 and picked in letters else ("", f"{lines[-1]!r} is not one of the options {letters}")
    if any(re.search(r"\b(?:nan|inf|none)\b", line, re.I) for line in lines):
        return "", f"the program printed no usable value: {'; '.join(lines)[:200]}"
    return "\\boxed{" + "; ".join(lines[:6]) + "}", ""


def _given_back(question: str, result: str) -> str:
    """The quantity of the question that a program returned as its result; "" when the result is none of them. The plate
    programs of 2026-12-26 found no root of their equation, summed nothing and returned the 35 °C of the fluid."""
    from ...harness.engineering_gates import convert_unit, given_quantities
    from ...verify.answer_match import _same_value, values

    found = values(result)
    if len(found) != 1:
        return ""
    number, unit = found[0]
    # The same quantity in another unit ("0.04 m" for 40 mm) or without one. A bare number is compared exactly.
    return next((text for text, value, given in given_quantities(question)
                 if given and _same_value((value, given), (number, unit))
                 and (convert_unit(value, given, unit) is not None if unit and unit != given else value == number)), "")


async def solve_from_question(run: RunContext) -> Second:
    """Solve the question without seeing the answer: by a program that is run here, or in words where no code may run."""
    from ...agentic.sandbox import execution_permitted_now, sandbox_enabled
    from .llm_call import ask, budget_admits

    question, letters = question_of(run), option_letters(question_of(run))

    async def reply(system: str, messages: Any) -> str:
        return await ask(run, system, messages, phase="second_solve", timeout_s=SOLVE_TIMEOUT_S, model=run.synthesis_model)

    if not (sandbox_enabled() and execution_permitted_now()):
        return Second(await reply(SYSTEM, question))
    messages = [("user", question)]
    text = await reply(PROGRAM_SYSTEM, messages)
    for attempt in range(2):
        code = _CODE.search(text)
        if code is None:
            return Second(text, problem="the model wrote no program")
        result, problem = await asyncio.to_thread(run_program, code.group(1), letters)
        back = "" if letters or attempt or not result else _given_back(question, result)
        if result and not back:
            return Second(result, code.group(1).strip())
        if back:  # once: a result may equal a given number, and then the second program says so too
            problem = (f"the program returned {back}, which the question gives. Check that every list of roots or terms holds what the "
                       "result needs; if the result is right all the same, send the program again")
        logger.info("the program of the second solution failed: %s", problem[:200])
        if attempt or not budget_admits(run, 1):
            why = (problem.strip().splitlines() or ["no output"])[-1][:200]
            return Second("", problem=f"the program failed{' twice' if attempt else ''}: {why}")
        messages += [("assistant", text), ("user", f"The program failed:\n{problem}\n\nSend the whole corrected program in one ```python block.")]
        text = await reply(PROGRAM_SYSTEM, messages)
    return Second("", problem="no program gave a result")


def start(run: RunContext) -> asyncio.Task[Second] | None:
    """Begin the second solution in the background; None when it is switched off, not needed or not affordable."""
    from ...config.settings import get_bool
    from .llm_call import budget_admits

    effort = str((run.agent_options or {}).get("effort_level") or "medium")
    if not get_bool("TRIBOS_SECOND_SOLVE") or effort == "low" or not run.llm_ok:
        return None
    if not has_one_result(run) or calculated(run) or not budget_admits(run, 1):
        return None
    return asyncio.create_task(solve_from_question(run))


@contextmanager
def alongside(run: RunContext) -> Iterator[asyncio.Task[Second] | None]:
    """The second solution, running for as long as the block does; it never outlives a run that stops early."""
    task = start(run)
    try:
        yield task
    finally:
        if task is not None and not task.done():
            task.cancel()


def _short(value: str) -> str:
    """The numbers of a program's output with six digits: "159.59291522735685 °C" is 159.593 °C."""
    return re.sub(r"(?<![\w.])-?\d+\.\d+(?:[eE][-+]?\d+)?", lambda m: f"{float(m[0]):.6g}", value)


def _gap(answer: str, second: str) -> float:
    """How far the two single results are apart, relative to the answer; 0.0 when they are not close or cannot be compared."""
    from ...harness.engineering_gates import convert_unit
    from ...verify.answer_match import values

    a, b = values(answer), values(second)
    if len(a) != 1 or len(b) != 1 or not a[0][0]:
        return 0.0
    other = b[0][0] if a[0][1] == b[0][1] or not (a[0][1] and b[0][1]) else convert_unit(b[0][0], b[0][1], a[0][1])
    gap = abs(other - a[0][0]) / abs(a[0][0]) if other is not None else 0.0
    return gap if gap <= CLOSE else 0.0


async def _leave_open(run: RunContext, halved: list[str], second: str, given: dict[str, Any]) -> None:
    """Rewrite the opening of an answer whose value rests on half or twice of a given length, when a calculation that uses it
    as given finds another value: the second program (`second`), or the same calculation run again (`given`). No model call:
    neither value is called final, and both are shown."""
    from ...verify.answer_match import boxed, unboxed
    from ...verify.run_claims import confirmed_values

    contract = getattr(run, "output_contract", None)
    if contract is not None and contract.strict_form:
        return  # the reader fixed the exact form of the answer; the check beside it carries the finding
    computed = [f"{value:.6g} {unit}".strip() for _name, value, unit in confirmed_values(run.tool_results)[:3]]
    words = " and ".join(f'"{w}"' for w in given.get("words") or [])
    first = "; ".join(computed) or (f"${boxed(run.candidate_response)}$" if boxed(run.candidate_response) else "the value stated there")
    run.candidate_response = (
        "**The result is open: this answer may rest on a misread number.**\n\n"
        f"- The calculation below uses {' and '.join(halved)} that the question gives (lengths in metres). It finds {first}.\n"
        + (f"- The same calculation with the length as the question gives it finds {given['value']:.6g} {given['unit']}".rstrip() + ".\n"
           if given else "")
        + (f"- A second program, {'written from the question alone' if given else 'which uses every number as the question gives it'}, "
           f"finds {second}.\n" if second else "")
        + (f"\nThe question says {words}, which speaks for the second value." if words
           else "\nIf the question means the length as it is written, the second value is the right one.")
        + f" The working below holds only for the first reading.\n\n{unboxed(run.candidate_response)}")
    run.streamed_draft = run.candidate_response
    await run.send({"type": "content_reset", "reason": "result_open"})
    await run.send({"type": "content_delta", "delta": run.candidate_response})


def _states_the_fit(answer: str, fit: dict[str, Any]) -> bool:
    """The answer gives every fitted constant as the fit found it (to three digits)."""
    from ...harness.engineering_gates import numbers_in

    stated = [value for value, _unit in numbers_in(answer.replace("\\,", ""))]
    wanted = [float(p["estimate"]) for p in fit["parameters"] if not str(p.get("name", "")).startswith("initial:")]
    return all(any(abs(v - w) <= 5e-3 * abs(w) for v in stated) for w in wanted)


async def finish(run: RunContext, task: asyncio.Task[Second] | None) -> None:
    """Compare the finished answer with the second solution and keep the outcome in the verification report."""
    if run.verification_report is None or not has_one_result(run):
        if task is not None:
            task.cancel()
        return
    from ...harness.engineering_gates import uses_all_quantities
    from ...verify.answer_match import final_result, same_answer
    from ...verify.run_claims import doubts, result_of_a_run, states_value_as_given, value_as_given
    from .codeact_stage import halved_lengths

    record: dict[str, Any] = {"state": "not_confirmed", "detail": "No independent check of the final result finished."}
    if calculated(run) and any(str(c.claim_id).startswith("calc:") for c in run.verification_report.claims):
        record = {"state": "calculated", "detail": "A built-in calculator gave the result."}
        run.verification_report.final_answer = record
        return
    fit = (getattr(run, "execution_artifacts", None) or {}).get("model_calibration")
    if isinstance(fit, dict) and fit.get("converged") and fit.get("parameters") and _states_the_fit(run.candidate_response or "", fit):
        if task is not None:
            task.cancel()
        run.verification_report.final_answer = {"state": "calculated", "detail": "A least-squares fit to your data gave the result."}
        return
    simulated = result_of_a_run(run.candidate_response or "", question_of(run), run.tool_results)
    halved = halved_lengths(run) if simulated and not states_value_as_given(run.candidate_response or "", run.tool_results) else []
    given = value_as_given(run.tool_results) if halved else {}
    contradicted = False  # by the second program, which uses the length as given
    if simulated:
        record = {"state": "calculated", "detail": "A simulation or script made for this question gave the result."}
    if task is not None:
        await run.emit("second_solve", "Solving the question a second time to check the result", status="running", agent="Verifier")
        second = Second("", problem="it gave no result")
        try:
            second = await asyncio.wait_for(task, WAIT_S)
        except Exception as exc:  # noqa: BLE001 - without a second solution the result stays unconfirmed
            second = Second("", problem=f"it did not finish ({type(exc).__name__})")
            logger.info("second solution: %s: %s", type(exc).__name__, exc)
        if second.text and (second.program or not simulated):
            letters = option_letters(question_of(run))
            same = same_answer(run.candidate_response or "", second.text, letters)
            other = final_result(second.text, letters)[:160]
            who = "A second program, written from the question alone and run by Tribos," if second.program else "A second, independent solution"
            if same is True and simulated:
                record["detail"] = f"A simulation or script made for this question gave the result. {who} gives the same. {HINT}"
            elif same is True:
                record = {"state": "agrees", "detail": f"{who} gives the same result. {HINT}"}
            elif same is False:
                gap = _gap(run.candidate_response or "", second.text)
                record = {"state": "differs", "detail": f"{who} gives another result: {other}. " + (
                    f"The two differ by {gap:.1%}, which one approximation more or less can explain." if gap else "At least one of the two is wrong.")}
                contradicted = bool(halved and second.program and uses_all_quantities(question_of(run), [second.program]))
                if contradicted:
                    record["detail"] = (f"The answer may rest on a misread number: it uses {' and '.join(halved)} that the question gives. "
                                        f"{who} uses the number as given and finds {_short(other)}.")
            elif not simulated:
                record = {"state": "not_confirmed", "detail": "A second solution could not be compared with the answer."}
            record["second_result"] = other
            if second.program:
                record["program"] = second.program[:4000]
        if second.problem and not second.program and (simulated or not second.text):
            record["second_problem"] = second.problem
            record["detail"] += f" A second program gave no result: {second.problem}."
        await run.emit("second_solve", {"agrees": "A second solution agrees", "differs": "A second solution disagrees",
                                        "calculated": "The result was computed"}.get(
            record["state"], "The final result was not confirmed"), record["detail"], agent="Verifier",
            status="error" if record["state"] == "differs" else "done")
    if given:
        record["state"] = "differs"
        record["detail"] = (f"The answer may rest on a misread number: it uses {' and '.join(halved)} that the question gives. The same "
                            f"calculation with the length as given finds {given['value']:.6g} {given['unit']}".rstrip() + "."
                            + (f" A second program finds {_short(record['second_result'])}." if record.get("second_result") else "")
                            + (f" A second program gave no result: {record['second_problem']}." if record.get("second_problem") else ""))
    if given or contradicted:
        await _leave_open(run, halved, _short(str(record.get("second_result") or "")), given)
    if halved and record["state"] != "differs":
        record["detail"] += f" It uses {' and '.join(halved)} that the question gives: read that part of the question again."
    against = doubts(run.tool_results, run.candidate_response or "")
    if against and record["state"] != "differs":
        record.update(state="differs", detail=against[0])
    if record["state"] == "differs":
        # Correct statements do not make a result right that another solution contradicts.
        run.verification_report.fully_verified = False
        run.verification_report.verification_score = min(run.verification_report.verification_score, CONTRADICTED_SCORE)
    run.verification_report.final_answer = record


__all__ = ["Second", "alongside", "finish", "has_one_result", "option_letters", "question_of", "run_program", "solve_from_question", "start"]
