"""
The code-writing stage before the first draft (tribos.agentic.codeact).

It runs when the question asks for computation, numerical exploration or Python, the sandbox may execute code, and
no code module already computed the answer (computed_results covers it). It also runs when the engineering loop left the
value of a simulation question open, whatever the reason, and for the lettered parts of a question that the loop left open. Its notebook (cells, outputs, the model's
summary) goes into the evidence under CODEACT; the draft cites the printed values.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

from ...harness.engineering_gates import halved_quantities
from ...verify.answer_match import boxed
from ..result_keys import CODEACT
from .context import RunContext, logger, mark_layer

_COMPUTE_RE = re.compile(
    r"\b(?:compute|calculate|evaluate|count|enumerate|tabulate|numerically|numerical(?:ly)?|estimate|approximate|"
    r"simulat\w*|explore|test\s+(?:the\s+|a\s+|this\s+)?conjectures?|verify\s+(?:numerically|for\s+(?:all|n|small))|"
    r"check\s+(?:for|up\s+to|all)|find\s+(?:all|the\s+smallest|the\s+largest|every))\b",
    re.I,
)


def _record(run: RunContext) -> dict[str, Any]:
    """What the engineering loop of this run recorded; {} when it did not run."""
    record = (run.execution_artifacts or {}).get("engineering_loop")
    if not isinstance(record, dict) and run.agent_state is not None:
        record = (getattr(run.agent_state, "artifacts", None) or {}).get("engineering_loop")
    return record if isinstance(record, dict) else {}


def _loop(run: RunContext) -> dict[str, Any]:
    """The same, for a simulation question only."""
    record = _record(run)
    return record if record.get("simulation") else {}


def nothing_left_to_work_out(run: RunContext) -> bool:
    """The writer only has to present: the tools computed the whole result and nothing speaks against it, or no tool did and
    the answer may give no value. Without this the writer worked the integration out by hand first, for 35 to 226 s (live
    runs of 2026-12-25)."""
    record = _record(run)
    if not record:
        return False
    if record.get("answered"):
        left = (record.get("not_done") or record.get("open_parts") or record.get("stopped")) and not (
            parts_open(run) and session_answered(run) and not run.tool_results[CODEACT].data.get("doubts"))
        return not (_differing(run) or record.get("flags") or left)
    if not record.get("simulation"):
        return False
    if session_answered(run):
        data = run.tool_results[CODEACT].data
        return not data.get("doubts") and (data.get("second_run") or {}).get("agrees") is not False
    return True


def _handed_over(run: RunContext) -> dict[str, Any]:
    """The confirmed results of the engineering loop, as the writer gets them."""
    from ...agentic.engineering_loop import SUMMARY_TOOL

    return next((r.data for r in (run.tool_results or {}).values() if getattr(r, "tool_name", "") == SUMMARY_TOOL
                 and getattr(r, "success", False) and isinstance(getattr(r, "data", None), dict)), {})


def _differing(run: RunContext) -> list[str]:
    return [str(d) for d in _handed_over(run).get("two_solutions_differ") or []]


async def _compare_with_loop(run: RunContext, data: dict[str, Any]) -> None:
    """The results of the engineering loop next to those of the Python session. One that the session contradicts is no longer
    handed over as confirmed: the writer is told both values."""
    from ...harness.result_consistency import against_session

    handed = _handed_over(run)
    rows = [r for r in handed.get("confirmed_results") or [] if isinstance(r, dict)]
    found = against_session(rows, data.get("cells") or []) if rows and data.get("stopped") == "final answer" else None
    if found is None:
        return
    said = [f"{d['quantity']}: the engineering steps gave {d['value']:g} {d['unit']}, the Python session {d['session']}" for d in found["differ"]]
    if said:
        names = {d["quantity"] for d in found["differ"]}
        handed["confirmed_results"] = [r for r in rows if str(r.get("quantity") or "result")[:120] not in names]
        handed["two_solutions_differ"] = said
    await run.emit("two_solutions", "The two solutions differ" if said else "Compared the two solutions",
                   "; ".join(said)[:600] if said else f"{found['agree']} of {found['of']} results also come from the Python session")


def simulation_open(run: RunContext) -> bool:
    """The question asks for a value of a system that changes in time, and the engineering loop did not compute it."""
    record = _loop(run)
    return bool(record) and not record.get("answered")


def parts_open(run: RunContext) -> list[dict[str, str]]:
    """The parts of the question that the engineering loop left without a value, although it computed others."""
    record = _record(run)
    return [p for p in record.get("open_parts") or [] if isinstance(p, dict)] if record.get("answered") else []


def wants_codeact(run: RunContext) -> bool:
    from ...agentic.codeact import session_available
    from ...agentic.one_pass import answer_stands
    from ...axiom.problem import has_math_intent
    from ..query_planner import PYTHON_REQUEST_RE
    from .presentation import computations_cover_question

    if not session_available():
        return False
    if getattr(run.ctx, "scope", "research") != "research":
        return False
    if simulation_open(run) or parts_open(run):
        return not getattr(run.ctx, "suppress_simulation", False)
    # agent_options.codeact == "always": the caller needs code run (a research project's experiments stage), even when
    # a code module computed part of the question or the wording does not look computational.
    forced = (run.agent_options or {}).get("codeact") == "always"
    if not forced and str((run.agent_options or {}).get("effort_level") or "medium") == "low":
        return False
    if not forced and computations_cover_question(run.tool_results):
        return False
    if not forced and answer_stands(run):
        # Every value was computed and confirmed, and the answer is written. "Calculate the deflection" started a session of
        # two or more calls here, "Find the deflection" did not: the wording is no reason to solve the problem again.
        return False
    # A dataset question is worked by the analyst phase's own code loop; Python another tool already ran is reused.
    if run.execution_artifacts.get("sandbox_analysis") or getattr(run.ctx, "dataset_attachment", None) is not None:
        return False
    if any(getattr(run.tool_results.get(k), "success", False) for k in ("calcula", "calcula_run_python",
                                                                           "analysis_run_python")):
        return False
    if forced:
        return True
    q = run.clean_query or run.query or ""
    from .plot_stage import wants_plot

    if wants_plot(run):
        # The plot script computes and prints the numbers the figure shows (and a "verify in Python" part forces this
        # session through the task plan): a second, free-form Python session only made the writer wait (35 s).
        return False
    return bool(PYTHON_REQUEST_RE.search(q) or (_COMPUTE_RE.search(q) and has_math_intent(q)))


def _context(run: RunContext) -> str:
    """What other tools already established, so the session builds on it instead of redoing it."""
    from ...verify.run_equations import systems_that_ran
    from ..stem_evidence import stem_evidence

    try:
        evidence = "\n".join(stem_evidence(run.tool_results))[:4000]
    except Exception:  # noqa: BLE001
        evidence = ""
    # A research project's earlier stages (the hypotheses and plan to test) arrive as an agent option.
    earlier = str((run.agent_options or {}).get("research_context") or "").strip()
    if earlier:
        evidence = f"{evidence}\n\nEarlier stages of this research project:\n{earlier[:6000]}".strip()
    record = _loop(run)
    if left := parts_open(run):
        known = [f"- {r.get('part') or ''} {r.get('quantity')}: {r.get('value')} {r.get('unit') or ''}".rstrip()
                 for r in _handed_over(run).get("confirmed_results") or [] if isinstance(r, dict)][:20]
        solved = systems_that_ran(run.tool_results)[:1]
        evidence = "\n".join([
            "Only these parts of the problem are still open. Compute them and print each value with its unit and the letter of its part:",
            *(f"- ({p['part']}) {p['asks']}" + (f" [not done before: {p['reason']}]" if p.get("reason") else "") for p in left),
            *(["Values that other steps confirmed; your model has to give them too, so print one or two of them as a check:", *known] if known else []),
            *([f"The equations that were solved: {solved[0].text()[:900]}"] if solved else []),
            evidence]).strip()
    elif record and not record.get("answered"):
        tried = [f"- {line}" for line in record.get("refused") or []]
        evidence = "\n".join([
            "The value asked for has not been computed: an attempt with ready-made tools stopped"
            + (f" ({record['stopped']})." if record.get("stopped") else "."),
            *(["Calls that were refused:", *tried] if tried else []),
            "Read the question's numbers again before you use them, integrate the system yourself, and print the value with its unit.",
            evidence]).strip()
    return evidence


def session_answered(run: RunContext) -> bool:
    """The Python session ran, and ended with a result and not at its limit."""
    return computed_in_python(run.tool_results)


def computed_in_python(tool_results: dict[str, Any]) -> bool:
    """A Python session of the run ended with a result that it printed."""
    data = getattr(tool_results.get(CODEACT), "data", None)
    return isinstance(data, dict) and data.get("ok_cells", 0) > 0 and data.get("stopped") == "final answer" and cells_print_a_number(data)


def cells_print_a_number(data: dict[str, Any]) -> bool:
    return any(c.get("status") == "ok" and re.search(r"\d", str(c.get("stdout") or "")) for c in data.get("cells") or [])


def settle_failed_steps(run: RunContext) -> None:
    """Every part of the question has its value: a step that failed on the way was replaced by another one, whatever tool that
    used. Without this the page said "Part of the question was not completed" over an answer with all parts."""
    settle_missing_solvers(run)
    record, session = _record(run), session_answered(run)
    left = record.get("not_done") or record.get("open_parts") or record.get("flags")
    if not record.get("answered") or (left and not session):
        return
    steps = {k: r for k, r in run.tool_results.items() if "engineering_loop" in str(k) and r is not None}
    instead = CODEACT if session else next((k for k in reversed(steps) if steps[k].success), None)
    for result in steps.values():
        if instead and not result.success and not (result.metadata or {}).get("recovered_by"):
            result.metadata = {**(result.metadata or {}), "recovered_by": instead}


_ASKS_FOR_A_SOLVER = re.compile(r"\b(finite[- ]elements?|finite[- ]volumes?|fe[ma]|cfd|mesh\w*|simulat\w*|numerical\w*|calculix|gmsh|openfoam|"
                                r"ngspice|spice|cad|cadquery|step file|3-?d (?:model|part)|podman|docker)\b", re.IGNORECASE)


def settle_missing_solvers(run: RunContext) -> None:
    """An agent may add a solver run that the question does not ask for, as a second look at a formula. On a computer without the
    solver that run cannot start. The calculation in Python stands for it, so the answer is not called incomplete."""
    if _ASKS_FOR_A_SOLVER.search(str(getattr(run, "query", "") or "")):
        return
    instead = next((k for k, r in run.tool_results.items() if r is not None and r.success
                    and str(getattr(r, "tool_name", "") or "").startswith(("calcula_run", "codeact"))), None)
    for result in run.tool_results.values():
        meta = getattr(result, "metadata", None) or {}
        if instead and not result.success and meta.get("status") == "solver_unavailable" and not meta.get("recovered_by"):
            result.metadata = {**meta, "recovered_by": instead}


def simulation_note(run: RunContext) -> list[str]:
    """What the writer is told about the value a simulation question asks for: which one was computed, or that none was."""
    from ...verify.run_claims import confirmed_values, lengths_used, value_as_given
    from ...verify.run_equations import systems_that_ran

    record = _loop(run)
    if not record:
        return []
    if record.get("answered"):
        differ = [f"TWO SOLUTIONS DIFFER: {'; '.join(differing)}. Work out from the other computed results which value is right, state "
                  "that one, and do not state the other."] if (differing := _differing(run)) else []
        given = "; ".join(f"{name} = {f'{value:.8g} {unit}'.strip()}" for name, value, unit in confirmed_values(run.tool_results)[:6])
        if not given:
            return differ
        other = value_as_given(run.tool_results)
        if other:
            words = " and ".join(f'"{w}"' for w in other.get("words") or [])
            return [f"COMPUTED WITH TWO READINGS: with {' and '.join(halved_lengths(run))} that the question gives, the tools computed {given}. "
                    f"With the length as the question gives it, the same calculation gives {other['value']:.8g} {other['unit']}. The question "
                    f"says {words}. Give the value that reads these words as they are written as the final result, show the equations with "
                    "that length, and do not work the value out again by hand."]
        read = " and ".join(f'"{r["the_question_says"]}" as {r["in_the_calculation"]}' for r in lengths_used(run.tool_results))
        with_length = (f"The calculation takes {read}. The question's words say so: write every equation, the domain and every number that "
                       "depends on this length with that value. ") if read else ""
        solved = systems_that_ran(run.tool_results)[:1]
        with_equations = (f"The run solved {solved[0].text()[:900]}. Equations of motion in the answer are these, in the question's symbols "
                          "and with these numbers. Call a quantity conserved only if these equations conserve it. ") if solved else ""
        return [f"COMPUTED RESULT: the tools computed {given}. {with_length}{with_equations}That is the final result of the answer, rounded sensibly. Do not "
                "work it out again by hand: show the equations with their numbers and say how they were solved. If you find that the "
                "computation used other numbers than the question gives, say which, and give no final value instead of another one.", *differ]
    if session_answered(run):
        twice = run.tool_results[CODEACT].data.get("second_run") or {}
        differ = [f"{v['value']:.6g} and then {v['again']:.6g}" for v in twice.get("values") or [] if not v["agrees"]]
        doubts = run.tool_results[CODEACT].data.get("doubts")
        if doubts:
            return [f"COMPUTED, WITH A DOUBT: the Python session in the evidence computed a value, but {doubts[0][0].lower()}{doubts[0][1:]} "
                    "Read that part of the question word by word. Unless it is clear that the session is right, say that the result is open "
                    "and why."]
        if differ:
            return ["COMPUTED TWICE, WITH DIFFERENT RESULTS: the Python session in the evidence computed the value asked for, and the same "
                    f"code run again with {twice.get('method')} gave another one: {'; '.join(differ[:4])}. Say so in the answer, and state "
                    "only the digits that both share."]
        return ["COMPUTED RESULT: the Python session in the evidence computed the value asked for. Its printed value is the final "
                "result of the answer. Do not work it out again by hand."]
    return ["NOT COMPUTED: no tool of this run computed the value asked for. Say so in the first sentence, set up the equations "
            "with their numbers, and say how they can be solved. Give no value for it, not even an estimate, and put nothing in a "
            "box. Do not evaluate a formula by hand instead: a root, a series or an exponential worked out without a tool is a guess."]


def open_parts_note(run: RunContext) -> list[str]:
    """What the writer is told about the parts that the engineering loop left open: a Python session computed them, or nothing did.
    Without this the writer filled them in by hand, and got them wrong."""
    left = parts_open(run)
    if not left:
        return []
    names = ", ".join(f"({p['part']})" for p in left)
    if session_answered(run):
        return [f"PARTS {names} WERE COMPUTED IN THE PYTHON SESSION of the evidence. State the values that it printed for them, and do not work "
                "them out again by hand. If it printed no value for one of them, say that this part was not computed."]
    return [f"PARTS {names} WERE NOT COMPUTED by any tool. Say so in each of them, give its equations with their numbers and how they can be "
            "solved. Give no value for them, not even an estimate, unless it follows from a computed value by a single multiplication or "
            "division that you show."]


_CALCULATIONS = ("dynamis", "calcula_run", "calcula", "analysis_run", "codeact", "axiom", "physis_engineering_calc", "engineering_loop",
                 "continuum", "computed_results")


def failed_calculations_note(run: RunContext) -> list[str]:
    """What the writer is told when tools were called to calculate and every one of them failed. Failures alone are listed
    in the tool status, which left open that no number of the answer has a calculation behind it."""
    ran = [r for r in (run.tool_results or {}).values() if r is not None and not (r.metadata or {}).get("skipped_by_user")
           and str(getattr(r, "tool_name", "") or "").startswith(_CALCULATIONS)]
    if not ran or any(r.success for r in ran):
        return []
    return ["NO CALCULATION SUCCEEDED: every tool that was to calculate something for this question failed. A value that follows from the "
            "given numbers by a formula may be worked out with every step shown; say in one sentence that it was worked out by hand and "
            "that no program checked it. Never write that something was simulated, solved numerically, fitted, sampled or computed. A "
            "value that needs such a run (a root, an integration in time, a fit, a mesh) is not given, not even as an estimate: say in "
            "the first sentence that it was not computed, and how it can be."]


def halved_lengths(run: RunContext) -> list[str]:
    """Where the computed value of a simulation question rests on half or twice of a length that the question gives."""
    record = _loop(run)
    if record.get("answered"):
        return [str(h) for h in record.get("halved") or []]
    return [str(h) for h in run.tool_results[CODEACT].data.get("halved") or []] if record and session_answered(run) else []


def _misread(run: RunContext, code: str) -> str:
    halved = halved_quantities(run.clean_query or run.query or "", [code])
    return f"This uses {' and '.join(halved)} that the question gives." if halved else ""


async def _check_session(run: RunContext, data: dict[str, Any]) -> None:
    """Add what speaks for and against the value a session computed: a misread number, and the same code run again."""
    from ...harness.second_run import session_second_run

    code = "\n".join(c["code"] for c in data["cells"] if c["status"] == "ok")
    said = _misread(run, code)
    if said:
        data["halved"] = halved_quantities(run.clean_query or run.query or "", [code])
        data["doubts"] = [f"The result may rest on a misread number. {said}"]
    try:
        data["second_run"] = await asyncio.to_thread(session_second_run, data["cells"], data["final"])
    except Exception as exc:  # noqa: BLE001 - without a second run the result stands unchecked
        logger.info("second run of the Python session skipped: %s", exc)


async def run_last_program(run: RunContext) -> None:
    """The last attempt at a value that neither the engineering loop nor the Python session computed: one program, written
    from the question alone, so that nothing of the failed attempts leads it. Its result is recorded as a session, in the
    place of the failed one, whose printed numbers answer nothing. Without a result the run says so (`ctx.value_open`),
    and the verifier reports an answer that gives a value all the same."""
    from ...agentic.codeact import session_available
    from ...tools.registry import ToolResult
    from .llm_call import budget_admits
    from .second_solve import option_letters, question_of, solve_from_question

    if not simulation_open(run) or session_answered(run):
        return
    if (session_available() and run.llm_ok and not getattr(run.ctx, "suppress_simulation", False)
            and not option_letters(question_of(run)) and budget_admits(run, 1)):
        await run.emit("codeact", "Writing one program from the question alone", "no attempt has computed the value yet", status="running")
        try:
            solved = await solve_from_question(run)
        except Exception as exc:  # noqa: BLE001 - a failed attempt never blocks the answer
            logger.info("the last program was skipped: %s: %s", type(exc).__name__, exc)
            solved = None
        if solved is not None and solved.program:
            value = boxed(solved.text)
            cell = {"code": solved.program, "status": "ok", "stdout": f"RESULT: {value}", "error": ""}
            data: dict[str, Any] = {"question": question_of(run)[:2000], "cells": [cell], "final": value, "stopped": "final answer",
                                    "steps": 1, "ok_cells": 1}
            await _check_session(run, data)
            run.tool_results[CODEACT] = ToolResult(success=True, tool_name=CODEACT, data=data)
            run.execution_artifacts[CODEACT] = data
        found = session_answered(run)
        await run.emit("codeact", "A program computed the value" if found else "The value was not computed",
                       str(solved.text)[:200] if found and solved else "", status="done" if found else "error")
    run.ctx.value_open = not session_answered(run)


async def run_codeact(run: RunContext) -> None:
    from ...agentic.codeact import solve
    from ...config.settings import get_int
    from ...tools.registry import ToolResult
    from .llm_call import ask, calls_left

    if not wants_codeact(run):
        return
    steps = calls_left(run, get_int("TRIBOS_CODEACT_MAX_STEPS"))
    if steps < 2:  # one call to compute and one to say what came out
        return
    mark_layer(run, "codeact")
    await run.emit("codeact", "Working the problem in Python", f"up to {steps} cells", status="running")

    async def on_cell(n: int, cell: dict[str, Any]) -> None:
        first = (cell.get("stdout") or cell.get("error") or "").strip().splitlines()[:1]
        await run.emit("codeact", f"Python cell {n}: {cell['status']}", (first[0] if first else "")[:200],
                       status="running")

    def remark(code: str) -> str:
        said = _misread(run, code)
        return said and (f"{said} Read that part of the question again, word by word. If the number was misread, correct it and run the "
                         "calculation again. If it is right, say why in the final answer.")

    try:
        data = await solve(run.clean_query or run.query, lambda s, m: ask(run, s, m, phase="codeact"), max_steps=steps,
                           context=_context(run), on_cell=on_cell, remark=remark if simulation_open(run) or parts_open(run) else None)
    except Exception as exc:  # noqa: BLE001 - a failed session never blocks the answer
        logger.info("codeact skipped: %s", exc)
        await run.emit("codeact", "Python session failed", str(exc)[:200], status="error")
        return
    ok = data["ok_cells"] > 0
    if ok and (simulation_open(run) or parts_open(run)):
        await _check_session(run, data)
    run.tool_results[CODEACT] = ToolResult(success=ok, tool_name=CODEACT, data=data,
                                           error=None if ok else "no Python cell ran successfully")
    run.execution_artifacts[CODEACT] = data
    mark_layer(run, "codeact", worked=ok)
    await run.emit("codeact", "Worked the problem in Python",
                   f"{data['ok_cells']} of {data['steps']} cells ran; {data['stopped']}", status="done" if ok else "error")
    if ok:
        await _compare_with_loop(run, data)


__all__ = ["computed_in_python", "failed_calculations_note", "halved_lengths", "nothing_left_to_work_out", "open_parts_note", "parts_open", "run_codeact", "run_last_program", "settle_failed_steps", "simulation_note", "simulation_open", "wants_codeact"]
