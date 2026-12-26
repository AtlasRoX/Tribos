"""
The code-writing stage before the first draft (tribos.agentic.codeact).

It runs when the question asks for computation, numerical exploration or Python, the sandbox may execute code, and
no code module already computed the answer (computed_results covers it). It also runs when the engineering loop left the
value of a simulation question open, whatever the reason. Its notebook (cells, outputs, the model's
summary) goes into the evidence under CODEACT; the draft cites the printed values.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

from ...harness.engineering_gates import halved_quantities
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
        return not (record.get("flags") or record.get("stopped") or record.get("not_done"))
    if not record.get("simulation"):
        return False
    if session_answered(run):
        data = run.tool_results[CODEACT].data
        return not data.get("doubts") and (data.get("second_run") or {}).get("agrees") is not False
    return True


def simulation_open(run: RunContext) -> bool:
    """The question asks for a value of a system that changes in time, and the engineering loop did not compute it."""
    record = _loop(run)
    return bool(record) and not record.get("answered")


def wants_codeact(run: RunContext) -> bool:
    from ...agentic.codeact import session_available
    from ...axiom.problem import has_math_intent
    from ..query_planner import PYTHON_REQUEST_RE
    from .presentation import computations_cover_question

    if not session_available():
        return False
    if getattr(run.ctx, "scope", "research") != "research":
        return False
    if simulation_open(run):
        return not getattr(run.ctx, "suppress_simulation", False)
    # agent_options.codeact == "always": the caller needs code run (a research project's experiments stage), even when
    # a code module computed part of the question or the wording does not look computational.
    forced = (run.agent_options or {}).get("codeact") == "always"
    if not forced and str((run.agent_options or {}).get("effort_level") or "medium") == "low":
        return False
    if not forced and computations_cover_question(run.tool_results):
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
    if record and not record.get("answered"):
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
    data = getattr(run.tool_results.get(CODEACT), "data", None)
    return isinstance(data, dict) and data.get("ok_cells", 0) > 0 and data.get("stopped") == "final answer" \
        and cells_print_a_number(data)


def cells_print_a_number(data: dict[str, Any]) -> bool:
    return any(c.get("status") == "ok" and re.search(r"\d", str(c.get("stdout") or "")) for c in data.get("cells") or [])


def simulation_note(run: RunContext) -> list[str]:
    """What the writer is told about the value a simulation question asks for: which one was computed, or that none was."""
    from ...verify.run_claims import confirmed_values

    record = _loop(run)
    if not record:
        return []
    if record.get("answered"):
        given = "; ".join(f"{name} = {f'{value:.8g} {unit}'.strip()}" for name, value, unit in confirmed_values(run.tool_results)[:6])
        if not given:
            return []
        return [f"COMPUTED RESULT: the tools computed {given}. That is the final result of the answer, rounded sensibly. Do not "
                "work it out again by hand: show the equations with their numbers and say how they were solved. If you find that the "
                "computation used other numbers than the question gives, say which, and give no final value instead of another one."]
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
            "box. The only exception is an exact formula that you evaluate in full in the answer."]


async def run_codeact(run: RunContext) -> None:
    from ...agentic.codeact import solve
    from ...config.settings import get_int
    from ...tools.registry import ToolResult
    from .llm_call import ask, budget_admits

    if not wants_codeact(run):
        return
    steps = get_int("TRIBOS_CODEACT_MAX_STEPS")
    if not budget_admits(run, steps):
        return
    mark_layer(run, "codeact")
    await run.emit("codeact", "Working the problem in Python", f"up to {steps} cells", status="running")

    async def on_cell(n: int, cell: dict[str, Any]) -> None:
        first = (cell.get("stdout") or cell.get("error") or "").strip().splitlines()[:1]
        await run.emit("codeact", f"Python cell {n}: {cell['status']}", (first[0] if first else "")[:200],
                       status="running")

    def misread(code: str) -> str:
        halved = halved_quantities(run.clean_query or run.query or "", [code])
        return f"This uses {' and '.join(halved)} that the question gives." if halved else ""

    def remark(code: str) -> str:
        said = misread(code)
        return said and (f"{said} Read that part of the question again, word by word. If the number was misread, correct it and run the "
                         "calculation again. If it is right, say why in the final answer.")

    try:
        data = await solve(run.clean_query or run.query, lambda s, m: ask(run, s, m, phase="codeact"), max_steps=steps,
                           context=_context(run), on_cell=on_cell, remark=remark if simulation_open(run) else None)
    except Exception as exc:  # noqa: BLE001 - a failed session never blocks the answer
        logger.info("codeact skipped: %s", exc)
        await run.emit("codeact", "Python session failed", str(exc)[:200], status="error")
        return
    ok = data["ok_cells"] > 0
    if ok and simulation_open(run):
        said = misread("\n".join(c["code"] for c in data["cells"] if c["status"] == "ok"))
        if said:
            data["doubts"] = [f"The result may rest on a misread number. {said}"]
        from ...harness.second_run import session_second_run

        try:
            data["second_run"] = await asyncio.to_thread(session_second_run, data["cells"], data["final"])
        except Exception as exc:  # noqa: BLE001 - without a second run the result stands unchecked
            logger.info("second run of the Python session skipped: %s", exc)
    run.tool_results[CODEACT] = ToolResult(success=ok, tool_name=CODEACT, data=data,
                                           error=None if ok else "no Python cell ran successfully")
    run.execution_artifacts[CODEACT] = data
    mark_layer(run, "codeact", worked=ok)
    await run.emit("codeact", "Worked the problem in Python",
                   f"{data['ok_cells']} of {data['steps']} cells ran; {data['stopped']}", status="done" if ok else "error")


__all__ = ["nothing_left_to_work_out", "run_codeact", "simulation_note", "simulation_open", "wants_codeact"]
