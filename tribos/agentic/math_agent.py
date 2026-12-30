"""
Agent phase: the verified mathematics agent (tribos/axiom/agent.py) on mathematical questions.

Runs in the augment stage of every agentic framework when the question parses as a concrete mathematical task
(an equation to solve, a derivative, integral, limit, series, sum, ODE, matrix operation or identity). The rules
policy handles the parsed task deterministically; the planning model chooses steps only when the rules reach no checked
answer. Beside the calculation the model reads the question once more in a fixed form (tribos/axiom/second_reading.py), and an
answer stays "verified" only when both readings agree. Every tool call goes through the run's budget-charged, traced registry.

The synthesis receives the answer with its verification status: a verified result is to be reported as the
result; a partially verified one with its stated gaps; anything else may not be presented as verified.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import replace
from html import escape
from typing import Any

from ..agents.evidence_need import is_closed_computation
from ..axiom.agent import HybridPolicy, MathAgentConfig, MathRun, MathState, Step, solve_math_problem
from ..axiom.problem import ProblemSpec, has_math_intent, parse_problem
from ..axiom.second_reading import Reading, as_problem, compare, described, read_question, same_formula, worth_a_second_reading
from ..evolve.config import harness
from .runtime import AgentPhase, PhaseOutcome, register_phase
from .state import AgentState

logger = logging.getLogger(__name__)

PHASE_KEY = "math_agent"
RESULT_KEY = "agent.math_agent.result"
AGENT_NAME = "Axiom"

_STATUS_TITLE = {
    "verified": "Verified answer",
    "partially_verified": "Partially verified answer",
    "unverified": "Unverified answer",
    "failed": "No verified answer",
    "rejected": "Rejected candidate (out of domain)",
    "invalidated": "Invalidated candidate",
}



def _verification_request(passed: list[str]) -> str:
    """How the answer reports the checks. Concise answers (the default) leave them to the run details shown beside
    the answer: checker names ("lhs - rhs simplifies to 0") are not something the reader asked for."""
    from ..agents.prompts import answer_style

    if answer_style() == "concise":
        return (", and add no Verification section and no list of checks: the checks are shown beside the answer. "
                "At most, end with one plain sentence such as 'Substituting back confirms it.'")
    return (", and name, in a sentence, the independent checks that "
            f"passed ({'; '.join(passed)[:300]}).")

def _enabled(state: AgentState) -> bool:
    from ..config.settings import get_bool

    return bool(get_bool("TRIBOS_MATH_AGENT")) and state.options.get("enable_math_agent", True) is not False


def agent_limits() -> MathAgentConfig:
    """The agent's step, repair and time limits: the settings, with the harness configuration as the default of the
    tunable ones."""
    from ..config.settings import get_int

    tuned = harness().tools
    return replace(
        MathAgentConfig.from_settings(),
        max_repairs=int(get_int("TRIBOS_MATH_AGENT_MAX_REPAIRS", tuned.math_max_repairs)),
        max_strategies=tuned.math_max_strategies, max_llm_steps=tuned.math_max_llm_steps,
        time_budget_s=tuned.math_time_budget_s,
    )


def _fallback_kind(name: str) -> str:
    return {"simplify": "simplify first", "expand": "expand first"}.get(name.partition(", then ")[0], name)


def ordered_policy(policy: HybridPolicy, spec: ProblemSpec) -> HybridPolicy:
    """The policy with its deterministic fallbacks in the configured order. The exact method stays first, no strategy is
    added or dropped, and the default order leaves the ladder as tribos/axiom/agent.py builds it."""
    order: dict[str, int] = {name: i for i, name in enumerate(harness().tools.math_fallback_order)}
    ladder = policy.rules._ladder(MathState(spec=spec))
    rest = sorted(ladder[1:], key=lambda s: order.get(_fallback_kind(s[0]), len(order)))
    policy.rules._strategies = [*ladder[:1], *rest]
    return policy


def _reads_twice(spec: ProblemSpec) -> bool:
    from ..config.settings import get_bool

    return get_bool("TRIBOS_MATH_SECOND_READING") and worth_a_second_reading(spec)


def math_agent_available(state: Any) -> bool:
    """Whether the verified mathematics agent can run this turn (switched on, Axiom tools registered)."""
    registry = getattr(state, "registry", None)
    return _enabled(state) and registry is not None and registry.get_entry("axiom_solve") is not None


def _evidence_xml(art: dict[str, Any]) -> str:
    def esc(value: Any, limit: int = 2000) -> str:
        text = str(value if value is not None else "")
        return escape(text if len(text) <= limit else text[:limit] + "...", quote=False)

    ver = art.get("verification") or {}
    problem = art.get("problem") or {}
    invalidated = bool(art.get("invalidated") or art.get("status") in ("rejected", "failed"))
    inval_reason = str(art.get("invalidation_reason") or "candidate result rejected or invalidated")
    # The benchmark rate is measured on verified answers only: it is never attached to an answer that is not verified.
    conf = (art.get("confidence") or {}) if (art.get("status") == "verified" and not invalidated) else {}
    conf_attr = (
        f'benchmark="{escape(str(conf.get("benchmark", "math-eval-v1")), quote=True)}" '
        f'benchmark_split="{escape(str(conf.get("split", "")), quote=True)}" '
        f'benchmark_precision="{conf["p_correct"]}" calibration_n="{conf["n"]}" '
        'precision_scope="this final answer expression only, not the written explanation" '
        'is_probability="false" '
        if conf else ""
    )
    inval_attr = f'invalidated="true" invalidation_reason="{escape(inval_reason, quote=True)}" ' if invalidated else ""
    out = [
        f'<math_agent key="{RESULT_KEY}" status="{escape(str(art.get("status")), quote=True)}" {conf_attr}{inval_attr}'
        f'kind="{escape(str(problem.get("kind", "")), quote=True)}" '
        'note="computed with SymPy/mpmath by the verified mathematics agent; the verifier re-checked the answer '
        'against the original problem statement. Quote the answer exactly; report the verification status honestly">'
    ]
    out.append(f"<math_problem>{esc(problem.get('text'), 1500)}</math_problem>")
    answer = art.get("answer") or {}
    if answer.get("text"):
        out.append(f"<math_answer>{esc(answer['text'], 3000)}</math_answer>")
    if answer.get("latex"):
        out.append(f"<math_answer_latex>{esc(answer['latex'], 3000)}</math_answer_latex>")
    if invalidated:
        out.append(f'<math_invalidated note="{esc(inval_reason)}">Candidate witness or computation was rejected '
                   f'({esc(inval_reason)}); do NOT cite as verified or state that independent domain checks passed.</math_invalidated>')
    checks = [c for c in ver.get("checks") or [] if c.get("level", 0) >= 1]
    if checks and not invalidated:
        out.append("<math_checks>")
        for c in checks:
            passed = {True: "passed", False: "failed", None: "not run"}[c.get("passed")]
            out.append(f'<math_check level="{c.get("level")}" result="{passed}">{esc(c.get("name"), 200)}'
                       f'{": " + esc(c.get("detail"), 400) if c.get("detail") else ""}</math_check>')
        out.append("</math_checks>")
    elif checks and invalidated:
        out.append("<math_checks>")
        for c in checks:
            passed_val = False if "domain" in c.get("name", "") else c.get("passed")
            passed = {True: "passed", False: "failed", None: "not run"}[passed_val]
            detail_msg = inval_reason if "domain" in c.get("name", "") else c.get("detail")
            out.append(f'<math_check level="{c.get("level")}" result="{passed}">{esc(c.get("name"), 200)}'
                       f'{": " + esc(detail_msg, 400) if detail_msg else ""}</math_check>')
        out.append("</math_checks>")
    # The derivation of a structured answer: only when not invalidated
    if not invalidated:
        derivation = [f"[{r.get('id')}] {s}" for r in answer.get("results") or [] if isinstance(r, dict)
                      for s in r.get("steps") or []]
        if derivation:
            out.append("<math_derivation note=\"checked steps, generated from the exact computation; use them as the "
                       "worked solution, in this order, without changing a value\">" + esc("\n".join(derivation[:60]), 6000)
                       + "</math_derivation>")
    for u in (art.get("uncertainty") or [])[:6]:
        out.append(f"<math_uncertainty>{esc(u, 600)}</math_uncertainty>")
    steps = art.get("steps") or []
    if steps:
        lines = [
            f"#{s['index']} {s['tool']} [{s.get('strategy_name') or s['policy']}] -> "
            f"{s['status']}{'' if s['failure'] == 'none' else ' (' + s['failure'] + ')'}"
            for s in steps[:12]
        ]
        out.append("<math_steps>" + esc("\n".join(lines), 2500) + "</math_steps>")
    out.append("</math_agent>")
    return "\n".join(out)


def _misread_problem(spec: Any, query: str) -> bool:
    """A parse that misses the problem: a multiple-choice question read with its given values left out, or an
    "expression" that is one bare symbol with no equation to solve (an option letter, a variable name)."""
    from ..agents.question_text import has_answer_options

    if spec.unaccounted and has_answer_options(query):
        return True
    expr = str(spec.expression or "").strip()
    return spec.kind in ("solve", "simplify") and not spec.equations and bool(re.fullmatch(r"[A-Za-z]", expr))


def _unmatched(run: Any) -> bool:
    """The checker could not tie the agent's call to the question (no alignment check passed): whatever it computed
    is a sub-result of the agent's own choosing, not an answer to what was asked."""
    verdict = getattr(run, "verdict", None)
    checks = list(getattr(verdict, "checks", None) or [])
    return bool(checks) and not any(c.passed for c in checks if c.level == 1)


def _same_answer(first: MathRun, second: MathRun) -> bool:
    a, b = (str(run.answer.get("text") or "").strip() for run in (first, second))
    return bool(a and b) and (a == b or same_formula(a, b) is True)


async def settle_reading(run: MathRun, spec: ProblemSpec, reading: Reading | None, solve: Callable[[ProblemSpec], Awaitable[MathRun]],
                         ) -> tuple[MathRun, dict[str, Any] | None]:
    """The run as far as its reading of the question holds, with the record of the second reading (None without one).

    The checks of a run compare its result with the problem as it was read. Only when the model reads the same problem in the
    question, or its reading has the same result, does "verified" stand. Otherwise the result is unverified and says why, and
    the engine works the model's reading too, so that the writer has the results of both."""
    if reading is None:
        return run, None
    found = compare(spec, reading)
    record: dict[str, Any] = {"reading": described(reading), "agrees": bool(found.same)}
    if found.same:
        return run, record
    record["why"] = found.why
    other = as_problem(reading, spec.text)
    if other is not None:
        second = await solve(other)
        if _same_answer(run, second):
            return run, {**record, "agrees": True, "why": "both readings have the same result"}
        if second.status in ("verified", "partially_verified"):
            record["answer"] = str(second.answer.get("text") or "")[:1500]
    if run.status not in ("verified", "partially_verified"):
        return run, record
    reason = f"the question was read in two ways: {found.why}"
    verdict = replace(run.verdict, status="unverified", uncertainty=[reason, *run.verdict.uncertainty]) if run.verdict else None
    return replace(run, status="unverified", verdict=verdict), record


class MathAgentPhase(AgentPhase):
    key = PHASE_KEY
    stage = "augment"
    order = 40
    frameworks = None
    needs_llm = False

    def applies(self, state: AgentState) -> bool:
        if not math_agent_available(state):
            return False
        if state.bag.get("engineering_loop_done"):
            state.bag["math_agent_skipped"] = "the engineering loop computed and checked the requested values"
            return False
        if state.bag.get("left_to_python"):
            state.bag["math_agent_skipped"] = state.bag["left_to_python"]
            return False
        from ..agents.orchestration.presentation import (
            computations_cover_question,
            facts_cover_question,
        )

        if facts_cover_question(state.tool_results):
            # Solved exactly by code and checked by substitution and the initial conditions (computed_results).
            state.bag["math_agent_skipped"] = "the initial-value problem was solved and checked by code"
            return False
        if computations_cover_question(state.tool_results):
            state.bag["math_agent_skipped"] = "the requested finite computations were run and verified twice by code"
            return False
        query = state.clean_query or state.query
        if re.search(r"\bMonte[ -]Carlo\b|\bFTCS\b|heat\s+equation", query, re.I):
            return False  # symbolic antiderivatives/stability arithmetic do not execute a numerical request
        # A closed computation ("What is 2+3?") is mathematics even without a keyword such as "solve".
        if not has_math_intent(query) and not is_closed_computation(getattr(state, "ctx", None)):
            return False
        spec = parse_problem(query)
        state.bag["math_problem_spec"] = spec
        if spec.parsed and _misread_problem(spec, query):
            # "Solve the problem in the image ... (A) ... (D)" parsed as "solve A": the agent would spend a minute on
            # a sub-expression that answers nothing asked (and the writer would have to explain it away).
            state.bag["math_agent_skipped"] = "the question does not reduce to one expression the agent can solve"
            return False
        return spec.parsed

    async def run(self, state: AgentState) -> PhaseOutcome | None:
        spec = state.bag.get("math_problem_spec") or parse_problem(state.clean_query or state.query)
        cfg = agent_limits()
        cfg.time_budget_s = max(10.0, min(cfg.time_budget_s, state.budget.remaining_seconds())) if state.budget.time_limited else cfg.time_budget_s
        await state.step("agent_math", f"Solving the {spec.kind} problem with verified tools", status="running", agent=AGENT_NAME)

        async def execute(tool: str, args: dict[str, Any]) -> Any:
            return await state.call_tool(tool, phase=PHASE_KEY, purpose=f"math agent: {tool}", store=False, **args)

        async def on_step(step: Step, st: MathState) -> None:
            verdict = (step.verdict or {}).get("status")
            text = step.error if step.status == "error" else str(step.output.get("result") or step.output.get("solutions") or step.output.get("simplified") or "")[:240]
            title = f"{step.tool} ({st.strategy_label or step.policy})" + (f": {verdict.replace('_', ' ')}" if verdict else "")
            await state.step(f"agent_math_{step.index}", title, text[:300], status="done" if step.status == "ok" and step.failure.value == "none" else "error", agent=AGENT_NAME)

        llm = state.llm if state.llm.available else None

        async def solve(problem: ProblemSpec, model: Any = None) -> MathRun:
            return await solve_math_problem(problem, executor=execute, policy=ordered_policy(HybridPolicy(model, cfg), problem), config=cfg, on_step=on_step)

        # The model reads the question while the engine works, and does not see how the pattern reader read it.
        question = state.clean_query or state.query
        reading = asyncio.create_task(read_question(llm, question)) if llm is not None and _reads_twice(spec) else None
        try:
            run = await solve(spec, llm)
            run, second = await settle_reading(run, spec, await reading if reading is not None else None, solve)
        finally:
            if reading is not None and not reading.done():
                reading.cancel()
        art = run.to_dict()
        if second is not None:
            art["second_reading"] = second
        elif reading is not None:  # as without a model: the checks of the first reading stand, and the record says what is missing
            art["second_reading"] = {"agrees": None, "why": "the model gave no reading in the fixed form"}

        # F09: Invalidate stale verification after revisions and contradictory evidence
        from ..axiom.correspondence import check_task_correspondence

        corr_ok, corr_detail, _ = check_task_correspondence(spec, "axiom_solve_problem", getattr(run, "metadata", {}) or art, art)
        domain_failed = any(
            c.get("name") == "domain" and c.get("passed") is False
            for c in (art.get("verification") or {}).get("checks") or []
        )
        if not corr_ok or domain_failed:
            inval_reason = corr_detail if not corr_ok else "domain verification failed"
            art["status"] = "rejected"
            art["invalidated"] = True
            art["historical"] = True
            art["invalidation_reason"] = inval_reason
            art["caveat"] = f"Candidate witness or result rejected: {inval_reason}"
            if "confidence" in art:
                art["confidence"] = None
            if "verification" in art and isinstance(art["verification"], dict):
                art["verification"]["status"] = "rejected"
                for c in art["verification"].get("checks") or []:
                    if "domain" in c.get("name", ""):
                        c["passed"] = False
                        c["detail"] = inval_reason

        state.artifacts["math_agent"] = art

        from ..tools.registry import ErrorType, ToolResult

        ok = run.status != "failed" and not art.get("invalidated") and art.get("status") not in ("rejected", "failed")
        err_msg = art.get("invalidation_reason") if art.get("invalidated") else ("; ".join((art.get("uncertainty") or [])[:2]) or "no verified answer")
        state.add_result(
            RESULT_KEY,
            ToolResult(
                success=ok,
                tool_name="axiom_solve_problem",
                data={k: art[k] for k in ("status", "answer", "verification", "uncertainty", "metrics") if k in art},
                error=None if ok else err_msg,
                error_type=None if ok else ErrorType.SIMULATION_FAILED,
                metadata={
                    "engine": "sympy",
                    "verification_status": art["status"],
                    "invalidated": bool(art.get("invalidated")),
                    "historical": bool(art.get("historical")),
                    "invalidation_reason": art.get("invalidation_reason", ""),
                },
            ),
            phase=PHASE_KEY,
            purpose=f"verified mathematics agent ({spec.kind})",
            render=False,
        )
        if (art["status"] in ("verified", "partially_verified") or art.get("invalidated") or art["status"] == "rejected") \
                and not (run.status == "partially_verified" and _unmatched(run)):
            state.evidence_sections.append(_evidence_xml(art))
        answer = str(run.answer.get("text") or "")
        from ..utils.output_contract import extract as extract_contract

        if art.get("invalidated") or art["status"] == "rejected":
            state.scope_notes.append(
                f"The candidate mathematical witness or computation was rejected ({art.get('invalidation_reason')}). "
                "Do NOT present any candidate witness as verified or claim that independent domain checks passed."
            )
        elif run.status == "verified" and extract_contract(state.query).strict_form:
            # The user fixed the answer's form (lines, words, plain text): the checked values go into that form; the
            # checks are shown by the interface, not written as report sections.
            state.brief_notes.append(
                "The verified mathematics agent solved the question (see <math_agent>). State its values exactly, in "
                "the user's requested format and nothing more; within a word limit, compress the checked steps in "
                "<math_derivation> (e.g. 'T(1) = 3*1 + 1 = 4') rather than dropping the reasoning; never re-derive a "
                "number in the text.")
        elif run.status == "verified":
            passed = [c.name for c in run.verdict.checks if c.passed and c.level >= 1] if run.verdict else []
            state.brief_notes.append(
                "The verified mathematics agent solved the question (see <math_agent>). Give its answer exactly as the "
                "Result, derive it step by step"
                + (" using the checked steps in <math_derivation> in order (each line states which definition or branch "
                   "applies and why, then the exact arithmetic), so every step of the worked solution is one the "
                   "checker confirmed" if any((r or {}).get("steps") for r in run.answer.get("results") or []) else "")
                + _verification_request(passed)
                + " Every other quantity you state must be one the evidence computed (for example a <parameter> in "
                  "<ode_verification>), copied exactly; never re-derive a number in the text."
            )
        elif run.status == "partially_verified" and _unmatched(run):
            # Q.7 run: "An automated symbolic check returned 3888*sqrt(6)/125 for a sub-expression, but its call could
            # not be matched ..." opened the answer. A value nobody asked for is not part of the answer.
            state.scope_notes.append(
                "The mathematics agent's computation could not be tied to the question, so it is "
                "not a result for this question: do not mention it or its value; solve the question itself.")
        elif run.status == "partially_verified":
            state.brief_notes.append(
                "The mathematics agent's answer (see <math_agent>) is only partially verified. Report it, and state "
                f"plainly what is not established: {'; '.join(art['uncertainty'][:3])[:500]}."
            )
        elif second is not None and second["agrees"] is False:
            state.evidence_sections.append(_evidence_xml(art))
            state.scope_notes.append(
                f"The question can be read in two ways ({second['why']}). The result in <math_agent> belongs to the first reading. "
                f"The other reading is: {second['reading']}"
                + (f", with the computed result {second['answer']}" if second.get("answer") else "")
                + ". Decide from the question's own words which one it asks for, answer that one, and say in a sentence how you "
                "read the question. Do not call the result verified.")
        else:
            state.scope_notes.append(
                "The mathematics agent found no verified answer; do not present any computed value as verified, and say "
                "which parts of the derivation are unchecked."
            )
        state.mark_phase(PHASE_KEY, "ok" if ok else "fallback", "" if ok else (art.get("invalidation_reason") or "no checked answer"))
        m = run.metrics
        # A long answer is cut with a visible ellipsis, so "... + 5*c" never reads as a term of the result.
        shown = answer if len(answer) <= 120 else answer[:119].rstrip() + "…"
        title = f"{_STATUS_TITLE.get(art['status'], 'Math candidate')}" + (f": {shown}" if answer else "")
        await state.step(
            "agent_math", title,
            f"{m['tool_executions']} tool call(s), {m['strategy_switches']} strategy switch(es), {m['llm_calls']} model step(s), {m['seconds']:.2f}s",
            status="done" if ok else "error", agent=AGENT_NAME,
        )
        return PhaseOutcome(artifacts={"math_agent": art})


register_phase(MathAgentPhase())
