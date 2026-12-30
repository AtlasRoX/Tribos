"""
Engineering tool loop: the model calls a tool, reads what it returned, and decides the next call itself, until the
question is answered or a limit is reached (ReAct, Yao et al., ICLR 2023, arXiv:2210.03629).

It takes the place of the up-front tool plan (plan_execute.py) for engineering questions with given quantities. The
differences that matter there:

- The model sees the computed values, not a summary of them, so a later step can build on an earlier result.
- It sees every calculator's exact input names, and the full error of a refused call, so it can correct the call.
- It may only finish with results that code confirms (tribos/harness/engineering_gates.py): each value is in the step
  it names, a script of its own is checked by a second step, and every numbered part is answered or explained.
- One calculation that settles the question ends the loop without another model call ("last": true).

Tools run through PlanExecutor and AgentState.call_tool: the same policies, pre-flight checks, approvals, budget and
live steps as a planned call. Settings: TRIBOS_ENGINEERING_LOOP=off|auto|on, TRIBOS_ENGINEERING_LOOP_STEPS.
Writes execution_artifacts["engineering_loop"], and execution_artifacts["agent_plan"] for the plan card.

The loop is done only when the value asked for was computed ("answered"). A question about a system that changes in time
that it leaves open goes to a Python session next (agents/orchestration/codeact_stage.py), not to the general tool plan.
So do the parts of a question with lettered parts that have no confirmed value ("open_parts").

A simulation is run twice. The simulator does that itself (dynamis/cross_check.py); a script of the model is run again by
code with another integrator and tight tolerances (harness/second_run.py). A difference goes back to the model, and what
is left of it at the end goes into the answer. The model is told as soon as a calculation leaves out a number that the
question gives, or uses half or twice of it. When a result rests on such a half and another step used the number itself
and gives another result, the finish is sent back (one turn more than the limit, if need be); a result that is handed
over all the same is a "doubt", which the verifier reports whatever the writer does with it. A result that was confirmed
once is not lost when a later finish is worse.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from typing import Any

from ..agents.evidence_need import is_closed_computation
from ..dynamis.unit_check import DISAGREE, NOT_STATED
from ..harness.engineering_gates import (
    LOOKUP_TOOLS,
    OWN_CODE_TOOLS,
    flags,
    halved_quantities,
    lengths_as_worded,
    misread_lengths,
    review_finish,
    trace,
    unused_quantities,
    uses_all_quantities,
    with_number,
)
from ..harness.second_run import compare, run_again
from ..tools.registry import ToolResult
from .budget import BudgetExhausted
from .codeact import session_available
from .config import AGENTIC, DEBATE, env_flag, env_int
from .executor import PlanExecutor
from . import one_pass
from .guardrails import SPOTLIGHT_RULE, spotlight
from .llm import AgentLLMUnavailable
from .plan_execute import link_recoveries, prior_calls, request_dag_approval
from .plan_graph import PlanNode, parse_plan, policy_violation, validate_plan
from .planner import constraint_lines, pipeline_summary, steering_messages
from .runtime import AgentPhase, PhaseOutcome, register_phase
from .tool_retrieval import retrieve_tools, tool_card

logger = logging.getLogger(__name__)

PHASE_KEY = "engineering_loop"
SUMMARY_TOOL = "engineering_loop"
CALLS_PER_TURN = 4
MAX_FORMAL = 3  # turns in which a simulation was sent back only for its units; they do not count as turns without a result
MAX_REVIEWS = 2  # how often a finish is sent back with what is wrong with it
TIME_KEPT = 0.4  # share of the time left at the start that this loop leaves to the next steps and the answer
OBSERVATION_CHARS = 3000
TRANSCRIPT_CHARS = 20_000

CALCULATOR = "physis_engineering_calc"
LITERATURE_TOOL = "archivon_literature_search"
PAPERS_ADVICE = (f"\n- Papers that a part asks for are searched with {LITERATURE_TOOL}, never named from memory. They are no value: leave that "
                 "part out of \"results\" and of \"not_done\" once a search found some.")
# Always offered when registered and allowed; tool retrieval adds what the question names (FEA, circuits, CFD, CAD).
CORE_TOOLS = (CALCULATOR, "physis_fluid_properties", "substrate_material_lookup", "physis_units", "axiom_nsolve",
              "dynamis_simulate_ode", "calcula_run_python")

_ENGINEERING = re.compile(
    r"\b(?:beams?|cantilever\w*|truss\w*|girders?|joists?|columns?|buckl\w+|deflect\w*|bending|torsion\w*|shafts?|gears?|"
    r"bolts?|welds?|rivets?|springs?|bearings?|flywheels?|fatigue|yield(?:s|ing)?|(?:hoop|shear|normal|axial|thermal|von mises)"
    r" stress\w*|stress concentration|safety factor|factor of safety|pressure vessels?|boilers?|tanks?|pipes?|pipelines?|"
    r"ducts?|pumps?|nozzles?|valves?|orifices?|weirs?|pressure (?:drop|loss)|head loss|flow rate|reynolds|laminar|turbulent|"
    r"drag|lift|heat (?:exchangers?|sinks?|loss|flux|transfer)|insulat\w+|radiators?|conduction|convection|"
    r"thermal resistance|fins?|motors?|generators?|transformers?|inverters?|batter(?:y|ies)|circuits?|resistors?|"
    r"capacitors?|inductors?|op-?amps?|voltage (?:drop|divider)|cables?|filters?|(?:low|high|band)[- ]?pass|"
    r"(?:rl?c|rl|lc)[- ](?:circuits?|networks?|ladders?|sections?|stages?|time constants?)|amplifiers?|impedances?|"
    r"power factor|conductors?|turbines?|compressors?|refrigerat\w+|"
    r"heat pumps?|engines?|rankine|brayton|carnot|concrete|footings?|foundations?|retaining walls?|soil|dams?|cranes?|"
    r"hydraulic\w*|pneumatic\w*|actuators?|brakes?|clutch\w*|rotors?|machin(?:e|ing)|steel|alumini?um|titanium|"
    r"reactors?|cstr|pfr|residence time|rate constants?|(?:first|second)[- ]order (?:reaction|kinetics)|activation energy|distillation|"
    r"otto|diesel cycle|compression ratio|isentropic\w*|adiabatic\w*|isothermal\w*|ideal gas|psychrometric\w*|"
    r"pendulums?|point mass|projectiles?|rigid (?:body|rod|bar)|released from rest|frictionless|moment of inertia|orbits?|"
    r"wavelengths?|lens(?:es)?|half[- ]life|dop(?:ed|ing)|antennas?|signal[- ]to[- ]noise)\b", re.I)
_QUANTITY = re.compile(
    r"(?<![\w.])\d+(?:[.,]\d+)?(?:\s*(?:[x×*]|\\times)\s*10\s*\^?\s*\{?[-−]?\d+\}?|[eE][-+]?\d+)?\s*"
    r"(?:[kMGmµunc]?(?:Pa|N|W|J|V|A|Hz|F|H|m|g|L)|kg|t|bar|psi|ksi|lbf?|in|ft|mil|m?mol|min|m?s|eV|d[Bb]m?|°\s?[CF]|K|Ω|[kM]?ohms?|k?Wh|rpm|hp|"
    r"l/(?:min|s|h)|litres?|liters?|met(?:er|re)s?|deg(?:rees)?|%)(?![A-Za-z])")

# A system that changes in time and has to be integrated: its equation of motion, or a problem that leads to one.
_DYNAMICS = re.compile(
    r"(?<![A-Za-z])[A-Za-zα-ωΑ-Ω]\s?(?:'{1,2}|[′″]{1,2})(?:\s*(?:=|\(\s*[t0])|\s[-+]\s)|\bd\s?\^?2?\s?[A-Za-zα-ω]\s?/\s?d\s?[tx]\b|\\d?dot\b|"
    r"\\frac\{d(?:\^\{?2\}?)?\s?\\?[A-Za-z]+\}\{d\s?[tx]|y\^\{\\prime|\b(?:differential equations?|initial value problem|equations? of motion|"
    r"pendulum|oscillators?|van der pol|lorenz|lotka|predators?|epidemic|quadratic (?:air )?drag|air (?:drag|resistance)|drag coefficient|"
    r"thermal diffusivity|transient)\b", re.I)
# Control engineering: its numbers stand in a transfer function and often have no unit.
_CONTROL = re.compile(
    r"\b(?:transfer functions?|(?:open|closed)[- ]loop|(?:unity|negative|state) feedback|feedback (?:loop|control\w*|gain)|pid?[- ]control\w*|"
    r"controllers?|(?:phase|gain) margins?|root locus|bode|nyquist|step response|settling time|overshoot|steady[- ]state error|"
    r"state[- ]space|laplace domain)\b|\b[A-Z][a-z]?\(\s*[sz]\s*\)\s*=", re.I)
# Statistics of data in the question: a p-value from memory looks like a calculated one.
_STATISTICS = re.compile(
    r"\b(?:t[- ]?tests?|z[- ]?tests?|f[- ]?tests?|welch\w*|anova|chi[- ]?squared?|p[- ]?values?|confidence intervals?|prediction intervals?|"
    r"standard (?:deviations?|errors?)|variances?|regression|least[- ]squares|correlation|mann[- ]whitney|wilcoxon|kolmogorov\w*|"
    r"control limits?|process capability|c_?pk|weibull|(?:line|curve) (?:fit|of best fit)|calibration)\b", re.I)
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_ASKS_VALUE = re.compile(
    r"\b(?:what (?:is|are|was|percentage|fraction|speed|angle|time|temperature)|how (?:far|long|high|fast|many|much|large)|find|determine|"
    r"calculate|compute|integrate|simulate|evaluate|estimate|solve|at what)\b", re.I)

INPUT_ADVICE = (" Read that part of the question again, word by word. If the number was misread or left out, correct the call and run it "
                "again. If it is not needed, or enters in another form, say how under \"assumptions\".")

ANOTHER_WRITER = " Another writer turns your confirmed results into the answer."
SYSTEM = """[phase:engineering_loop]
You are the working loop of an engineering and science assistant. You solve the question by calling tools, reading what they return, and deciding the next step.@WRITER@

Each turn, reply with only one JSON object, in one of two forms.

1. Call tools:
{"think": "<one sentence: what you need next and why>", "calls": [{"id": "n1", "tool": "<name>", "args": {...}, "depends_on": [], "purpose": "<what it finds>"}], "last": false}
- At most @CALLS@ calls a turn; calls that do not need each other go in the same turn and run in parallel. Number the ids on through the whole loop.
- An argument may use an earlier result: "$n1.results[0].value".
- Set "last": true when these calls give everything the question asks for. If they succeed, you are done.

2. Finish:
{"think": "<one sentence>", "finish": {"results": [{"quantity": "...", "value": <number>, "unit": "...", "from": "n2", "part": "1"}], "assumptions": ["<value or condition you assumed, and why>"], "check": "<which step confirms the results, by id, and how>", "not_done": [{"part": "2", "reason": "..."}]}}
- Copy each value from the step it comes from, in a unit you state. Code compares them and sends a mismatch back.
- "part" only when the question has numbered parts.

How to work:
- Use a built-in calculator when one fits: it implements a cited method and checks its own range. Write a script only for what no calculator covers, and confirm a script with an independent step (another method, a limiting case, a balance).
- A system that changes in time (an equation of motion, a reaction, a population) is integrated, never estimated: dynamis_simulate_ode takes first-order equations in "rhs" (x'' becomes x: "v", v: "..."), and Abs(v) for |v|. "summary.final" is the value at the end of "t_span", so end it at the time asked for; "extrema" holds the largest and smallest values with their times. A helper quantity such as a speed goes in "definitions": {"speed": "sqrt(vx**2 + vy**2)"}, never in "rhs". For the moment a condition is met (landing, crossing a level) set "stop_when" to the expression that becomes zero there ("y", or "T - 40") with a "t_span" that is long enough: "summary.final" then holds the values at that moment and "stopped.t" the time. No script is needed for this. A run ended by "stop_when" says nothing about later times. A process with phases (a switch, a thermostat, friction that holds a body at rest) is one run with the case written into "rhs" or "definitions", such as "(K*i - T_load)/J if omega > 0 or K*i > T_load else 0", or a second run whose "initial_state" is the final state of the first. Values asked for at several times take one run: list the times in "report_at" ([1.0, 600.0]); "at" in the result holds every state at each of them. "units" holds the unit of t, of every state and of every parameter; an equation whose units do not agree is not solved.
- Arguments are JSON, so a number stands there worked out. Better: give the given values as "parameters" and write the arithmetic into "rhs", where it is evaluated.
- Conduction that changes in time is solved by dynamis_solve_pde: "parameters": {"alpha": ...}, the position asked for in "probe_at". A surface cooled by a fluid is "boundary": {"x1": "robin"} with "boundary_values": {"x1": {"h": ..., "k": ..., "u_inf": ...}}; a symmetry plane is "x0": "neumann". It holds for flat walls; a cylinder or sphere needs a script.
- A statistical test, interval or fit is computed in a script with scipy.stats from the data as given, never from tables or memory.
- A transfer function is computed in a script: multiply the loop out to one numerator and one denominator in s, then use scipy.signal for the response and the roots of the denominator for the poles, and refine a peak or a crossing between the samples. Written as differential equations it keeps every term of the numerator: (2s + 5)/(s^2 + 3s + 7) contains the derivative of the input as well, so give the integral of a PI controller a state of its own (z' = r - y) instead of dropping that term.
- Compute only the system the question states, with its numbers. Assume a missing value only when it has a usual one (E of steel), and list it under "assumptions".
- When a call is refused, read the error, correct the call and send it again. Do not repeat a call that already ran.
- When a result says a check is not met or the method is outside its range, use a method that holds there, or keep the result and say so.
- Finish as soon as the question is answered: no extra studies.
@SPOTLIGHT_RULE@"""


def is_engineering_question(query: str) -> bool:
    """An engineering term together with a number that has a unit: something there to calculate."""
    text = query or ""
    return bool(_ENGINEERING.search(text)) and bool(_QUANTITY.search(text))


def count_quantities(query: str) -> int:
    """How many numbers with a unit the question gives."""
    return len(_QUANTITY.findall(query or ""))


def is_simulation_question(query: str) -> bool:
    """A system that changes in time, with the numbers to integrate it and a value asked for."""
    text = query or ""
    return bool(_DYNAMICS.search(text)) and len(_NUMBER.findall(text)) >= 3 and bool(_ASKS_VALUE.search(text))


def is_control_question(query: str) -> bool:
    """A control loop or a transfer function, with its numbers and a value asked for."""
    text = query or ""
    return bool(_CONTROL.search(text)) and len(_NUMBER.findall(text)) >= 3 and bool(_ASKS_VALUE.search(text))


def is_statistics_question(query: str) -> bool:
    """A test, an interval or a fit of data that stand in the question, with a value asked for."""
    text = query or ""
    return bool(_STATISTICS.search(text)) and len(_NUMBER.findall(text)) >= 5 and bool(_ASKS_VALUE.search(text) or "compare" in text.lower())


def is_proof_question(query: str) -> bool:
    """The question as a whole wants a proof. A proof in one part of several leaves the other parts to be calculated."""
    from ..verify.formal.prove import wants_proof
    from ..writer.outline import task_outline

    if not wants_proof(query):
        return False
    parts = [text for _label, text in task_outline(query)]
    return 2 * sum(wants_proof(text) for text in parts) >= len(parts)


def literature_is_one_part(query: str) -> bool:
    """Papers are asked for in fewer than half of the parts, so the others are still to be calculated."""
    from ..agents.evidence_need import assess_evidence_need
    from ..writer.outline import task_outline

    parts = [text for _label, text in task_outline(query, with_case=False)]
    wanted = sum(assess_evidence_need(text).kind == "literature" for text in parts)
    return 0 < 2 * wanted < len(parts)


def loop_tools(state: Any) -> list[Any]:
    registry, query = state.registry, state.clean_query or state.query
    names = CORE_TOOLS + (("dynamis_solve_pde",) if is_simulation_question(query) else ())
    names += (LITERATURE_TOOL,) if literature_is_one_part(query) else ()
    entries = [e for name in names if (e := registry.get_entry(name)) is not None and not policy_violation(e, state.ctx)]
    try:
        excluded = [e.name for e in registry.list_tools() if policy_violation(e, state.ctx)]
        found = retrieve_tools(registry, state.clean_query or state.query, k=5, exclude=excluded)
    except Exception as exc:  # noqa: BLE001 - the core tools are enough to start
        logger.debug("Tool retrieval unavailable: %s", exc)
        found = []
    listed = {e.name for e in entries}
    return entries + [e for e in found if e.name not in listed][:4]


def calculator_guide() -> str:
    """Every calculator's exact inputs; a tool card cuts this list short, and a guessed name is refused."""
    from ..engcalc import CALCULATORS

    lines = []
    for c in CALCULATORS.values():
        inputs = ", ".join(
            f"{p.name} [{'|'.join(p.choices) if p.is_choice else p.unit or '1'}]"
            + ("" if p.default is None and not p.optional and not p.material else "?")
            for p in c.params)
        rarer = "".join(f"; {p.name} also {'|'.join(p.more_choices)}" for p in c.params if p.more_choices)
        lines.append(f"{c.id}: {inputs}{rarer}")
    return "\n".join(lines)


def _compact(value: Any, depth: int = 0) -> Any:
    """A tool's output without empty fields and prose about its inputs, and with long lists cut in the middle."""
    if isinstance(value, dict):
        return {k: _compact(v, depth + 1) for k, v in value.items()
                if v not in (None, "", [], {}) and k not in ("description", "given_as", "reference", "spec", "downloads", "content_base64")}
    if isinstance(value, (list, tuple)):
        rows = list(value)
        if len(rows) > 12:
            return [*(_compact(v, depth + 1) for v in rows[:4]), f"... {len(rows) - 8} more ...",
                    *(_compact(v, depth + 1) for v in rows[-4:])]
        return [_compact(v, depth + 1) for v in rows]
    if isinstance(value, float):
        return float(f"{value:.8g}")
    return value


def observe(node: PlanNode, result: Any) -> str:
    """What the model reads about one finished call: its real output, or the whole reason it did not run."""
    head = f"{node.id} {node.tool} ({node.purpose or 'no purpose given'}): "
    if node.status == "done":
        return head + json.dumps(_compact(getattr(result, "data", None)), ensure_ascii=False, default=str)
    error = str(getattr(result, "error", "") or node.error or "did not run")
    return head + f"{node.status.upper()}: {error[:1200]}"


def _lifted(call: Any) -> Any:
    """The call with its own fields taken out of its arguments. A bracket in the wrong place put "purpose" there in every
    second run of the twelve questions of tests/quality; each time the call was refused and a turn was lost, and two runs
    ended without a result for no other reason."""
    args = call.get("args") if isinstance(call, dict) else None
    if not isinstance(args, dict) or "purpose" not in args or not set(args) - {"purpose", "depends_on"}:
        return call
    return {"purpose": args["purpose"], **call, "args": {k: v for k, v in args.items() if k != "purpose"}}


CONSTANT_ADVICE = ("Work this constant out from the question's numbers in one step, and take the results from a run that uses exactly that "
                   "value. If the two are different things, say so under \"assumptions\".")


def two_values(nodes: list[PlanNode], results: dict[str, Any], sources: set[str]) -> list[str]:
    """The constants that a run behind the results uses with another value than a different step gave them.

    A live run on a ball with air drag solved the same equations with kd = 0.007003 and with 0.003502, a script gave 0.006965,
    and the answer took the run with half the drag: 115 m instead of 92 m, and every check passed. Runs that are all behind the
    results are cases of the question, a value that a script of the run gives too is the one it worked out, and a value in
    another power of ten is another unit."""
    given: dict[str, list[tuple[str, float]]] = {}
    for node in nodes:
        data = getattr(results.get(node.id), "data", None)
        found = data.get("result") if node.tool in OWN_CODE_TOOLS and isinstance(data, dict) else (node.resolved_args or node.args).get("parameters")
        for name, value in found.items() if node.status == "done" and isinstance(found, dict) else ():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value:
                given.setdefault(str(name), []).append((node.id, float(value)))
    scripts = {n.id for n in nodes if n.tool in OWN_CODE_TOOLS}
    used = sources - scripts
    out = []
    for name, rows in given.items():
        for step, value in rows:
            if step not in used or any(s in scripts and abs(v - value) <= 2e-3 * abs(value) for s, v in rows):
                continue
            others = [(s, v) for s, v in rows if s not in sources and abs(v - value) > 2e-3 * abs(value)
                      and (v * value < 0 or abs(math.log10(v / value) - round(math.log10(v / value))) > 1e-3 or round(math.log10(v / value)) == 0)]
            if others:
                out.append(f"{step} uses {name} = {value:.6g}, but " + " and ".join(f"{s} has {name} = {v:.6g}" for s, v in others[:3]) + ".")
    return out[:3]


class _Transcript:
    """The loop so far. The oldest outputs are shortened first when it grows past its limit."""

    def __init__(self) -> None:
        self.entries: list[tuple[str, str]] = []

    def add(self, text: str, *, source: str = "", short: str = "") -> None:
        full = spotlight(text, source, OBSERVATION_CHARS) if source else text
        self.entries.append((full, spotlight(short, source, 400) if source and short else full))

    def render(self) -> str:
        total = sum(len(full) for full, _ in self.entries)
        out = []
        for full, short in self.entries:
            if total > TRANSCRIPT_CHARS and len(short) < len(full):
                total -= len(full) - len(short)
                out.append(short)
            else:
                out.append(full)
        return "\n".join(out)


def _in_place(reply: dict[str, Any]) -> dict[str, Any]:
    """The reply with "last" beside the calls. A model that forgets the bracket behind "args" writes it as one more call."""
    calls = reply.get("calls")
    if not isinstance(calls, list):
        return reply
    stray = [c for c in calls if isinstance(c, dict) and set(c) == {"last"}]
    return {**stray[-1], **reply, "calls": [c for c in calls if c not in stray]} if stray else reply


def turns_for(parts: int) -> int:
    """Turns for a question with that many lettered parts: 8, and one more for each part from the fifth on, at most 14."""
    return min(14, 8 + max(0, parts - 4))


def _parts(query: str) -> list[str]:
    from ..writer.outline import task_outline

    return [re.sub(r"[^\w]", "", label) for label, _text in task_outline(query)]


_IN_WORDS = re.compile(r"\b(?:explain|why|discuss|comment|interpret|derive|prove|show that|sketch|plot|draw|describe|papers|publications)\b", re.I)


def open_parts(query: str, finish: dict[str, Any] | None) -> list[dict[str, str]]:
    """The parts of the question that ask for a value and have no confirmed one: not in the results, or named as not done.
    A part that asks for words or a drawing is the writer's."""
    from ..writer.outline import task_outline

    def label(value: Any) -> str:
        return re.sub(r"[^\w]", "", re.sub(r"^\s*part\b", "", str(value or ""), flags=re.I)).lower()

    rows = [r for r in (finish or {}).get("results") or [] if isinstance(r, dict)]
    outline = task_outline(query, with_case=False)  # "The sketch shows a beam" does not make its parts ones in words
    if not any(label(r.get("part")) for r in rows) and len(rows) >= len(outline):
        return []  # the results name no parts, and there are enough of them
    missed = {label(r.get("part")): str(r.get("reason") or "")[:300] for r in (finish or {}).get("not_done") or [] if isinstance(r, dict)}
    given = {label(r.get("part")) for r in rows} - set(missed)
    # "b(i)" and "b(ii)" answer part b when the outline keeps that list in the text of b.
    names = {label(name) for name, _text in outline}

    def inside(name: str, parts: set[str]) -> bool:
        return any(re.fullmatch(rf"{re.escape(name)}(?:[a-z]+|(?<!\d)\d+)", part) for part in parts - names)

    given |= {name for name in names - set(missed) if inside(name, given) and not inside(name, set(missed))}
    return [{"part": label(name), "asks": text.strip()[:600], "reason": missed.get(label(name), "")}
            for name, text in outline if label(name) not in given and not _IN_WORDS.search(text)]


class EngineeringLoopPhase(AgentPhase):
    key = PHASE_KEY
    stage = "augment"
    order = 8  # before the tool plan (10) and the mathematics agent (40), which it replaces when it succeeds
    frameworks = (AGENTIC, DEBATE)
    needs_llm = True

    def applies(self, state: Any) -> bool:
        if env_flag("TRIBOS_ENGINEERING_LOOP", "auto") == "off" or state.options.get("enable_plan") is False:
            return False
        if state.registry is None or getattr(state.ctx, "scope", "research") != "research":
            return False
        query = state.clean_query or state.query
        simulation = is_simulation_question(query)
        calculated = is_control_question(query) or is_statistics_question(query)
        if not simulation and not calculated and not is_engineering_question(query):
            return False
        need = getattr(state.ctx, "evidence_need", None)
        kind = getattr(need, "kind", "")
        if kind in ("literature", "current", "format") and not (kind == "literature" and literature_is_one_part(query)):
            return False
        # "open" is also the kind of every sizing question (a heat exchanger, a beam) and of whatever has no clearer sign.
        # With two or more given quantities there is something to calculate.
        if kind == "open" and not simulation and not calculated and len(_QUANTITY.findall(query)) < 2:
            return False
        from ..agents.orchestration.presentation import computations_cover_question

        # Code already computed and checked it, or the question wants a proof: no loop.
        return not computations_cover_question(getattr(state, "tool_results", None) or {}) and not is_proof_question(query)

    async def run(self, state: Any) -> PhaseOutcome | None:
        query = state.clean_query or state.query
        limit = env_int("TRIBOS_ENGINEERING_LOOP_STEPS", turns_for(len(_parts(query))), 1, 20)
        if state.effort_level == "low":
            limit = min(limit, 4)
        simulation = is_simulation_question(query)
        tools, parts = loop_tools(state), _parts(query)
        writes = bool(state.bag.get(one_pass.ASKED))
        system = (SYSTEM.replace("@CALLS@", str(CALLS_PER_TURN)).replace("@SPOTLIGHT_RULE@", SPOTLIGHT_RULE)
                  .replace("@WRITER@", "" if writes else ANOTHER_WRITER))
        if any(e.name == LITERATURE_TOOL for e in tools):
            system += PAPERS_ADVICE
        if writes:
            from ..skills import skills_prompt

            system += "\n\n" + one_pass.WRITE_THE_ANSWER + skills_prompt(query)  # the procedures that the writer gets
        asked: dict[str, Any] = {"answer": [], "max_output": one_pass.MAX_OUTPUT_TOKENS} if writes else {}
        head = self._question(state, tools)
        log = _Transcript()
        nodes: list[PlanNode] = []
        results: dict[str, Any] = {}
        failed: set[str] = set()
        artifact: dict[str, Any] = {"turns": 0, "reviews": [], "stopped": "", "results": [], "assumptions": [], "flags": [],
                                    "simulation": simulation, "answered": False, "refused": [], "second_run": []}
        plan: dict[str, Any] = {"planner": "llm", "mode": "react", "rationale": "", "replans": 0, "nodes": [], "rejected": []}
        finish: dict[str, Any] | None = None
        idle, formal, settled, asked_about_inputs, asked_about_constants = 0, 0, False, False, False
        disputed: list[str] = []
        extended = False
        best: tuple[Any, ...] | None = None  # a finish that was sent back although a step confirms its results
        repeated: dict[str, Any] = {}  # step -> the output of its second run
        as_given: dict[str, str] = {}  # a step that misread a length -> the same calculation with the length as given
        kept = TIME_KEPT * state.budget.remaining_seconds() if state.budget.time_limited else 0.0
        closing = False  # the time for this loop is over: one turn is left to finish with what the steps gave
        await state.step("agent_engineering", "Working the problem step by step", "", status="running", agent="Engineer")
        try:
            for turn in range(1, limit + 2):
                if turn > limit and not extended:
                    artifact["stopped"] = f"the limit of {limit} turns was reached"
                    break
                state.control.checkpoint()
                if state.budget.exhausted():
                    artifact["stopped"] = state.budget.exhausted_reason or "the agent budget is used up"
                    break
                if state.budget.time_limited and state.budget.remaining_seconds() < kept:
                    if closing or not self._done(nodes, results):
                        artifact["stopped"] = "the rest of the time is kept for the next steps and the answer"
                        break
                    closing = True
                left = 0 if closing else max(0, limit - turn)
                steer = steering_messages(state)
                user = "\n\n".join(p for p in (
                    head, log.render(),
                    "<researcher_instructions>\n" + "\n".join(f"- {m}" for m in steer[-6:]) + "\n</researcher_instructions>"
                    if steer else "",
                    "This is your last turn: finish now with what the steps confirm." if left == 0 and nodes
                    else f"Your next id is n{len(nodes) + 1}. Turns left after this one: {left}. Reply with one JSON object.",
                ) if p)
                try:
                    reply = await state.llm.json(system, user, phase=PHASE_KEY, **asked)
                except (ValueError, BudgetExhausted, AgentLLMUnavailable) as exc:
                    if not nodes and isinstance(exc, ValueError) and not idle and left:
                        # One sentence of prose instead of a first call: asked once more before the problem goes to the
                        # general tool plan, which costs several times as much.
                        idle += 1
                        artifact["turns"] = turn
                        log.add("Your last reply held no JSON object, so nothing ran. Reply with the calls themselves.")
                        continue
                    if not nodes:
                        raise
                    # What the finished steps computed still reaches the writer.
                    artifact["stopped"] = f"model reply unusable: {str(exc)[:160]}"
                    break
                artifact["turns"] = turn
                if isinstance(reply, list):  # the calls without the object around them
                    reply = {"calls": reply}
                reply = _in_place(reply) if isinstance(reply, dict) else {}
                think = str(reply.get("think") or "")[:300]
                plan["rationale"] = plan["rationale"] or think
                calls = reply.get("calls")
                if not calls and isinstance(reply.get("finish"), dict):
                    review = review_finish(reply["finish"], self._done(nodes, results), parts, simulation=simulation)
                    if simulation:
                        artifact["second_run"] = await self._second_runs(state, review.results, nodes, results, repeated)
                        differing = [self._difference(r) for r in artifact["second_run"] if r["agrees"] is False]
                        review.problems += [f"{d}. Tighten the tolerances or the step until two runs agree. If they never do, "
                                            "say so and state only the digits that both share." for d in differing]
                        disputed = [*review.unagreed, *differing]
                        sources = {str(r.get("from")) for r in review.results}
                        halved, unused = self._inputs(query, [n for n in nodes if n.id in sources], nodes)
                        others = self._others(query, review.results, nodes, results, as_given) if halved else []
                        artifact["doubts"] = []
                        artifact["constants"] = two_values(nodes, results, sources)
                        if artifact["constants"] and not asked_about_constants:
                            review.problems += [f"{c} {CONSTANT_ADVICE}" for c in artifact["constants"]]
                            asked_about_constants, extended = True, extended or not left
                        if others:
                            halved += f" {' and '.join(others)} used the number itself and gave another value."
                            artifact["doubts"] = [f"The result may rest on a misread number. {halved}"]
                            review.problems.append(halved + " Read that part of the question again, word by word, and decide which "
                                                            "of the two reads it as it is written.")
                            extended = extended or not left
                        elif (halved or unused) and not asked_about_inputs:
                            review.problems.append((halved or unused) + INPUT_ADVICE)
                        asked_about_inputs = asked_about_inputs or bool(halved or unused)
                        if halved:
                            disputed.append(halved + " Unless the question makes it clear why, say that the result may rest on a "
                                                     "misread number.")
                    artifact["reviews"].append(review.problems)
                    finish = {**reply["finish"], "results": review.results, "unconfirmed": review.unconfirmed}
                    if review.problems and not closing and len(artifact["reviews"]) <= MAX_REVIEWS and (left or (extended and turn == limit)):
                        await state.step(f"agent_engineering_review_{turn}", "Checked the results: something to fix",
                                         " ".join(review.problems)[:600], agent="Engineer")
                        if review.results and (best is None or len(review.results) >= len(best[0]["results"])):
                            best = (finish, disputed, artifact["second_run"], artifact.get("doubts"))
                        log.add("Your finish was sent back:\n" + "\n".join(f"- {p}" for p in review.problems))
                        continue
                    break
                calls, held = self._hold_back(query, calls, as_given)
                ran, rejected = await self._run_calls(state, calls, turn, nodes, results, failed, tools) if calls or not held else ([], [])
                rejected = held + rejected
                plan["rejected"].extend(rejected)
                log.add(f"Turn {turn}. {think}")
                for r in rejected:
                    log.add(f"{r.get('node')}: NOT RUN: {r.get('reason')}")
                for node in ran:
                    res = results.get(node.id) or state.tool_results.get(node.result_key or "")
                    text = observe(node, res)
                    log.add(text, source=node.id, short=text[:380])
                if simulation:
                    # At once, not at the finish: a misread number is otherwise built on for the rest of the turns.
                    fresh = [n for n in ran if n.status == "done" and n.tool not in LOOKUP_TOOLS]
                    noticed = "" if asked_about_inputs else next(
                        (said for n in fresh if (said := " ".join(filter(None, self._inputs(query, [n], nodes))))), "")
                    if noticed:
                        asked_about_inputs = True
                        log.add(noticed + INPUT_ADVICE)
                    for n in fresh:
                        for line in await self._run_as_given(state, query, n, turn, nodes, results, failed, tools, as_given):
                            log.add(line)
                said_no = [str(getattr(results.get(n.id), "error", "") or n.error or "") for n in ran] + [str(r.get("reason") or "") for r in rejected]
                if formal < MAX_FORMAL and said_no and not any(n.status == "done" for n in ran) and all(NOT_STATED in e or DISAGREE in e for e in said_no):
                    formal += 1  # the call was sent back for its units: work goes on, nothing was tried in vain
                else:
                    idle = 0 if any(n.status == "done" for n in ran) else idle + 1
                if idle >= 3:
                    artifact["stopped"] = "three turns in a row gave no result"
                    break
                settled = self._settled(reply, ran, rejected, results, parts)
                if settled:
                    break
            else:
                artifact["stopped"] = f"the limit of {limit} turns was reached"  # the additional turn gave no finish
        except asyncio.CancelledError:
            artifact["stopped"] = artifact["stopped"] or "the time of the run was used up"
            raise
        finally:
            if asked.get("answer"):
                state.bag[one_pass.TEXT] = asked["answer"][-1]  # the last one: a corrected finish may leave it as it was
            if best is not None and not (finish or {}).get("results"):
                finish, disputed, artifact["second_run"], artifact["doubts"] = best
            done = self._done(nodes, results)
            if simulation:
                sources = {str(r.get("from")) for r in (finish or {}).get("results") or [] if isinstance(r, dict)}
                artifact["halved"] = halved_quantities(query, self._used([n for n in nodes if n.id in sources], nodes))
                artifact["as_given"] = self._value_as_given(query, finish, nodes, results, as_given) if artifact["halved"] else {}
                behind = self._used([n for n in nodes if n.id in sources], nodes)
                artifact["lengths"] = [] if artifact["halved"] else [
                    {"the_question_says": words, "in_the_calculation": f"{length:g} m"} for words, length, _other in lengths_as_worded(query, behind)]
                artifact["replaced"] = self._drop_replaced(state, query, nodes, sources) if artifact["lengths"] else []
                artifact["equations"] = self._equations(nodes, sources, artifact["replaced"])
            recovered = link_recoveries(nodes, state.tool_results)
            plan["nodes"] = [n.to_artifact() for n in nodes][:50]
            plan["status"] = "ok"
            if recovered:
                plan["recovered"] = recovered
            if nodes:
                state.artifacts["agent_plan"] = plan
                state.bag["agent_plan_results"] = {n.id: n.result_key for n in nodes if n.result_key}
            artifact["flags"] = list(dict.fromkeys([*disputed, *(f for data in self._behind(finish, done) for f in flags(data))]))
            artifact["answered"] = settled or self._answered(finish, done, simulation)
            artifact["open_parts"] = open_parts(query, finish) if artifact["answered"] and not settled else []
            artifact["refused"] = [f"{n.tool}: {str(n.error)[:300]}" for n in nodes if n.status != "done" and n.error][-4:]
            state.artifacts[PHASE_KEY] = artifact
            if simulation and not artifact["answered"] and session_available():
                state.bag["left_to_python"] = "a Python session works on the value that the engineering loop did not compute"
            # A question with a material looked up and every calculation refused is not worked out: the tool plan is next.
            nothing_computed = not simulation and not artifact["answered"] and not (finish or {}).get("not_done") and all(
                tool in LOOKUP_TOOLS for tool, _data in done.values())
            if done and not nothing_computed:  # here, so that a stop at the time limit does not lose what was confirmed
                self._hand_over(state, finish, artifact)
        if not done or nothing_computed:
            said = "No calculation succeeded" if done else "No step gave a result"
            state.mark_phase(self.key, "error", artifact["stopped"] or said.lower())
            await state.step("agent_engineering", said, artifact["stopped"], status="error", agent="Engineer")
            return None
        if not artifact["answered"] and simulation:
            state.mark_phase(self.key, "error", artifact["stopped"] or "no step computed the value asked for")
            await state.step("agent_engineering", "The value asked for was not computed yet", artifact["stopped"],
                             status="error", agent="Engineer")
            return None
        state.bag["engineering_loop_done"] = True
        state.bag.setdefault("not_needed_phases", {})["plan_execute"] = "the engineering loop ran the tools step by step"
        summary = f"{len(done)} step(s) done in {artifact['turns']} turn(s)"
        if len(nodes) > len(done):
            summary += f" · {len(nodes) - len(done)} did not succeed"
        await state.step("agent_engineering", "Worked the problem step by step",
                         summary + (f" · stopped: {artifact['stopped']}" if artifact["stopped"] else ""), agent="Engineer")
        return None

    def _question(self, state: Any, tools: list[Any]) -> str:
        query = state.clean_query or state.query
        constraints = [c for c in constraint_lines(state.ctx, CALLS_PER_TURN) if not c.startswith("plan at most")]
        parts = [f"<question>{query}</question>"]
        if constraints:
            parts.append("<constraints>\n" + "\n".join(f"- {c}" for c in constraints) + "\n</constraints>")
        found = pipeline_summary(state.tool_results)
        if found and not is_closed_computation(state.ctx):
            parts.append("<already_searched>\n" + spotlight(json.dumps(found, ensure_ascii=False, default=str),
                                                             "pipeline_results", 2000) + "\n</already_searched>")
        parts.append("<tools>\n" + json.dumps([tool_card(e) for e in tools], ensure_ascii=False, default=str) + "\n</tools>")
        if any(e.name == CALCULATOR for e in tools):
            parts.append(f'<calculators note="the inputs of {CALCULATOR}; ? marks an optional one, [..] its unit or its '
                         f'choices; a value may carry another unit as text, such as &quot;5 kN&quot;">\n{calculator_guide()}\n</calculators>')
        return "\n\n".join(parts)

    async def _run_calls(self, state: Any, calls: Any, turn: int, nodes: list[PlanNode], results: dict[str, Any],
                         failed: set[str], tools: list[Any]) -> tuple[list[PlanNode], list[dict[str, Any]]]:
        if not isinstance(calls, list) or not calls:
            return [], [{"node": "-", "reason": "the reply had neither calls nor a finish"}]
        graph = parse_plan({"nodes": [_lifted(c) for c in calls[:CALLS_PER_TURN]]}, round_no=turn, taken_ids={n.id for n in nodes})
        offered = {e.name for e in tools}
        validate_plan(graph, state.registry, state.ctx, max_nodes=CALLS_PER_TURN, prior_calls=prior_calls(state, nodes),
                      external_ids=set(results))
        for node in [n for n in graph.nodes if n.tool not in offered]:
            graph.reject(node, f"'{node.tool}' is not one of the tools listed in <tools>")
        # Said to the model, or a part of the question would be missing without a word.
        rejected = list(graph.rejected) + [
            {"node": str(c.get("id") or "-") if isinstance(c, dict) else "-",
             "reason": f"only {CALLS_PER_TURN} calls run in one turn; send this one again in the next"} for c in calls[CALLS_PER_TURN:]]
        graph.rejected = []
        if graph.nodes:
            await request_dag_approval(state, graph, turn)
            rejected.extend(graph.rejected)
        if not graph.nodes:
            return [], rejected
        ran = list(graph.nodes)
        nodes.extend(ran)
        executor = PlanExecutor(state, phase=PHASE_KEY, results=results, failed=failed,
                                prior_calls=prior_calls(state, [n for n in nodes if n not in ran]))
        await executor.run(graph)
        return ran, rejected

    @staticmethod
    def _done(nodes: list[PlanNode], results: dict[str, Any]) -> dict[str, tuple[str, Any]]:
        return {n.id: (n.tool, getattr(results[n.id], "data", None)) for n in nodes if n.status == "done" and n.id in results}

    @staticmethod
    def _behind(finish: dict[str, Any] | None, done: dict[str, tuple[str, Any]]) -> list[Any]:
        """The outputs whose warnings concern the answer: all of them, but without a simulation that the finish names
        nowhere, such as a first try that a better one replaced."""
        named = {str(r.get("from")) for r in (finish or {}).get("results") or [] if isinstance(r, dict)}
        named |= set(re.findall(r"\w+", str((finish or {}).get("check") or "")))
        return [data for step, (tool, data) in done.items()
                if step in named or not named & set(done) or not tool.startswith("dynamis_")]

    @staticmethod
    async def _second_runs(state: Any, rows: list[dict[str, Any]], nodes: list[PlanNode], results: dict[str, Any],
                           repeated: dict[str, Any]) -> list[dict[str, Any]]:
        """Each result with the value that a second run of its step gave; "agrees" is None when there was none."""
        by_id, out = {n.id: n for n in nodes}, []
        for row in rows:
            step = str(row.get("from") or "")
            node, data = by_id.get(step), getattr(results.get(step), "data", None)
            if node is None or not isinstance(data, dict) or isinstance(row.get("value"), str):
                continue
            entry: dict[str, Any] = {"step": step, "quantity": str(row.get("quantity") or "result")[:120], "value": row.get("value"),
                                     "unit": str(row.get("unit") or ""), "again": None, "agrees": None, "method": ""}
            if node.tool in OWN_CODE_TOOLS and "sage" not in node.tool:
                args = node.resolved_args or node.args
                if step not in repeated:
                    await state.step(f"agent_second_run_{step}", "Running the script a second time", "another method, tighter settings",
                                     status="running", agent="Engineer")
                    try:
                        repeated[step] = await asyncio.to_thread(run_again, str(args.get("code") or ""), args.get("inputs"))
                    except Exception as exc:  # noqa: BLE001 - without a second run the result stands unchecked
                        logger.info("Second run of %s failed: %s", step, exc)
                        repeated[step] = None
                again = repeated[step]
                found = compare(float(row["value"]), entry["unit"], data, again) if again else None
                if found is not None:
                    entry.update(again=found["again"], agrees=found["agrees"], method=again["method"])
                await state.step(f"agent_second_run_{step}", "Ran the script a second time" if again else "The script has no second run",
                                 f"{entry['quantity']}: {entry['value']:.6g}, then {entry['again']:.6g}" if found is not None
                                 else "no setting to tighten, or nothing to compare", agent="Engineer")
            elif isinstance(data.get("cross_check"), dict):
                check = data["cross_check"]  # its differences are among the flags of this step
                entry.update(method=str(check.get("method") or ""), agrees=True if check.get("agrees") else None)
            out.append(entry)
        return out

    @staticmethod
    def _difference(row: dict[str, Any]) -> str:
        return (f"{row['quantity']}: {row['step']} gave {row['value']:.6g}, and the same script run a second time ({row['method']}) "
                f"gives {row['again']:.6g} {row['unit']}").strip()

    @classmethod
    def _others(cls, query: str, rows: list[dict[str, Any]], nodes: list[PlanNode], results: dict[str, Any],
                as_given: dict[str, str]) -> list[str]:
        """The steps that used every number of the question as it is given and give another value than the first result."""
        try:
            value, unit = float(rows[0]["value"]), str(rows[0].get("unit") or "")
        except (IndexError, KeyError, TypeError, ValueError):
            return []
        used_all = [n for n in nodes if n.status == "done" and n.tool not in LOOKUP_TOOLS and n.tool != CALCULATOR
                    and (n.id in as_given.values() or uses_all_quantities(query, [n.resolved_args or n.args]))]
        return [n.id for n in used_all if trace(value, unit, getattr(results.get(n.id), "data", None)) is not None]

    @staticmethod
    def _hold_back(query: str, calls: Any, as_given: dict[str, str]) -> tuple[Any, list[dict[str, Any]]]:
        """(the calls to run, the ones held back): once a misread length was computed again as the question gives it, no further
        calculation is run with the misread one. In the live run of 2026-12-26 five of them followed, and the last gave the
        answer."""
        if not as_given or not isinstance(calls, list):
            return calls, []
        (wrong, right), run, held = next(iter(as_given.items())), [], []
        for call in calls:
            inputs = {k: v for k, v in call.items() if k not in ("id", "tool", "purpose", "depends_on")} if isinstance(call, dict) else {}
            misread = misread_lengths(query, [inputs]) if inputs and call.get("tool") not in LOOKUP_TOOLS else []
            if not misread:
                run.append(call)
                continue
            words, length, other = misread[0]
            held.append({"node": str(call.get("id") or "-"), "reason": (
                f'it uses {other:g} m again where the question says "{words}". {right} is the calculation with {length:g} m: finish with its '
                f"result, or use {length:g} m in this call. If other words of the question rule that out, finish with {wrong} and quote them.")})
        return run, held

    async def _run_as_given(self, state: Any, query: str, node: PlanNode, turn: int, nodes: list[PlanNode], results: dict[str, Any],
                            failed: set[str], tools: list[Any], as_given: dict[str, str]) -> list[str]:
        """The same calculation once more with the length as the question gives it, when the question's own words rule out
        the half or the double that this step uses. No model call; what the model is told about it, or nothing."""
        args = node.resolved_args or node.args
        misread = misread_lengths(query, [args])
        if not misread or node.id in as_given or len(as_given) >= 2:
            return []
        for _words, length, other in misread:
            args = with_number(args, other, length)
        call = {"id": f"n{len(nodes) + 1}", "tool": node.tool, "args": args, "purpose": "the same calculation with the length as given"}
        ran, _rejected = await self._run_calls(state, [call], turn, nodes, results, failed, tools)
        if not ran or ran[0].status != "done":
            return []
        as_given[node.id] = ran[0].id
        res = results.get(ran[0].id) or state.tool_results.get(ran[0].result_key or "")
        words = " and ".join(f'"{w}"' for w, _length, _other in misread)
        numbers = " and ".join(f"{length:g} m" for _words, length, _other in misread)
        return [observe(ran[0], res),
                f"The question says {words}, so {node.id} misread it. {ran[0].id} is the same calculation, run for you with {numbers}. "
                f"Take the result from {ran[0].id}, unless other words of the question rule that out."]

    @staticmethod
    def _drop_replaced(state: Any, query: str, nodes: list[PlanNode], sources: set[str]) -> list[str]:
        """Keep a calculation that misread a length out of the writer's evidence once another one gave the result. In both live
        runs of 2026-12-26 the writer described the replaced 20 mm calculation next to the value for 40 mm. The step stays in
        the record of the run."""
        dropped = []
        for node in nodes:
            label = state.evidence_labels.get(node.result_key or "")
            if node.id not in sources and label is not None and misread_lengths(query, [node.resolved_args or node.args]):
                label["render"] = ""
                dropped.append(node.id)
        return dropped

    @staticmethod
    def _equations(nodes: list[PlanNode], sources: set[str], replaced: list[str]) -> list[dict[str, Any]]:
        """The systems of equations that this run solved, the one behind the result first. The writer is given them, and the
        answer check compares the equations of the answer with them."""
        from ..verify.run_equations import system_of_call

        ran = [n for n in nodes if n.status == "done" and n.id not in replaced]
        systems = [system_of_call(n.tool, n.resolved_args or n.args, n.id) for n in sorted(ran, key=lambda n: n.id not in sources)]
        return [s.to_dict() for s in systems if s is not None][:6]

    @staticmethod
    def _value_as_given(query: str, finish: dict[str, Any] | None, nodes: list[PlanNode], results: dict[str, Any],
                        as_given: dict[str, str]) -> dict[str, Any]:
        """What the first result becomes with the length as the question gives it: {value, unit, step, words}, or {}. A step
        that was not computed again itself may state the value of one that was: a script that repeats a simulation."""
        row = next((r for r in (finish or {}).get("results") or [] if isinstance(r, dict)), {})
        source, by_id = str(row.get("from") or ""), {n.id: n for n in nodes}
        for step in sorted(as_given, key=lambda s: s != source):
            node = by_id.get(step)
            first, second = (getattr(results.get(s), "data", None) for s in (step, as_given[step]))
            if node is None or not isinstance(first, dict) or not isinstance(second, dict):
                continue
            if node.tool not in OWN_CODE_TOOLS:
                first, second = {"result": first}, {"result": second}
            try:
                found = compare(float(row["value"]), str(row.get("unit") or ""), first, second)
            except (KeyError, TypeError, ValueError):
                return {}
            if found is not None and not found["agrees"]:
                return {"value": found["again"], "unit": str(row.get("unit") or ""), "step": as_given[step],
                        "words": [w for w, _length, _other in misread_lengths(query, [node.resolved_args or node.args])]}
        return {}

    @staticmethod
    def _used(steps: list[PlanNode], nodes: list[PlanNode]) -> list[Any]:
        """The arguments of these steps and of the steps they take values from."""
        by_id = {n.id: n for n in nodes}
        return [n.resolved_args or n.args for n in steps + [by_id[d] for n in steps for d in n.depends_on if d in by_id]]

    @classmethod
    def _inputs(cls, query: str, steps: list[PlanNode], nodes: list[PlanNode]) -> tuple[str, str]:
        """What is odd about the numbers these steps use: (half or twice of a given one, a given one that is missing); "" each
        when nothing is. The second is a question to the model only: a number may be left out for a reason."""
        used, names = cls._used(steps, nodes), ", ".join(n.id for n in steps)
        halved, missing = halved_quantities(query, used), unused_quantities(query, used)
        return (f"{names} uses {' and '.join(halved)} that the question gives." if halved else "",
                f"The question gives {missing[0]}, and {names} does not use it." if missing and not halved else "")

    @staticmethod
    def _answered(finish: dict[str, Any] | None, done: dict[str, tuple[str, Any]], simulation: bool) -> bool:
        """The value asked for was computed: a result that code confirms. For a design question the calculators' own
        outputs do too; a simulation needs the number itself, not a side calculation."""
        rows = [r for r in (finish or {}).get("results") or [] if isinstance(r, dict)]
        if not simulation:
            return bool(rows) or any(tool == CALCULATOR for tool, _ in done.values())
        for r in rows:
            try:
                float(r["value"])
                return True
            except (KeyError, TypeError, ValueError):
                continue
        return False

    @staticmethod
    def _settled(reply: dict[str, Any], ran: list[PlanNode], rejected: list[dict[str, Any]], results: dict[str, Any],
                 parts: list[str]) -> bool:
        """The model called these its last calls, and nothing is left to check: only built-in calculators ran, all of
        them succeeded, and none of them objects to its own result."""
        return (reply.get("last") is True and bool(ran) and not rejected and len(parts) <= 1
                and all(n.tool == CALCULATOR and n.status == "done" for n in ran)
                and not any(flags(getattr(results[n.id], "data", None)) for n in ran))

    def _hand_over(self, state: Any, finish: dict[str, Any] | None, artifact: dict[str, Any]) -> None:
        """The confirmed results and what the answer has to say about them, next to the steps' own outputs."""
        finish = finish or {}
        texts = lambda v: [str(x)[:300] for x in v[:12]] if isinstance(v, list) else []  # noqa: E731
        artifact["results"] = finish.get("results") or []
        artifact["assumptions"] = texts(finish.get("assumptions"))
        artifact["not_done"] = finish.get("not_done") or []
        data: dict[str, Any] = {
            "confirmed_results": artifact["results"], "assumptions_to_state": artifact["assumptions"],
            "check": str(finish.get("check") or "")[:400], "not_done": artifact["not_done"],
            "not_confirmed_by_any_step": finish.get("unconfirmed") or [], "warnings_to_state": artifact["flags"],
            "stopped_early": artifact["stopped"], "doubts": artifact.get("doubts") or [],
            "with_the_length_as_given": artifact.get("as_given") or {}, "lengths": artifact.get("lengths") or [],
            "equations": artifact.get("equations") or [],
            "run_twice_with_the_same_result": [f"{r['quantity']} ({r['step']}, second run: {r['method']})" for r in artifact["second_run"]
                                               if r["agrees"]],
        }
        data = {k: v for k, v in data.items() if v}
        if data:
            state.add_result(state.next_key(PHASE_KEY, "summary"),
                             ToolResult(success=True, tool_name=SUMMARY_TOOL, data=data),
                             phase=PHASE_KEY, purpose="the results the engineering steps confirm, and what to state with them")


register_phase(EngineeringLoopPhase())

__all__ = ["EngineeringLoopPhase", "calculator_guide", "count_quantities", "literature_is_one_part", "is_control_question", "is_engineering_question", "is_proof_question", "is_simulation_question", "is_statistics_question", "loop_tools", "observe", "open_parts"]
