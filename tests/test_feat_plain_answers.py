"""A short calculation reads as a reply: the calculator takes the words planners send, a checked answer is not reported
as failed because a tool step was, and the layout of a report is not left in a short answer."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.agentic_fakes import ScriptedLLM
from tests.fakes import build_recording_registry
from tests.test_agentic_planning import _ctx, _phase, make_state
from tests.test_agentic_verification import make_state as make_verified_state
from tribos.agentic.confidence import compute_claim_confidence
from tribos.agentic.plan_execute import _calculator_settled_it
from tribos.agentic.plan_graph import PlanNode
from tribos.agents.authoritative_orchestrator import AuthoritativeOrchestrator
from tribos.agents.prompts import CONCISE_ANSWER_RULE, SYNTHESIS_SYSTEM_PROMPT
from tribos.engcalc import run_calculator
from tribos.engcalc.materials import find_material
from tribos.extensions.engcalc import register_tools
from tribos.tools.registry import ErrorType, ToolResult
from tribos.verify.latex_math import tokenize
from tribos.verify.math_claims import audit_answer
from tribos.writer.lint import clean_presentation

QUESTION = "How far does a 3 m steel cantilever deflect under 5 kN at its tip, with I = 8e-6 m^4?"
CALL = {"length": "3 m", "load": "5 kN", "I": "8e-6 m^4", "type": "cantilever", "load_position": "tip"}


def _value(data, name):
    return next(r["value"] for r in data["results"] if r["name"] == name)


# Calculator inputs --------------------------------------------------------------------------------------------------
def test_the_beam_calculator_takes_the_call_a_planner_sent():
    data = run_calculator("beam", CALL, "steel")
    assert _value(data, "max_deflection") == pytest.approx(5000 * 27 / (3 * 200e9 * 8e-6), rel=1e-6)
    assert data["material"]["id"] == "a36"


def test_a_general_key_can_name_the_load_case():
    data = run_calculator("beam", {"length": 4, "w": 1000, "I": 8e-6, "type": "simply supported, uniform load",
                                   "E": "200 GPa"})
    assert _value(data, "max_deflection") == pytest.approx(5 * 1000 * 4**4 / (384 * 200e9 * 8e-6), rel=1e-6)


@pytest.mark.parametrize("change", [
    {"type": "arch"},  # names no support or load
    {"type": "cantilever", "support": "simply_supported"},  # says two different things
    {"load_position": "quarter point"},  # not the default position
    {"type": "simply supported", "load_position": "tip"},  # a place this beam does not have
])
def test_words_that_do_not_fit_are_still_refused(change):
    with pytest.raises(ValueError):
        run_calculator("beam", {**CALL, **change}, "steel")


def test_plain_steel_is_not_stainless():
    assert find_material("steel")[0] == "a36"
    assert find_material("stainless steel")[0] == "ss304"


# Task status --------------------------------------------------------------------------------------------------------
def _outcome(*, passed=True, evaluated=2, llm_ok=True, kind="closed_computation", claims=()):
    failed = ToolResult(success=False, tool_name="physis_engineering_calc", error="Unknown input(s) ['type']",
                        error_type=ErrorType.VALIDATION_ERROR)
    ctx = SimpleNamespace(evidence_need=SimpleNamespace(kind=kind), has_single_cell_intent=False)
    report = SimpleNamespace(passed=passed, verification_score=1.0 if passed else 0.2, claims=list(claims),
                             coverage={"evaluated": evaluated, "extracted": 3})
    return AuthoritativeOrchestrator._task_outcome(ctx, None, {"physis_engineering_calc": failed}, report, llm_ok)


def test_a_checked_answer_is_not_a_failed_request():
    out = _outcome()
    assert out.task_status == "completed_fallback" and out.request_match
    assert "did not run" in out.reason and out.unresolved_failures  # the failed step is still reported


@pytest.mark.parametrize("case", [
    {"passed": False}, {"evaluated": 0}, {"llm_ok": False}, {"kind": "literature"},
    {"claims": [{"status": "contradicted"}]}, {"claims": [{"status": "unsupported"}]},
])
def test_an_unchecked_or_missing_answer_still_fails(case):
    assert _outcome(**case).task_status == "failed"


# Checker ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("tex", [r"a \\[4pt] b", r"a \\ [-1.5ex] b", r"a \\*[2mm] b", r"a \\* b"])
def test_row_spacing_is_not_read_as_symbols(tex):
    assert [t.value for t in tokenize(tex)] == ["a", "\\\\", "b"]


def test_a_bracket_after_a_line_break_is_kept():
    assert [t.value for t in tokenize(r"a \\ [x + 1]")] == ["a", "\\\\", "[", "x", "+", "1", "]"]


@pytest.mark.parametrize(("last", "status"), [("2.8125", "passed"), ("3.8125", "failed")])
def test_a_spaced_derivation_is_checked(last, status):
    answer = (r"$$\begin{aligned} \delta &= \frac{5.0\times10^{3}\times 27}{3\times 2.0\times10^{11}\times 8.0\times10^{-6}}"
              r" \\[4pt] &= \frac{1.35\times10^{5}}{4.8\times10^{6}} \\[4pt] &= " + last + r"\times10^{-2} \end{aligned}$$")
    assert status in {c.status for c in audit_answer(answer, QUESTION).claims}


# Layout -------------------------------------------------------------------------------------------------------------
BODY = "The tip deflects **0.0281 m (≈ 28 mm)**.\n\n{heading}$$\\delta = \\frac{{PL^3}}{{3EI}}$$"


def test_a_short_answer_loses_the_step_heading_and_the_repeated_box():
    box = "\n\nThus  \n\n\\[\n\\boxed{\\delta = 2.81\\times10^{-2}\\ \\text{m} \\;\\approx\\; 28\\ \\text{mm}}.\n\\]"
    draft = BODY.format(heading="**Derivation**\n\n") + box
    assert clean_presentation(draft, QUESTION) == BODY.format(heading="")


@pytest.mark.parametrize("box", [
    "\n\n$$\\boxed{\\delta = 31\\ \\text{mm}}$$",  # another value
    "\n\n$$\\boxed{x(t) = 28 e^{-t}}$$",  # a formula
    "\n\n$$\\boxed{\\delta = \\frac{PL^3}{3EI}}$$",
])
def test_a_box_that_says_something_new_is_kept(box):
    draft = BODY.format(heading="") + box
    assert clean_presentation(draft, QUESTION) == draft


def test_a_box_or_heading_the_question_asks_for_is_kept():
    draft = BODY.format(heading="**Derivation**\n\n") + "\n\n$$\\boxed{\\delta = 28\\ \\text{mm}}$$"
    assert clean_presentation(draft, "Give the derivation and box the final answer.") == draft


def test_headings_of_a_longer_or_structured_answer_are_kept():
    structured = "It holds.\n\n### Why the flow is turbulent\n\nRe is high.\n\n### Calculation\n\nRe = 5000"
    long = "It holds.\n\n### Derivation\n\n" + "A sentence. " * 200
    assert clean_presentation(structured) == structured
    assert "### Derivation" in clean_presentation(long)


def test_the_writer_is_told_how_a_short_answer_reads():
    assert "no list of the given values" in SYNTHESIS_SYSTEM_PROMPT and "<example" in SYNTHESIS_SYSTEM_PROMPT
    assert "a calculated value also gets the formula" in CONCISE_ANSWER_RULE


# Model calls --------------------------------------------------------------------------------------------------------
def _node(**change):
    return PlanNode(**{"id": "n1", "tool": "physis_engineering_calc", "status": "done", **change})


def test_one_finished_calculation_needs_no_second_look_at_the_plan():
    assert _calculator_settled_it(SimpleNamespace(sub_questions=[]), [_node()], [])


@pytest.mark.parametrize(("nodes", "rejected", "parts"), [
    ([_node(status="error")], [], 0),
    ([_node(tool="archivon_literature_search")], [], 0),
    ([_node(), _node(id="n2")], [], 0),
    ([_node()], [{"reason": "unknown tool"}], 0),
    ([_node()], [], 2),  # the question has another part
])
def test_other_plans_are_still_reviewed(nodes, rejected, parts):
    assert not _calculator_settled_it(SimpleNamespace(sub_questions=[object()] * parts), nodes, rejected)


def test_the_planner_is_called_once_for_a_calculation():
    plan = json.dumps({"rationale": "beam", "nodes": [
        {"id": "n1", "tool": "physis_engineering_calc", "args": {"calculator": "beam", "inputs": CALL, "material": "steel"},
         "purpose": "tip deflection"}]})
    registry, _ = build_recording_registry()
    register_tools(registry)
    llm = ScriptedLLM({"plan_execute": plan, "plan_join": json.dumps({"decision": "finish", "reason": "enough"})})
    state, _, _ = make_state(registry, ctx=_ctx(QUESTION), llm=llm)
    asyncio.run(_phase().run(state))
    assert [n["status"] for n in state.artifacts["agent_plan"]["nodes"]] == ["done"]
    assert llm.phases() == ["plan_execute"]


def test_no_confidence_is_asked_for_claims_without_a_source():
    llm = ScriptedLLM({"confidence": json.dumps({"claims": []})})
    state = make_verified_state({}, llm, draft="The tip deflects 28 mm under the given load at the free end.")
    art = asyncio.run(compute_claim_confidence(state))
    assert art["claims"] and "confidence" not in llm.phases()
