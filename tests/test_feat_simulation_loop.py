"""Questions about systems that change in time get the tool loop, and a numerical run nobody made is caught."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from tests.agentic_fakes import ScriptedLLM
from tests.fakes import build_recording_registry
from tests.test_agentic_planning import _ctx, make_state
from tribos.agentic.engineering_loop import EngineeringLoopPhase
from tribos.agents.evidence_need import assess_evidence_need
from tribos.tools.registry import ToolResult, get_tool_registry
from tribos.verify.run_claims import unrun_calculations

DEV = Path("tribos/eval/ablation/tasks/v2/dev.jsonl")


def _applies(question: str) -> bool:
    registry, _ = build_recording_registry()
    ctx = _ctx(question)
    ctx.evidence_need = assess_evidence_need(question)
    state, _, _ = make_state(registry, ctx=ctx, llm=ScriptedLLM({}))
    return EngineeringLoopPhase().applies(state)


@pytest.mark.parametrize("question, expected", [
    ("Integrate x'' - 3.5 (1 - x²) x' + x = 0 from x(0) = 0.9 and x'(0) = 0. What is x(12)?", True),
    ("A pendulum of length 0.7 m is released from rest at 130 degrees. What is its angle at t = 7 s?", True),
    ("Consider the initial value problem y' + y/4 = 3 + 2 cos 2t, y(0) = 0. Determine the first t with y = 12.", True),
    ("If dN/dt = 0.3 N (1 - N/500) and N(0) = 20, how large is N after 10 days?", True),
    ("What is the derivative of f(x) = x^3 at x = 2?", False),
    ("Let h(x) = 1/(sqrt(x) + 1). What is h''(x) when x = 1?", False),
    ("Explain what a differential equation is.", False),
    ("Review papers from 2020 to 2024 on epidemic models with 3 compartments.", False),
    ("What's the capital of Australia, and what's 2 + 2 and 3 + 3?", False),
])
def test_which_questions_are_simulated(question, expected):
    assert _applies(question) is expected


def test_every_practice_simulation_question_gets_the_loop_and_no_literature_or_proof_question_does():
    rows = [json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines()]
    missed = [r["id"] for r in rows if r["bucket"] == "simulation" and not _applies(r["case"]["query"])]
    wrong = [r["id"] for r in rows if r["bucket"] in ("literature_trap", "formal") and _applies(r["case"]["query"])]
    assert missed == [] and wrong == []


def test_the_simulator_gives_the_end_value_and_the_peak():
    run = get_tool_registry().execute
    pendulum = asyncio.run(run("dynamis_simulate_ode", {
        "rhs": {"th": "w", "w": "-(g/L)*sin(th) - c*w*Abs(w)"}, "parameters": {"g": 9.81, "L": 0.7, "c": 0.05},
        "initial_state": {"th": 2.268928028, "w": 0}, "t_span": [0, 7]}))
    assert pendulum.data["summary"]["th"]["final"] == pytest.approx(-0.86834187, rel=1e-4)


# A run that was not made ----------------------------------------------------------------------------------------------

GUESS = "This pendulum has no closed form; integrating it numerically (RK4) from t = 0 to t = 7 s gives\n\n$$\\theta(7) = 0.4$$"


def test_a_result_of_a_run_that_was_not_made_is_caught():
    assert unrun_calculations(GUESS, {}) and "0.4" in unrun_calculations(GUESS, None)[0]
    failed = {"dynamis": ToolResult(success=False, tool_name="dynamis_simulate_ode", error="refused")}
    assert unrun_calculations(GUESS, failed)


@pytest.mark.parametrize("name", ["dynamis_simulate_ode", "calcula_run_python"])
def test_a_run_that_was_made_is_not(name):
    assert unrun_calculations(GUESS, {"n1": ToolResult(success=True, tool_name=name, data={"x": 1})}) == []


@pytest.mark.parametrize("text", [
    "The equation can be integrated numerically with RK4, which gives an error of order h^4.",
    "I did not integrate it numerically, so no value is given for t = 7 s.",
    "Smith et al. solved it numerically, which gives 0.41 [3].",
    "The exact solution gives x(2) = 0.135.",
])
def test_advice_and_sources_are_not_claims_of_a_run(text):
    assert unrun_calculations(text, {}) == []


def test_the_answer_check_reports_it():
    from tribos.verify.verifier import TribosVerifier

    report = TribosVerifier().verify_response("What is the angle at t = 7 s?", GUESS, {})
    assert any("numerical run that was not made" in d.description for d in report.defects)
