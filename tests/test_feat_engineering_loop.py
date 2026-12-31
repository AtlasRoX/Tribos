"""The engineering tool loop: the model calls a tool, reads the computed values, corrects itself and decides the next
step; code confirms its results before the writer gets them."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.agentic_fakes import ScriptedLLM, collect_events, make_agentic_orchestrator
from tests.fakes import build_recording_registry
from tests.test_agentic_planning import _ctx, make_state
from tribos.agentic.engineering_loop import (
    EngineeringLoopPhase,
    calculator_guide,
    is_control_question,
    is_statistics_question,
    is_engineering_question,
    observe,
)
from tribos.agentic.math_agent import MathAgentPhase
from tribos.agentic.plan_execute import PlanExecutePhase
from tribos.agentic.plan_graph import PlanNode
from tribos.agents.evidence_need import assess_evidence_need
from tribos.extensions.engcalc import register_tools
from tribos.harness.engineering_gates import flags, review_finish, trace
from tribos.tools.registry import ToolResult

QUESTION = "How far does a 3 m steel cantilever deflect under 5 kN at its tip, with I = 8e-6 m^4?"
BEAM = {"support": "cantilever", "load": "point", "length": "3 m", "point_load": "5 kN", "second_moment_of_area": "8e-6 m^4"}
TOOL = "physis_engineering_calc"


def _call(node="n1", inputs=None, **reply):
    args = {"calculator": "beam", "inputs": inputs or BEAM, "material": "steel"}
    return {"think": "size the beam", "calls": [{"id": node, "tool": TOOL, "args": args, "purpose": "tip deflection"}], **reply}


def _finish(value=28.125, unit="mm", step="n1", **more):
    return {"think": "done", "finish": {"results": [{"quantity": "tip deflection", "value": value, "unit": unit, "from": step}],
                                        "assumptions": ["E = 200 GPa, structural steel"], **more}}


def _run(replies, question=QUESTION, **options):
    """Run the loop on scripted replies: (state, prompts the model saw, steps shown)."""
    registry, _ = build_recording_registry()
    register_tools(registry)
    prompts: list[str] = []

    def model(_system, user):
        prompts.append(user)
        return json.dumps(replies[min(len(prompts), len(replies)) - 1])

    state, steps, _ = make_state(registry, ctx=_ctx(question), llm=ScriptedLLM({"engineering_loop": model}), options=options)
    asyncio.run(EngineeringLoopPhase().run(state))
    return state, prompts, steps


def _summary(state):
    return next((r.data for r in state.tool_results.values() if r.tool_name == "engineering_loop"), None)


# The loop -----------------------------------------------------------------------------------------------------------
def test_one_calculation_that_settles_the_question_takes_one_model_call():
    state, prompts, steps = _run([_call(last=True)])
    assert len(prompts) == 1 and state.bag["engineering_loop_done"]
    assert steps[-1]["status"] == "done" and any(s["id"] == "agent_node_n1" for s in steps)


def test_the_model_reads_the_computed_value_before_it_finishes():
    state, prompts, _ = _run([_call(), _finish()])
    assert len(prompts) == 2 and "28.125" in prompts[1]
    assert _summary(state)["confirmed_results"][0]["value"] == 28.125
    assert _summary(state)["assumptions_to_state"] == ["E = 200 GPa, structural steel"]


def test_a_refused_call_is_corrected_from_its_error():
    bad = {**BEAM, "colour": "red"}
    state, prompts, _ = _run([_call(inputs=bad, last=True), _call("n2", last=True)])
    assert len(prompts) == 2 and "Unknown input(s) ['colour']" in prompts[1] and "second_moment_of_area" in prompts[1]
    failed = next(r for r in state.tool_results.values() if not r.success)
    assert failed.metadata["recovered_by"]


def test_a_value_no_step_gives_is_sent_back():
    state, prompts, _ = _run([_call(), _finish(31.0), _finish()])
    assert "31 mm is not in that step's output" in prompts[2]
    assert _summary(state)["confirmed_results"][0]["value"] == 28.125


def test_a_value_that_stays_unconfirmed_never_reaches_the_writer_as_a_result():
    state, _, _ = _run([_call(), _finish(31.0)])
    data = _summary(state)
    assert "confirmed_results" not in data and data["not_confirmed_by_any_step"] == ["tip deflection"]


def test_the_loop_stops_at_its_limit_and_keeps_what_it_has(monkeypatch):
    monkeypatch.setenv("TRIBOS_ENGINEERING_LOOP_STEPS", "3")
    replies = [_call(f"n{i}", {**BEAM, "length": f"{i + 2} m"}) for i in range(1, 9)]
    state, prompts, _ = _run(replies)
    assert len(prompts) == 3 and "This is your last turn" in prompts[-1]
    assert "limit of 3 turns" in state.artifacts["engineering_loop"]["stopped"] and state.bag["engineering_loop_done"]


def test_a_loop_without_a_result_leaves_the_question_to_the_other_phases():
    state, prompts, steps = _run([{"think": "hm"}])
    assert len(prompts) == 3 and "engineering_loop_done" not in state.bag and _summary(state) is None
    assert steps[-1]["status"] == "error"


def test_a_tool_that_was_not_offered_does_not_run():
    call = {"think": "x", "calls": [{"id": "n1", "tool": "targetgraph_kegg_pathways", "args": {"target_symbol": "BRAF"}}]}
    state, prompts, _ = _run([call, _call("n2", last=True)])
    assert "NOT RUN" in prompts[1] and all(r.tool_name != "targetgraph_kegg_pathways" for r in state.tool_results.values())


def test_a_later_call_can_use_an_earlier_result():
    second = _call("n2", {**BEAM, "length": "$n1.inputs[2].value"}, last=True)
    state, _, _ = _run([_call(), second])
    assert [n["status"] for n in state.artifacts["agent_plan"]["nodes"]] == ["done", "done"]


# When it runs -------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("question", "expected"), [
    (QUESTION, True),
    ("What wall thickness does a pipe of 200 mm diameter need at 40 bar?", True),
    ("Size a heat sink for 15 W at 40 °C ambient.", True),
    ("What current flows through a 220 ohm resistor at 5 V in this circuit?", True),
    ("Solve dy/dx + 2y = exp(-x) with y(0) = 1.", False),
    ("What is the Euler buckling formula?", False),  # nothing to calculate
    ("A two-section RC ladder low-pass has R = 4.7 kohm and C = 10 nF. Find its -3 dB frequency.", True),
    ("An ideal Otto cycle has a compression ratio of 9.5 and starts at 300 K. Find the efficiency.", True),
    ("The reaction A -> B (first order) runs in a stirred tank reactor with 2 mol/L of A for 3 min. Find the outlet.", True),
    ("A point mass on a rod of 1.2 m is released from rest at 120 degrees. Find the period.", True),
    ("What is an adiabatic process?", False),
    ("What is the time constant of an RL circuit with 2 mH and 50 ohm?", True),
    ("What power factor does a 5 kW load drawing 25 A at 230 V have?", True),
    ("How often is a C-section planned when the baby weighs 4 kg?", False),
    ("Factor x^4 - 5x^2 + 4.", False),
    ("Is there a path of length 3 in this graph?", False),
])
def test_engineering_questions_are_recognised(question, expected):
    assert is_engineering_question(question) is expected


@pytest.mark.parametrize(("question", "expected"), [
    ("The plant G(s) = 2/((s + 1)(s + 2)) is controlled by a PI controller C(s) = 4 + 3/s in a unity feedback loop. Find the "
     "largest value of the output for a unit step.", True),
    ("Determine the phase margin of L(s) = 60/(s (s + 2)(s + 10)).", True),
    ("What is a transfer function?", False),  # nothing to calculate
    ("Find the inverse Laplace transform of 1/(s^2 + 4).", False),
    ("Does the drug controller agency approve 3 doses of 5 mg in 2 weeks?", False),  # no value asked for
    ("How many of the 120 patients in the 3 control groups had a response after 4 weeks?", False),
])
def test_control_questions_are_recognised(question, expected):
    assert is_control_question(question) is expected


@pytest.mark.parametrize(("question", "expected"), [
    ("Process 1: 5.1, 4.9, 5.6; process 2: 4.4, 4.8, 4.1. Compare the means with Welch's t-test and find the p-value.", True),
    ("Readings at load 10, 20, 30, 40 are 12.1, 18.0, 25.2, 31.1. Fit a line by least squares and find its slope.", True),
    ("What does a p-value of 0.05 mean?", False),
    ("Prove that the variance of a sum of 2 independent variables is the sum of the variances.", False),
])
def test_statistics_of_data_in_the_question_are_recognised(question, expected):
    assert is_statistics_question(question) is expected


@pytest.mark.parametrize("question, expected", [
    ("A counterflow heat exchanger has U = 280 W/(m²·K) and an area of 25 m². Oil enters at 105 °C with 2.8 kg/s, water "
     "at 12 °C with 1.7 kg/s. At what temperature does the oil leave?", True),
    ("Design a steel shaft to carry 200 N·m at 1500 rpm with a safety factor of 2.", True),
    ("What pump power do I need to lift 20 l/s of water by 15 m?", True),
    ("A rocket engine lifts a payload of 5.2 t with 210 t of propellant. What speed does it reach?", True),
    ("Why do turbine blades fail at 1000 °C?", False),
    ("Review recent papers on fatigue of welded steel joints at 10 Hz and 200 MPa.", False),
    # One part of three wants a proof: the other two are still calculated.
    ("A steel beam of 2 m carries 5 kN at its middle.\n(a) Find the largest bending moment in kN m.\n"
     "(b) Prove that the deflection is largest at the middle.\n(c) Find the largest deflection in mm for I = 8.0e-6 m^4.", True),
    ("Prove that a steel beam of 2 m that carries 5 kN at its middle bends most there.", False),
    # Papers in one part of three: the same. Papers in most parts: a literature question.
    ("A steel beam of 2 m carries 5 kN at its middle.\n(a) Find the largest bending moment in kN m.\n"
     "(b) Find the largest deflection in mm for I = 8.0e-6 m^4.\n(c) Search the literature for two papers on beam vibration.", True),
    ("A steel beam of 2 m carries 5 kN at its middle.\n(a) Find papers on beam vibration.\n(b) Give the DOI of each.\n"
     "(c) Find the largest bending moment in kN m.", False),
])
def test_a_sizing_question_gets_the_loop_and_a_literature_question_does_not(question, expected):
    registry, _ = build_recording_registry()
    register_tools(registry)
    ctx = _ctx(question)
    ctx.evidence_need = assess_evidence_need(question)
    state, _, _ = make_state(registry, ctx=ctx, llm=ScriptedLLM({}))
    assert EngineeringLoopPhase().applies(state) is expected


def test_the_phases_it_replaces_stand_down():
    registry, _ = build_recording_registry()
    register_tools(registry)
    state, _, _ = make_state(registry, ctx=_ctx(QUESTION), llm=ScriptedLLM({}))
    assert EngineeringLoopPhase().applies(state) and PlanExecutePhase().applies(state)
    state.bag["engineering_loop_done"] = True
    assert not PlanExecutePhase().applies(state) and not MathAgentPhase().applies(state)


def test_it_can_be_switched_off(monkeypatch):
    registry, _ = build_recording_registry()
    state, _, _ = make_state(registry, ctx=_ctx(QUESTION), llm=ScriptedLLM({}))
    monkeypatch.setenv("TRIBOS_ENGINEERING_LOOP", "off")
    assert not EngineeringLoopPhase().applies(state)


def test_the_model_is_shown_every_calculator_input():
    guide = calculator_guide()
    assert "support [simply_supported|cantilever]?" in guide and "second_moment_of_area [m^4]?" in guide
    assert "length [m]," in guide and "heat_exchanger:" in guide


# The checks ---------------------------------------------------------------------------------------------------------
DATA = {"inputs": [{"name": "length", "value": 3.0, "unit": "m"}],
        "results": [{"name": "max_deflection", "value": 0.028125, "unit": "m", "display_value": 28.125, "display_unit": "mm"}]}


@pytest.mark.parametrize(("value", "unit", "problem"), [
    (28.125, "mm", None),
    (28.1, "mm", None),
    (0.0281, "m", None),
    (2.8125, "cm", None),
    (28.1, "m", "gives 28.1 mm, not 28.1 m"),
    (26.8, "mm", "not in that step's output"),
    (3.0, "m", "not in that step's output"),  # an input, not a result
])
def test_a_value_is_traced_to_its_step(value, unit, problem):
    found = trace(value, unit, DATA)
    assert (found is None) if problem is None else problem in found


def test_a_script_needs_an_independent_check():
    steps = {"n1": ("calcula_run_python", {"result": {"power": 1250.0}}), "n2": (TOOL, {"results": []})}
    finish = {"results": [{"quantity": "power", "value": 1250, "unit": "W", "from": "n1"}]}
    assert any("own script" in p for p in review_finish(finish, steps).problems)
    assert not review_finish({**finish, "check": "n2 gives the same by an energy balance"}, steps).problems


def test_every_numbered_part_is_answered_or_explained():
    steps = {"n1": (TOOL, DATA)}
    row = {"quantity": "deflection", "value": 28.1, "unit": "mm", "from": "n1", "part": "1"}
    assert "Part(s) 2" in review_finish({"results": [row]}, steps, ["1", "2"]).problems[0]
    explained = {"results": [row], "not_done": [{"part": "2", "reason": "the depth of the section is not given"}]}
    assert not review_finish(explained, steps, ["1", "2"]).problems


def test_a_failed_check_is_passed_on_and_keeps_the_loop_open():
    data = {"checks": [{"name": "yield", "ok": False, "detail": "utilisation 1.4"}], "validity": [{"name": "thin wall", "ok": True}]}
    assert flags(data) == ["Check not met: yield: utilisation 1.4"]
    node = PlanNode(id="n1", tool=TOOL, status="done")
    settled = EngineeringLoopPhase._settled
    assert settled({"last": True}, [node], [], {"n1": SimpleNamespace(data=DATA)}, [])
    assert not settled({"last": True}, [node], [], {"n1": SimpleNamespace(data=data)}, [])
    assert not settled({"last": True}, [node], [], {"n1": SimpleNamespace(data=DATA)}, ["1", "2"])


def test_long_lists_are_shortened_and_values_kept():
    node = PlanNode(id="n1", tool="dynamis_simulate_ode", status="done", purpose="time course")
    text = observe(node, ToolResult(success=True, tool_name="x", data={"t": list(range(100)), "peak": 1.23456}))
    assert "92 more" in text and "1.23456" in text and len(text) < 300


# End to end ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("framework", ["auto", "agentic-plan-execute"])
def test_a_simple_question_takes_two_model_calls(monkeypatch, tmp_path, framework):
    answer = "The tip deflects about 28 mm, taking E = 200 GPa for structural steel."
    orch, _, llm = make_agentic_orchestrator(
        monkeypatch, tmp_path, responses={"engineering_loop": json.dumps(_call(last=True))}, default_synthesis=answer)
    register_tools(orch.registry)
    res, _ = asyncio.run(collect_events(orch, query=QUESTION, thread_id="loop", framework=framework))
    assert llm.phases() == ["engineering_loop", "synthesis"]
    assert 'display="28.125 mm"' in llm.prompts("synthesis")[0]
    assert res.response == answer and res.task_status["task_status"] == "completed"
    # The stated value is checked against the calculation, and no document score is shown for it.
    assert res.verification_report["coverage"]["passed"] == 1 and res.task_status["grounding_status"] == "supported"
    confidence = res.execution_artifacts["claim_confidence"]
    assert confidence["answer_confidence"] is None and confidence["label"] == "1 stated value equals the calculated result"
    assert "equals the computed value 28.125 mm" in confidence["basis"][0]


def test_a_wrong_value_is_not_reported_as_checked(monkeypatch, tmp_path):
    orch, _, _ = make_agentic_orchestrator(
        monkeypatch, tmp_path, responses={"engineering_loop": json.dumps(_call(last=True))},
        default_synthesis="The tip deflects about 31 mm, taking E = 200 GPa for structural steel.")
    register_tools(orch.registry)
    res, _ = asyncio.run(collect_events(orch, query=QUESTION, thread_id="loop", framework="auto"))
    assert res.task_status["grounding_status"] != "supported"
    assert res.execution_artifacts["claim_confidence"]["method"] != "calculation_match"
