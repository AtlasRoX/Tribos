"""Solving and writing in one step: the last step of the engineering loop writes the answer, and the separate writing call
is left out. Anything in doubt goes to the usual writer."""

from __future__ import annotations

import asyncio
import json

import pytest

from tests.agentic_fakes import ScriptedLLM, collect_events, make_agentic_orchestrator
from tests.fakes import build_recording_registry
from tests.test_agentic_planning import _ctx, make_state
from tribos.agentic import one_pass
from tribos.agentic.engineering_loop import SYSTEM, EngineeringLoopPhase, _lifted
from tribos.agentic.llm import cut_answer
from tribos.agents.evidence_need import assess_evidence_need
from tribos.extensions.engcalc import register_tools

QUESTION = ("A 3 m steel cantilever with E = 200 GPa and I = 8e-6 m^4 carries 5 kN at its tip. Find the deflection of the "
            "tip in mm.")
BEAM = {"support": "cantilever", "load": "point", "length": "3 m", "point_load": "5 kN", "second_moment_of_area": "8e-6 m^4",
        "youngs_modulus": "200 GPa"}
WRITTEN = r"""The tip deflects by 28.1 mm.

For a cantilever with a load at its end,

$$\delta = \frac{F L^3}{3 E I} = \frac{5000 \times 3^3}{3 \times 200\times10^{9} \times 8\times10^{-6}} = 0.0281\ \text{m} = 28.1\ \text{mm}.$$

This is about 1/107 of the length, which is more than a floor beam is usually allowed."""


def _call(node="n1", inputs=None, **reply):
    args = {"calculator": "beam", "inputs": inputs or BEAM}
    return json.dumps({"think": "size the beam", "calls": [
        {"id": node, "tool": "physis_engineering_calc", "args": args, "purpose": "tip deflection"}], **reply})


def _finish(answer=WRITTEN, value=28.125, unit="mm", step="n1", **more):
    finish = {"results": [{"quantity": "tip deflection", "value": value, "unit": unit, "from": step}], **more}
    return json.dumps({"think": "done", "finish": finish}) + (f"\n<answer>\n{answer}\n</answer>" if answer is not None else "")


def _ask(monkeypatch, tmp_path, replies, question=QUESTION, *, model="test-model", setting="auto", env=None, revised=None, **kwargs):
    """One whole run on scripted turns of the loop: (result, events, the phases of the model calls in order)."""
    monkeypatch.setenv("TRIBOS_ONE_PASS", setting)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    turns: list[int] = []

    def loop(_system, _user):
        turns.append(1)
        return replies[min(len(turns), len(replies)) - 1]

    orch, _, llm = make_agentic_orchestrator(monkeypatch, tmp_path, {"engineering_loop": loop, **({"correction": revised} if revised else {})},
                                             default_synthesis="The usual writer says that the tip deflects by 28.1 mm.")
    register_tools(orch.registry)
    result, events = asyncio.run(collect_events(orch, query=question, thread_id="one-pass", model_name=model,
                                                framework="agentic-plan-execute", enable_web_search=False, **kwargs))
    return result, events, llm


def _record(result):
    return result.execution_artifacts["engineering_loop"].get("one_pass")


def _shown(events):
    text = ""
    for e in events:
        text = "" if e["type"] == "content_reset" else text + e.get("delta", "") if e["type"] == "content_delta" else text
    return text


# The saved call -------------------------------------------------------------------------------------------------------
def test_the_loops_answer_saves_the_writing_call(monkeypatch, tmp_path):
    before, _, old = _ask(monkeypatch, tmp_path / "a", [_call(), _finish()], setting="off")
    after, events, new = _ask(monkeypatch, tmp_path / "b", [_call(), _finish()])
    assert old.phases() == ["engineering_loop", "engineering_loop", "synthesis"] and _record(before) == {"used": False, "why": "switched off"}
    assert new.phases() == ["engineering_loop", "engineering_loop"] and _record(after) == {"used": True, "why": ""}
    assert "28.1" in after.response and "usual writer" not in after.response
    # The page got the text, and the answer went through the same checks.
    assert _shown(events).strip() == after.response.strip()
    assert after.verification_report["passed"] and after.verification_report["claims"]
    assert not before.verification_report["defects"]


def test_calculate_starts_no_second_solution_when_the_answer_stands(monkeypatch, tmp_path):
    """The word used to start a Python session of the model after the loop had computed and confirmed every value."""
    question = QUESTION.replace("Find the", "Calculate the")
    result, _, llm = _ask(monkeypatch, tmp_path / "a", [_call(), _finish()], question)
    assert llm.phases() == ["engineering_loop", "engineering_loop"] and "28.1" in result.response
    _, _, doubted = _ask(monkeypatch, tmp_path / "b", [_call(), _finish(None)], question)
    assert len(doubted.phases()) > 3  # with a doubt the session runs as before


def test_a_switched_off_setting_leaves_the_loop_as_it_was(monkeypatch, tmp_path):
    _, _, llm = _ask(monkeypatch, tmp_path, [_call(), _finish()], setting="off")
    system = llm.calls[0][1]
    assert "Another writer turns your confirmed results into the answer." in system and "<answer>" not in system


def test_a_false_statement_in_the_loops_answer_is_still_corrected(monkeypatch, tmp_path):
    wrong = WRITTEN + "\n\nThe largest moment is $M = 5 \\times 3 = 18\\ \\text{kN·m}$."
    result, _, llm = _ask(monkeypatch, tmp_path, [_call(), _finish(wrong)], revised=wrong.replace("18", "15"))
    assert _record(result)["used"] and llm.phases()[-1] == "correction"  # as after the usual writer
    assert "= 15" in result.response and "18" not in result.response


# Every way back to the usual writer ------------------------------------------------------------------------------------
@pytest.mark.parametrize(("replies", "why"), [
    ([_call(), _finish(None)], "no complete answer"),
    ([_call(), _finish().replace("</answer>", "")], "no complete answer"),  # cut off by the output limit
    ([_call(), _finish("28.1 mm.")], "not usable"),
    ([_call(), _finish(WRITTEN.replace("28.1", "26.4").replace("0.0281", "0.0264"))], "does not give tip deflection"),
    ([_call(), _finish(WRITTEN + " Step n1 gave this.")], "names a step"),
    ([_call(), _finish(WRITTEN + " It was found with physis_engineering_calc.")], "names a step"),
    ([_call(), _finish(assumptions=["the density of steel is 7850 kg/m^3"])], "an assumption is not stated"),
    ([_call(inputs={**BEAM, "colour": "red"}), _call("n2"), _finish(step="n2")], "a step failed"),
    ([_call(), _finish(value=31.0), _finish(value=31.0), _finish(value=31.0)], ""),
    ([_call(last=True)], "no complete answer"),
])
def test_a_doubt_goes_to_the_usual_writer(monkeypatch, tmp_path, replies, why):
    result, _, llm = _ask(monkeypatch, tmp_path, replies)
    record = _record(result)
    assert not record["used"] and why in record["why"]
    assert llm.phases()[-1] == "synthesis" and "usual writer" in result.response


def test_an_open_part_goes_to_the_usual_writer(monkeypatch, tmp_path):
    question = QUESTION.replace("Find the deflection of the tip in mm.",
                                "Find (a) the deflection of the tip in mm and (b) the largest bending stress in MPa.")
    finish = json.loads(_finish(None))
    finish["finish"]["results"][0]["part"] = "a"
    finish["finish"]["not_done"] = [{"part": "b", "reason": "no section modulus is given"}]
    result, _, _ = _ask(monkeypatch, tmp_path, [_call(), json.dumps(finish) + f"\n<answer>\n(a) {WRITTEN}\n</answer>"], question)
    assert _record(result) == {"used": False, "why": "a part of the question is open"}


@pytest.mark.parametrize(("changes", "why"), [
    ({"env": {"TRIBOS_SYNTHESIS_MODEL": "a-larger-model"}}, "another model is set for writing"),
    ({"question": QUESTION + " Cite published papers for the formula."}, "the question may need sources"),
    ({"question": QUESTION + " Answer in one line."}, "the question fixes the form of the answer"),
    ({"question": QUESTION + " Also plot the deflection along the beam."}, "the question asks for a plot"),
    ({"agent_options": {"effort_level": "high"}}, "high effort"),
])
def test_some_questions_are_never_answered_in_one_step(monkeypatch, tmp_path, changes, why):
    result, _, llm = _ask(monkeypatch, tmp_path, [_call(), _finish()], **changes)
    loop = [system for phase, system, _user in llm.calls if phase == "engineering_loop"]
    assert all("<answer>" not in system for system in loop)
    if loop:
        assert why in _record(result)["why"]


def test_the_users_own_instructions_go_to_the_usual_writer(monkeypatch, tmp_path):
    judge = one_pass.refused_before

    def in_a_project(run):
        run.project_instructions = "Always use imperial units."
        return judge(run)

    monkeypatch.setattr(one_pass, "refused_before", in_a_project)
    result, _, llm = _ask(monkeypatch, tmp_path, [_call(), _finish()])
    assert "the user's own instructions" in _record(result)["why"] and llm.phases()[-1] == "synthesis"


# Parts ----------------------------------------------------------------------------------------------------------------
def test_an_answer_block_is_cut_out_whole_or_not_at_all():
    assert cut_answer('{"a": 1}\n<answer>\n$\\times$ {x}\n</answer>') == ('{"a": 1}\n', "$\\times$ {x}")
    assert cut_answer('{"a": 1}\n<answer>half') == ('{"a": 1}\n', "")
    assert cut_answer('{"a": 1}') == ('{"a": 1}', "")


@pytest.mark.parametrize(("value", "text", "given"), [
    (28.125, "28.1 mm", True), (28.125, "0.0281 m", True), (28.125, "28 mm", False), (28.125, "28.2 mm", False),
    (0.01436928, "0.01437 mV/N", True), (0.01436928, "$1.437\\times10^{-2}$", True), (0.01436928, "0.014", False),
    (31758.44, "31.76 kvar", True), (31758.44, "31,758 var", True), (3000.0, "3000 rad/s", True), (3000.0, "$3\\times10^3$", True),
    (0.0, "the moment is 0", True), (0.0, "2.5", False), (12.0, "12 V", True),
])
def test_a_value_counts_as_given_when_the_text_rounds_it(value, text, given):
    assert one_pass.states(value, one_pass.numbers_of(text)) is given


def test_a_purpose_inside_the_arguments_does_not_cost_a_turn():
    call = {"id": "n1", "tool": "calcula_run_python", "args": {"code": "result=1", "purpose": "one"}}
    assert _lifted(call) == {"id": "n1", "tool": "calcula_run_python", "args": {"code": "result=1"}, "purpose": "one"}
    assert _lifted({"id": "n1", "args": {"code": "x"}}) == {"id": "n1", "args": {"code": "x"}} and _lifted("x") == "x"
    registry, _ = build_recording_registry()
    register_tools(registry)
    inside = json.loads(_call())
    inside["calls"][0]["args"]["purpose"] = inside["calls"][0].pop("purpose")
    llm = ScriptedLLM({"engineering_loop": json.dumps({**inside, "last": True})})
    state, _, _ = make_state(registry, ctx=_ctx(QUESTION), llm=llm)
    asyncio.run(EngineeringLoopPhase().run(state))
    assert len(llm.calls) == 1 and state.bag["engineering_loop_done"]


def test_a_first_reply_in_prose_is_asked_again():
    registry, _ = build_recording_registry()
    register_tools(registry)
    replies = ["Solving the beam equation.", "Solving the beam equation.", _call(last=True)]
    llm = ScriptedLLM({"engineering_loop": lambda _s, _u: replies.pop(0)})
    state, _, _ = make_state(registry, ctx=_ctx(QUESTION), llm=llm)
    asyncio.run(EngineeringLoopPhase().run(state))
    assert state.bag["engineering_loop_done"] and "held no JSON object" in llm.calls[-1][2]


def test_the_loop_prompt_has_no_open_place():
    assert "@WRITER@" in SYSTEM and "n1" in one_pass.WRITE_THE_ANSWER


# The question carries its data ------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("question", "kind"), [
    ("Find the smallest shaft diameter for a torque of 1400 N m. The yield strength is 350 MPa and the safety factor 2.5.", "self_contained"),
    ("Water (density 998 kg/m^3, viscosity 1.0e-3 Pa s) flows at 2 m/s in a 100 mm pipe. Find the Reynolds number.", "self_contained"),
    ("Air at 300 K is compressed at a pressure ratio of 12 and heated to 1400 K, with k = 1.4. Find the net work.", "self_contained"),
    ("A shaft of S355 steel carries 1400 N m at 20 °C. Find its yield strength and the smallest diameter.", "empirical"),
    ("Oil flows at 2 m/s in a 50 mm pipe. Find the Reynolds number for the viscosity of the oil.", "empirical"),
])
def test_a_property_with_its_value_needs_no_source(question, kind):
    assert assess_evidence_need(question).kind == kind
