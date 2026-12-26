"""A simulation is run twice, and a result that the second run, the check or the question's own numbers contradict is not passed on."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.agentic_fakes import ScriptedLLM
from tests.fakes import build_recording_registry
from tests.test_agentic_planning import _ctx, make_state
from tribos.agentic import engineering_loop as loop
from tribos.agents.orchestration import codeact_stage as stage
from tribos.agents.stem_evidence import render_codeact, render_dynamis
from tribos.dynamis import cross_check
from tribos.dynamis.engine import dynamis_simulate_ode
from tribos.harness import second_run
from tribos.harness.engineering_gates import (
    flags,
    halved_quantities,
    review_finish,
    unused_quantities,
    uses_all_quantities,
)
from tribos.tools.registry import ToolResult

PENDULUM = ("A pendulum of length 0.7 m is released from rest at 130 degrees from the vertical. It obeys θ'' = -(g/L) sin θ - c θ'|θ'| with "
            "c = 0.05 and g = 9.81 m/s². What is θ in radians at t = 7 s?")
PLATE = ("A large plate 40 mm thick on each side of its mid-plane is at 240 °C throughout. From t = 0 both faces are cooled by a fluid at "
         "35 °C with h = 450 W/(m²·K). The conductivity is 12 W/(m·K) and the thermal diffusivity 3.5×10^-6 m²/s. What is the temperature "
         "in °C at the mid-plane after 5 minutes?")
THROW = ("A sphere with a mass of 1.2 kg and a diameter of 120 mm leaves the ground at 32 m/s and 28 degrees above the horizontal. It feels "
         "gravity (9.81 m/s²) and quadratic air drag with a drag coefficient of 0.35 in air of 1.225 kg/m³. How far away in m does it land?")
# The script of a live run on 2026-12-25, which took half of the 40 mm: its answer was 82 °C instead of 160 °C.
PLATE_SCRIPT = """import mpmath as mp
h = mp.mpf('450')
Lc = mp.mpf('0.020')
k = mp.mpf('12')
alpha = mp.mpf('3.5e-6')
t = mp.mpf('300')
Tinf = mp.mpf('35')
Ti = mp.mpf('240')
"""
LOOSE = """from scipy.integrate import solve_ivp
s = solve_ivp(lambda t, y: [y[1], -y[0]], (0, 10), [1, 0], rtol=1e-3)
print("x(10) =", s.y[0, -1])
result = {"x": float(s.y[0, -1])}"""
TIGHT = LOOSE.replace("rtol=1e-3", "rtol=1e-10, atol=1e-12")


# The simulator -------------------------------------------------------------------------------------------------------
def _pendulum(**kw):
    return dynamis_simulate_ode(rhs={"th": "w", "w": "-(g/L)*sin(th) - c*w*Abs(w)"}, initial_state={"th": 2.268928, "w": 0.0},
                                parameters={"g": 9.81, "L": 0.7, "c": 0.05}, t_span=(0.0, 7.0), **kw)


@pytest.mark.parametrize("method", ["RK45", "DOP853", "LSODA", "Radau"])
def test_a_simulation_that_holds_agrees_with_its_second_run(method):
    run = _pendulum(method=method)
    check = run["cross_check"]
    assert check["agrees"] is True and check["method"] != method and check["largest_relative_difference"] < 1e-3
    assert run["verified"] and flags(run) == []
    assert '<second_run method="' + check["method"] + '" agrees="true">' in "\n".join(render_dynamis(ToolResult(
        success=True, tool_name="dynamis_simulate_ode", data=run)))


def test_a_chaotic_system_has_no_reliable_late_value():
    run = dynamis_simulate_ode(rhs={"x": "10*(y-x)", "y": "x*(28-z)-y", "z": "x*y-8*z/3"}, initial_state={"x": 1.0, "y": 1.0, "z": 1.0},
                               t_span=(0.0, 60.0))
    assert run["cross_check"]["agrees"] is False and run["verified"] is False
    assert "run a second time" in flags(run)[0]


def test_a_coarse_fixed_step_is_reported_with_its_error():
    run = _pendulum(method="RK4", step_size=0.25)
    assert run["cross_check"]["agrees"] is False and flags(run)
    assert _pendulum(method="RK4", step_size=0.001)["cross_check"]["agrees"] is True


def test_a_second_run_that_takes_too_long_says_nothing(monkeypatch):
    monkeypatch.setattr(cross_check, "MAX_EVALUATIONS", 20)
    run = _pendulum()
    assert run["cross_check"]["agrees"] is None and "too long" in run["cross_check"]["note"]
    assert run["verified"] and flags(run) == []


def test_a_field_whose_mesh_study_did_not_converge_warns():
    data = {"equation": "heat", "convergence": {"converged": False}, "warnings": ["treat the field as unverified."]}
    assert flags(data) == ["treat the field as unverified."]
    assert flags({"warnings": ["of another tool"]}) == []


# The script ----------------------------------------------------------------------------------------------------------
def _first(code):
    from tribos.agentic.sandbox.gateway import execute

    report = execute(code, timeout_s=60)
    assert report["status"] == "ok", report
    return report


@pytest.mark.parametrize("code, agrees", [(LOOSE, False), (TIGHT, True)])
def test_a_script_is_run_again_with_tight_tolerances(code, agrees):
    first, again = _first(code), second_run.run_again(code)
    assert "TRIBOS" not in again["stdout"] and again["method"].startswith("DOP853")
    row = second_run.compare(round(first["result"]["x"], 5), "", first, again)
    assert row["agrees"] is agrees and row["again"] == pytest.approx(-0.8390715, abs=2e-5)


def test_a_time_step_set_by_hand_is_halved_only_when_the_end_time_stays():
    loop_code = "dt = 0.01  # s\nn = int(10 / dt)\nx = 1.0\nfor i in range(n):\n    x -= dt * x"
    assert "dt = 0.01 / 2  # s" in second_run.stricter(loop_code)[0]
    assert second_run.stricter("dt = 0.01\nx = 1.0\nfor i in range(1000):\n    x -= dt * x") is None
    assert second_run.stricter(PLATE_SCRIPT) is None


@pytest.mark.parametrize("value, unit, first, second, agrees", [
    (77.3, "m", {"result": {"x": 77.293}}, {"result": {"x": 77.2931}}, True),
    (77.3, "m", {"result": {"x": 77.293}}, {"result": {"x": 71.2}}, False),
    (7730, "cm", {"result": {"x": 77.293}}, {"result": {"x": 77.2931}}, True),
    (86.85, "°C", {"stdout": "T = 360.0"}, {"stdout": "T = 380.0"}, False),
    (5.0, "", {"stdout": "1 2 5.0"}, {"stdout": "1 5.0"}, None),  # not the same print-out: nothing to compare
])
def test_the_same_quantity_is_compared(value, unit, first, second, agrees):
    row = second_run.compare(value, unit, first, second)
    assert (row and row["agrees"]) is agrees


# The numbers of the question -----------------------------------------------------------------------------------------
# The first script of the live run of 2026-12-26 in the evening: right, with h and k already combined in Bi.
COMBINED = "Bi = 1.5; lam = 0.98824; L = 0.04; alpha = 3.5e-6; t = 300.0; T = 35.0 + (240.0-35.0)*ratio"


@pytest.mark.parametrize("used, halved", [
    ({"code": PLATE_SCRIPT}, ["0.02, half of the 40 mm"]),
    ({"code": PLATE_SCRIPT.replace("0.020", "0.080")}, ["0.08, twice of the 40 mm"]),
    ({"code": COMBINED}, []),
    ({"equation": "tan(x) = 1.5/x", "lower": 0.01, "upper": 1.5, "samples": 20}, []),  # neither twice 5 minutes nor half of 40 mm
])
def test_only_half_or_twice_a_length_is_a_sign_of_a_misreading(used, halved):
    assert halved_quantities(PLATE, [used]) == halved


def test_numbers_that_were_combined_beforehand_are_not_missing():
    assert unused_quantities(PLATE, [{"code": COMBINED}]) == [] and not uses_all_quantities(PLATE, [{"code": COMBINED}])
    assert halved_quantities(THROW, [{"code": "r = 0.06"}]) == []  # the radius of a given diameter


def test_half_of_a_given_thickness_is_noticed():
    assert unused_quantities(PLATE, [{"code": PLATE_SCRIPT}]) == ["40 mm"]
    assert unused_quantities(PLATE, [{"code": PLATE_SCRIPT.replace("0.020", "0.040")}]) == []


@pytest.mark.parametrize("question, used", [
    (THROW, {"code": "m=1.2; d=0.120; rho=1.225; Cd=0.35; g=9.81; v0=32.0; th=np.deg2rad(28.0)"}),
    (THROW, {"code": "m=1.2; r=0.06; rho=1.225; Cd=0.35; g=9.81; v0=32.0; th=0.4886922"}),
    (THROW, {"parameters": {"k": 0.00202}, "t_span": [0, 5]}),  # worked out beforehand: too little to say anything
    (PENDULUM, {"parameters": {"g": 9.81, "L": 0.7, "c": 0.05}, "initial_state": {"th": 2.2689}, "t_span": [0, 7]}),
])
def test_numbers_in_another_form_are_not_missed(question, used):
    assert unused_quantities(question, [used]) == []


# The check -----------------------------------------------------------------------------------------------------------
def _review(check_data, **kw):
    steps = {"n1": ("calcula_run_python", {"result": {"x": 77.293, "t": 4.123}}), "n2": ("dynamis_simulate_ode", check_data)}
    row = {"quantity": "distance", "value": 77.293, "unit": "m", "from": "n1", **kw}
    return review_finish({"results": [row], "check": "n2 by simulation"}, steps, simulation=True)


def test_the_check_has_to_give_the_same_value():
    assert _review({"summary": {"x": {"final": 77.2931}}}).problems == []
    wrong = _review({"summary": {"x": {"final": 71.2}}, "spec": {"initial_state": {"x": 77.293}}})
    assert "does not give this value" in wrong.problems[0] and wrong.unagreed
    assert _review({"summary": {"y": {"final": 0.0}}, "t_span": [0, 4.123]}, value=4.123, unit="s").problems == []


# The loop ------------------------------------------------------------------------------------------------------------
def _run(monkeypatch, replies, question=PENDULUM, again=None, rerun=None):
    calls: list[str] = []
    monkeypatch.setattr(loop, "session_available", lambda: False)
    monkeypatch.setattr(loop, "run_again", lambda code, inputs=None: (calls.append(code), (again or {}).get(code))[1])
    seen: list[str] = []

    def model(_system, user):
        seen.append(user)
        return json.dumps(replies[min(len(seen), len(replies)) - 1])

    state, steps, _ = make_state(build_recording_registry()[0], ctx=_ctx(question), llm=ScriptedLLM({"engineering_loop": model}))

    async def ran(_self, _state, wanted, _turn, nodes, results, _failed, _tools):
        new = []
        for call in wanted:
            data = call["data"] if "data" in call else rerun and rerun(call)  # without: the loop's own call
            if not data:
                continue
            node = loop.PlanNode(id=f"n{len(nodes) + 1}", tool=call["tool"], args=call.get("args") or {}, purpose="")
            node.status, results[node.id] = "done", ToolResult(success=True, tool_name=node.tool, data=data)
            nodes.append(node)
            new.append(node)
        return new, []

    phase = loop.EngineeringLoopPhase()
    phase._run_calls = ran.__get__(phase)
    asyncio.run(phase.run(state))
    return state, seen, calls, steps


USED = {"g": 9.81, "L": 0.7, "c": 0.05, "th": 130, "t": 7}


def _script(code, value, **args):
    return {"tool": "calcula_run_python", "args": {"code": code, "inputs": {**USED, **args}}, "data": {"result": {"theta": value}}}


def _simulate(value):
    return {"tool": "dynamis_simulate_ode", "args": USED, "data": {"summary": {"th": {"final": value}}, "cross_check": {"agrees": True, "method": "DOP853"}}}


def _finish(value, step, check="n2"):
    return {"finish": {"results": [{"quantity": "angle", "value": value, "unit": "", "from": step}], "check": check}}


def _handed(state):
    return next(r.data for r in state.tool_results.values() if r.tool_name == loop.SUMMARY_TOOL)


def test_a_script_that_a_second_run_contradicts_goes_back(monkeypatch):
    state, seen, calls, steps = _run(monkeypatch, [
        {"calls": [_script("loose", -0.8683), _simulate(-0.8683)]}, _finish(-0.8683, "n1"),
        {"calls": [_script("tight", -0.9512), _simulate(-0.9512)]}, _finish(-0.9512, "n3", "n4"),
    ], again={"loose": {"result": {"theta": -0.9512}, "method": "DOP853"}, "tight": {"result": {"theta": -0.9512}, "method": "DOP853"}})
    assert calls == ["loose", "tight"] and "gives -0.9512" in seen[2] and "Tighten" in seen[2]
    handed = _handed(state)
    assert handed["confirmed_results"][0]["value"] == -0.9512 and "warnings_to_state" not in handed
    assert "second run: DOP853" in handed["run_twice_with_the_same_result"][0]


def test_a_difference_that_stays_is_stated(monkeypatch):
    state, _seen, calls, _ = _run(monkeypatch, [{"calls": [_script("loose", -0.8683), _simulate(-0.8683)]}, _finish(-0.8683, "n1")],
                                  again={"loose": {"result": {"theta": -0.9512}, "method": "DOP853"}})
    assert calls == ["loose"]  # one second run per script, however often the model finishes
    assert "gives -0.9512" in _handed(state)["warnings_to_state"][0]


def test_a_simulation_is_enough_and_its_own_second_run_counts(monkeypatch):
    state, seen, calls, _ = _run(monkeypatch, [{"calls": [_simulate(-0.8683)]}, _finish(-0.8683, "n1", "")])
    assert len(seen) == 2 and not calls and _handed(state)["run_twice_with_the_same_result"]


def _plate(value, script=PLATE_SCRIPT):
    return {"tool": "calcula_run_python", "args": {"code": script}, "data": {"result": {"T": value}}}


def test_a_misread_number_is_named_right_after_the_first_calculation(monkeypatch):
    right = PLATE_SCRIPT.replace("0.020", "0.040")
    state, seen, _calls, _ = _run(monkeypatch, [{"calls": [_plate(82.16)]}, {"calls": [_plate(159.58, right), _plate(159.58, right)]},
                                                _finish(159.58, "n2", "n3")], question=PLATE)
    assert "n1 uses 0.02, half of the 40 mm that the question gives" in seen[1] and len(seen) == 3
    assert "warnings_to_state" not in _handed(state)


def test_a_misread_number_that_stays_is_a_warning_for_the_answer(monkeypatch):
    # The live run of 2026-12-26: another problem was open at the finish, so the 40 mm were never mentioned.
    state, seen, _calls, _ = _run(monkeypatch, [{"calls": [_plate(82.16)]}, _finish(82.16, "n1", "")], question=PLATE)
    assert seen[-1].count("half of the 40 mm") == 1
    assert state.artifacts[loop.PHASE_KEY]["halved"] == ["0.02, half of the 40 mm"]
    assert "misread number" in _handed(state)["warnings_to_state"][0]
    assert state.artifacts[loop.PHASE_KEY]["reviews"][0]  # the other problem was still sent back


# The Python session --------------------------------------------------------------------------------------------------
def _session_run(code, final, stdout):
    data = {"cells": [{"code": code, "status": "ok", "stdout": stdout, "seconds": 1.0}], "ok_cells": 1, "final": final, "stopped": "final answer"}
    data["second_run"] = second_run.session_second_run(data["cells"], final)
    return SimpleNamespace(tool_results={stage.CODEACT: ToolResult(success=True, tool_name="codeact", data=data)}, agent_state=None,
                           execution_artifacts={"engineering_loop": {"simulation": True, "answered": False}})


@pytest.mark.parametrize("code, says", [(LOOSE, "COMPUTED TWICE, WITH DIFFERENT RESULTS"), (TIGHT, "COMPUTED RESULT")])
def test_the_cells_of_a_session_are_run_again(code, says):
    stdout = _first(code)["stdout"]
    run = _session_run(code, f"x(10) = {float(stdout.split('=')[1]):.5f}", stdout)
    assert stage.simulation_note(run)[0].startswith(says)
    assert f'agrees="{str(says == "COMPUTED RESULT").lower()}"' in "\n".join(render_codeact(run.tool_results[stage.CODEACT]))


# A result that another step of the run contradicts --------------------------------------------------------------------
RIGHT_SCRIPT = PLATE_SCRIPT.replace("0.020", "0.040")
CHANGED_MIND = [{"calls": [_plate(159.58, RIGHT_SCRIPT)]}, {"calls": [_plate(82.16), _plate(82.16)]}, _finish(82.16, "n2", "n3")]


def test_the_step_that_used_every_number_is_named(monkeypatch):
    # The live runs of 2026-12-26: the first script read 40 mm rightly, and a later one with 20 mm was handed over.
    monkeypatch.setenv("TRIBOS_ENGINEERING_LOOP_STEPS", "3")
    state, seen, _calls, _ = _run(monkeypatch, [*CHANGED_MIND, _finish(159.58, "n1", "")], question=PLATE)
    assert len(seen) == 4 and "n1 used the number itself and gave another value" in seen[3]
    handed = _handed(state)
    assert handed["confirmed_results"][0]["value"] == 159.58 and "doubts" not in handed


def test_a_result_that_is_kept_all_the_same_is_reported(monkeypatch):
    from tribos.agents.orchestration import second_solve
    from tribos.verify.verifier import TribosVerifier, VerificationReport

    monkeypatch.setenv("TRIBOS_ENGINEERING_LOOP_STEPS", "3")
    state, seen, _calls, _ = _run(monkeypatch, CHANGED_MIND, question=PLATE)
    assert len(seen) == 4 and _handed(state)["doubts"]
    answer = "The mid-plane is at $$\\boxed{82.16\\ ^\\circ\\text{C}}$$"
    report = TribosVerifier().verify_response(PLATE, answer, state.tool_results)
    assert any("misread number" in d.description for d in report.defects)
    run = SimpleNamespace(query=PLATE, clean_query=PLATE, resolved_query=PLATE, agent_options={}, candidate_response=answer,
                          ctx=SimpleNamespace(evidence_need=None, scope="research"), tool_results=state.tool_results,
                          verification_report=VerificationReport(passed=True, verification_score=1.0))
    asyncio.run(second_solve.finish(run, None))
    assert run.verification_report.final_answer["state"] == "differs" and "40 mm" in run.verification_report.final_answer["detail"]


def _simulated_plate(value, script):
    return {"tool": "calcula_run_python", "args": {"code": script}, "data": {"result": {"T_mid_C": value}}}


def test_a_right_result_is_not_traded_for_a_broken_script(monkeypatch):
    # The live run of 2026-12-26 in the evening. n1 is right (159.59) and n2, the check, is broken (25382). An earlier rule
    # preferred n2 because it names every number; the model then gave the right value under the wrong id and lost it.
    state, seen, _calls, _ = _run(monkeypatch, [
        {"calls": [_simulated_plate(159.5929152, COMBINED), _simulated_plate(25381.83, RIGHT_SCRIPT)]},
        _finish(159.59, "n1", ""), _finish(159.59, "n2", ""),
    ], question=PLATE)
    assert "used the number itself" not in "".join(seen) and "does not use it" not in "".join(seen)
    handed = _handed(state)
    assert (handed["confirmed_results"][0]["value"], handed["confirmed_results"][0]["from"]) == (159.59, "n1")
    assert "doubts" not in handed and state.artifacts[loop.PHASE_KEY]["answered"]


def test_a_confirmed_result_survives_a_worse_finish(monkeypatch):
    state, _seen, _calls, _ = _run(monkeypatch, [{"calls": [_simulated_plate(159.5929, RIGHT_SCRIPT)]}, _finish(159.59, "n1", ""),
                                                 _finish(77.7, "n1", "")], question=PLATE)
    assert _handed(state)["confirmed_results"][0]["value"] == 159.59 and state.artifacts[loop.PHASE_KEY]["answered"]


def test_the_session_is_told_about_a_half(monkeypatch):
    from tribos.agentic import codeact
    from tribos.verify.run_claims import doubts

    cell = f"```python\n{PLATE_SCRIPT}print('T_mid = 82.16')\n```"
    seen: list[str] = []

    async def ask(_run, _system, messages, **_kw):
        seen.append(messages[-1][1])
        return cell if len(seen) == 1 else "FINAL ANSWER: 82.16 °C"

    async def emit(*_a, **_k):
        return None

    monkeypatch.setattr("tribos.agents.orchestration.llm_call.ask", ask)
    monkeypatch.setattr("tribos.agents.orchestration.llm_call.budget_admits", lambda *_a: True)
    monkeypatch.setattr(codeact, "session_available", lambda: True)
    run = SimpleNamespace(tool_results={}, agent_state=None, clean_query=PLATE, query=PLATE, agent_options={}, emit=emit, pipeline_phases=[],
                          layers={}, ctx=SimpleNamespace(scope="research", suppress_simulation=False),
                          execution_artifacts={"engineering_loop": {"simulation": True, "answered": False}})
    monkeypatch.setattr(stage, "mark_layer", lambda *_a, **_k: None)
    asyncio.run(stage.run_codeact(run))
    assert "This uses 0.02, half of the 40 mm" in seen[1]
    assert "misread number" in doubts(run.tool_results)[0] and stage.simulation_note(run)[0].startswith("COMPUTED, WITH A DOUBT")
    assert not stage.nothing_left_to_work_out(run)
