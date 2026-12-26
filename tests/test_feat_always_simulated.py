"""A value of a system that changes in time is computed by a tool, or the answer says that it was not."""

from __future__ import annotations

import asyncio
import json
import math
from types import SimpleNamespace

import pytest

from tests.agentic_fakes import ScriptedLLM, collect_events, make_agentic_orchestrator
from tests.fakes import build_recording_registry
from tests.test_agentic_planning import _ctx, make_state
from tribos.agentic import config as agent_config
from tribos.agentic import engineering_loop as loop
from tribos.agentic.llm import _worked_out, extract_json
from tribos.agentic.math_agent import MathAgentPhase
from tribos.agentic.plan_execute import PlanExecutePhase
from tribos.agents.orchestration import codeact_stage as stage
from tribos.harness.engineering_gates import review_finish
from tribos.tools.registry import ToolResult, get_tool_registry
from tribos.verify.run_claims import replaced_results, result_of_a_run

PENDULUM = "A pendulum of length 0.7 m is released from rest at 130 degrees. What is its angle at t = 7 s?"
THROW = (
    "A sphere with a mass of 1.2 kg and a diameter of 120 mm leaves the ground at 32 m/s and 28 degrees above the horizontal. It feels "
    "gravity (9.81 m/s²) and quadratic air drag with a drag coefficient of 0.35 in air of 1.225 kg/m³. How far away in m does it land?"
)
# The reply of a live run on 2026-12-25 that was thrown away twice: arithmetic as a value, and a bracket too few.
THROW_REPLY = (
    '{"think": "Integrate until y returns to zero.", "calls": [{"id": "n1", "tool": "dynamis_simulate_ode", "args": {"rhs": {"x": "vx", '
    '"vx": "-k*vx*sqrt(vx*vx+vy*vy)"}, "t_span": [0.0, 6.0], "parameters": {"k": 0.5*0.35*1.225*pi*(0.12**2)/4/1.2, "g": 9.81}, '
    '"method": "RK45", "units": {"x": "m", "vx": "m/s"}}], "last": true}]'
)


# Replies --------------------------------------------------------------------------------------------------------------
def test_arithmetic_in_a_call_does_not_cost_the_simulation():
    call = extract_json(THROW_REPLY)["calls"][0]
    assert call["args"]["parameters"]["k"] == pytest.approx(0.5 * 0.35 * 1.225 * math.pi * 0.12**2 / 4 / 1.2)
    assert call["args"]["rhs"]["vx"] == "-k*vx*sqrt(vx*vx+vy*vy)" and call["args"]["units"] == {"x": "m", "vx": "m/s"}


@pytest.mark.parametrize("reply, expected", [
    ('{"a": [-1/2, math.sqrt(4), 2**3], "b": "1/2", "c": true}', {"a": [-0.5, 2.0, 8.0], "b": "1/2", "c": True}),
    ('{"a": np.pi, "t": [0, 2*60]}', {"a": math.pi, "t": [0, 120.0]}),
    ('{"say": "a \\"quoted\\": 3*4, end", "a": 3*4}', {"say": 'a "quoted": 3*4, end', "a": 12.0}),
])
def test_only_arithmetic_outside_quotes_is_worked_out(reply, expected):
    assert extract_json(reply) == expected


@pytest.mark.parametrize("value", ["__import__('os')", "k*2", "9**9**9", "1/0", "(1).real", "abs(-1)", "sqrt(-1)"])
def test_nothing_but_plain_arithmetic_is_evaluated(value):
    text = '{"a": ' + value + "}"
    assert _worked_out(text) == text


def test_a_root_may_be_called_lambda():
    res = asyncio.run(get_tool_registry().execute("axiom_nsolve", {
        "equation": "lambda*tan(lambda) = 0.75", "variable": "lambda", "lower": 0.01, "upper": 1.5}))
    assert res.success and float(res.data["roots"][0]) == pytest.approx(0.7713594, rel=1e-6)


# The loop -------------------------------------------------------------------------------------------------------------
def _run(monkeypatch, replies, python=True, question=PENDULUM):
    monkeypatch.setattr(loop, "session_available", lambda: python)
    registry, _ = build_recording_registry()
    seen: list[str] = []

    def model(_system, user):
        seen.append(user)
        reply = replies[min(len(seen), len(replies)) - 1]
        return reply if isinstance(reply, str) else json.dumps(reply)

    state, steps, _ = make_state(registry, ctx=_ctx(question), llm=ScriptedLLM({"engineering_loop": model}))

    async def ran(_self, _state, calls, _turn, nodes, results, _failed, _tools):
        node = loop.PlanNode(id=f"n{len(nodes) + 1}", tool=calls[0]["tool"], args={}, purpose="")
        node.status, results[node.id] = "done", ToolResult(success=True, tool_name=node.tool, data=calls[0]["data"])
        nodes.append(node)
        return [node], []

    phase = loop.EngineeringLoopPhase()
    phase._run_calls = ran.__get__(phase)
    try:
        asyncio.run(phase.run(state))
    except ValueError:
        pass  # the runtime records the failed phase and goes on
    return state, seen, steps


UNITS = {"think": "check", "calls": [{"tool": "physis_units", "data": {"consistent": True, "value": 1.0}}]}
SIMULATE = {"think": "integrate", "calls": [{"tool": "dynamis_simulate_ode", "data": {"summary": {"th": {"final": -0.8683}}}}]}


def _finish(value, step):
    return {"think": "done", "finish": {"results": [{"quantity": "angle", "value": value, "unit": "", "from": step}], "check": step}}


def test_a_side_calculation_does_not_finish_a_simulation(monkeypatch):
    monkeypatch.setenv("TRIBOS_ENGINEERING_LOOP_STEPS", "3")
    state, _, steps = _run(monkeypatch, [UNITS])
    assert state.artifacts["engineering_loop"]["answered"] is False and "engineering_loop_done" not in state.bag
    assert "not computed yet" in steps[-1]["title"]
    # The Python session is next, and no general tool plan or symbolic mathematics in between.
    assert "Python session" in state.bag["left_to_python"]
    assert not PlanExecutePhase().applies(state) and not MathAgentPhase().applies(state)


def test_without_python_the_other_phases_get_the_question(monkeypatch):
    monkeypatch.setenv("TRIBOS_ENGINEERING_LOOP_STEPS", "3")
    state, _, _ = _run(monkeypatch, [UNITS], python=False)
    assert "left_to_python" not in state.bag and "engineering_loop_done" not in state.bag


def test_a_unit_check_is_no_source_of_the_value(monkeypatch):
    state, seen, _ = _run(monkeypatch, [UNITS, _finish(1.0, "n1"), SIMULATE, _finish(-0.8683, "n2")])
    assert "simulates nothing" in seen[2]
    record = state.artifacts["engineering_loop"]
    assert record["answered"] is True and record["results"][0]["from"] == "n2" and state.bag["engineering_loop_done"]
    # In a design question a material value can be the answer.
    steps = {"n1": ("substrate_material_lookup", {"density": 7850})}
    row = {"results": [{"quantity": "density", "value": 7850, "from": "n1"}]}
    assert not review_finish(row, steps).problems and review_finish(row, steps, simulation=True).problems


def test_a_loop_that_never_got_a_usable_reply_is_left_to_python(monkeypatch):
    state, _, _ = _run(monkeypatch, ["I would integrate this."])
    assert state.artifacts["engineering_loop"]["answered"] is False and "left_to_python" in state.bag


# The Python session and the writer's note -----------------------------------------------------------------------------
def _pipeline_run(answered=False, simulation=True, results=None, suppress=False):
    return SimpleNamespace(
        execution_artifacts={"engineering_loop": {"simulation": simulation, "answered": answered, "stopped": "the limit",
                                                  "refused": ["dynamis_solve_pde: Unknown boundary condition 'robin'"]}},
        agent_state=None, agent_options={"effort_level": "low"}, tool_results=results or {}, clean_query=PENDULUM, query=PENDULUM,
        ctx=SimpleNamespace(scope="research", suppress_simulation=suppress, dataset_attachment=None))


def _session(stopped="final answer", stdout="theta = -0.8683", final="-0.8683 rad"):
    data = {"question": PENDULUM, "cells": [{"code": "print(1)", "status": "ok", "stdout": stdout}], "final": final, "stopped": stopped,
            "steps": 1, "ok_cells": 1}
    return {"codeact": ToolResult(success=True, tool_name="codeact", data=data)}


def _loop_result(value=82.16, unit="°C"):
    rows = [{"quantity": "mid-plane temperature", "value": value, "unit": unit, "from": "n2"}]
    return {"s": ToolResult(success=True, tool_name="engineering_loop", data={"confirmed_results": rows})}


def test_an_open_simulation_goes_to_python_at_every_effort(monkeypatch):
    monkeypatch.setattr("tribos.agentic.codeact.session_available", lambda: True)
    assert stage.wants_codeact(_pipeline_run())
    assert "robin" in stage._context(_pipeline_run()) and "has not been computed" in stage._context(_pipeline_run())
    assert not stage.wants_codeact(_pipeline_run(answered=True))
    assert not stage.wants_codeact(_pipeline_run(suppress=True))
    monkeypatch.setattr("tribos.agentic.codeact.session_available", lambda: False)
    assert not stage.wants_codeact(_pipeline_run())


@pytest.mark.parametrize("run, says", [
    (_pipeline_run(answered=True, results=_loop_result()), "mid-plane temperature = 82.16 °C"),
    (_pipeline_run(results=_session()), "Its printed value is the final result"),
    (_pipeline_run(results=_session(stopped="step limit", final="")), "NOT COMPUTED"),
    (_pipeline_run(results=_session(stdout="done")), "NOT COMPUTED"),
    (_pipeline_run(), "NOT COMPUTED"),
])
def test_the_writer_is_told_what_was_computed(run, says):
    [note] = stage.simulation_note(run)
    assert says in note


def test_other_questions_get_no_note():
    assert stage.simulation_note(_pipeline_run(simulation=False)) == []


def test_the_words_of_a_session_are_no_result_of_a_run():
    answer = "The angle is $$\\boxed{-0.512\\ \\text{rad}}$$"
    assert not result_of_a_run(answer, PENDULUM, _session(final="FINAL: -0.512 rad"))
    assert result_of_a_run(answer.replace("0.512", "0.8683"), PENDULUM, _session())


# The answer's own number instead of the computed one -------------------------------------------------------------------
@pytest.mark.parametrize("box, replaced", [
    ("T(5\\ \\text{min})=55.70\\ ^\\circ\\mathrm{C}", True),
    ("82.2\\ ^\\circ\\mathrm{C}", False),
    ("355.31\\ \\text{K}", False),
])
def test_a_result_worked_out_by_hand_does_not_replace_the_computed_one(box, replaced):
    found = replaced_results(f"The series gives\n\n$$\\boxed{{{box}}}$$", "What is the temperature after 5 minutes?", _loop_result())
    assert bool(found) is replaced
    if replaced:
        assert "82.16 °C" in found[0]


def test_what_cannot_be_compared_is_not_reported():
    question = "What is the temperature after 5 minutes?"
    assert replaced_results("The temperature is 55.7 °C.", question, _loop_result()) == []  # no box
    assert replaced_results("$$\\boxed{55.7}$$", question, {}) == []
    assert replaced_results("$$\\boxed{0.47}$$", question, _loop_result(47.0, "%")) == []
    parts = "1. Find the temperature after 5 minutes.\n2. Find the heat lost after 5 minutes."
    assert replaced_results("$$\\boxed{55.7\\ \\text{kJ}}$$", parts, _loop_result()) == []


def test_the_verifier_reports_it():
    from tribos.verify.verifier import TribosVerifier

    report = TribosVerifier().verify_response("What is the temperature after 5 minutes?",
                                              "The series gives $$\\boxed{55.70\\ ^\\circ\\mathrm{C}}$$", _loop_result())
    assert any("not the computed one" in d.description for d in report.defects)


# The whole pipeline ---------------------------------------------------------------------------------------------------
CELL = """Integrate with an event at the ground.
```python
import numpy as np
from scipy.integrate import solve_ivp
k = 0.5 * 1.225 * 0.35 * np.pi * 0.12**2 / 4 / 1.2
f = lambda t, s: [s[2], s[3], -k * s[2] * np.hypot(s[2], s[3]), -9.81 - k * s[3] * np.hypot(s[2], s[3])]
hit = lambda t, s: s[1]
hit.terminal, hit.direction = True, -1
a = np.radians(28)
r = solve_ivp(f, (0, 10), [0, 0, 32 * np.cos(a), 32 * np.sin(a)], events=hit, rtol=1e-9, atol=1e-11)
print("range", round(float(r.y_events[0][0][0]), 3), "m")
```"""


def _pipeline(monkeypatch, tmp_path, python):
    prompts: dict[str, list[str]] = {"session": [], "draft": []}

    def reply(system, user):
        if "persistent Python session" in system:
            prompts["session"].append(user)
            return CELL if len(prompts["session"]) == 1 else "FINAL ANSWER: 77.293 m"
        prompts["draft"].append(user)
        return "The sphere lands $$\\boxed{77.29\\ \\text{m}}$$ away." if python else "The landing distance was not computed."

    if not python:
        monkeypatch.setenv("TRIBOS_CODEACT", "off")
    monkeypatch.setenv("TRIBOS_SECOND_SOLVE", "off")
    orch, _, llm = make_agentic_orchestrator(monkeypatch, tmp_path, responses={"engineering_loop": "I would integrate it.",
                                                                               "synthesis": reply})
    res, _ = asyncio.run(collect_events(orch, query=THROW, thread_id="t-throw", framework=agent_config.AGENTIC))
    return res, prompts, llm


def test_the_throw_is_computed_although_the_loop_failed(monkeypatch, tmp_path):
    res, prompts, llm = _pipeline(monkeypatch, tmp_path, python=True)
    assert "engineering_loop" in llm.phases() and "plan_execute" not in llm.phases()
    assert "has not been computed" in prompts["session"][0] and "range 77.293 m" in prompts["session"][1]
    assert "COMPUTED RESULT: the Python session" in prompts["draft"][0] and "77.293" in prompts["draft"][0]
    assert "77.29" in res.response


def test_a_throw_that_nothing_computed_is_said_to_be_open(monkeypatch, tmp_path):
    _res, prompts, _ = _pipeline(monkeypatch, tmp_path, python=False)
    assert not prompts["session"] and "NOT COMPUTED" in prompts["draft"][0]
