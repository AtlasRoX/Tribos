"""A misplaced bracket does not cost a simulation, a run nobody made is caught, and a simulated value stands."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.test_feat_final_answer_check import _run
from tribos.agentic.engineering_loop import EngineeringLoopPhase
from tribos.agentic.llm import extract_json
from tribos.tools.registry import ToolResult
from tribos.verify.run_claims import result_of_a_run, unrun_calculations

# Replies of a live run on 2026-12-25, shortened. Each was thrown away for one bracket.
PENDULUM = (
    '{"think": "I will integrate it.", "calls": [{"id": "n1", "tool": "dynamis_simulate_ode", "args": {"rhs": {"th": "w", '
    '"w": "-(g/L)*sin(th)"}, "initial_state": {"th": 2.27, "w": 0.0}, "t_span": [0.0, 7.0], "units": {"th": "rad"}}], "last": true}]'
)
PEAK = (
    '{"think": "Confirm the peak.", "calls": [{"id": "n2", "tool": "dynamis_simulate_ode", "args": {"rhs": {"x": "1.4*x"}, '
    '"t_span": [0.0, 1.18], "num_points": 1000}, "purpose": "Confirm y"}, "last": true}], "last": true}'
)
PLATE = (
    '{"think": "Compute it.", "calls": [{"id": "n3", "tool": "calcula_run_python", "args": '
    "{\"code\": \"d = {'Bi': [1}\\nprint(d)\"}, "
    '"timeout_s": 60}}], "last": false}'
)


@pytest.mark.parametrize("reply, tool, key, value", [
    (PENDULUM, "dynamis_simulate_ode", "t_span", [0.0, 7.0]),
    (PEAK, "dynamis_simulate_ode", "num_points", 1000),
    (PLATE, "calcula_run_python", "code", "d = {'Bi': [1}\nprint(d)"),
])
def test_a_misplaced_bracket_is_repaired(reply, tool, key, value):
    with pytest.raises(ValueError):
        json.loads(reply)
    out = extract_json(reply)
    assert set(out) >= {"think", "calls", "last"} and len(out["calls"]) == 1
    call = out["calls"][0]
    assert call["tool"] == tool and call["args"][key] == value


@pytest.mark.parametrize("reply, expected", [
    ('{"a": [1, 2}', {"a": [1, 2]}),
    ('{"a": [{"b": 1}, "last": true}', {"a": [{"b": 1}], "last": True}),
    ('{"parts": ["p"], "calls": [{"id": "n1"}}], "last": true}', {"parts": ["p"], "calls": [{"id": "n1"}], "last": True}),
    # Read as before: valid, followed by prose, and cut off.
    ('Here: {"a": 1} and that is all.', {"a": 1}),
    ('{"a": [1, {"b": 2}, {"c"', {"a": [1, {"b": 2}]}),
])
def test_other_replies(reply, expected):
    assert extract_json(reply) == expected


def test_a_repair_never_merges_two_objects():
    # Without the brace between them the two calls would share the keys "id" and "x".
    try:
        out = extract_json('{"calls": [{"id": 1, "x": 1, {"id": 2, "x": 2}]}')
    except ValueError:
        return
    assert out != {"calls": [{"id": 2, "x": 2}]}


def test_an_unusable_reply_is_explained_to_the_model():
    with pytest.raises(ValueError, match="does not close the open"):
        extract_json('{"a": [1}, {"b": (2]}}]]')
    with pytest.raises(ValueError, match="no JSON object"):
        extract_json("I would integrate this equation.")


def test_a_long_reply_that_cannot_be_repaired_is_given_up_quickly():
    import time

    reply = '{"calls": [' + '{"id": "n", "args": {"x": [1, 2}}, ' * 300 + "oops"
    t = time.perf_counter()
    with pytest.raises(ValueError):
        extract_json(reply)
    assert time.perf_counter() - t < 5


def test_a_bare_list_of_calls_reaches_the_tools():
    from tests.agentic_fakes import ScriptedLLM
    from tests.fakes import build_recording_registry
    from tests.test_agentic_planning import _ctx, make_state
    from tests.test_feat_simulation_loop import _applies  # the same fakes as the loop's own tests

    question = "A pendulum of length 0.7 m is released from rest at 130 degrees. What is its angle at t = 7 s?"
    assert _applies(question)
    registry, _ = build_recording_registry()
    state, _, _ = make_state(registry, ctx=_ctx(question), llm=ScriptedLLM({}))
    seen = []

    async def reply(*_a, **_k):
        return [{"id": "n1", "tool": "dynamis_simulate_ode", "args": {}}]

    async def ran(_self, _state, calls, *_a):
        seen.append(calls)
        return [], []

    state.llm = SimpleNamespace(json=reply)
    phase = EngineeringLoopPhase()
    phase._run_calls = ran.__get__(phase)
    asyncio.run(phase.run(state))
    assert seen and seen[0][0]["tool"] == "dynamis_simulate_ode"


# A run that was not made ----------------------------------------------------------------------------------------------

INVENTED = "With $c=0.05$, a fourth-order Runge–Kutta integration gives\n\n$$\\boxed{\\theta(7) \\approx -0.123\\ \\text{rad}}$$"


def _ok(name, data=None):
    return ToolResult(success=True, tool_name=name, data=data if data is not None else {"status": "partially_verified"})


@pytest.mark.parametrize("key, result", [
    ("agent.math_agent.result", _ok("axiom_solve_problem")),
    ("n1", _ok("axiom_nsolve", {"solutions": [1.076]})),
    ("agent.engineering_loop.summary", _ok("engineering_loop", {"warnings_to_state": ["x"]})),
    ("n1", _ok("dynamis_equilibrium", {"equilibria": [[0.0, 0.0]]})),
])
def test_a_step_that_integrated_nothing_does_not_excuse_an_invented_run(key, result):
    assert unrun_calculations(INVENTED, {key: result})


@pytest.mark.parametrize("key, result", [
    ("n1", _ok("dynamis_simulate_ode")), ("n1", _ok("calcula_run_python")), ("codeact", _ok("codeact")),
    ("computed_results", _ok("computed_results", {"theta": -0.12304})),  # the value came from code
])
def test_a_real_run_is_accepted(key, result):
    assert unrun_calculations(INVENTED, {key: result}) == []


def test_a_numerical_root_is_a_result_of_a_root_finder():
    text = "Solving the equation numerically gives x = 1.0769."
    assert unrun_calculations(text, {"n1": _ok("axiom_nsolve")}) == []
    assert unrun_calculations(text, {"agent.math_agent.result": _ok("axiom_solve_problem")})
    integral = "Integrating numerically gives 0.7468."
    assert unrun_calculations(integral, {"n1": _ok("axiom_nintegrate")}) == []
    assert unrun_calculations(integral, {"n1": _ok("axiom_nsolve")})


# A value that a run gave ----------------------------------------------------------------------------------------------

QUESTION = "A body is thrown at 35 m/s. How far does it go in m, if it is 1.50 kg?"
SCRIPT = {"n1": _ok("calcula_run_python", {"stdout": "range 77.29312\r\n", "result": {"r": 77.29312}, "seconds": 3.15})}
ODE = {"n1": _ok("dynamis_simulate_ode", {
    "spec": {"parameters": {"k": 0.123}}, "t": [0.1 * i for i in range(200)], "trajectories": {"x": [0.5 * i for i in range(200)]},
    "summary": {"x": {"initial": 9.11, "final": 6.5153, "max": 10.6677}}})}


@pytest.mark.parametrize("answer, tools, expected", [
    (r"\boxed{77.293\ \text{m}}", SCRIPT, True),
    (r"\boxed{77.3\ \text{m}}", SCRIPT, True),
    ("It goes about 77.3 m.\n\nWith drag ...", SCRIPT, True),
    (r"\boxed{77.4\ \text{m}}", SCRIPT, False),
    (r"\boxed{77\ \text{m}}", SCRIPT, False),  # two digits could agree by chance
    (r"\boxed{3.15\ \text{m}}", SCRIPT, False),  # the time the script took
    (r"\boxed{1.50\ \text{kg}}", SCRIPT, False),  # a number of the question
    (r"\boxed{10.668}", ODE, True),
    (r"\boxed{45.5}", ODE, False),  # one of 200 points
    (r"\boxed{9.11}", ODE, False),  # the start value
    (r"\boxed{0.123}", ODE, False),  # an input
    (r"\boxed{77.293\ \text{m}}", {"n1": ToolResult(success=False, tool_name="calcula_run_python", data={"r": 77.293})}, False),
    (r"\boxed{77.293\ \text{m}}", {"n1": _ok("axiom_nsolve", {"r": 77.293})}, False),
])
def test_whether_a_run_gave_the_final_result(answer, tools, expected):
    assert result_of_a_run(answer, QUESTION, tools) is expected


def test_a_second_solution_without_tools_does_not_doubt_a_simulated_value(monkeypatch):
    other = r"\boxed{54.4\ \text{m}}"
    final, _ = _run(monkeypatch, other, QUESTION, r"\boxed{77.293\ \text{m}}", tools=SCRIPT)
    assert final["state"] == "calculated" and "simulation or script" in final["detail"]
    # An answer that is not what the script gave is still compared.
    final, _ = _run(monkeypatch, other, QUESTION, r"\boxed{71.2\ \text{m}}", tools=SCRIPT)
    assert final["state"] == "differs"
