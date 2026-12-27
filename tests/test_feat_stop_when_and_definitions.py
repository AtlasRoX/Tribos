"""The sphere with drag cost 81,000 to 106,000 tokens in each of three live runs. Each time the simulator refused the helper
quantity "speed", and the loop's instructions asked for a script to find the landing. One call now does both."""

from __future__ import annotations

import asyncio
import json
import math

import pytest

from tests.agentic_fakes import ScriptedLLM
from tests.test_agentic_planning import _ctx, make_state
from tribos.agentic import engineering_loop as loop
from tribos.agents.stem_evidence import render_dynamis
from tribos.dynamis.engine import dynamis_simulate_ode, inline_definitions
from tribos.tools.registry import get_tool_registry
from tribos.verify.run_equations import systems_that_ran

QUESTION = ("A sphere with a mass of 1.2 kg and a diameter of 120 mm leaves the ground at 32 m/s and 28 degrees above the horizontal. It "
            "feels gravity (9.81 m/s²) and quadratic air drag with a drag coefficient of 0.35 in air of 1.225 kg/m³. How far away in m "
            "does it land on level ground?")
SPHERE = {"rhs": {"x": "vx", "y": "vy", "vx": "-k*speed*vx", "vy": "-g - k*speed*vy"}, "definitions": {"speed": "sqrt(vx**2 + vy**2)"},
          "initial_state": {"x": 0.0, "y": 0.0, "vx": 32 * math.cos(math.radians(28)), "vy": 32 * math.sin(math.radians(28))},
          "parameters": {"k": 0.5 * 1.225 * 0.35 * math.pi * 0.06**2 / 1.2, "g": 9.81}, "t_span": [0.0, 10.0], "method": "DOP853",
          "stop_when": "y", "units": {"x": "m", "y": "m", "vx": "m/s", "vy": "m/s", "t": "s", "k": "1/m", "g": "m/s^2"}}


def test_one_call_finds_where_the_sphere_lands():
    data = dynamis_simulate_ode(**SPHERE)
    assert data["summary"]["x"]["final"] == pytest.approx(77.293014, abs=1e-4)  # the reference of the question
    assert data["stopped"]["t"] == pytest.approx(2.9721580803, abs=1e-7) and abs(data["summary"]["y"]["final"]) < 1e-6
    assert data["cross_check"]["agrees"] is True and data["t_span"][1] == data["stopped"]["t"]
    assert "speed" not in json.dumps(data["spec"]) and "<stopped>" in "".join(render_dynamis(type("R", (), {"data": data, "tool_name": "d"})()))


def test_a_level_is_reached_at_the_exact_time():
    data = dynamis_simulate_ode(rhs={"T": "-0.1*(T - 20)"}, initial_state={"T": 90.0}, t_span=(0.0, 50.0), stop_when="T - 40", method="DOP853")
    assert data["stopped"]["t"] == pytest.approx(10 * math.log(70 / 20), rel=1e-6)


def test_the_start_is_no_crossing_but_the_first_return_is():
    data = dynamis_simulate_ode(rhs={"x": "v", "v": "-x"}, initial_state={"x": 0.0, "v": 1.0}, t_span=(0.0, 20.0), stop_when="x", method="DOP853")
    assert data["stopped"]["t"] == pytest.approx(math.pi, rel=1e-6)


@pytest.mark.parametrize("change, says", [
    ({"stop_when": "y + 500"}, "Give a longer t_span"),
    ({"stop_when": "g"}, "must be an expression of the states"),
    ({"stop_when": "__import__('os')"}, ""),
    ({"method": "RK4", "num_steps": 100}, "needs an adaptive method"),
    ({"definitions": {"speed": "a", "a": "speed"}}, "in a circle"),
    ({"definitions": {"vx": "3"}}, "not both"),
    ({"definitions": {"speed": "__import__('os').getcwd()"}}, ""),
    ({"definitions": None}, "goes in definitions"),
    ({"definitions": None, "rhs": {**SPHERE["rhs"], "speed": "sqrt(vx**2 + vy**2)"}}, "move it from rhs to definitions"),
])
def test_a_wrong_call_says_how_to_correct_it(change, says):
    with pytest.raises(Exception) as error:
        dynamis_simulate_ode(**{**SPHERE, **change})
    assert says in str(error.value)


def test_definitions_may_use_each_other_and_whole_names_only():
    out = inline_definitions({"v": "-c*q*vq"}, {"q": "r**2", "r": "v + 1"})
    assert out == {"v": "-c*((v + 1)**2)*vq"}


def test_the_sphere_takes_two_turns():
    seen = []

    def model(_system, user):
        seen.append(user)
        return json.dumps([{"calls": [{"id": "n1", "tool": "dynamis_simulate_ode", "args": SPHERE, "purpose": "the landing"}]},
                           {"finish": {"results": [{"quantity": "range", "value": 77.293, "unit": "m", "from": "n1"}], "check": "n1"}}][len(seen) - 1])

    state, _steps, _ = make_state(get_tool_registry(), ctx=_ctx(QUESTION), llm=ScriptedLLM({"engineering_loop": model}))
    asyncio.run(loop.EngineeringLoopPhase().run(state))
    record = state.artifacts["engineering_loop"]
    assert len(seen) == 2 and record["results"][0]["value"] == 77.293 and record["reviews"] == [[]]
    assert '"stopped"' in seen[1] and "sqrt(vx**2 + vy**2)" in systems_that_ran(state.tool_results)[0].text()
