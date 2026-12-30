"""One constant with two values in a run (live run of 2026-12-30: half the drag, 115 m instead of 92 m, every check passed)."""

from __future__ import annotations

import pytest

from tests.test_feat_length_as_given import _real_run
from tribos.agentic.engineering_loop import two_values
from tribos.agentic.plan_graph import PlanNode
from tribos.tools.registry import ToolResult

BALL = ("A ball of mass 0.145 kg and radius 36.6 mm is thrown from ground level at 40 m/s, 40 degrees above the horizontal. Air density "
        "1.2 kg/m^3, drag coefficient 0.4, no lift, no wind, g = 9.81 m/s^2, flat ground. Find the horizontal range in m.")
SCRIPT = {"id": "n1", "tool": "calcula_run_python", "purpose": "the drag constant",
          "args": {"code": "import math\nresult = {'kd': 0.5*1.2*0.4*math.pi*0.0366**2/0.145}"}}


def _flight(step, kd):
    return {"id": step, "tool": "dynamis_simulate_ode", "purpose": "the flight", "args": {
        "rhs": {"x": "vx", "y": "vy", "vx": "-kd*sqrt(vx**2+vy**2)*vx", "vy": "-g-kd*sqrt(vx**2+vy**2)*vy"},
        "initial_state": {"x": 0, "y": 0, "vx": 30.641777724759, "vy": 25.711504387462}, "parameters": {"kd": kd, "g": 9.81},
        "t_span": [0, 10], "stop_when": "y",
        "units": {"t": "s", "x": "m", "vx": "m/s", "y": "m", "vy": "m/s", "kd": "1/m", "g": "m/s^2"}}}


def _finish(value, step):
    return {"finish": {"results": [{"quantity": "range", "value": value, "unit": "m", "from": step}], "check": ""}}


def test_a_run_with_half_the_drag_is_sent_back():
    state, seen = _real_run([{"calls": [SCRIPT, _flight("n2", 0.003502)]}, _finish(115.357, "n2"),
                             {"calls": [_flight("n3", 0.0069651)]}, _finish(92.24, "n3")], BALL)
    assert "n2 uses kd = 0.003502, but n1 has kd = 0.0069" in seen[2] and "Work this constant out" in seen[2]
    record = state.artifacts["engineering_loop"]
    assert record["results"][0]["value"] == 92.24
    assert record["constants"] == []  # the script gives the value that n3 uses


def _step(name, tool, parameters=None, result=None):
    node = PlanNode(id=name, tool=tool, args={"parameters": parameters or {}})
    node.status = "done"
    return node, ToolResult(success=True, tool_name=tool, data={"result": result} if result else {})


@pytest.mark.parametrize("steps, sources, found", [
    ([("a", "dynamis_simulate_ode", {"k": 2.0}), ("b", "dynamis_simulate_ode", {"k": 1.0})], {"b"}, 1),
    ([("a", "dynamis_simulate_ode", {"k": 2.0}), ("b", "dynamis_simulate_ode", {"k": 1.0})], {"a", "b"}, 0),  # two cases of the question
    ([("a", "calcula_run_python", None, {"k": 2.0}), ("b", "dynamis_simulate_ode", {"k": 2.0001})], {"b"}, 0),  # rounded
    ([("a", "calcula_run_python", None, {"k": 2000.0}), ("b", "dynamis_simulate_ode", {"k": 2.0})], {"b"}, 0),  # another unit
    ([("a", "calcula_run_python", None, {"k": -2.0}), ("b", "dynamis_simulate_ode", {"k": 2.0})], {"b"}, 1),
    ([("a", "calcula_run_python", None, {"k": 2.0}), ("c", "dynamis_simulate_ode", {"k": 1.0}), ("b", "dynamis_simulate_ode", {"k": 2.0})], {"b"}, 0),
    ([("a", "calcula_run_python", None, {"q": 3.0}), ("b", "dynamis_simulate_ode", {"k": 2.0})], {"b"}, 0),
])
def test_which_values_disagree(steps, sources, found):
    made = [_step(*s) for s in steps]
    assert len(two_values([n for n, _ in made], {n.id: r for n, r in made}, sources)) == found
