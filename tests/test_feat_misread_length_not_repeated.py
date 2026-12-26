"""The live plate run of 2026-12-26 on 86178a0: the loop computed 159.58 °C with the length as given, the model computed five more
times with the misread one and finished from its own script. That script had no second calculation of its own, so 82.16 °C
went out in a box, for 118,865 tokens."""

from __future__ import annotations

import pytest

from tests.test_feat_length_as_given import BOTH_FACES, CALL, HALF, PLATE, WRONG, _checked, _finish, _real_run
from tests.test_feat_simulation_checked_twice import _handed
from tribos.agentic.engineering_loop import EngineeringLoopPhase
from tribos.agentic.plan_graph import PlanNode
from tribos.dynamis.pde import solve_pde
from tribos.harness.engineering_gates import numbers_in, trace
from tribos.tools.registry import ToolResult
from tribos.verify.run_claims import value_as_given

SERIES = """import math
L, alpha, h, k, t = {L}, 3.5e-6, 450.0, 12.0, 300.0
Bi = h * L / k
lo, hi = 1e-9, math.pi / 2 - 1e-9
for _ in range(200):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if mid * math.tan(mid) < Bi else (lo, mid)
C = 4 * math.sin(lo) / (2 * lo + math.sin(2 * lo))
result = {{"Tmid": 35 + 205 * C * math.exp(-lo ** 2 * alpha * t / L ** 2)}}
"""


def _script(length, step):
    return {"id": step, "tool": "calcula_run_python", "args": {"code": SERIES.format(L=length)}, "purpose": "the series solution"}


def _nodes(state):
    return [n["id"] for n in state.artifacts["agent_plan"]["nodes"]]


def test_the_misread_length_is_not_computed_with_again():
    state, seen = _real_run([CALL, {"calls": [_script("0.02", "n3")]}, _finish(159.58, "n2")])
    assert _nodes(state) == ["n1", "n2"]
    assert "n3: NOT RUN: it uses 0.02 m again" in seen[2] and "n2 is the calculation with 0.04 m" in seen[2]
    assert "quote them" in seen[2]  # the reason is not cut off
    assert _handed(state)["confirmed_results"][0]["value"] == 159.58


def test_a_calculation_with_the_length_as_given_still_runs():
    state, _seen = _real_run([CALL, {"calls": [_script("0.02", "n3"), _script("0.04", "n4")]}, _finish(159.58, "n2")])
    assert _nodes(state) == ["n1", "n2", "n4"]


def test_nothing_is_held_back_where_the_half_may_be_right():
    calls = [_script("0.02", "n3")]
    assert EngineeringLoopPhase._hold_back(BOTH_FACES, calls, {"n1": "n2"}) == (calls, [])
    assert EngineeringLoopPhase._hold_back(PLATE, calls, {}) == (calls, [])


def test_a_misread_length_is_computed_again_in_a_later_turn_too():
    # The first turn leaves out numbers of the question, which used up the only look at the inputs.
    first = {"calls": [{"id": "n1", "tool": "calcula_run_python", "args": {"code": "result = {'Tdiff': 240 - 35}"}, "purpose": ""}]}
    state, seen = _real_run([first, {"calls": [{**CALL["calls"][0], "id": "n2"}]}, _finish(159.58, "n3")])
    assert "n3 is the same calculation, run for you with 0.04 m" in seen[2]


@pytest.fixture(scope="module")
def from_a_script():
    """Three misread calculations in one turn, of which two are computed again. The finish names the third."""
    other = _script("0.02", "n3")
    other["args"] = {"code": other["args"]["code"].replace("200", "100")}
    state, _ = _real_run([{"calls": [CALL["calls"][0], _script("0.02", "n2"), other]}, *[_finish(82.16, "n3")] * 3])
    return state


def test_the_value_is_compared_whichever_step_it_comes_from(from_a_script):
    record = from_a_script.artifacts["engineering_loop"]
    assert _nodes(from_a_script) == ["n1", "n2", "n3", "n4", "n5"] and record["results"][0]["from"] == "n3"
    given = value_as_given(from_a_script.tool_results)
    assert given["value"] == pytest.approx(159.58, abs=0.01) and given["step"] in ("n4", "n5") and given["words"]


def test_such_an_answer_stays_open(from_a_script):
    text, record = _checked(from_a_script, WRONG)
    assert text.startswith("**The result is open") and "159.58" in text and "\\boxed" not in text and record["state"] == "differs"


def test_another_value_is_not_compared():
    nodes = [PlanNode(id="n1", tool="dynamis_solve_pde", args=HALF), PlanNode(id="n7", tool="calcula_run_python", args={"code": "L = 0.02"})]
    results = {"n1": ToolResult(success=True, tool_name="t", data={"Tmid": 82.16}), "n2": ToolResult(success=True, tool_name="t", data={"Tmid": 159.58})}
    values = [EngineeringLoopPhase._value_as_given(PLATE, _finish(v, "n7")["finish"], nodes, results, {"n1": "n2"}) for v in (82.16, 12.5)]
    assert values[0]["value"] == pytest.approx(159.58) and values[1] == {}


def test_the_probed_value_is_found_behind_a_large_field():
    data = solve_pde(**{**HALF, "num_points": 201, "num_times": 101})
    assert len(list(numbers_in(data["snapshots"]))) > 4000
    assert trace(82.16, "°C", data) is None and trace(500.0, "°C", data)
