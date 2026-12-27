r"""The live run of 2026-12-27 on a baseball with drag. A script gave the reduction of the range as 71.79 % beside the two ranges
that give 43.89 %. Its second run repeated the number, so it was handed to the writer as a confirmed final result. In the same
run four statements of a right draft were reported as wrong: the rates $\dot x(0) = 45\,\cos 35^\circ$ were read as positions,
and the definitions of the impact speed and angle as equations of motion."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tribos.agents.orchestration import codeact_stage as stage
from tribos.harness.engineering_gates import review_finish
from tribos.harness.result_consistency import against_session, changes_that_do_not_follow
from tribos.tools.registry import ToolResult
from tribos.verify.run_claims import confirmed_values
from tribos.verify.run_equations import other_equations
from tribos.verify.verifier import TribosVerifier

PERCENT = "percentage by which drag reduces range"
VALUES = [("terminal speed", 39.2785, "m/s"), ("maximum height above ground", 25.2185, "m"), ("time of maximum height", 2.06798, "s"),
          ("flight time", 4.47032, "s"), ("horizontal range", 109.635, "m"), ("impact speed", 25.9266, "m/s"),
          ("impact angle below horizontal", 49.515, "deg"), ("range without drag", 195.391, "m")]


def rows(percent=71.7914):
    return [{"quantity": n, "value": v, "unit": u, "from": "n3"} for n, v, u in [*VALUES, (PERCENT, percent, "%")]]


PRINTED = """Terminal speed: 39.2785 m/s
Maximum height: 25.2185 m at t = 2.0680 s
Flight time: 4.4703 s
Horizontal range with drag: 109.635 m
Impact speed = 25.927 m/s
Range without drag: 195.391 m
Range reduction by drag (%): 43.889
"""


def cells(text=PRINTED):
    return [{"code": "print(1)", "status": "ok", "stdout": text}]


# A percentage and the two values it compares ---------------------------------------------------------------------------
def test_a_percentage_that_its_own_values_do_not_give_is_found():
    [(name, wrong)] = changes_that_do_not_follow(rows())
    assert name == PERCENT and "109.635 m" in wrong and "195.391 m" in wrong and "43.89 %" in wrong


@pytest.mark.parametrize("percent", [43.8892, 43.9, 78.22, -43.89])
def test_a_percentage_of_either_value_follows(percent):
    assert changes_that_do_not_follow(rows(percent)) == []


@pytest.mark.parametrize("others", [
    [("flight time", 4.47, "s"), ("time of maximum height", 2.07, "s")],  # neither is the case without the change
    [("range at sea level", 109.6, "m"), ("range without drag", 195.4, "m"), ("range at altitude", 120.0, "m")],
    [("range without drag", 195.4, "m")],
    [("range with drag", 109.6, "m"), ("range without drag", 0.1954, "km")],
])
def test_an_unclear_comparison_says_nothing(others):
    listed = [{"quantity": n, "value": v, "unit": u} for n, v, u in others]
    assert changes_that_do_not_follow([*listed, {"quantity": "percentage increase in flight time and range", "value": 12.0, "unit": "%"}]) == []


def test_a_finish_with_such_a_percentage_is_sent_back_and_the_number_is_not_handed_over():
    output = " ".join(str(r["value"]) for r in rows())
    steps = {"n3": ("calcula_run_python", {"stdout": output}), "n4": ("dynamis_simulate_ode", {"stdout": output})}
    review = review_finish({"results": rows(), "check": "n4"}, steps, simulation=True)
    assert any("does not follow" in p for p in review.problems) and review.unconfirmed == [PERCENT]
    assert [r["quantity"] for r in review.results] == [n for n, _v, _u in VALUES]
    steps = {k: (t, {"stdout": output.replace("71.7914", "43.8892")}) for k, (t, _d) in steps.items()}
    assert review_finish({"results": rows(43.8892), "check": "n4"}, steps, simulation=True).problems == []


# The two solutions of one run ------------------------------------------------------------------------------------------
def test_the_python_session_contradicts_a_result():
    found = against_session(rows(), cells())
    assert [(d["quantity"], d["session"]) for d in found["differ"]] == [(PERCENT, "43.889 %")]
    assert against_session(rows(43.8892), cells())["differ"] == []


@pytest.mark.parametrize("text", ["Range reduction by drag (%): 43.889", "Mass: 0.145 kg\nArea: 0.0043 m^2", "", PRINTED.replace("(%)", "")])
def test_a_session_about_something_else_or_without_a_unit_contradicts_nothing(text):
    found = against_session(rows(), cells(text))
    assert found is None or found["differ"] == []


def _run(percent):
    said = []

    async def emit(step, title, text="", **_):
        said.append((step, title, text))

    handed = ToolResult(success=True, tool_name="engineering_loop", data={"confirmed_results": rows(percent)})
    return SimpleNamespace(tool_results={"s": handed}, execution_artifacts={"engineering_loop": {"simulation": True, "answered": True}},
                           agent_state=None, emit=emit), said


def test_the_writer_is_not_told_to_state_a_contradicted_value():
    run, said = _run(71.7914)
    assert (PERCENT, 71.7914, "%") in confirmed_values(run.tool_results)
    asyncio.run(stage._compare_with_loop(run, {"cells": cells(), "stopped": "final answer"}))
    _computed, second = stage.simulation_note(run)
    assert second.startswith("TWO SOLUTIONS DIFFER") and "43.889 %" in second
    assert [n for n, _v, _u in confirmed_values(run.tool_results)] == [n for n, _v, _u in VALUES] and not stage.nothing_left_to_work_out(run)
    assert said[0][1] == "The two solutions differ" and "71.7914 %" in said[0][2]


def test_two_solutions_that_agree_are_reported_and_change_nothing():
    run, said = _run(43.8892)
    asyncio.run(stage._compare_with_loop(run, {"cells": cells(), "stopped": "final answer"}))
    assert len(confirmed_values(run.tool_results)) == 9 and stage.nothing_left_to_work_out(run)
    assert said[0][1] == "Compared the two solutions" and "of 9 results" in said[0][2]


# Right statements of the draft -----------------------------------------------------------------------------------------
RHS = {"x": "vx", "y": "vy", "vx": "-k*vx*sqrt(vx**2+vy**2)", "vy": "-g-k*vy*sqrt(vx**2+vy**2)"}
SOLVED = {"e": ToolResult(success=True, tool_name="engineering_loop",
                          data={"equations": [{"step": "n1", "rhs": RHS, "parameters": {"k": 0.00635857, "g": 9.81}}]})}
MOTION = r"$$\ddot x=-k\dot x\sqrt{\dot x^2+\dot y^2},\qquad \ddot y=-g-k\dot y\sqrt{\dot x^2+\dot y^2}.$$"
IMPACT = r"""

At impact $v_{\mathrm{impact}} = \sqrt{\dot x^{2}+\dot y^{2}} = 25.93\ \text{m/s}$ and
$\theta_{\mathrm{impact}} = \tan^{-1}\left(\frac{|\dot y|}{\dot x}\right) = 49.5^\circ$."""


def test_the_definition_of_a_value_at_one_moment_is_no_equation_of_motion():
    assert other_equations(MOTION + IMPACT, SOLVED) == []


def test_a_wrong_equation_of_motion_is_still_reported():
    [found] = other_equations(MOTION.replace("=-g-k", "=-g+k") + IMPACT, SOLVED)
    assert found["kind"] == "equation" and "ddot y" in found["stated"]


SIMULATED = {"d": ToolResult(success=True, tool_name="dynamis_simulate_ode", data={
    "final": {"x": 109.635, "y": 0.0}, "summary": {"x": {"min": 0, "max": 109.635}, "y": {"min": 0, "max": 25.2185}},
    "time": [0, 4.47], "trajectories": {"x": [0, 109.635], "y": [1.0, 0.0]}, "states": ["x", "y"]})}


def _values(text):
    claims, defects = [], []
    return TribosVerifier()._check_simulation_values(text, SIMULATED, claims, defects, [])


@pytest.mark.parametrize("text", [r"$\dot y(0) = 45\,\sin 35^\circ$", r"$\dot{y}(0) = 45$ m/s", r"$\ddot y = 45$", r"$\dot x(0) = 45$ m/s",
                                  r"$y(0) = 45\,\sin 35^\circ$"])
def test_a_rate_or_a_factor_is_not_a_position(text):
    assert _values(text) == (0, 0)


def test_a_wrong_position_is_still_reported():
    assert _values("The largest height is $y = 45$ m.") == (0, 1) and _values("At the end $x = 109.635$ m.") == (1, 0)
