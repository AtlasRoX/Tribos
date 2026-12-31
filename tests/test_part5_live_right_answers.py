r"""Three right answers of the live questions that a check had called wrong, each with a wrong neighbour."""

from __future__ import annotations

import pytest

from tribos.dynamis.engine import dynamis_simulate_ode
from tribos.tools.registry import ToolResult
from tribos.verify.math_claims import audit_answer
from tribos.verify.run_claims import states_confirmed_results
from tribos.verify.verifier import _ARGUMENT_LIST, TribosVerifier

BEAM = "A steel beam rests on a pin at A and a roller at B (x = 6 m). E = 200 GPa and I = 8.0e-5 m^4. Find the deflection in mm."


@pytest.mark.parametrize("unit", [r"\text{N m}^2", r"\text{N m}^{2}", r"\mathrm{N\,m}^2", r"\text{N·m}^2"])
def test_a_power_behind_two_units_belongs_to_the_last(unit):
    line = r"$$EI = (200\times 10^9\ \text{Pa})(8.0\times 10^{-5}\ \text{m}^4)=%s\times 10^6\ " + unit + "$$"
    assert not audit_answer(line % "16.0", query=BEAM).failed
    assert audit_answer(line % "26.0", query=BEAM).failed


@pytest.mark.parametrize(("before", "is_argument"), [
    (r"\int_0^{0.9}\frac{\mathrm{d}X}{k(", True), (r"k_{1}(", True), ("H(x, ", True), ("at the exit ", False), ("temperature (", False),
])
def test_the_name_in_a_bracket_behind_a_function_has_no_value_there(before, is_argument):
    assert bool(_ARGUMENT_LIST.search(before)) is is_argument


HEATING = {"d": ToolResult(success=True, tool_name="dynamis_simulate_ode", data=dynamis_simulate_ode(
    {"T": "k*(Tm - T)"}, {"T": 350.0}, (0, 2.3), parameters={"k": 1.0, "Tm": 362.5}, units={"t": "min", "T": "K", "k": "1/min", "Tm": "K"}))}


@pytest.mark.parametrize(("text", "failed"), [
    (r"$$t = \int_0^{0.9}\frac{\mathrm{d}X}{k(T(X))(1-X)}.$$", 0), ("The final temperature T = 340 K.", 1), ("k(T(X)) grows, T = 340 K.", 1),
])
def test_the_temperature_inside_a_rate_constant(text, failed):
    assert TribosVerifier()._check_simulation_values(text, HEATING, [], [], [], "Find the time in minutes.")[1] == failed


def test_a_sentence_that_repeats_a_confirmed_result():
    rows = [{"quantity": "(a)", "value": 92.2412, "unit": "m"}, {"quantity": "(c)", "value": 24.2286, "unit": "m/s"}]
    run = {"s": ToolResult(success=True, tool_name="engineering_loop", data={"confirmed_results": rows})}
    assert states_confirmed_results("The $x$ value when the trajectory returns to $y=0$ is about 92.24 m.", run)
    assert not states_confirmed_results("The $x$ value when the trajectory returns to $y=0$ is about 93.24 m.", run)
    assert not states_confirmed_results("The range is 92.24 m and the speed is 25.0 m/s.", run)
    assert not states_confirmed_results("The range is 92.24 m/s.", run)
    assert not states_confirmed_results("The body returns to y = 0.", run)


def test_the_moment_of_a_run_is_no_result_to_confirm():
    """Two right values of a rocket question were marked as unsupported on 2026-12-30, because "t = 20 s" is no result."""
    rows = [{"quantity": "h", "value": 6025.7299, "unit": "m"}, {"quantity": "v", "value": 577.744, "unit": "m/s"}]
    run = {"loop": ToolResult(success=True, tool_name="engineering_loop", data={"confirmed_results": rows}),
           "burn": ToolResult(success=True, tool_name="dynamis_simulate_ode", data={"units": {"t": "s"}, "t_span": [0.0, 20.0]})}
    assert states_confirmed_results("Integration to $t=20$ s gives $h=6025.73$ m, i.e. about 6026 m.", run)
    assert states_confirmed_results(r"At $t = 20\ \mathrm{s}$ the speed is 577.7 m/s.", run)
    assert not states_confirmed_results("At $t=20$ s the altitude is 6126 m.", run)
    assert not states_confirmed_results("At $t=21$ s the altitude is 6026 m.", run)


def test_the_length_of_a_run_is_no_result_to_confirm():
    run = {"n1": ToolResult(success=True, tool_name="dynamis_simulate_ode", data={"units": {"t": "s"}, "t_span": [0.0, 7200.0]})}
    assert states_confirmed_results("Integration to 7200 s gives essentially complete conversion and a single temperature peak", run)
    assert not states_confirmed_results("Integration to 3600 s gives a single temperature peak", run)
    assert not states_confirmed_results("Integration to 7200 s gives a peak of 377 K", run)
    assert not states_confirmed_results("The reaction needs 7200 s to finish", run)
