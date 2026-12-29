"""Regression tests of the solvers: textbook problems with known answers that came out wrong, unread or unchecked."""

from __future__ import annotations

import asyncio
import math
import time

import pytest

from tribos.axiom.agent import solve_math_problem
from tribos.axiom.analysis import axiom_nintegrate, axiom_optimize, axiom_vector_calculus
from tribos.axiom.engine import axiom_calculus, axiom_dsolve, axiom_linalg, axiom_solve
from tribos.dynamis.engine import dynamis_equilibrium, dynamis_optimize, dynamis_simulate_ode
from tribos.dynamis.pde import solve_pde
from tribos.engcalc import run_calculator
from tribos.physis.uncertainty import propagate_uncertainty
from tribos.physis.units import check_dimensional_homogeneity, convert_units, get_unit_registry


def _final(run: dict, state: str) -> float:
    return run["summary"][state]["final"]


def _values(run: dict) -> dict[str, float]:
    return {r["name"]: r["value"] for r in run["results"]}


# -- Differential equations ----------------------------------------------------------------------------------------


def test_a_state_far_below_one_is_integrated_to_its_own_size() -> None:
    charge = dynamis_simulate_ode(rhs={"q": "(V-q/C)/R"}, initial_state={"q": 0}, parameters={"V": 5, "R": 1000, "C": 1e-12}, t_span=(0, 5e-9))
    assert _final(charge, "q") == pytest.approx(5e-12 * (1 - math.exp(-5)), rel=1e-4)
    decay = dynamis_simulate_ode(rhs={"y": "-y"}, initial_state={"y": 1e-12}, t_span=(0, 5))
    assert _final(decay, "y") == pytest.approx(1e-12 * math.exp(-5), rel=1e-4)


@pytest.mark.parametrize("force", ["(1000 if 50<t<50.01 else 0)", "1000*(Heaviside(t-50)-Heaviside(t-50.01))"])
def test_a_short_pulse_is_not_stepped_over(force: str) -> None:
    run = dynamis_simulate_ode(rhs={"v": f"{force} - 10*v"}, initial_state={"v": 0}, t_span=(0, 100))
    assert run["extrema"]["v"]["dense_max"] == pytest.approx(100 * (1 - math.exp(-0.1)), rel=1e-3)


def test_a_tank_that_runs_empty_gives_the_time_it_is_empty() -> None:
    run = dynamis_simulate_ode(rhs={"h": "-0.1*sqrt(h)"}, initial_state={"h": 1}, t_span=(0, 30), stop_when="h")
    assert run["stopped"]["t"] == pytest.approx(20.0, rel=1e-4)


@pytest.mark.parametrize("condition", ["T=40", "T == 40", "T <= 40", "T - 40"])
def test_a_stop_condition_may_be_written_as_an_equation(condition: str) -> None:
    run = dynamis_simulate_ode(rhs={"T": "-0.1*(T-20)"}, initial_state={"T": 90}, t_span=(0, 60), stop_when=condition)
    assert run["stopped"]["t"] == pytest.approx(10 * math.log(3.5), rel=1e-5)


def test_a_decay_constant_may_be_called_lambda() -> None:
    run = dynamis_simulate_ode(rhs={"N": "-lambda*N"}, initial_state={"N": 1}, parameters={"lambda": 1}, t_span=(0, 1))
    assert _final(run, "N") == pytest.approx(math.exp(-1), rel=1e-5)


def test_an_equilibrium_of_equations_in_time_says_why_there_is_none() -> None:
    with pytest.raises(ValueError, match="depends on the time t"):
        dynamis_equilibrium({"x": "t-x"}, {"x": 3})


# -- Optimisation --------------------------------------------------------------------------------------------------


def test_a_flat_start_or_a_local_minimum_is_not_reported_as_the_answer() -> None:
    assert dynamis_optimize("x^4-3*x^2", ["x"])["optimal_value"] == pytest.approx(-2.25, rel=1e-6)
    assert dynamis_optimize("cos(x)", ["x"], bounds={"x": (-6, 6)})["optimal_value"] == pytest.approx(-1.0, rel=1e-6)


def test_an_objective_without_a_minimum_is_not_verified() -> None:
    run = dynamis_optimize("x^3", ["x"])
    assert not run["verified"] and not run["converged"]


def test_a_constraint_in_pascal_is_met() -> None:
    run = dynamis_optimize("7850*b*h*2", ["b", "h"], bounds={"b": (0.01, 0.2), "h": (0.01, 0.4)},
                           constraints=[{"type": "ineq", "expr": "6*10000/(b*h^2)<=1e8"}, {"type": "ineq", "expr": "h<=3*b"}])
    b, h = run["optimal_point"]["b"], run["optimal_point"]["h"]
    assert run["verified"] and h == pytest.approx(0.0018 ** (1 / 3), rel=1e-3) and b == pytest.approx(h / 3, rel=1e-3)


def test_a_pole_outside_the_interval_does_not_make_the_minimum_infinite() -> None:
    run = axiom_optimize("x+1/x", lower="0", upper="oo")
    assert run["minimum"]["numeric"] == pytest.approx(2.0)
    assert run["maximum"]["approached_at"] == ["0", "oo"]


# -- Equations -----------------------------------------------------------------------------------------------------


def test_current_and_youngs_modulus_are_quantities_not_constants() -> None:
    assert axiom_solve("V=I*R", "R")["solutions"] == [{"R": "V/I"}]
    assert axiom_solve("sigma=E*eps", "eps")["solutions"] == [{"eps": "sigma/E"}]
    beam = axiom_dsolve("E*I*v''(x) = -P*x", "v")
    assert "exp(" not in str(beam["solution"]) and "E*I" in str(beam["solution"]).replace("I*E", "E*I")


@pytest.mark.parametrize(("question", "answer"), [
    ("Solve V = I*R for R", {"R": "V/I"}), ("Solve sigma = E*eps for eps", {"eps": "sigma/E"}), ("Solve P = pi^2*E*I/L^2 for I", {"I": "L**2*P/(pi**2*E)"}),
    ("Solve Q = m*c*dT for dT", {"dT": "Q/(c*m)"}),
])
def test_a_formula_question_is_answered_for_the_quantity_it_names(question: str, answer: dict[str, str]) -> None:
    run = asyncio.run(solve_math_problem(question))
    assert run.status == "verified" and run.answer["solutions"] == [answer]
    assert "exp" not in run.answer["set_text"] and "i" not in run.answer["set_text"].replace("sigma", "").replace("pi", "")


def test_a_formula_without_a_named_unknown_is_not_read_as_one_side_of_it() -> None:
    assert asyncio.run(solve_math_problem("What is the solution of sigma = E*eps")).answer["text"] != "sigma = 0"


def test_a_quintic_is_solved_in_seconds_with_numbers() -> None:
    started = time.monotonic()
    run = axiom_solve("x^5-x-1=0", "x")
    assert time.monotonic() - started < 20
    real = [float(s["x"]) for s in run["numeric_solutions"] if "I" not in s["x"]]
    assert run["verified"] and real == [pytest.approx(1.1673039782614187)]


def test_an_equation_with_an_absolute_value_is_solved() -> None:
    assert {s["x"] for s in axiom_solve("Abs(x-3)=5", "x")["solutions"]} == {"-2", "8"}


def test_an_equation_without_a_closed_form_names_the_numerical_tools() -> None:
    with pytest.raises((ValueError, NotImplementedError), match="axiom_nsolve|dynamis_root_find"):
        axiom_solve("x*tan(x)=exp(-x)+x^3", "x")


def test_a_pendulum_is_refused_at_once() -> None:
    started = time.monotonic()
    with pytest.raises((ValueError, NotImplementedError), match="dynamis_simulate_ode"):
        axiom_dsolve("theta''(t) + 9.81*sin(theta(t)) = 0", "theta(t)")
    assert time.monotonic() - started < 20


def test_eigenvalues_of_a_four_by_four_matrix_come_at_once() -> None:
    started = time.monotonic()
    run = axiom_linalg([[4, 1, 0, 2], [1, 3, 1, 0], [0, 1, 2, 1], [2, 0, 1, 7]], "eigen")
    assert run["verified"] and time.monotonic() - started < 20


def test_a_matrix_of_decimals_is_verified() -> None:
    assert axiom_linalg([["0.1", "0.2"], ["0.3", "0.7"]], "inv")["verified"]


# -- Calculus ------------------------------------------------------------------------------------------------------


def test_the_only_variable_of_an_expression_is_differentiated() -> None:
    run = axiom_calculus("t^2*sin(t)", "diff")
    assert run["result"] == "t**2*cos(t) + 2*t*sin(t)"


def test_two_names_without_a_stated_variable_are_asked_for() -> None:
    with pytest.raises(ValueError, match="variable"):
        axiom_calculus("a*t^2", "diff")


@pytest.mark.parametrize(("integrand", "low", "high", "exact"), [
    ("1/sqrt(x)", "0", "1", 2.0),
    ("log(x)/sqrt(x)", "0", "1", -4.0),
    ("sin(x)/x", "0", "oo", math.pi / 2),
    ("exp(-(x-50)^2*1000)", "0", "100", math.sqrt(math.pi / 1000)),
])
def test_hard_textbook_integrals_are_right_and_verified(integrand: str, low: str, high: str, exact: float) -> None:
    run = axiom_nintegrate(integrand, low, high)
    assert run["value"] == pytest.approx(exact, rel=1e-8) and run["verified"]


def test_an_integral_over_a_pole_does_not_converge() -> None:
    assert "does not converge" in axiom_calculus("1/x", "integrate", variable="x", lower="-1", upper="1")["verification"]
    for integrand, low, high in (("1/x", "0", "1"), ("1/x", "-1", "1"), ("1/(x-0.3)^2", "0", "1"), ("tan(x)", "0", "pi/2")):
        with pytest.raises(ValueError, match="does not converge"):
            axiom_nintegrate(integrand, low, high)


def test_the_curl_of_a_plane_field() -> None:
    assert axiom_vector_calculus("curl", components=["-y", "x"], variables=["x", "y"])["result"] == ["0", "0", "2"]


# -- Units and uncertainty -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("written", "meant"), [
    ("m3/h", "m**3/hour"), ("cm4", "cm**4"), ("W/m2K", "W/(m**2*K)"), ("W/m^2-K", "W/(m**2*K)"), ("W/mK", "W/(m*K)"), ("J/kgK", "J/(kg*K)"),
    ("kJ/kg.K", "kJ/(kg*K)"), ("J/molK", "J/(mol*K)"), ("W m-2 K-1", "W/(m**2*K)"), ("Nm", "N*m"), ("kNm", "kN*m"), ("Nmm", "N*mm"),
    ("ft-lb", "ft*lbf"), ("lb-ft", "ft*lbf"), ("gpm", "gallon/minute"), ("cfm", "ft**3/minute"), ("RPM", "rpm"), ("lbm/ft3", "lb/ft**3"),
    ("deg C", "degC"),
])
def test_units_are_read_as_engineers_write_them(written: str, meant: str) -> None:
    registry = get_unit_registry()
    read, expected = (registry.Quantity(1.0, u).to_base_units() for u in (written, meant))
    assert read.units == expected.units and read.magnitude == pytest.approx(expected.magnitude)


def test_names_with_digits_that_are_no_powers_stay_as_they_are() -> None:
    registry = get_unit_registry()
    assert registry.Quantity(1.0, "mmH2O").to("Pa").magnitude == pytest.approx(9.80665)
    assert registry.Quantity("2e-3 m").magnitude == pytest.approx(0.002)


@pytest.mark.parametrize(("value", "source", "target", "expected"), [
    (3000, "rpm", "Hz", 50.0), (50, "Hz", "rpm", 3000.0), (50, "Hz", "rad/s", 100 * math.pi), (3000, "rpm", "rad/s", 100 * math.pi),
    (212, "F", "C", 100.0), (100, "C", "K", 373.15), (5, "1/s", "Hz", 5.0),
])
def test_speeds_frequencies_and_temperatures_convert(value: float, source: str, target: str, expected: float) -> None:
    run = convert_units(value, source, target)
    assert run["compatible"] and run["converted_value"] == pytest.approx(expected)


def test_a_power_without_a_sign_is_checked_in_an_equation() -> None:
    assert check_dimensional_homogeneity("N/m2 = kg/(m*s^2)")["equation_homogeneous"]


def test_the_uncertainty_of_a_beam_deflection_with_e_and_i() -> None:
    run = propagate_uncertainty("F*L**3/(48*E*I)", {
        "F": {"value": 1000, "uncertainty": 10, "unit": "N"}, "L": {"value": 2, "unit": "m"},
        "E": {"value": 200e9, "uncertainty": 5e9, "unit": "Pa"}, "I": {"value": 8.33, "unit": "cm4"}}, method="linear")
    assert run["nominal_value"] == pytest.approx(8000 / (48 * 200e9 * 8.33e-8), rel=1e-9)
    assert run["standard_uncertainty"] == pytest.approx(run["nominal_value"] * math.hypot(0.01, 0.025), rel=1e-9)
    assert run["unit"] == "meter"


# -- Engineering calculators ---------------------------------------------------------------------------------------

_BEAM = {"length": "2 m", "elastic_modulus": "200 GPa", "second_moment_of_area": "1e-6 m^4"}
_PL3, _WL4 = 10e3 * 8 / 2e5, 5e3 * 16 / 2e5  # P L^3 / (E I) and w L^4 / (E I)


@pytest.mark.parametrize(("support", "deflection", "moment"), [
    ("fixed-fixed", _PL3 / 192, 10e3 * 2 / 8), ("fixed at both ends", _PL3 / 192, 10e3 * 2 / 8),
    ("propped cantilever", _PL3 / (48 * math.sqrt(5)), 3 * 10e3 * 2 / 16), ("fixed", _PL3 / 3, 10e3 * 2),
    ("simply supported", _PL3 / 48, 10e3 * 2 / 4),
])
def test_a_beam_held_at_both_ends_is_not_a_cantilever(support: str, deflection: float, moment: float) -> None:
    got = _values(run_calculator("beam", {**_BEAM, "support": support, "point_load": "10 kN"}))
    assert got["max_deflection"] == pytest.approx(deflection) and got["max_bending_moment"] == pytest.approx(moment)


@pytest.mark.parametrize(("support", "factor", "moment"), [("fixed_fixed", 1 / 384, 1 / 12), ("propped_cantilever", 0.00541612, 1 / 8)])
def test_a_uniform_load_on_a_beam_held_at_an_end(support: str, factor: float, moment: float) -> None:
    got = _values(run_calculator("beam", {**_BEAM, "support": support, "load": "udl", "distributed_load": "5 kN/m"}))
    assert got["max_deflection"] == pytest.approx(_WL4 * factor, rel=1e-5) and got["max_bending_moment"] == pytest.approx(5e3 * 4 * moment)


def test_a_point_load_and_a_distributed_load_act_together() -> None:
    got = _values(run_calculator("beam", {**_BEAM, "point_load": "10 kN", "distributed_load": "5 kN/m"}))
    assert got["max_deflection"] == pytest.approx(_PL3 / 48 + 5 * _WL4 / 384) and got["max_bending_moment"] == pytest.approx(7500)


def test_a_beam_with_only_a_distributed_load() -> None:
    got = _values(run_calculator("beam", {**_BEAM, "distributed_load": "5 kN/m"}))
    assert got["max_deflection"] == pytest.approx(5 * _WL4 / 384)


def test_a_rectangular_column_buckles_about_its_weaker_axis() -> None:
    size = {"length": "3 m", "elastic_modulus": "200 GPa", "yield_strength": "250 MPa"}
    for sides in ({"width": "50 mm", "height": "100 mm"}, {"width": "100 mm", "height": "50 mm"}):
        load = _values(run_calculator("column_buckling", {**size, **sides}))["critical_load"]
        assert load == pytest.approx(math.pi**2 * 200e9 * (0.1 * 0.05**3 / 12) / 9)


def test_the_euler_load_needs_no_yield_strength() -> None:
    run = run_calculator("column_buckling", {"length": "3 m", "elastic_modulus": "200 GPa", "second_moment_of_area": "1e-6 m^4"})
    assert _values(run)["critical_load"] == pytest.approx(math.pi**2 * 2e5 / 9)
    assert any("Euler load" in w for w in run["warnings"])


# -- Partial differential equations --------------------------------------------------------------------------------


def test_a_wave_that_passes_through_zero_is_converged() -> None:
    run = solve_pde(equation="wave", parameters={"c": 1}, initial_condition="sin(pi*x)", t_span=(0, 0.5))
    assert run["convergence"]["converged"] and run["convergence"]["relative_error"] < 1e-3


def test_a_plate_with_one_hot_edge_is_converged_away_from_the_corners() -> None:
    run = solve_pde(equation="laplace", domain=[(0, 1), (0, 1)], boundary_values={"y1": 100}, probe_at=[(0.5, 0.5)])  # the default grid
    assert run["probes"][0]["values"][-1] == pytest.approx(25.0, rel=1e-6)
    assert run["convergence"]["converged"] and "corner" in run["convergence"]["note"]


def test_a_diffusivity_that_was_not_given_is_named() -> None:
    run = solve_pde(equation="heat", initial_condition="sin(pi*x)", t_span=(0, 0.1))
    assert any("alpha = 1" in w for w in run["warnings"])


def test_a_grid_over_the_cap_names_the_largest_one() -> None:
    with pytest.raises(ValueError, match="at most 80"):
        solve_pde(equation="laplace", domain=[(0, 1), (0, 1)], num_points=200)
