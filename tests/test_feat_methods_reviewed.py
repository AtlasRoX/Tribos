"""What reviewers found on the integration methods, their choice and their second run. Each finding has a test here that failed
before its repair; the others keep a repair from going too far."""

from __future__ import annotations

import math
import threading
import time

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import solve_ivp

from tribos.dynamis.choice import after_failure, choose
from tribos.dynamis.engine import FiniteTimeBlowUp, dynamis_simulate_ode
from tribos.dynamis.methods import all_methods
from tribos.dynamis.pieces import lsoda_turn
from tribos.harness.engineering_gates import flags
from tribos.verify.run_claims import unrun_calculations

METHODS = all_methods()


def ode(rhs, start, end, method="RK45", *, begin=0.0, **more):
    return dynamis_simulate_ode(rhs=rhs, initial_state=start, t_span=(begin, end), method=method, **more)


def picked(rhs, start, end, asked="auto", *, begin=0.0):
    return choose(rhs, list(rhs), {}, start, (begin, end), asked=asked)


# --- Fixed implicit steps: the right root --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("rate", "power", "start", "end", "steps"), [
    (1e-10, 2, 1e20, 10, 100), (5.67e-8, 4, 1e6, 1000, 10), (1.0, 2, 1.0, 1e9, 3), (1.0, 3, 1.0, 1e15, 2)])
def test_backward_euler_solves_its_equation_in_a_very_fast_decay(rate, power, start, end, steps):
    run = METHODS["BackwardEuler"].fixed(lambda t, y: -rate * y**power, [start], (0, end), num_steps=steps)
    h = end / steps
    before, after = run.y[0, :-1], run.y[0, 1:]
    assert (after > 0).all() and (after < before).all()
    assert after + h * rate * after**power == pytest.approx(before, rel=1e-13)


def test_backward_euler_keeps_the_digits_of_a_small_intermediate():
    """The value of b is that of backward Euler with 50 digits."""
    k = 1e9
    run = METHODS["BackwardEuler"].fixed(lambda t, y: [-k * y[0] * y[1] + y[2], -k * y[0] * y[1] + 1.1 * y[2], k * y[0] * y[1] - 1.1 * y[2]],
                                         [1, 1e-3, 0], (0, 1000), num_steps=50)
    assert run.y[1, 1] == pytest.approx(1.153e-12, rel=1e-3)


def test_gauss_stays_on_the_root_that_grows_out_of_a_small_step():
    """The values are those of the root followed from h = 0 in 20,000 parts. The method rings here, but it does not run away."""
    run = METHODS["GaussLegendre6"].fixed(lambda t, y: [-1000 * y[0] * y[1], -1000 * y[0] * y[1], 1000 * y[0] * y[1]], [1, 0.5, 0], (0, 10), num_steps=20)
    assert run.y[1, :6] == pytest.approx([0.5, -0.45494519, 0.41265209, -0.37536976, 0.34057191, -0.3097338], abs=1e-8)


# --- Between the ends of the steps -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("rate", [1e4, 1e6, 1e8])
@pytest.mark.parametrize("name", [n for n, m in METHODS.items() if m.stiff and m.adaptive and n != "Rosenbrock23"])
def test_a_stiff_method_is_right_inside_its_steps(name, rate):
    run = solve_ivp(lambda t, y: -rate * (y - np.exp(-t)), (0, 2), [1.0], method=METHODS[name].solver, rtol=1e-8, atol=1e-10, dense_output=True)
    times = np.linspace(0.01, 2, 3001)
    assert run.sol(times)[0] == pytest.approx(rate * np.exp(-times) / (rate - 1), rel=2e-7)


def test_the_second_run_looks_at_the_curve_and_not_only_at_its_ends():
    from tribos.dynamis.cross_check import second_integration

    summary = {"y": {"min": math.exp(-2), "max": 1.0, "final": math.exp(-2)}}
    extrema = {"y": {"dense_min": math.exp(-2), "dense_max": 1.0, "dense_grid_points": 9}}

    def check(bump):
        path = lambda t: np.exp(-t)[None, :] + bump * np.sin(math.pi * t)[None, :] ** 2  # noqa: E731
        return second_integration(lambda t, y: -y, [1.0], (0.0, 2.0), "TR-BDF2", ["y"], summary, extrema, path=path)

    assert check(0.0)["agrees"] is True
    wrong = check(0.01)
    assert wrong["agrees"] is False and wrong["differences"][0]["what"].startswith("at t = ")


def test_a_spike_between_the_places_compared_is_no_disagreement():
    run = ode({"x": "v", "v": "1000*(1 - x**2)*v - x"}, {"x": 2, "v": 0}, 2000, "LSODA")
    assert run["cross_check"]["agrees"] is True and run["verified"]


def test_an_extreme_between_the_steps_is_found():
    w, z = 500.0, 0.01
    run = ode({"x": "v", "v": "-w**2*x - 2*z*w*v"}, {"x": 1e-3, "v": 0}, 2, "Vern8", parameters={"w": w, "z": z})
    assert run["extrema"]["x"]["dense_min"] == pytest.approx(-1e-3 * math.exp(-math.pi * z / math.sqrt(1 - z * z)), rel=1e-7)


# --- Far from t = 0, and far below 1 ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["Vern6", "Vern8", "Vern9"])
def test_the_rounding_of_a_large_time_does_not_make_the_steps_tiny(name):
    calls = {}
    for begin in (0.0, 1e9):
        run = solve_ivp(lambda t, y, begin=begin: [y[1], -4 * y[0] + 3 * np.cos(t - begin)], (begin, begin + 30), [1.0, 0.0], method=METHODS[name].solver,
                        rtol=1e-8, atol=1e-10)
        assert run.y[0, -1] == pytest.approx(math.cos(30), abs=3e-5)
        calls[begin] = run.nfev
    assert calls[1e9] < 4 * calls[0.0]
    # Without t in the equations nothing is rounded, and nothing changes.
    far, near = (solve_ivp(lambda t, y: [y[1], -y[0]], (b, b + 30), [1.0, 0.0], method=METHODS[name].solver, rtol=1e-8, atol=1e-10) for b in (2.0**30, 0.0))
    assert far.y[0, -1] == pytest.approx(near.y[0, -1], abs=1e-8)


@pytest.mark.parametrize("name", ["TR-BDF2", "Vern8", "RK45"])
def test_a_population_that_starts_with_almost_nothing_grows(name):
    run = ode({"x": "x*(1 - x)"}, {"x": 1e-30}, 100, name)
    assert run["summary"]["x"]["final"] == pytest.approx(1, rel=1e-6) and run["verified"] and run["cross_check"]["agrees"] is True


def test_a_tolerance_that_is_too_coarse_for_a_state_is_said(monkeypatch):
    from tribos.dynamis import stepping

    monkeypatch.setattr(stepping, "_FREE_WORK", 0)
    run = ode({"x": "x*(1 - x)"}, {"x": 1e-30}, 100, "TR-BDF2")
    assert not run["verified"] and any("smaller than the absolute tolerance" in f for f in flags(run))


# --- The choice -------------------------------------------------------------------------------------------------------------------


GROWING = [({"x": "v", "v": "-x + x**3"}, {"x": 1.1, "v": 0}, 10, 2.5857299), ({"x": "v", "v": "-9*x + x**3"}, {"x": 0, "v": 6.5}, 20, 1.7133425),
           ({"x": "v", "v": "6*x**2"}, {"x": 1, "v": 2}, 3, 1.0)]


@pytest.mark.parametrize("asked", ["RK45", "auto", "LSODA"])
@pytest.mark.parametrize(("rhs", "start", "end", "when"), GROWING)
def test_a_solution_that_grows_without_bound_is_reported_as_such(rhs, start, end, when, asked):
    run = ode(rhs, start, end, asked)
    assert run["blow_up"]["t_blow_up_estimate"] == pytest.approx(when, abs=1e-6)
    assert asked == "LSODA" or run["method"] == "RK45"


def test_stiffness_from_before_the_growth_still_counts():
    assert picked({"x": "x**2", "w": "-1e6*(w - x)"}, {"x": 1, "w": 0}, 3).method == "LSODA"


def test_failures_of_lsoda_itself_lead_to_the_next_method():
    chosen = picked({"x": "-1e4*(x - cos(t))"}, {"x": 0}, 50)
    assert chosen.method == "LSODA" and after_failure(chosen, ValueError("`ts` must be strictly increasing or decreasing.")).method == "Radau"
    assert after_failure(chosen, FiniteTimeBlowUp(0.5, 1e7, "step size")) is None
    late = ode({"x": "-1e4*(x - cos(t))"}, {"x": 0}, 1e7 + 1, begin=1e7)
    assert late["summary"]["x"]["final"] == pytest.approx(math.cos(1e7 + 1), abs=2e-4)
    root = ode({"h": "-1e4*sqrt(h) + 1e4*q", "q": "-0.1*(q - 1)"}, {"h": 0, "q": 0}, 50, "auto")
    assert root["summary"]["h"]["final"] == pytest.approx(0.98656924, rel=1e-6) and root["cross_check"]["agrees"] is True


@pytest.mark.parametrize(("rhs", "right"), [
    ({"x": "1", "y": "1000 if 5 < x < 5.001 else 0"}, 1.0), ({"x": "1", "y": "1000*(Heaviside(x - 5) - Heaviside(x - 5.001))"}, 1.0)])
def test_a_case_that_holds_only_inside_one_step_is_not_passed_over(rhs, right):
    run = ode(rhs, {"x": 0, "y": 0}, 10, "auto")
    assert run["summary"]["y"]["final"] == pytest.approx(right, rel=1e-6) and run["verified"]
    assert "does not step over it" not in run["method_note"]


def test_a_chaotic_system_is_followed_exactly_rather_than_with_long_steps():
    rhs = {"x": "10*(y - x)", "y": "x*(28 - z) - y", "z": "x*y - 8/3*z", "w": "-1000*(w - x)"}
    run = ode(rhs, {"x": 1, "y": 1, "z": 1, "w": 0}, 20, "auto")
    assert run["method"] == "RK45" and "errors grow" in run["method_note"] and run["cross_check"]["agrees"] is True
    assert run["summary"]["x"]["final"] == pytest.approx(13.7931996, abs=2e-4)  # DOP853 with rtol 1e-13


@pytest.mark.parametrize("force", ["-x + 0.1*sqrt(sin(3*t)**2)", "-x - 2*(x + sqrt(x**2))", "-x*(x**2)**0.25", "-x - 0.01*v*sqrt(v**2)", "-x - sqrt(x**2 - 2*x + 1)"])
def test_a_corner_written_as_a_root_is_a_corner(force):
    chosen = picked({"x": "v", "v": force}, {"x": 1.5, "v": 0}, 400)
    assert chosen.facts.corners and chosen.method == "RK45"


def test_an_orbit_has_no_corner_and_a_large_time_keeps_rk45():
    orbit = {"x": "vx", "y": "vy", "vx": "-x/(x**2 + y**2)**1.5", "vy": "-y/(x**2 + y**2)**1.5"}
    assert not picked(orbit, {"x": 1, "y": 0, "vx": 0, "vy": 1}, 300).facts.corners
    driven = {"x": "v", "v": "-4*x + 3*cos(t)"}
    assert picked(driven, {"x": 2, "v": 0}, 300).method == "Vern8"
    assert picked(driven, {"x": 2, "v": 0}, 1e9 + 300, begin=1e9).method == "RK45"


def test_stiffness_is_seen_at_the_edge_of_a_root():
    assert picked({"x": "-1e4*(x - 0.5) + sqrt(1 - x)"}, {"x": 1}, 50).method == "LSODA"


@pytest.mark.parametrize(("rhs", "start", "end", "periods"), [
    ({"x": "v", "v": "-100*(x - 1)"}, {"x": 1, "v": 0}, 100, 0), ({"x": "v", "v": "-100*x"}, {"x": 0, "v": 0}, 100, 0),
    ({"x": "vx", "y": "vy", "vx": "-x/(x**2 + y**2)**1.5", "vy": "-y/(x**2 + y**2)**1.5"}, {"x": 1, "y": 0, "vx": 0, "vy": 1}, 100, 15.9),
    ({"x": "vx", "y": "vy", "vx": "-x/(x**2 + y**2)**1.5", "vy": "-y/(x**2 + y**2)**1.5"}, {"x": 1, "y": 0, "vx": 0, "vy": 1}, 300, 47.7),
    ({"x": "v", "v": "-x + exp(-200*(x + 0.9))"}, {"x": 1, "v": 0}, 300, 55)])
def test_periods_are_counted_and_not_only_worked_out(rhs, start, end, periods):
    chosen = picked(rhs, start, end)
    assert chosen.facts.periods == pytest.approx(periods, rel=0.03) and chosen.method == ("Vern8" if periods > 30 else "RK45")


def test_periods_of_a_first_part_are_called_that():
    assert "if it goes on as in its first part" in picked({"x": "v", "v": "-x*(1 + t)**3 - 0.01*v"}, {"x": 1, "v": 0}, 60).reason


def test_no_absurd_rate_at_a_switch():
    motor = {"i": "(24 - 0.5*i - 0.05*w)/1e-3", "w": "(0.05*i - (0.1 if w > 0 or 0.05*i > 0.1 else 0) - 1e-5*w)/1e-4"}
    chosen = picked(motor, {"i": 0, "w": 0}, 2, "RK45")
    assert chosen.facts.fastest_rate < 1e4 and chosen.method == "LSODA" and "stays on a switch" in chosen.reason


# --- The second run and the result ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["BDF", "LSODA"])
def test_a_value_beyond_a_singularity_is_not_verified(name):
    run = ode({"x": "x/(t - 1) + 1"}, {"x": 1.0}, 3, name)
    assert run["cross_check"]["agrees"] is False and not run["verified"]


@pytest.mark.parametrize(("rhs", "start", "end", "method", "more"), [
    ({"x": "v", "v": "-14*sin(x) - 0.05*v"}, {"x": 2, "v": 0}, 100, "BDF", {}), ({"h": "-0.05*sqrt(h)"}, {"h": 2}, 100, "RK23", {"stop_when": "h"})])
def test_a_check_that_cannot_finish_is_followed_by_another(rhs, start, end, method, more):
    assert ode(rhs, start, end, method, **more)["cross_check"]["agrees"] is True


def test_many_states_are_compared_at_once():
    n = 30
    rhs = {f"x{i}": f"v{i}" for i in range(n)}
    rhs |= {f"v{i}": f"100*({f'x{i - 1}' if i else 0} - 2*x{i} + {f'x{i + 1}' if i < n - 1 else 0})" for i in range(n)}
    from scipy.integrate import OdeSolution

    calls, real = [], OdeSolution.__call__
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(OdeSolution, "__call__", lambda self, t: calls.append(np.size(t)) or real(self, t))
        assert ode(rhs, dict.fromkeys(rhs, 0.0) | {"x0": 1.0}, 4)["cross_check"]["agrees"] is True
    assert sum(c > 10_000 for c in calls) <= 3


def test_a_run_with_jumps_does_not_wait_for_another_lsoda_run():
    held, over = threading.Event(), threading.Event()

    def long_run():
        with lsoda_turn("LSODA"):
            held.set()
            over.wait(20)

    thread = threading.Thread(target=long_run)
    thread.start()
    held.wait(5)
    begun = time.monotonic()
    timer = threading.Timer(10, over.set)
    timer.start()
    try:
        run = ode({"x": "-x + (1 if t > 1 else 0)"}, {"x": 1}, 5)
        assert time.monotonic() - begun < 8 and run["cross_check"]["agrees"] is True and run["cross_check"]["method"] == "DOP853"
    finally:
        timer.cancel()
        over.set()
        thread.join()


@pytest.mark.parametrize("rate", ["2*(1 - t/40)**0.8", "sqrt(1 - t/40)", "(1 - t/40)**(-1/3)"])
def test_a_power_without_a_real_value_is_no_growth_without_bound(rate):
    with pytest.raises(RuntimeError, match="no real, finite value beyond t = 40"):
        ode({"v": rate}, {"v": 0.0}, 60, "LSODA")


def test_the_sum_of_long_equations_is_not_simplified_in_vain(monkeypatch):
    asked, real = [], sp.simplify
    monkeypatch.setattr(sp, "simplify", lambda *a, **k: asked.append(a) or real(*a, **k))
    assert not ode({"a": "-a*exp(-b)", "b": "a*exp(-b) - b"}, {"a": 1, "b": 0}, 2)["conserved_check"]["checked"] and not asked
    assert ode({"a": "-a*exp(-b)", "b": "a*exp(-b)"}, {"a": 1, "b": 0}, 2)["conserved_check"]["conserved"] and asked


_DIODE = {"V": "(1e-12*(exp((10*sin(100*pi*t) - V)/0.05) - 1) - V/1000)/1e-4"}


@pytest.mark.parametrize("method", ["LSODA", "BDF"])
def test_a_check_that_steps_over_a_short_pulse_does_not_contradict_a_right_run(method):
    # DOP853 at its tight tolerance takes one step over a whole charging pulse of the rectifier; Radau does not.
    run = ode(_DIODE, {"V": 0.0}, 0.05, method)
    assert run["cross_check"]["agrees"] is True and run["cross_check"]["method"] == "Radau"
    assert run["extrema"]["V"]["dense_max"] == pytest.approx(8.8231118, rel=1e-6)


def test_a_run_that_steps_over_a_short_pulse_is_still_contradicted():
    run = ode(_DIODE, {"V": 0.0}, 0.05, "Tsit5")
    assert run["cross_check"]["agrees"] is False and run["verified"] is False


def test_a_dense_output_that_overflows_inside_a_step_fails_the_method():
    run = ode(_DIODE, {"V": 0.0}, 0.05, "Vern8")
    assert run["method"] == "LSODA" and run["cross_check"]["agrees"] is True
    assert run["summary"]["V"]["final"] == pytest.approx(8.4267890, rel=1e-6)


# --- Claims of a run -------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [
    "Two-point Gauss–Radau quadrature gives $\\int_{-1}^{1} e^x dx \\approx 2.3472$.", "The two-point Radau quadrature gives 2.3472 for the integral.",
    "Left Radau quadrature with nodes -1 and 1/3 yields 2.3472.", "The Radau IIA stability function at z = -1 gives R = 0.3636.",
    "One step of the TR-BDF2 scheme by hand gives y_1 = 0.9048.", "The stability limit of RK23 gives h = 2.51/50 = 0.0502 s."])
def test_what_is_worked_out_by_hand_about_a_method_is_no_claim_of_a_run(text):
    assert not unrun_calculations(text, {})


@pytest.mark.parametrize("text", ["Integrating with Radau IIA gives y(10) = 0.8413.", "A run with TR-BDF2 gives 0.4123 m at the end.", "RK23 yields x = 1.234 m."])
def test_a_claim_of_a_run_is_still_found(text):
    assert unrun_calculations(text, {})
