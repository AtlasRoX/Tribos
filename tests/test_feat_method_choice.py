"""tribos.dynamis.choice: the integration method that fits the equations, and the next one after a failed run."""

from __future__ import annotations

import math
import re
import time

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import solve_ivp

from tribos.dynamis import choice as module
from tribos.dynamis.choice import TOO_SLOW, TOO_SLOW_ASKED, Choice, Facts, after_failure, choose
from tribos.dynamis.engine import FiniteTimeBlowUp, _build_ode_exprs, suited_method
from tribos.dynamis.limits import ARRAY_MODULES
from tribos.dynamis.methods import all_methods, method_of
from tribos.dynamis.stepping import IntegrationStopped, StandsStill

VDP = {"x": "v", "v": "mu*(1 - x**2)*v - x"}
FLAME = {"y": "y**2 - y**3"}
SPRING = {"x": "v", "v": "-w**2*x"}
ORBIT = {"x": "vx", "y": "vy", "vx": "-x/(x**2 + y**2)**1.5", "vy": "-y/(x**2 + y**2)**1.5"}
REACTOR = {"c": "-k0*exp(-Ta/T)*c", "T": "rise/c0*k0*exp(-Ta/T)*c"}  # ignites after a minute
ROBERTSON = {"A": "-0.04*A + 1e4*B*C", "B": "0.04*A - 1e4*B*C - 3e7*B**2", "C": "3e7*B**2"}
FOLLOWER = {"x": "v", "v": "-W**2*(x - cos(t)) - 2*d*W*(v + sin(t)) - cos(t)"}  # x = cos(t) solves it
FRICTION = {"x": "v", "v": "-k*x - f*sign(v)"}
MOTOR = {"i": "(V - R*i - K*omega)/L", "omega": "(K*i - load)/J if omega > 0 or K*i > load else 0"}
MOTOR_START, MOTOR_VALUES = {"i": 0, "omega": 0}, {"V": 48, "R": 0.5, "L": 0.002, "K": 0.12, "J": 0.004, "load": 1.2}

# name: (equations, start, end, parameters, method)
SYSTEMS = {
    "growth": ({"N": "r*N*(1 - N/K)"}, {"N": 10}, 12, {"r": 0.8, "K": 1000}, "RK45"),
    "charge of a picofarad": ({"Q": "I", "I": "(5 - 20*I - Q/1e-12)/1e-8"}, {"Q": 0, "I": 0}, 1e-9, {}, "RK45"),
    "chaos": ({"x": "10*(y - x)", "y": "x*(28 - z) - y", "z": "x*y - 2.5*z"}, {"x": 1, "y": 1, "z": 1}, 12, {}, "RK45"),
    "few orbits": (ORBIT, {"x": 0.4, "y": 0, "vx": 0, "vy": 2}, 60, {}, "RK45"),
    "singularity": ({"x": "x**3"}, {"x": 1}, 1, {}, "RK45"),
    "at rest": ({"x": "0*x"}, {"x": 0}, 1, {}, "RK45"),
    "chemistry": (ROBERTSON, {"A": 1, "B": 0, "C": 0}, 4e4, {}, "LSODA"),
    "relaxation": (VDP, {"x": 2, "v": 0}, 2000, {"mu": 1000}, "LSODA"),
    "relaxation from rest": (VDP, {"x": 0.1, "v": 0}, 2000, {"mu": 1000}, "LSODA"),
    "flame": (FLAME, {"y": 1e-5}, 1e6, {}, "LSODA"),
    "reactor": (REACTOR, {"c": 2000, "T": 350}, 1e5, {"k0": 1e12, "Ta": 12000, "rise": 150, "c0": 2000}, "LSODA"),
    "stiff and at rest": (FOLLOWER, {"x": 1, "v": 0}, 50, {"W": 1e4, "d": 0}, "Radau"),
    "stiff and hardly damped": (FOLLOWER, {"x": 1.1, "v": 0}, 50, {"W": 1e4, "d": 1e-3}, "Radau"),
    "long oscillation": (SPRING, {"x": 0.01, "v": 0}, 100, {"w": 2 * math.pi}, "Vern8"),
    "very long oscillation": (SPRING, {"x": 1, "v": 0}, 1e5, {"w": 1}, "Vern8"),
    "friction": (FRICTION, {"x": 0.2, "v": 0}, 0.8, {"k": 100, "f": 2.9}, "RK45"),
    "motor held by friction": (MOTOR, MOTOR_START, 600, MOTOR_VALUES, "LSODA"),
    "case that is over at the end": ({"v": "1/(50 - 1.0*t) if t < 20 else 0"}, {"v": 0}, 50, {}, "RK45"),
}
LATE = ("relaxation from rest", "flame", "reactor")  # nothing of it shows at the start


def pick(name: str, asked: str = "auto", **more) -> Choice:
    rhs, start, end, values, _ = SYSTEMS[name]
    return choose(rhs, list(rhs), values, start, (0, end), asked=asked, **more)


def solved(rhs, start, end, values, method, rtol=1e-8, atol=1e-10):
    t, symbols, expressions = _build_ode_exprs(rhs, list(rhs), values)
    function = sp.lambdify((t, symbols), expressions, modules=ARRAY_MODULES)
    return solve_ivp(lambda s, y: np.asarray(function(s, y), dtype=float), (0, end), [float(start[n]) for n in rhs],
                     method=method_of(method).solver, rtol=rtol, atol=atol)


def one_sentence(text: str) -> bool:
    return text.isascii() and text.endswith(".") and not re.search(r"\. [A-Z]", text)


# --- The free choice ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SYSTEMS)
@pytest.mark.parametrize("asked", ["auto", ""])
def test_a_free_choice_fits_the_equations(name, asked):
    chosen = pick(name, asked)
    assert chosen.method == SYSTEMS[name][4], chosen
    assert chosen.facts.decided and one_sentence(chosen.reason) and not chosen.changed
    assert chosen.fallbacks and chosen.method not in chosen.fallbacks
    assert all(method_of(f).adaptive for f in chosen.fallbacks)
    assert pick(name, asked) == chosen or chosen.facts.stiff  # the walk of a stiff one may end at its time limit


@pytest.mark.parametrize("name", LATE)
def test_stiffness_that_comes_later_is_seen(name):
    rhs, start, end, values, _ = SYSTEMS[name]
    assert suited_method(rhs, list(rhs), values, start, (0, end), "RK45")[0] == "LSODA"  # the engine asks here
    chosen = pick(name, "RK45")
    assert chosen.method == "LSODA" and chosen.changed and chosen.asked == "RK45"
    assert chosen.facts.stable_steps > TOO_SLOW_ASKED and "RK45" in chosen.reason and "stiff" in chosen.reason
    assert chosen.facts.fastest_at > 0


@pytest.mark.parametrize(("rhs", "start", "end", "values"), [(FLAME, {"y": 1e-3}, 2e4, {}), (VDP, {"x": 0.1, "v": 0}, 100, {"mu": 100})])
def test_the_estimated_steps_are_those_an_explicit_method_takes(rhs, start, end, values):
    facts = choose(rhs, list(rhs), values, start, (0, end), asked="auto").facts
    assert len(solved(rhs, start, end, values, "RK45").t) - 1 == pytest.approx(facts.stable_steps, rel=0.4)


def test_the_method_for_late_stiffness_gives_the_right_values():
    rhs, start, end, values, method = SYSTEMS["relaxation from rest"]
    right = solved(rhs, start, end, values, "Radau", 1e-11, 1e-13).y[:, -1]
    found = solved(rhs, start, end, values, pick("relaxation from rest").method)
    assert found.success and found.y[:, -1] == pytest.approx(right, rel=1e-5) and found.nfev < 20_000


def test_a_hidden_fast_oscillation_needs_radau():
    rhs, start, _, values, _ = SYSTEMS["stiff and at rest"]
    run = solved(rhs, start, 5, values, "Radau")
    assert run.y[:, -1] == pytest.approx([math.cos(5), -math.sin(5)], abs=1e-7) and run.nfev < 30_000
    assert pick("stiff and at rest", "LSODA").method == "Radau"  # LSODA had not arrived after 3 s, Radau after 2 s
    assert pick("stiff and at rest", "RODAS4").method == "RODAS4"


def test_the_method_for_long_oscillations_is_cheaper_and_more_accurate():
    rhs, start, end, values, _ = SYSTEMS["long oscillation"]
    facts = pick("long oscillation").facts
    assert facts.periods == pytest.approx(100, rel=0.02) and facts.even and facts.energy
    runs = {m: solved(rhs, start, end + 0.3, values, m) for m in ("Vern8", "RK45")}
    error = {m: np.max(np.abs(r.y[0] - 0.01 * np.cos(2 * math.pi * r.t))) for m, r in runs.items()}
    assert error["Vern8"] < error["RK45"] / 3 and runs["Vern8"].nfev < runs["RK45"].nfev / 2


def test_an_oscillation_that_fades_counts_only_while_it_lasts():
    rhs = {"x": "v", "v": "-2500*x - 6*v"}  # exp(-3 t)
    facts = choose(rhs, list(rhs), {}, {"x": 1, "v": 0}, (0, 100), asked="auto").facts
    assert facts.periods == pytest.approx(18 / 3 * 50 / (2 * math.pi), rel=0.1)


def test_no_high_order_across_a_pulse_or_a_corner():
    """Vern8 stepped over the current pulse of this rectifier: 20 % error."""
    rectifier = {"V": "(1e-12*(exp((10*sin(314.159*t) - V)/0.05) - 1) - V/1000)/1e-4"}
    assert choose(rectifier, ["V"], {}, {"V": 0}, (0, 0.05), asked="auto").method == "RK45"
    corner = {"x": "v", "v": "-x - 0.5*Abs(x)"}
    chosen = choose(corner, ["x", "v"], {}, {"x": 1, "v": 0}, (0, 400), asked="auto")
    assert chosen.method == "RK45" and chosen.facts.corners and not chosen.facts.jumps


# --- Jumps -------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("asked", ["auto", "RK45", "Radau", "BDF", "radau5", "LSODA", "DOP853", "RK4", "ESDIRK43"])
@pytest.mark.parametrize("name", ["friction", "motor held by friction", "case that is over at the end"])
def test_radau_and_bdf_never_run_across_a_jump(name, asked):
    chosen = pick(name, asked)
    assert chosen.facts.jumps
    while chosen is not None:
        assert chosen.method not in ("Radau", "BDF")
        assert not {"Radau", "BDF"} & set(chosen.fallbacks)
        chosen = after_failure(chosen, StandsStill("The integration stands still."))


def test_the_reason_for_a_change_across_a_jump_is_said():
    chosen = pick("friction", "BDF")
    assert (chosen.method, chosen.changed) == ("LSODA", True) and "BDF can step over a sudden switch" in chosen.reason
    assert choose({"x": "Mod(t, 1)"}, ["x"], {}, {"x": 0}, (0, 5), asked="Radau").method == "LSODA"


# --- What was asked for ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("asked", ["RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA", "Tsit5", "Vern7", "TRBDF2", "RODAS4", "RK4", "dormand-prince"])
def test_a_method_that_works_is_kept(asked):
    chosen = pick("growth", asked)
    assert chosen.method == method_of(asked).name and not chosen.changed and chosen.asked == asked
    assert "asked for" in chosen.reason and one_sentence(chosen.reason) and chosen.method not in chosen.fallbacks


def test_a_slow_method_is_kept_until_it_is_very_slow():
    def on_flame(asked, end):
        return choose(FLAME, ["y"], {}, {"y": 1e-2}, (0, end), asked=asked)

    assert TOO_SLOW < on_flame("RK45", 3e4).facts.stable_steps < TOO_SLOW_ASKED
    assert on_flame("RK45", 3e4).method == "RK45" and "to stay stable" in on_flame("RK45", 3e4).reason
    assert on_flame("auto", 3e4).method == "LSODA"
    assert on_flame("RK45", 3e5).method == on_flame("Tsit5", 3e5).method == "LSODA"
    assert on_flame("Radau", 3e5).method == "Radau"


def test_a_method_for_mechanics_is_replaced_where_it_does_not_hold():
    damped = {"x": "v", "v": "-x - 0.1*v"}
    assert pick("long oscillation", "Verlet").method == "Verlet"
    chosen = choose(damped, ["x", "v"], {}, {"x": 1, "v": 0}, (0, 10), asked="Yoshida6")
    assert chosen.method == "GaussLegendre6" and chosen.changed and "Yoshida6" in chosen.reason and one_sentence(chosen.reason)


# --- Constant energy ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("force_a", "force_b", "constant"), [
    ("(100*(b - a) - 100*a)/1", "-100*(b - a)/3", True),  # two unequal masses on springs
    ("-100*a + 20*b", "-100*b - 20*a", False),  # goes round: such a force has no potential
    ("-100*a + 0.1*cos(t)", "-100*b", False),
    ("-100*a - 0.01*va", "-100*b", False),
])
def test_a_constant_energy_is_recognised(force_a, force_b, constant):
    rhs = {"a": "va", "b": "vb", "va": force_a, "vb": force_b}
    facts = choose(rhs, list(rhs), {}, {"a": 0.1, "b": 0, "va": 0, "vb": 0}, (0, 60), asked="auto").facts
    assert facts.energy is constant


def test_a_symplectic_method_only_when_the_energy_is_wanted():
    rhs, start, end, values, _ = SYSTEMS["long oscillation"]
    chosen = pick("long oscillation", purpose="energy")
    method = method_of(chosen.method)
    assert method.symplectic and not method.adaptive and 1000 <= chosen.num_steps <= 9999 and one_sentence(chosen.reason)
    w = values["w"]
    run = method.fixed(lambda t, y: np.array([y[1], -w * w * y[0]]), list(start.values()), (0, end), num_steps=chosen.num_steps, pairs=((0, 1),))
    energy = run.y[1] ** 2 + (w * run.y[0]) ** 2
    assert np.max(np.abs(energy / energy[0] - 1)) < 1e-9
    assert after_failure(chosen, "failed").num_steps is None
    assert pick("very long oscillation", purpose="energy").method == "Vern8"  # 9999 steps are too few
    assert pick("growth", purpose="energy").method == "RK45" and pick("long oscillation", purpose="rough").method == "Vern8"


# --- It never raises and never hangs -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("rhs", "start", "span"), [
    ({"x": "1/("}, {"x": 0}, (0, 1)), ({"x": "1/x"}, {"x": 0}, (0, 1)), ({"x": "sqrt(x)"}, {"x": -1}, (0, 1)), ({"x": "unknown*x"}, {"x": 1}, (0, 1)),
    ({"x": "x"}, {}, (0, 1)), ({"x": "x"}, {"x": float("nan")}, (0, 1)), ({"x": "x"}, {"x": 1}, (1, 0)), ({"x": "x"}, {"x": 1}, (0, float("inf"))),
    ({"x": "exp(exp(x))"}, {"x": 5}, (0, 1e9)), ({}, {}, (0, 1)), ({"x": "x"}, {"x": 1}, ()), (None, None, None),
])
def test_equations_that_cannot_be_judged_get_the_default(rhs, start, span):
    names = list(rhs or {})
    assert choose(rhs, names, None, start, span, asked="auto").method == "RK45"
    assert choose(rhs, names, None, start, span, asked="DOP853").method == "DOP853"
    assert choose(rhs, names, None, start, span, asked="no such method").method == "no such method"


def test_slow_equations_do_not_hold_the_choice_up(monkeypatch):
    monkeypatch.setattr(module, "_WALL_SECONDS", 0.3)

    def slow(t, y):
        time.sleep(0.01)
        return -y

    begun = time.monotonic()
    with pytest.raises(module._Enough):
        module._Walk(slow, np.ones(40), (0.0, 1e6), []).run()
    assert time.monotonic() - begun < 1.0


def test_an_ordinary_system_is_judged_quickly():
    pick("growth")  # loads the modules
    for name in ("growth", "few orbits", "chaos", "reactor", "chemistry"):
        took = []
        for _ in range(3):
            begun = time.perf_counter()
            pick(name)
            took.append(time.perf_counter() - begun)
        assert min(took) < 0.3, name  # 10 to 50 ms on a quiet PC


def test_many_states_are_judged_by_their_rate_at_least():
    n = 150
    rhs = {f"T{i}": f"r*({f'T{i - 1}' if i else 1} - 2*T{i}{f' + T{i + 1}' if i < n - 1 else ''})" for i in range(n)}
    for r, method in ((1000.0, "LSODA"), (0.1, "RK45")):
        assert choose(rhs, list(rhs), {"r": r}, dict.fromkeys(rhs, 0), (0, 100), asked="RK45").method == method


@pytest.mark.parametrize("missing", ["the new families", "the whole list"])
def test_missing_methods_are_tolerated(monkeypatch, missing):
    scipy_only = {"RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"}

    def few(name):
        if missing == "the whole list" or (found := method_of(name)).name not in scipy_only:
            raise ValueError(name)
        return found

    monkeypatch.setattr("tribos.dynamis.methods.method_of", few)
    for name, (*_, method) in SYSTEMS.items():
        chosen = pick(name)
        assert chosen.method == ("RK45" if method == "Vern8" else method) and set(chosen.fallbacks) <= scipy_only
    assert pick("growth", "bdf").method == "BDF" and pick("growth", "RK4").method == "RK4" and pick("friction", "Radau").method == "LSODA"


# --- After a failure ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SYSTEMS)
@pytest.mark.parametrize("error", [StandsStill("The integration stands still."), RuntimeError("ODE integration failed"), "did not converge", None])
def test_every_method_comes_up_once_at_most(name, error):
    chosen, seen = pick(name), []
    while chosen is not None:
        assert chosen.method not in seen and one_sentence(chosen.reason)
        seen.append(chosen.method)
        assert len(seen) <= 6
        chosen = after_failure(chosen, error)
    assert len(seen) > 1


def test_a_run_that_stood_still_goes_on_with_a_method_of_another_kind():
    chosen = pick("growth")
    following = []
    while chosen := after_failure(chosen, StandsStill("The integration stands still.")):
        following.append(chosen.method)
    assert following == ["LSODA", "Radau"]


def test_digits_that_do_not_settle_ask_for_accuracy():
    after = after_failure(pick("growth"), "the two runs do not agree")
    assert after.method == "Vern8" and "more accurate" in after.reason
    assert after_failure(pick("chemistry"), "did not converge").method == "Radau"
    assert after_failure(pick("growth"), RuntimeError("the differential equations failed")).method == "LSODA"  # no matter of digits


def test_no_other_method_helps_against_the_equations_themselves():
    chosen = pick("growth")
    assert after_failure(chosen, FiniteTimeBlowUp(0.5, 1e7, "step size")) is None
    assert after_failure(chosen, ValueError("The equation of x has no real, finite value at the start.")) is None
    assert after_failure(chosen, np.linalg.LinAlgError("Singular matrix")) is not None  # a ValueError, but of the method
    assert after_failure(chosen, ZeroDivisionError("float division by zero")) is not None


def test_a_time_limit_is_worth_one_change_of_kind():
    out_of_time = IntegrationStopped("The integration was stopped at its time limit")
    second = after_failure(pick("growth"), out_of_time)
    assert second.method == "LSODA" and "time limit" in second.reason and second.tried == ("RK45",)
    assert after_failure(second, out_of_time) is None


def test_a_choice_that_was_asked_for_says_that_it_changed():
    first = pick("growth", "DOP853")
    after = after_failure(first, StandsStill("The integration stands still."))
    assert after.changed and after.asked == "DOP853" and "DOP853 stood still" in after.reason
    assert not after_failure(pick("growth"), "failed").changed


def test_the_names_in_the_module_are_names_of_the_list():
    assert set(module._BY_ACCURACY) <= set(all_methods()) and set(module._SCIPY.values()) <= set(all_methods())
    assert Facts().to_dict()["states"] == 0
