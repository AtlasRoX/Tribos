"""Every integration method by its name in the simulator, "auto", the next method after a failed run, and the second run."""

from __future__ import annotations

import math
import re
import threading
import time

import numpy as np
import pytest

from tribos.agents.entity_lexicon import NON_GENE_ACRONYMS
from tribos.agents.orchestration.simulation_figures import script
from tribos.dynamis import cross_check, engine, interactive, stepping
from tribos.dynamis.choice import Choice, Facts
from tribos.dynamis.engine import dynamis_fit_parameters, dynamis_simulate_ode, integrate_system
from tribos.dynamis.methods import FAMILIES, all_methods, method_of, scipy_method
from tribos.dynamis.pieces import lsoda_turn, solve_pieces
from tribos.dynamis.schemas import DynamisSimulateOdeInput
from tribos.dynamis.stepping import StandsStill, run_until
from tribos.export.notebook import _ode
from tribos.verify.run_claims import unrun_calculations

METHODS = all_methods()
ADAPTIVE = [m.name for m in METHODS.values() if m.adaptive]
FIXED = [m.name for m in METHODS.values() if not m.adaptive]
SCIPY = {"RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"}
SPRING = {"rhs": {"x": "v", "v": "-k*x"}, "initial_state": {"x": 1.0, "v": 0.0}, "parameters": {"k": 4.0}, "t_span": (0.0, 3.0)}
FALL = {"rhs": {"y": "v", "v": "-9.81"}, "initial_state": {"y": 20.0, "v": 0.0}, "t_span": (0.0, 5.0)}
DECAY = {"rhs": {"x": "-r*(x - cos(t))"}, "initial_state": {"x": 0.0}, "parameters": {"r": 1e6}, "t_span": (0.0, 100.0)}
SIZES = {1: 0.02, 2: 1e-3}  # by order: how far the final value of 1000 equal steps may be off


def ode(problem: dict, **more) -> dict:
    return dynamis_simulate_ode(**{**problem, **more})


# --- The list ----------------------------------------------------------------------------------------------------------------


def test_every_name_and_alias_means_one_method():
    words = [(re.sub(r"[^a-z0-9]", "", w.lower()), m.name) for m in METHODS.values() for w in {m.name, *m.aliases}]
    assert len({w for w, _ in words}) >= len(METHODS) and all(method_of(w).name == name for w, name in words)
    assert len({w: n for w, n in words}) == len(set(words))
    assert {"explicit", "implicit", "rosenbrock", "multistep", "structure"} == {m.family for m in METHODS.values()}
    assert len(FAMILIES) == 4 and SCIPY < set(ADAPTIVE) and "RK4" in FIXED


def test_an_unknown_name_is_refused_everywhere_with_the_names_there_are():
    wrong = "RK99"
    calls = [
        lambda: ode(SPRING, method=wrong),
        lambda: ode(SPRING, method=wrong, stop_when="x"),
        lambda: integrate_system(SPRING["rhs"], SPRING["initial_state"], (0, 1), SPRING["parameters"], wrong, np.array([0.0, 1.0])),
        lambda: solve_pieces(lambda t, y: -y, (0, 1), [1.0], method=wrong),
        lambda: run_until(lambda t, y: -y, lambda x: x - 0.5, [1.0], (0, 1), wrong, ["x"], rtol=1e-8),
        lambda: interactive.resolve_spec({**SPRING, "method": wrong}),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="no integration method 'RK99'.*DOP853.*Vern7"):
            call()


# --- Every method in the simulator -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ADAPTIVE)
def test_every_adaptive_method_runs_with_values_extremes_and_a_check(name):
    run = ode(SPRING, method=name.lower(), report_at=[1.0])
    loose = 1e-3 if METHODS[name].order <= 3 else 1e-5
    assert run["method"] == run["spec"]["method"] == name and "method_note" not in run
    assert run["summary"]["x"]["final"] == pytest.approx(math.cos(6), rel=loose)
    assert run["at"][0]["x"] == pytest.approx(math.cos(2), rel=loose) and run["extrema"]["v"]["dense_max"] == pytest.approx(2, rel=loose)
    check = run["cross_check"]
    assert check["agrees"] is True and run["verified"] and check["method"] in SCIPY
    assert METHODS[check["method"]].family != METHODS[name].family


@pytest.mark.parametrize("name", ADAPTIVE)
def test_every_adaptive_method_ends_at_a_condition(name):
    run = ode(FALL, method=name, stop_when="y")
    assert run["method"] == name and run["stopped"]["t"] == pytest.approx(math.sqrt(40 / 9.81), rel=1e-6)
    assert run["summary"]["v"]["final"] == pytest.approx(-math.sqrt(2 * 9.81 * 20), rel=1e-6)


@pytest.mark.parametrize("name", FIXED)
def test_every_fixed_step_method_takes_the_steps_asked_for(name):
    run = ode(SPRING, method=name, num_steps=1000)
    assert run["method"] == name and run["solver"]["internal_steps"] == 1000 and run["spec"]["num_steps"] == 1000
    assert f"actual {name} steps" in run["solver"]["step_control"]
    assert run["summary"]["x"]["final"] == pytest.approx(math.cos(6), rel=SIZES.get(METHODS[name].order, 1e-6))
    assert METHODS[run["cross_check"]["method"]].family != METHODS[name].family
    again = ode(SPRING, method=name, step_size=0.003)
    assert again["trajectories"] == run["trajectories"]
    with pytest.raises(ValueError, match="step_size or num_steps"):
        ode(SPRING, method=name)
    with pytest.raises(ValueError, match=f"stop_when needs an adaptive method such as DOP853, not {name}"):
        ode(SPRING, method=name, num_steps=10, stop_when="x")


@pytest.mark.parametrize("name", [n for n in ADAPTIVE if METHODS[n].family == "explicit"])
def test_a_short_pulse_is_met_by_every_explicit_method(name):
    run = ode({"rhs": {"v": "1000 if 50 < t < 50.01 else 0"}, "initial_state": {"v": 0.0}, "t_span": (0.0, 100.0)}, method=name)
    assert run["method"] == name and run["summary"]["v"]["final"] == pytest.approx(10, rel=1e-6)


def test_a_step_needs_a_method_with_fixed_steps():
    with pytest.raises(ValueError, match="fixed step/count requires method='RK4'"):
        ode(SPRING, method="Vern7", num_steps=100)
    with pytest.raises(ValueError, match="RK4 takes fixed steps"):
        solve_pieces(lambda t, y: -y, (0, 1), [1.0], method="RK4")


def test_a_method_for_mechanics_is_replaced_where_it_does_not_hold():
    damped = {**SPRING, "rhs": {"x": "v", "v": "-k*x - 0.1*v"}}
    run = ode(damped, method="Verlet", num_steps=1000)
    assert run["method"] == "GaussLegendre4" and run["requested_method"] == "Verlet" and "Verlet holds only for" in run["method_note"]
    assert run["cross_check"]["agrees"] is True
    with pytest.raises(ValueError, match="Verlet holds only for"):
        integrate_system(damped["rhs"], damped["initial_state"], (0, 1), damped["parameters"], "Verlet", np.array([0.0, 1.0]), num_steps=10)


@pytest.mark.parametrize("name", ["Radau", "BDF", "TR-BDF2", "ESDIRK43", "Rosenbrock23", "RODAS4", "Rodas5P"])
def test_no_implicit_method_runs_across_a_jump(name):
    run = ode({"rhs": {"x": "v", "v": "-100*x - 2.9*sign(v)"}, "initial_state": {"x": 0.2, "v": 0.0}, "t_span": (0.0, 0.8)}, method=name)
    assert run["method"] == "LSODA" and run["requested_method"] == name and "sudden switch" in run["method_note"]


def test_a_case_that_is_over_is_not_divided_by_zero():
    """LSODA gives the time as a number of Python, for which 1/(50 - t) raises at t = 50 also where the case is not used."""
    run = ode({"rhs": {"v": "1/(50 - 1.0*t) if t < 20 else 0"}, "initial_state": {"v": 0.0}, "t_span": (0.0, 50.0)}, method="LSODA")
    assert run["summary"]["v"]["final"] == pytest.approx(math.log(5 / 3), rel=1e-7)


# --- The results of before ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("preset", "end", "state", "final"), [  # from version 1.7.0
    ("harmonic_oscillator", 10, "x", -0.839071517801334), ("damped_oscillator", 15, "x", -0.0036953490896829743),
    ("lorenz", 20, "z", 34.914513075093716), ("lotka_volterra", 30, "x", 6.089707955079739), ("van_der_pol", 20, "x", 2.0081497575277223),
])
def test_the_default_gives_the_same_values_as_before(preset, end, state, final):
    run = dynamis_simulate_ode(model_name=preset, t_span=(0.0, end))
    assert run["method"] == "RK45" and "method_note" not in run and run["summary"][state]["final"] == pytest.approx(final, rel=1e-9)


# --- "auto" ------------------------------------------------------------------------------------------------------------------


def test_auto_chooses_and_says_why():
    plain, stiff, long = ode(SPRING, method="auto"), ode(DECAY, method="auto"), ode({**SPRING, "t_span": (0.0, 200.0)}, method="auto")
    assert (plain["method"], stiff["method"], long["method"]) == ("RK45", "LSODA", "Vern8")
    for run in (plain, stiff, long):
        assert run["requested_method"] == "auto" and run["spec"]["method"] == run["method"] and run["cross_check"]["agrees"] is True
    assert "not stiff" in plain["method_note"] and "stiff" in stiff["method_note"] and "periods" in long["method_note"]
    assert long["summary"]["x"]["final"] == pytest.approx(math.cos(400), abs=1e-5)
    assert ode(FALL, method="auto", stop_when="y")["stopped"]["t"] == pytest.approx(math.sqrt(40 / 9.81), rel=1e-8)


def test_auto_with_a_step_is_rk4():
    run = ode(SPRING, method="auto", num_steps=300)
    assert run["method"] == "RK4" and run["requested_method"] == "auto" and "a step was given" in run["method_note"]


def test_stiffness_that_comes_late_no_longer_takes_a_million_steps():
    flame = {"rhs": {"y": "y**2 - y**3"}, "initial_state": {"y": 1e-5}, "t_span": (0.0, 1e6)}
    run = ode(flame)  # the default, RK45
    assert run["method"] == "LSODA" and run["requested_method"] == "RK45" and "instead of RK45" in run["method_note"]
    assert run["summary"]["y"]["final"] == pytest.approx(1, rel=1e-7) and run["solver"]["function_evaluations"] < 20_000


# --- After a run that failed -------------------------------------------------------------------------------------------------


@pytest.fixture
def explicit_first(monkeypatch):
    """The choice does not see that the equations are stiff, so RK45 stands still."""
    monkeypatch.setattr(engine, "choose", lambda *a, asked, **k: Choice("RK45", "RK45 was asked for.", Facts(), ("LSODA", "Radau", "BDF"), asked))


def test_the_next_method_takes_over_and_the_result_says_so(explicit_first):
    run = ode(DECAY)
    assert run["method"] == "LSODA" and run["requested_method"] == "RK45" and run["cross_check"]["agrees"] is True
    assert run["method_note"].startswith("RK45 stood still, so LSODA was used")
    assert run["summary"]["x"]["final"] == pytest.approx(math.cos(100), abs=1e-5)
    assert run["cross_check"]["method"] == "Radau"  # not DOP853, which would use up the time of the check
    stopped = ode(DECAY, stop_when="x + 0.5", method="auto")
    assert stopped["method"] == "LSODA" and stopped["requested_method"] == "auto" and stopped["stopped"]["t"] == pytest.approx(2 * math.pi / 3, abs=2e-6)


def test_two_more_methods_at_most_and_then_the_first_message(explicit_first, monkeypatch):
    tried = []

    def stands_still(*args, **more):
        tried.append(args[4])
        raise StandsStill(f"The integration stands still with {args[4]}.")

    monkeypatch.setattr(engine, "integrate_system", stands_still)
    with pytest.raises(StandsStill, match="stands still with RK45"):
        ode(DECAY)
    assert tried == ["RK45", "LSODA", "Radau"]


def test_the_note_names_every_method_that_failed(explicit_first, monkeypatch):
    real = engine.integrate_system

    def only_radau(*args, **more):
        if args[4] != "Radau":
            raise StandsStill("The integration stands still.")
        return real(*args, **more)

    monkeypatch.setattr(engine, "integrate_system", only_radau)
    note = ode(SPRING)["method_note"]
    assert "RK45 stood still, so LSODA was used" in note and "LSODA stood still, so Radau was used" in note


@pytest.mark.parametrize("agrees", [None, False])
def test_a_result_after_a_failure_counts_only_when_it_is_confirmed(explicit_first, monkeypatch, agrees):
    monkeypatch.setattr(cross_check, "second_integration", lambda *a, **k: {"method": "Radau", "agrees": agrees, "differences": []})
    with pytest.raises(StandsStill):
        ode(DECAY)


def test_a_check_that_decides_has_more_time(explicit_first, monkeypatch):
    """On a busy PC the check of a run that replaced another one did not end in its 5 seconds, and a right result was thrown away."""
    needed, real = [], cross_check.second_integration

    def seen(*args, **more):
        needed.append(more["needed"])
        return real(*args, **more)

    monkeypatch.setattr(cross_check, "second_integration", seen)
    monkeypatch.setattr(cross_check, "MAX_SECONDS", 0.0)
    assert ode(DECAY)["cross_check"]["agrees"] is True and needed == [True]
    ode(SPRING)
    assert needed == [True, False]


def test_all_attempts_share_one_time_limit(explicit_first, monkeypatch):
    left = []
    real = engine.integrate_system

    def slow(*args, **more):
        left.append(stepping._deadline.get())
        if args[4] == "RK45":
            time.sleep(0.2)
            raise StandsStill("The integration stands still.")
        return real(*args, **more)

    monkeypatch.setattr(engine, "integrate_system", slow)
    begun = time.monotonic()
    ode(DECAY)
    assert left[0] is None and left[1] < begun + stepping.time_limit() + 0.15 and stepping._deadline.get() is None


# --- The second run ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("jumps", [False, True])
@pytest.mark.parametrize("name", METHODS)
def test_the_second_run_is_of_another_family_and_of_scipy(name, jumps):
    other = cross_check.other_method(name, jumps)
    assert other in SCIPY and METHODS[other].family != METHODS[name].family and not (jumps and other in ("Radau", "BDF"))


@pytest.mark.parametrize(("name", "other"), [("RK45", "Radau"), ("Rodas5P", "BDF"), ("ESDIRK43", "BDF")])
def test_the_second_run_does_not_wait_for_a_long_lsoda_run(monkeypatch, name, other):
    monkeypatch.setattr(cross_check, "MAX_WAIT", 0.05)
    held, over = threading.Event(), threading.Event()

    def long_run():
        with lsoda_turn("LSODA"):
            held.set()
            over.wait(30)

    thread = threading.Thread(target=long_run)
    thread.start()
    try:
        assert held.wait(5)
        check = ode(SPRING, method=name)["cross_check"]
    finally:
        over.set()
        thread.join()
    assert check["method"] == other and check["agrees"] is True and METHODS[other].family != METHODS[name].family


# --- Scripts, words and the other callers ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["Tsit5", "Rodas5P", "Yoshida6", "BackwardEuler", "RK4", "BDF"])
def test_scripts_and_notebooks_run_with_scipy_alone(name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fixed = {} if METHODS[name].adaptive else {"num_steps": 300}
    run = ode(SPRING, method=name, **fixed)
    scope: dict = {}
    exec(script(run), scope)  # noqa: S102 - our own script
    assert scope["sol"].y[0, -1] == pytest.approx(math.cos(6), rel=1e-7)
    plt.close("all")
    code, checks = _ode({"output_digest": run}, 0, {})
    scope = {}
    exec("from sympy import *\nfrom sympy.functions.elementary.piecewise import ExprCondPair\n" + "\n".join([code, *checks]), scope)  # noqa: S102
    assert scope["ode_0"].y[0, -1] == pytest.approx(math.cos(6), rel=1e-5) and bool(checks) is not bool(fixed)


def test_the_method_of_scipy_for_a_script_is_of_the_same_kind():
    for m in METHODS.values():
        found = method_of(scipy_method(m.name))
        assert found.name in SCIPY and found.stiff == m.stiff and (found.name == m.name) == (m.name in SCIPY)
    assert scipy_method("auto") == scipy_method("no such method") == "RK45"


def test_the_model_is_told_of_auto_and_not_of_the_whole_list():
    from tribos.tools.registry import ToolRegistry

    fields = DynamisSimulateOdeInput.model_fields
    said = fields["method"].description
    assert fields["method"].default == "RK45" and '"auto"' in said and len(said) < 330
    assert sum(m in said for m in METHODS) < 14
    for word in re.findall(r"\b(?:RK\d+|DOP\d+|Tsit5|Vern8|Radau|BDF|LSODA|Euler|Heun|Verlet)\b", said):
        assert method_of(word).adaptive is (word not in ("RK4", "Euler", "Heun", "Verlet"))
    from tribos.extensions.dynamis import register_tools

    registry = ToolRegistry()
    register_tools(registry)
    assert '"auto"' in registry.get_entry("dynamis_simulate_ode").description


def test_the_names_of_methods_are_no_genes_and_claims_of_a_run():
    assert {n.upper() for n in METHODS if re.search(r"\d", n)} <= NON_GENE_ACRONYMS
    for name in ("RK45", "Tsit5", "Vern8", "LSODA", "Radau", "Rodas5P", "TR-BDF2", "GaussLegendre4"):
        assert unrun_calculations(f"Integrating with {name} gives x = 0.4123 m.", {}), name
    for other in ("Gauss-Radau quadrature gives 0.4123.", "Euler's formula gives 0.4123.", "Minimising the Rosenbrock function gives 0.0012."):
        assert unrun_calculations(other, {}) == []


def test_the_explorer_takes_every_name():
    spec = interactive.resolve_spec({**SPRING, "method": "tsit5"})
    assert spec["method"] == "Tsit5" and interactive.simulate(spec)["method"] == "Tsit5"
    run = interactive.simulate({**SPRING, "method": "auto"})
    assert run["method"] == run["spec"]["method"] == "RK45"
    with pytest.raises(interactive.SpecError, match="Fixed-step Verlet needs"):
        interactive.resolve_spec({**SPRING, "method": "Verlet"})
    stepped = interactive.simulate({**SPRING, "method": "verlet", "num_steps": 300})
    assert stepped["method"] == "Verlet" and stepped["solver"]["internal_steps"] == 300
    damped = {"rhs": {"x": "v", "v": "-k*x - 0.5*v"}, "initial_state": {"x": 1.0, "v": 0.0}, "parameters": {"k": 4.0}, "t_span": [0.0, 20.0]}
    rows = {m: interactive.bifurcation({**damped, "method": m}, "k", 1.0, 4.0, steps=3) for m in ("RK45", "Vern7", "auto")}
    assert rows["auto"]["method"] == "RK45" and all(p["status"] == "ok" for r in rows.values() for p in r["points"])
    assert [p["final"] for p in rows["Vern7"]["points"]] == pytest.approx([p["final"] for p in rows["RK45"]["points"]], abs=1e-5)
    with pytest.raises(interactive.SpecError, match="adaptive integration"):
        interactive.bifurcation({**damped, "method": "Heun", "num_steps": 100}, "k", 1.0, 4.0, steps=3)


@pytest.mark.parametrize(("asked", "used"), [("RK45", "RK45"), ("auto", "RK45"), ("tsit5", "Tsit5")])
def test_a_fit_takes_the_methods_too(asked, used):
    t = np.linspace(0, 3, 13)
    fit = dynamis_fit_parameters(rhs={"x": "-a*x"}, initial_state={"x": 2.0}, param_names=["a"], initial_guess={"a": 0.3},
                                 data={"t": t.tolist(), "x": (2 * np.exp(-0.7 * t)).tolist()}, method=asked)
    assert fit["parameters"]["a"] == pytest.approx(0.7, rel=1e-5) and method_of(fit["spec"]["method"]).name == used
    with pytest.raises(ValueError, match="RK4 takes fixed steps"):
        dynamis_fit_parameters(rhs={"x": "-a*x"}, initial_state={"x": 2.0}, param_names=["a"], data={"t": t.tolist(), "x": t.tolist()}, method="RK4")
