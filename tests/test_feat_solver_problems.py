"""The problems that judge the integration methods (tests/quality/solver_problems.py) are themselves right, and the table that
runs the methods on them (tests/quality/solver_table.py) reports errors, failures and slow runs as what they are."""

from __future__ import annotations

import importlib.util
import math
import random
import sys
from types import SimpleNamespace

import mpmath
import numpy as np
import pytest
from scipy.integrate import DOP853, LSODA, Radau

from tests.quality import solver_problems, solver_table
from tests.quality.solver_problems import KINDS, PROBLEMS, closed_values, error, problem_of, text_function
from tribos.dynamis.engine import dynamis_simulate_ode
from tribos.dynamis.methods import Method

SOLVERS = {
    "LSODA": Method("LSODA", "", "multistep", 5, 1, LSODA, stiff=True),
    "DOP853": Method("DOP853", "", "explicit", 8, 12, DOP853),
    "Radau": Method("Radau", "", "implicit", 5, 3, Radau, stiff=True),
}
# Orbits, chaos, a pole and an ignition enlarge the error of each step; the others end within 1e-6.
GOALS = {"kepler": 1e-3, "arenstorf": 1e-2, "duffing": 1e-4, "tangent": 1e-3, "riccati": 1e-4, "adiabatic_reactor": 1e-5, "flame_ignition": 1e-5}
ids = [p.name for p in PROBLEMS]


def test_the_list_is_complete():
    assert len(PROBLEMS) >= 24 and len(set(ids)) == len(ids)
    assert {p.kind for p in PROBLEMS} == set(KINDS)
    for p in PROBLEMS:
        assert list(p.initial_state) == list(p.rhs) == list(p.expected) == list(p.largest), p.name
        assert p.digits >= 9 and p.obtained and (p.closed is None) != (p.plain is None), p.name
        assert all(map(math.isfinite, p.expected.values())), p.name
        # `largest` is rounded to three digits.
        assert all(abs(p.expected[n]) <= 1.006 * p.largest[n] for n in p.rhs), p.name


@pytest.mark.parametrize("problem", [p for p in PROBLEMS if p.closed], ids=lambda p: p.name)
def test_a_stored_value_is_that_of_its_formula(problem):
    assert error(problem, closed_values(problem)) < 1e-14


@pytest.mark.parametrize("problem", [p for p in PROBLEMS if p.plain], ids=lambda p: p.name)
def test_the_text_and_the_function_behind_the_reference_are_the_same_equations(problem):
    function, draw = text_function(problem)[0], random.Random(1)
    for _ in range(20):
        t = problem.t_span[1] * draw.random()
        y = [problem.largest[n] * draw.uniform(0.1, 0.9) for n in problem.rhs]
        plain = [float(v) for v in problem.plain(mpmath.mpf(t), [mpmath.mpf(v) for v in y], mpmath)]
        size = max(map(abs, plain))
        assert function(t, np.array(y)) == pytest.approx(plain, rel=1e-9, abs=1e-12 * size), problem.name


@pytest.mark.parametrize("problem", PROBLEMS, ids=ids)
def test_two_solvers_of_scipy_come_to_the_stored_values(problem):
    for name in ("LSODA", "Radau" if problem.stiff else "DOP853"):
        row = solver_table.run_one(SOLVERS[name], problem, rtol=1e-10, seconds=30)
        assert row.finished and row.error < GOALS.get(problem.name, 1e-6), row


@pytest.mark.parametrize("problem", PROBLEMS, ids=ids)
def test_tribos_takes_the_text_of_every_problem(problem):
    run = dynamis_simulate_ode(rhs=problem.rhs, initial_state=problem.initial_state, t_span=problem.t_span, parameters=problem.parameters,
                               method="LSODA" if problem.stiff else "DOP853", num_points=50)
    off = error(problem, [run["summary"][n]["final"] for n in problem.rhs])
    assert off < 100 * GOALS.get(problem.name, 1e-6)


def test_the_rocket_has_the_height_and_speed_that_were_given_for_it():
    values = problem_of("rocket_burn").expected
    assert (round(values["h"], 4), round(values["v"], 4)) == (6025.7299, 577.7440)


def test_the_stiff_references_are_the_published_ones():
    """The final values in vdpol.f, hires.f and orego.f of the Test Set for Initial Value Problem Solvers (University of Bari).
    There the time of the Van der Pol equation is t/1000, so that its speed is 1000 times ours."""
    published = {
        "van_der_pol_1000": [0.1706167732170483e1, -0.8928097010247975e-3],
        "hires": [0.7371312573325668e-3, 0.1442485726316185e-3, 0.5888729740967575e-4, 0.1175651343283149e-2, 0.2386356198831331e-2,
                  0.6238968252742796e-2, 0.2849998395185769e-2, 0.2850001604814231e-2],
        "oregonator": [0.1000814870318523e1, 0.1228178521549917e4, 0.1320554942846706e3],
    }
    for name, values in published.items():
        assert error(problem_of(name), values) < 1e-10, name


def test_a_wrong_value_is_a_large_error():
    problem = problem_of("picofarad_circuit")
    right = list(problem.expected.values())
    assert error(problem, right) == 0
    assert error(problem, [0.0, right[1]]) == 1  # a charge of 7e-12 C that was lost
    assert error(problem, [math.nan, right[1]]) == math.inf


def test_the_table_reports_a_slow_run_and_a_failed_one():
    def endless(rhs, initial, t_span, *, num_steps):
        try:
            while True:
                rhs(0.0, np.array(initial))
        except Exception:  # noqa: BLE001 - as a method that tries again after an error of the equations
            return None

    def broken(rhs, initial, t_span, *, num_steps):
        raise RuntimeError("no\nstep")

    problem = problem_of("draining_tank")
    slow = solver_table.run_one(Method("Slow", "", "explicit", 1, 1, fixed=endless), problem, seconds=0.05)
    assert slow.note == "longer than 0.05 s" and slow.error == math.inf and slow.calls > 0 and slow.seconds < 2
    failed = solver_table.run_one(Method("Broken", "", "explicit", 1, 1, fixed=broken), problem)
    assert failed.note == "RuntimeError: no step" and not failed.finished
    text = solver_table.summary([slow, failed], 1e-5)
    assert "draining_tank      none" in text


def test_a_method_for_separable_equations_is_told_which_state_is_the_velocity_of_which():
    def verlet(rhs, initial, t_span, *, num_steps, pairs):
        x, v = (np.array(part) for part in zip(*pairs, strict=True))
        y, h = np.array(initial), (t_span[1] - t_span[0]) / num_steps
        for i in range(num_steps):
            y[v] += h / 2 * rhs(i * h, y)[v]
            y[x] += h * y[v]
            y[v] += h / 2 * rhs((i + 1) * h, y)[v]
        return SimpleNamespace(y=y[:, None])

    method = Method("Verlet", "", "structure", 2, 1, fixed=verlet, needs="separable")
    coarse, fine = (solver_table.run_one(method, problem_of("large_pendulum"), steps=n).error for n in (4000, 8000))
    assert fine < 1e-3 and coarse / fine == pytest.approx(4, rel=0.05)


def test_a_method_runs_on_the_problems_that_suit_it():
    explicit, implicit = SOLVERS["DOP853"], SOLVERS["Radau"]
    splitting = Method("Verlet", "", "structure", 2, 1, fixed=lambda: None, needs="separable")
    assert [solver_table.suits(m, problem_of("robertson")) for m in (explicit, implicit, splitting)] == [False, True, False]
    assert [solver_table.suits(m, problem_of("thermostat")) for m in (explicit, implicit, splitting)] == [True, False, False]
    assert [solver_table.suits(m, problem_of("kepler")) for m in (explicit, implicit, splitting)] == [True, True, True]
    assert not solver_table.allowed(splitting, problem_of("arenstorf"))  # its accelerations depend on the speeds


def test_a_separable_problem_has_accelerations_without_speeds_or_time():
    for p in (p for p in PROBLEMS if p.separable):
        half, names = len(p.rhs) // 2, list(p.rhs)
        assert [p.rhs[n] for n in names[:half]] == names[half:], p.name
        function = text_function(p)[0]
        place = np.array(list(p.initial_state.values())) + 0.1
        moved = place + np.r_[np.zeros(half), np.ones(half)]
        assert (function(0.0, place)[half:] == function(1.0, moved)[half:]).all(), p.name


def test_importing_the_table_runs_nothing_and_a_misspelt_name_is_refused(capsys, monkeypatch):
    monkeypatch.setattr(solver_problems, "text_function", lambda problem: pytest.fail("a problem was run"))
    spec = importlib.util.spec_from_file_location("solver_table_again", solver_table.__file__)
    again = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, again)  # a dataclass looks its module up there
    spec.loader.exec_module(again)
    assert capsys.readouterr().out == ""
    with pytest.raises(SystemExit):
        solver_table.main(["--problems", "keppler"])
    assert "keppler" in capsys.readouterr().err
