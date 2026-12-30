"""The explicit Runge-Kutta methods: every tableau is proved from its numbers, and every order is measured as well."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from mpmath import mp, mpf
from order_conditions import TREES_PER_ORDER, density, largest_residual, nodes, order_of, residuals, rooted_trees
from numpy.polynomial.chebyshev import chebvander
from scipy.integrate import solve_ivp

from tribos.dynamis.fixed_step import rk4_integrate
from tribos.dynamis.methods import _key, scipy_methods
from tribos.dynamis.methods.explicit import METHODS, TABLEAUS

ADAPTIVE = [m for m in METHODS if m.adaptive]
FIXED = [m for m in METHODS if not m.adaptive]
EXACT = 1e-22  # of tableaus with 30 digits, whose largest coefficients are about 1e4
adaptive = pytest.mark.parametrize("method", ADAPTIVE, ids=lambda m: m.name)
fixed = pytest.mark.parametrize("method", FIXED, ids=lambda m: m.name)


def coupled(t, y):
    """Nonlinear and with t in every equation; the solution is known."""
    a, b, c, d = y
    return np.array([2 * t * b**0.2 * d, 10 * t * np.exp(5 * (c - 1)) * d, 2 * t * d, -2 * t * np.log(a)])


def solution(t):
    s = np.sin(np.square(t))
    return np.array([np.exp(s), np.exp(5 * s), s + 1, np.cos(np.square(t))])


def long_numbers(rows):
    """With 60 digits: the products of fractions of 30-digit decimals would get very long."""
    with mp.workdps(60):
        return [[mpf(x.numerator) / x.denominator for x in row] for row in rows]


def slope(steps, errors):
    """The measured order: the slope of log(error) against log(h)."""
    return float(np.polyfit(np.log(steps), np.log(errors), 1)[0])


# --- the check itself -------------------------------------------------------------------------------------------------------


def test_the_trees_are_counted_right():
    assert tuple(len(rooted_trees(n)) for n in range(1, 11)) == TREES_PER_ORDER
    assert sorted(density(t) for t in rooted_trees(4)) == [4, 8, 12, 24]


def test_the_check_finds_a_wrong_coefficient_and_the_order_of_an_implicit_method():
    a, b = [list(row) for row in TABLEAUS["RK4"].a], TABLEAUS["RK4"].weights
    assert order_of(a, b, tol=0) == 4
    a[2][1] += Fraction(1, 1000)
    assert order_of(a, b, tol=1e-9) == 1
    root = 3**0.5 / 6
    assert order_of([[0.25, 0.25 - root], [0.25 + root, 0.25]], [0.5, 0.5]) == 4


# --- the tableaus -----------------------------------------------------------------------------------------------------------


@adaptive
def test_a_pair_has_the_order_that_it_states(method):
    pair = method.solver.pair
    a, zeros = pair.a, (Fraction(0),) * (len(pair.a) - pair.stages - 1)
    weights = (*pair.weights, Fraction(0), *zeros)
    embedded = tuple(b - e for b, e in zip(weights, (*pair.error, *zeros), strict=True))
    a, (weights, embedded) = long_numbers(a), long_numbers([weights, embedded])
    with mp.workdps(60):
        assert order_of(a, weights, tol=EXACT, highest=pair.order + 1) == pair.order == method.order
        assert min(pair.order, order_of(a, embedded, tol=EXACT, highest=pair.order + 1)) == pair.error_order
    assert any(pair.error)
    assert (len(pair.weights), len(pair.error)) == (method.stages, method.stages + 1)


@adaptive
def test_a_dense_output_has_the_order_that_it_states(method):
    pair = method.solver.pair

    def weights(theta):
        return [sum(x * theta**p for p, x in enumerate(row, 1)) for row in pair.dense]

    # A residual is a polynomial in theta that is zero at 0. Zero at as many other places as its degree, it is zero everywhere.
    degree = max(pair.dense_order, *map(len, pair.dense))
    a, known, beyond = long_numbers(pair.a), {}, 0.0
    with mp.workdps(60):
        for theta in (Fraction(k, degree + 1) for k in range(1, degree + 1)):
            (b,), x = long_numbers([weights(theta)]), mpf(theta.numerator) / theta.denominator
            left = residuals(a, b, pair.dense_order + 1, theta=x, known=known)
            assert max(abs(v) for t, v in left.items() if nodes(t) <= pair.dense_order) < EXACT
            beyond = max(beyond, *(abs(v) for t, v in left.items() if nodes(t) > pair.dense_order))
    assert beyond > 1e-7  # and no higher order is there without being stated
    ends = weights(Fraction(1))
    assert max(abs(x - y) for x, y in zip(ends, pair.weights, strict=False)) < EXACT
    assert max(map(abs, ends[pair.stages:])) < EXACT
    assert pair.dense_order >= (4 if pair.order >= 4 else 3)


@adaptive
def test_the_floats_of_a_solver_are_those_of_its_tableau(method):
    kind, pair = method.solver, method.solver.pair
    assert np.array_equal(kind.B, [float(x) for x in pair.weights])
    for i in range(pair.stages):
        assert np.array_equal(kind.A[i, :i], [float(x) for x in pair.a[i]]) and not kind.A[i, i:].any()
    assert np.allclose(kind.A.sum(axis=1), kind.C[:pair.stages], atol=1e-13)
    assert kind.C[0] == 0 and kind.C[pair.stages] == 1
    assert largest_residual(kind.A.tolist(), kind.B.tolist(), pair.order) < 1e-10
    # The two ways to write the dense output are the polynomial of the tableau.
    ends = np.append(kind.B, np.zeros(len(pair.dense) - pair.stages))
    for theta in (Fraction(1, 7), Fraction(2, 5), Fraction(8, 9)):
        exact = np.array([float(sum(x * theta**p for p, x in enumerate(row, 1))) for row in pair.dense])
        waves = chebvander(float(2 * theta - 1), len(pair.dense[0]) - 1)[0]
        for weights in (float(theta) * (kind.P_first @ waves), ends + float(theta - 1) * (kind.P_second @ waves)):
            assert np.allclose(weights, exact, rtol=0, atol=2e-15 * max(1, np.abs(kind.P_first).max()))


@pytest.mark.parametrize("name", TABLEAUS)
def test_a_fixed_step_tableau_has_the_order_that_it_states(name):
    tableau = TABLEAUS[name]
    assert order_of(tableau.a, tableau.weights, tol=0, highest=tableau.order + 1) == tableau.order


# --- the measured orders ----------------------------------------------------------------------------------------------------


def with_50_digits(pair, count, end=1.5):
    """(state, error) at the end of `count` equal steps through the coupled equations, from the tableau itself."""
    a, c = long_numbers(pair.a[:pair.stages + 1]), [sum(row, Fraction(0)) for row in pair.a]
    with mp.workdps(50):
        c, h, y = [mpf(x.numerator) / x.denominator for x in c], mpf(end) / count, [mpf(1), mpf(1), mpf(1), mpf(1)]
        for i in range(count):
            slopes = []
            for row, node in zip(a, c, strict=False):
                p, q, r, s = there = [v + h * sum(x * k[n] for x, k in zip(row, slopes, strict=True)) for n, v in enumerate(y)]
                t = (i + node) * h
                slopes.append((2 * t * mp.root(q, 5) * s, 10 * t * mp.exp(5 * (r - 1)) * s, 2 * t * s, -2 * t * mp.log(p)))
            y = there  # the last row is the state at the end of the step
        s = mp.sin(mpf(end) ** 2)
        right = [mp.exp(s), mp.exp(5 * s), s + 1, mp.cos(mpf(end) ** 2)]
        return np.array(y, dtype=float), float(max(abs(v - w) for v, w in zip(y, right, strict=True)))


@pytest.mark.parametrize("method", [m for m in ADAPTIVE if m.order >= 6], ids=lambda m: m.name)
def test_the_order_of_a_high_pair_is_measured_below_the_rounding_of_floats(method):
    """In floats the errors of the orders 8 and 9 are down to rounding before the steps are small enough to show the order."""
    # The first term of the error is very small in Vern6: it takes shorter steps until it is the largest.
    end, counts = (1.0, (256, 512)) if method.order == 6 else (0.7, (128, 256))
    errors = [with_50_digits(method.solver.pair, n, end)[1] for n in counts]
    assert slope([1 / n for n in counts], errors) == pytest.approx(method.order, abs=0.12), errors
    # The solver does the same steps in floats.
    assert np.allclose(one_grid(method, 24).y[:, -1], with_50_digits(method.solver.pair, 24)[0], rtol=0,
                       atol=2e-10 if method.name == "Vern6" else 1e-11)

def one_grid(method, count, end=1.5):
    h = end / count
    return solve_ivp(coupled, (0, end), solution(0), method=method.solver, first_step=h, max_step=h * (1 + 1e-12), rtol=1e6, atol=1e6,
                     dense_output=True)


COUNTS = {3: (60, 90, 140, 200), 4: (40, 60, 90, 140), 5: (30, 45, 70, 100), 6: (16, 24, 36, 54), 7: (16, 24, 36, 48), 8: (16, 24, 32, 40), 9: (20, 24, 28, 32)}


@adaptive
def test_the_error_of_a_pair_falls_with_its_order(method):
    counts, ends, inner = COUNTS[method.order], [], []
    looks = np.linspace(0, 1.5, 1001)
    for count in counts:
        run = one_grid(method, count)
        assert run.success and len(run.t) - 1 == count
        ends.append(np.abs(run.y[:, -1] - solution(1.5)).max())
        inner.append(np.abs(run.sol(looks) - solution(looks)).max())
    measured = slope([1 / n for n in counts], ends)
    # The orders 8 and 9 are measured with more digits above; here only that they lose none of it in floats.
    assert method.order - (0.35 if method.order < 8 else 0.75) < measured < method.order + (1.2 if method.order < 8 else 2.2), ends
    # A dense output of order q adds an error of h^(q + 1) to that of the states.
    assert slope([1 / n for n in counts], inner) > min(method.order, method.solver.pair.dense_order + 1) - 0.45, inner


@adaptive
def test_the_error_within_one_step_falls_with_the_order_of_the_dense_output(method):
    order = method.solver.pair.dense_order
    steps, errors = np.array([0.4, 0.3, 0.22, 0.16]) * (1 if order > 4 else 0.25), []
    for h in steps:
        solver = method.solver(coupled, 0.8, solution(0.8), 3.0, first_step=h, rtol=1e6, atol=1e6)
        solver.step()
        times = 0.8 + h * np.linspace(0.05, 0.95, 19)
        errors.append(np.abs(solver.dense_output()(times) - solution(times)).max())
    assert slope(steps, errors) > order + 1 - 0.5, errors


@fixed
def test_the_error_of_a_fixed_step_method_falls_with_its_order(method):
    counts = {1: (800, 1600, 3200), 2: (200, 400, 800)}.get(method.order, (60, 100, 160))
    runs = [method.fixed(coupled, list(solution(0)), (0, 1.5), num_steps=n) for n in counts]
    errors = [np.abs(run.y[:, -1] - solution(1.5)).max() for run in runs]
    assert method.order - 0.3 < slope([1 / n for n in counts], errors) < method.order + 0.9, errors
    assert [run.nfev for run in runs] == [method.stages * n for n in counts]


# --- as a method of solve_ivp -----------------------------------------------------------------------------------------------


@adaptive
@pytest.mark.parametrize("rtol", [1e-5, 1e-8])
def test_the_error_follows_the_tolerance(method, rtol):
    run, usual = (solve_ivp(coupled, (0, 2), solution(0), method=kind, rtol=rtol, atol=rtol, t_eval=np.linspace(0, 2, 50))
                  for kind in (method.solver, "RK23" if method.order == 3 else "RK45"))
    assert run.success
    # b reaches 148 and the equation magnifies errors: with SciPy's RK45 the error is up to 2e3 times the tolerance.
    assert np.abs(run.y - solution(run.t)).max() < 6e3 * rtol
    assert run.nfev < 3 * usual.nfev


@adaptive
def test_events_output_times_and_a_tolerance_for_each_state(method):
    def fall(t, y):
        return [y[1], -9.81]

    def ground(t, y):
        return y[0]

    def top(t, y):
        return y[1]

    ground.terminal, ground.direction = True, -1
    times = np.linspace(0, 1.8, 7)
    run = solve_ivp(fall, (0, 10), [2.0, 10.0], method=method.solver, events=[ground, top], t_eval=times, max_step=0.3, atol=[1e-9, 1e-7],
                    rtol=1e-8, dense_output=True)
    lands = (10 + np.sqrt(100 + 4 * 9.81)) / 9.81
    assert run.status == 1
    # Vern6 multiplies slopes by up to 4e3 in its last stages, which costs it a digit or two of the rounding.
    digits = 1e-11 if method.name == "Vern6" else 1e-12
    assert run.t_events[0] == pytest.approx([lands], rel=digits) and run.t_events[1] == pytest.approx([10 / 9.81], rel=digits)
    assert np.allclose(run.y[0], 2 + 10 * times - 4.905 * times**2, rtol=0, atol=10 * digits) and np.array_equal(run.t, times)
    assert np.diff(run.sol.ts).max() <= 0.3 + 1e-12


@adaptive
def test_backward_in_time_and_back_again(method):
    rtol = 1e-7 if method.order == 3 else 1e-10
    there = solve_ivp(coupled, (1.2, 0.2), solution(1.2), method=method.solver, rtol=rtol, atol=rtol, t_eval=[1.0, 0.61, 0.2], dense_output=True)
    assert np.allclose(there.y, solution(there.t), atol=1e3 * rtol)
    assert np.allclose(there.sol(0.77), solution(0.77), atol=1e3 * rtol)


@adaptive
def test_the_dense_output_meets_the_states_at_both_ends_of_a_step(method):
    solver = method.solver(coupled, 0.0, solution(0.0), 2.0, rtol=1e-6, atol=1e-8)
    for _ in range(5):
        solver.step()
        dense = solver.dense_output()
        assert np.array_equal(dense(solver.t), solver.y) and np.array_equal(dense(solver.t_old), solver.y_old)
        assert np.array_equal(dense(np.array([solver.t_old, solver.t])).T, [solver.y_old, solver.y])
        middle = (solver.t + solver.t_old) / 2
        assert np.allclose(dense(np.nextafter(middle, -1)), dense(np.nextafter(middle, 9)), rtol=1e-11)


@adaptive
def test_a_dense_output_loses_no_digits_inside_a_step(method):
    solver = method.solver(lambda t, y: np.array([1.0, 2 * t]), 0.0, [0.0, 0.0], 1.0, first_step=1.0)
    solver.step()
    times = np.linspace(0, 1, 101)
    assert np.allclose(solver.dense_output()(times), [times, times**2], rtol=0, atol=2e-13)


@adaptive
def test_the_error_estimate_sees_an_equation_of_the_time_alone(method):
    """Some embedded pairs give the error 0 for y' = f(t) and then take steps of any length."""
    run = solve_ivp(lambda t, y: [np.cos(3 * t) * np.exp(-t / 5)], (0, 20), [0.0], method=method.solver, rtol=1e-6, atol=1e-7)
    rate = complex(-0.2, 3)
    assert run.y[0, -1] == pytest.approx(((np.exp(20 * rate) - 1) / rate).real, abs=1e-4)


@adaptive
def test_a_slope_that_is_not_finite_ends_the_run_with_a_failure(method):
    run = solve_ivp(lambda t, y: y**2, (0, 2), [1.0], method=method.solver, rtol=1e-6, atol=1e-8)
    assert not run.success and run.t[-1] == pytest.approx(1.0, abs=1e-3)


def test_the_high_orders_reach_nearly_every_digit_of_an_orbit():
    def orbit(t, y):
        r = np.hypot(y[0], y[1]) ** 3
        return [y[2], y[3], -y[0] / r, -y[1] / r]

    e = 0.5
    start = [1 - e, 0, 0, np.sqrt((1 + e) / (1 - e))]
    for method in ADAPTIVE:
        if method.order >= 7:
            run = solve_ivp(orbit, (0, 20 * np.pi), start, method=method.solver, rtol=1e-13, atol=1e-14)
            assert np.abs(run.y[:, -1] - start).max() < 2e-9, method.name


# --- strong stability -------------------------------------------------------------------------------------------------------


def ssp_coefficient(a, b):
    """The largest r with r K (I + r K)^-1 >= 0 and its row sums <= 1 (Kraaijevanger 1991), K = [[A, 0], [b, 0]]."""
    s = len(b)
    k = np.zeros((s + 1, s + 1))
    k[:s, :s], k[s, :s] = a, b

    def holds(r):
        m = r * k @ np.linalg.inv(np.eye(s + 1) + r * k)
        return m.min() > -1e-12 and m.sum(axis=1).max() < 1 + 1e-12

    return max((r for r in np.linspace(0, 4, 401) if holds(r)), default=0.0)


def test_the_strong_stability_methods_keep_the_total_variation():
    shu = TABLEAUS["SSP33"]
    square = np.zeros((3, 3))
    for i, row in enumerate(shu.a):
        square[i, :i] = [float(x) for x in row]
    assert ssp_coefficient(square, [float(x) for x in shu.weights]) == pytest.approx(1.0)
    pair = next(m.solver for m in ADAPTIVE if m.name == "SSP43")
    assert ssp_coefficient(pair.A, pair.B) == pytest.approx(2.0)

    cells = 100
    wave = np.where((np.arange(cells) > 20) & (np.arange(cells) < 50), 1.0, 0.0)

    def upwind(t, u):  # Burgers; Euler is stable for steps up to 1/cells
        return -cells * (u**2 - np.roll(u, 1) ** 2) / 2

    def variation(u):
        return np.abs(u - np.roll(u, 1, axis=0)).sum(axis=0)

    run = solve_ivp(upwind, (0, 0.5), wave, method=pair, max_step=2 / cells, rtol=1e-2, atol=1e-2)
    assert np.diff(variation(run.y)).max() < 1e-12
    grid = next(m.fixed for m in FIXED if m.name == "SSP33")(upwind, list(wave), (0, 0.5), num_steps=50)
    assert np.diff(variation(grid.y)).max() < 1e-12


# --- fixed steps ------------------------------------------------------------------------------------------------------------


def test_rk4_gives_the_same_bits_as_before():
    """The checks moved into a shared function; the arithmetic must not have changed."""
    y, h, times = solution(0), 1.5 / 40, np.linspace(0, 1.5, 41)
    expected = [y]
    for t in map(float, times[:-1]):
        k1 = coupled(t, y)
        k2 = coupled(t + h / 2, y + h * k1 / 2)
        k3 = coupled(t + h / 2, y + h * k2 / 2)
        k4 = coupled(t + h, y + h * k3)
        y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        expected.append(y)
    run = rk4_integrate(coupled, list(solution(0)), (0, 1.5), num_steps=40)
    assert np.array_equal(run.y.T, expected) and np.array_equal(run.t, times)
    assert run.message == "Completed the requested fixed-step RK4 grid." and run.nfev == 160
    assert next(m for m in METHODS if m.name == "RK4").fixed is rk4_integrate


@fixed
def test_every_fixed_step_method_checks_its_input_like_rk4(method):
    def decay(t, y):
        return -y

    run = method.fixed(decay, [1.0, 2.0], (0, 1), step_size=0.25)
    same = method.fixed(decay, [1.0, 2.0], (0, 1), num_steps=4)
    assert np.array_equal(run.y, same.y) and run.y.shape == (2, 5) and run.success and run.sol is None
    for arguments, words in (({}, "needs step_size or num_steps"), ({"step_size": 0.3}, "integer number"), ({"num_steps": 0}, "from 1 to 9999"),
                             ({"step_size": 0.25, "num_steps": 5}, "disagree"), ({"step_size": -1.0}, "positive and finite")):
        with pytest.raises(ValueError, match=words) as caught:
            method.fixed(decay, [1.0], (0, 1), **arguments)
        assert method.name in str(caught.value)
    with pytest.raises(ValueError, match="increasing"):
        method.fixed(decay, [1.0], (1, 0), num_steps=4)
    with pytest.raises(ValueError, match="initial values"):
        method.fixed(decay, [np.nan], (0, 1), num_steps=4)
    with np.errstate(invalid="ignore"), pytest.raises(RuntimeError, match=f"{method.name} produced a non-finite state at step 1"):
        method.fixed(lambda t, y: y * np.inf, [1.0], (0, 1), num_steps=4)


def test_no_name_is_used_twice():
    words = [w for m in (*METHODS, *scipy_methods.METHODS) for w in {_key(m.name), *map(_key, m.aliases)}]
    assert len(words) == len(set(words))
    assert all(m.family == "explicit" and m.use and m.source and not m.stiff for m in METHODS)
