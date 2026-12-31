"""The methods for stiff equations: the tableaus are proved from their numbers, stability from the stability function, and the
solvers on problems whose solution is known."""

from __future__ import annotations

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from order_conditions import largest_residual, largest_row_error, order_of
from scipy.integrate import solve_ivp
from scipy.sparse import csc_matrix

from tribos.dynamis.methods import implicit
from tribos.dynamis.methods.implicit import METHODS, KennedyCarpenter43, Rodas4, TRBDF2, backward_euler

ADAPTIVE = [m for m in METHODS if m.adaptive]
ITERATED = [TRBDF2, KennedyCarpenter43]
# Order of the solution, of the embedded one, and of the dense output.
ORDERS = {"TR-BDF2": (2, 3, 2), "ESDIRK43": (4, 3, 4), "Rosenbrock23": (2, 3, 2), "RODAS4": (4, 3, 3), "Rodas5P": (5, 4, 4)}
adaptive = pytest.mark.parametrize("method", ADAPTIVE, ids=lambda m: m.name)
iterated = pytest.mark.parametrize("solver", ITERATED, ids=lambda s: s.__name__)


@pytest.fixture(autouse=True)
def _no_warnings():
    """A division by zero or an overflow in a solver is a mistake, also when the result looks right."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def numbers(method):
    """a, a + gamma, b, b_hat, c, dense, of either family. For a Runge-Kutta method the first two are the same."""
    table = method.solver.tableau
    if isinstance(table, implicit.DirkTableau):
        return table.a, table.a, table.a[-1], table.b_hat, table.c, table.dense
    a, single, b, b_hat, dense = (x.tolist() for x in table.standard())
    return a, single, b, b_hat, table.alpha, dense


# --- the tableaus -----------------------------------------------------------------------------------------------------------


def test_the_lists_are_complete():
    assert {m.name for m in ADAPTIVE} == set(ORDERS)
    assert all(m.stiff and m.l_stable and m.use and m.source for m in METHODS)


@adaptive
def test_the_order_conditions_hold_up_to_the_stated_order_and_no_further(method):
    a, single, b, b_hat, _, _ = numbers(method)
    tol = 0 if method.name == "ESDIRK43" else 3e-14  # fractions are proved exactly
    order, embedded, _ = ORDERS[method.name]
    assert order_of(a, b, tol=tol, single=single, highest=6) == order == method.order
    assert order_of(a, b_hat, tol=tol, single=single, highest=6) == embedded
    assert method.solver.error_order == min(order, embedded)
    assert len(b) == method.stages


@adaptive
def test_the_times_of_the_stages_fit_the_rows(method):
    """The tree conditions are for y' = f(y). With f(t, y) they hold when each stage is at the time that its row gives, and the
    factor of df/dt is the sum of its row of gamma."""
    a, single, _, _, c, _ = numbers(method)
    assert largest_row_error(a, c) < 2e-14
    if single is not a:
        assert np.allclose(np.sum(single, axis=1) - np.sum(a, axis=1), method.solver.tableau.d, rtol=0, atol=2e-14)


@adaptive
def test_the_dense_output_has_its_order_and_ends_at_the_new_state(method):
    a, single, b, _, _, dense = numbers(method)
    order = ORDERS[method.name][2]
    exact = method.name == "ESDIRK43"
    for theta in (Fraction(1, 10), Fraction(1, 3), Fraction(3, 4)):
        theta = theta if exact else float(theta)
        weights = [sum(x * theta**p for p, x in enumerate(row, 1)) for row in dense]
        assert largest_residual(a, weights, order, single=single, theta=theta) <= (0 if exact else 5e-14)
        assert largest_residual(a, weights, order + 1, single=single, theta=theta) > 1e-6
    assert max(abs(float(sum(row) - x)) for row, x in zip(dense, b, strict=True)) <= (0 if exact else 5e-14)


def test_the_check_finds_a_wrong_digit():
    a, single, b, _, _, _ = numbers(next(m for m in ADAPTIVE if m.name == "Rodas5P"))
    single = [list(row) for row in single]
    single[4][2] += 1e-9
    assert order_of(a, b, tol=3e-14, single=single) < 5


# --- stability --------------------------------------------------------------------------------------------------------------


def stability_function(b_matrix, b, gamma):
    """R(z) = N(z) / (1 - gamma z)^s for y' = lambda y, z = h lambda, from R = 1 + z b (I - z B)^-1 1. B is lower triangular and
    nilpotent apart from its diagonal, so the numerator is a polynomial; its coefficients (lowest first) in the given numbers.

    The diagonal is 0 (an explicit first stage) or gamma."""
    s = len(b)
    # u_i(z) (1 - gamma z)^s as polynomials: u_i = (1 + z sum_{j<i} B_ij u_j) / (1 - z B_ii).
    one = gamma * 0 + 1

    def times(p, q):
        out = [one * 0] * (len(p) + len(q) - 1)
        for i, x in enumerate(p):
            for j, y in enumerate(q):
                out[i + j] += x * y
        return out

    def plus(p, q):
        size = max(len(p), len(q))
        return [(p[i] if i < len(p) else one * 0) + (q[i] if i < len(q) else one * 0) for i in range(size)]

    implicit_stages = sum(1 for i in range(s) if b_matrix[i][i] != 0)
    power = [[one]]
    for _ in range(implicit_stages):
        power.append(times(power[-1], [one, -gamma]))
    # u_i = p_i / (1 - gamma z)^k_i, where k_i counts the implicit stages up to i.
    parts, k = [], 0
    for i in range(s):
        total = power[k]
        for j, (p, kj) in enumerate(parts):
            total = plus(total, times([one * 0, one * b_matrix[i][j]], times(p, power[k - kj])))
        k += b_matrix[i][i] != 0
        parts.append((total, k))
    numerator = power[k]
    for weight, (p, kj) in zip(b, parts, strict=True):
        numerator = plus(numerator, times([one * 0, one * weight], times(p, power[k - kj])))
    return numerator, power[k]


def value(polynomial, z):
    return sum(float(x) * z**i for i, x in enumerate(polynomial))


def e_polynomial(numerator, denominator):
    """|D(iy)|^2 - |N(iy)|^2 as a polynomial in y^2, lowest power first. Never negative = |R| <= 1 on the imaginary axis."""
    def square(p):
        out = [p[0] * 0] * len(p)
        for i, x in enumerate(p):
            for j, y in enumerate(p):
                if (i + j) % 2 == 0:  # i^(i) * conj(i^(j)) = (-1)^((i - j) / 2)
                    out[(i + j) // 2] += x * y * (-1) ** (abs(i - j) // 2)
        return out

    size = max(len(numerator), len(denominator))
    numerator, denominator = ([*p, *[p[0] * 0] * (size - len(p))] for p in (numerator, denominator))
    return [d - n for d, n in zip(square(denominator), square(numerator), strict=True)]


def assert_a_stable(numerator, denominator, gamma):
    """The only pole, 1/gamma, is right of the axis; so by the maximum principle |R| <= 1 on the axis is enough."""
    assert gamma > 0
    e = np.array([float(x) for x in e_polynomial(numerator, denominator)])
    e[np.abs(e) < 1e-13] = 0  # rounding: the order of the method makes the low powers vanish
    e = np.trim_zeros(np.trim_zeros(e, "f"), "b")
    assert e[-1] > 0
    roots = np.roots(e[::-1])
    assert not any(abs(r.imag) < 1e-9 * abs(r) and r.real > 0 for r in roots), roots
    # Once more without the polynomial, on the axis and left of it.
    y = np.concatenate([[0], np.logspace(-3, 8, 2000)])
    for z in (1j * y, -y, -y + 1j * y, -0.01 * y + 1j * y):
        assert np.abs(value(numerator, z) / value(denominator, z)).max() <= 1 + 1e-12


@adaptive
def test_a_and_l_stability_follow_from_the_stability_function(method):
    _, single, b, _, _, _ = numbers(method)
    gamma = single[-1][-1]
    numerator, denominator = stability_function(single, b, gamma)
    # It is the stability function: it agrees with 1 + z b (I - z B)^-1 1.
    full = np.array([[float(x) for x in row] for row in single])
    for z in (-0.7, 2.1j, -3 + 1j):
        direct = 1 + z * np.array([float(x) for x in b]) @ np.linalg.solve(np.eye(len(b)) - z * full, np.ones(len(b)))
        assert abs(value(numerator, z) / value(denominator, z) - direct) < 1e-12
    assert_a_stable(numerator, denominator, float(gamma))
    # L-stable: also R -> 0 for z -> infinity, so the numerator is of lower degree.
    top = len(denominator) - 1
    assert all(abs(float(x)) < (1e-30 if method.name == "ESDIRK43" else 1e-13 * abs(float(gamma))) for x in numerator[top:])
    assert abs(float(denominator[top])) > 1e-7


def test_the_stability_check_refuses_a_method_that_is_not_stable():
    gamma = 0.1  # the two-stage SDIRK method of order 2 with this gamma is not A-stable
    with pytest.raises(AssertionError):
        assert_a_stable(*stability_function([[gamma, 0.0], [1 - 2 * gamma, gamma]], [0.5, 0.5], gamma), gamma)


@adaptive
def test_a_solver_does_what_the_stability_function_says(method):
    """One step of y' = lambda y is R(h lambda): this ties the code to the coefficients."""
    _, single, b, _, _, _ = numbers(method)
    numerator, denominator = stability_function(single, b, single[-1][-1])
    for rate in (-1.0, -30.0, -1e4):
        run = fixed_steps(method.solver, lambda t, y, rate=rate: rate * y, (0, 1), [1.0], 1)
        assert run.y[0, -1] == pytest.approx(value(numerator, rate) / value(denominator, rate), rel=1e-7, abs=1e-12)


# --- measured order ---------------------------------------------------------------------------------------------------------


def fixed_steps(solver, rhs, t_span, initial, count, **options):
    """The method with equal steps: its estimates of the error are taken away and the step is held by max_step."""
    kind = type("Equal", (solver,), {"tableau": solver.tableau, "looks_inside": False})
    kind.error_weights = np.zeros_like(solver.error_weights)
    h = (t_span[1] - t_span[0]) / count * (1 + 1e-14)
    run = solve_ivp(rhs, t_span, initial, method=kind, first_step=min(h, t_span[1] - t_span[0]), max_step=h, rtol=1e-11, atol=1e-13, **options)
    assert run.success and len(run.t) == count + 1
    return run


def coupled(t, y):
    """Nonlinear and with t in every equation; the solution is known. No number where a long trial step makes a or b negative."""
    a, b, c, d = y
    with np.errstate(invalid="ignore"):
        return np.array([2 * t * b**0.2 * d, 10 * t * np.exp(5 * (c - 1)) * d, 2 * t * d, -2 * t * np.log(a)])


def solution(t):
    s = np.sin(np.square(t))
    return np.array([np.exp(s), np.exp(5 * s), s + 1, np.cos(np.square(t))])


def coupled_jacobian(t, y):
    a, b, c, d = y
    e = np.exp(5 * (c - 1))
    return np.array([[0, 0.4 * t * b**-0.8 * d, 0, 2 * t * b**0.2], [0, 0, 50 * t * e * d, 10 * t * e], [0, 0, 0, 2 * t], [-2 * t / a, 0, 0, 0]])


@pytest.mark.parametrize("jac", [None, coupled_jacobian], ids=["differences", "given"])
@adaptive
def test_measured_order_of_the_steps_and_of_the_dense_output(method, jac):
    counts = {2: (80, 160, 320), 4: (40, 80, 160), 5: (30, 60, 120)}[method.order]
    ends, inside = [], []
    middle = np.linspace(0.2, 1.4, 173)
    for count in counts:
        run = fixed_steps(method.solver, coupled, (0.2, 1.4), solution(0.2), count, jac=jac, dense_output=True)
        ends.append(np.abs(run.y[:, -1] - solution(1.4)).max())
        inside.append(np.abs(run.sol(middle) - solution(middle)).max())
    measured = np.polyfit(np.log(counts), np.log(ends), 1)[0]
    assert -measured == pytest.approx(method.order, abs=0.35), ends
    # The error inside a step is one order better than the dense output alone, up to the order of the steps.
    expected = min(method.order, ORDERS[method.name][2] + 1)
    assert -np.polyfit(np.log(counts), np.log(inside), 1)[0] > expected - 0.35, inside


# --- stiff problems ---------------------------------------------------------------------------------------------------------


def robertson(t, y):
    fast, slow, last = 1e4 * y[1] * y[2], 0.04 * y[0], 3e7 * y[1] ** 2
    return [fast - slow, slow - fast - last, last]


def van_der_pol(t, y):
    return [y[1], 1000 * (1 - y[0] ** 2) * y[1] - y[0]]


@adaptive
def test_robertson(method):
    """Reference: the test set for initial value problem solvers (Bari), at 1e11, and SciPy's Radau at rtol 1e-11, at 40."""
    atol = np.array([1e-13, 1e-19, 1e-9])  # below the values at the end, 2e-8 and 8e-14
    run = solve_ivp(robertson, (0, 1e11), [1, 0, 0], method=method.solver, rtol=1e-5, atol=atol, t_eval=[40, 1e11])
    assert run.success
    assert run.y[:, 0] == pytest.approx([0.7158270688, 9.18553476e-6, 0.2841637457], rel=3e-4, abs=0)
    assert run.y[:, 1] == pytest.approx([0.2083340149701255e-07, 0.8333360770334713e-13, 0.9999999791665050], rel=5e-4, abs=0)
    assert np.abs(run.y.sum(axis=0) - 1).max() < 1e-9
    assert run.nfev < 10_000  # an explicit method needs about 1e14


@adaptive
def test_van_der_pol_with_mu_1000(method):
    """Reference: the same test set, there with the time divided by mu."""
    expected = [1.706167732170483, -0.8928097010247975e-3]
    for rtol, near in ((1e-3, 2e-2), (1e-6, 3e-4)):  # the first: with a loose iteration a method ended on the other branch
        run = solve_ivp(van_der_pol, (0, 2000), [2, 0], method=method.solver, rtol=rtol, atol=rtol / 100)
        assert run.success
        assert run.y[:, -1] == pytest.approx(expected, rel=near)
        assert len(run.t) < 6000


LINEAR = np.array([[-50_000.5, 49_999.5], [49_999.5, -50_000.5]])  # the rates -1 and -1e5


def forced(t, y):
    return LINEAR @ (y - [np.sin(t), np.cos(t)]) + [np.cos(t), -np.sin(t)]


def forced_solution(t):
    slow, fast = np.exp(-np.asarray(t, dtype=float)), np.exp(-1e5 * np.asarray(t, dtype=float))
    return np.array([np.sin(t) + slow + fast, np.cos(t) + slow - fast])


@pytest.mark.parametrize("jac", [None, LINEAR, csc_matrix(LINEAR), lambda t, y: LINEAR], ids=["none", "matrix", "sparse", "function"])
@adaptive
def test_a_stiff_linear_system_with_a_known_solution(method, jac):
    """Starts in the fast decay, 1e-5 long, and goes on to t = 5. The equations depend on the time."""
    times = np.concatenate([[0, 1e-6, 1e-5, 1e-4], np.linspace(0.01, 5, 60)])
    run = solve_ivp(forced, (0, 5), forced_solution(0.0), method=method.solver, rtol=1e-6, atol=1e-8, t_eval=times, jac=jac)
    assert run.success and np.array_equal(run.t, times)
    assert np.abs(run.y - forced_solution(times)).max() < 1e-4
    assert run.nfev < 50_000  # the stability of an explicit method asks for about 1.5e5 steps of 6 values


@adaptive
def test_a_smaller_tolerance_gives_a_smaller_error(method):
    errors = []
    for rtol in (1e-3, 1e-5, 1e-7):
        run = solve_ivp(coupled, (0.2, 2), solution(0.2), method=method.solver, rtol=rtol, atol=rtol)
        errors.append(np.abs(run.y[:, -1] - solution(2)).max())
        # The problem multiplies an error in c by up to 5 e^5 = 740. With error per step the error of a method of order 2 goes
        # with rtol^(2/3), and of the others, whose error is that of the order below, with rtol.
        assert errors[-1] < (200 * rtol ** (2 / 3) if method.order == 2 else 1000 * rtol)
    assert errors[0] > 100 * errors[2]


# --- what solve_ivp offers ----------------------------------------------------------------------------------------------------


@adaptive
def test_events_and_the_end_of_a_run(method):
    def ground(t, y):
        return y[0]

    ground.terminal, ground.direction = True, -1

    def top(t, y):
        return y[1]

    run = solve_ivp(lambda t, y: [y[1], -9.81], (0, 10), [2.0, 5.0], method=method.solver, events=(ground, top), rtol=1e-8, atol=1e-10)
    fall = (5 + math.sqrt(25 + 4 * 9.81)) / 9.81
    assert run.status == 1
    assert run.t_events[0] == pytest.approx([fall], rel=1e-7)
    assert run.t_events[1] == pytest.approx([5 / 9.81], rel=1e-7)
    assert run.t[-1] == run.t_events[0][0]


@adaptive
def test_backwards_in_time_and_the_tolerance_of_each_state(method):
    run = solve_ivp(coupled, (1.2, 0.4), solution(1.2), method=method.solver, rtol=1e-8, atol=[1e-9, 1e-8, 1e-9, 1e-9], dense_output=True)
    assert run.success and (np.diff(run.t) < 0).all()
    times = np.linspace(1.2, 0.4, 41)
    assert (np.abs(run.sol(times) - solution(times)) / np.maximum(1, solution(times))).max() < 1e-4
    assert run.sol(run.t) == pytest.approx(run.y, rel=1e-12)
    # A very small state counts only when its own tolerance says so.
    def two(t, y):
        return [-y[0], 1e-9 * np.cos(20 * t) * 20]

    fine = solve_ivp(two, (0, 1), [1, 0], method=method.solver, rtol=1e-6, atol=[1e-6, 1e-14])
    rough = solve_ivp(two, (0, 1), [1, 0], method=method.solver, rtol=1e-6, atol=[1e-6, 1e-6])
    assert len(fine.t) > 2 * len(rough.t)
    assert fine.y[1, -1] == pytest.approx(1e-9 * np.sin(20), rel=1e-3)


@adaptive
def test_step_options_and_wrong_input(method):
    run = solve_ivp(lambda t, y: -y, (0, 1), [1.0], method=method.solver, first_step=0.01, max_step=0.05)
    assert run.t[1] == pytest.approx(0.01) and np.diff(run.t).max() <= 0.05 * (1 + 1e-12)
    with pytest.raises(ValueError, match="shape"):
        solve_ivp(lambda t, y: -y, (0, 1), [1.0], method=method.solver, jac=np.eye(2))
    with pytest.raises(ValueError, match="complex"):
        solve_ivp(lambda t, y: 1j * y, (0, 1), [1.0 + 0j], method=method.solver)


@adaptive
def test_a_solution_that_ends_is_reported_and_not_continued(method):
    run = solve_ivp(lambda t, y: y**2, (0, 2), [1.0], method=method.solver, rtol=1e-6)  # 1 / (1 - t)
    assert not run.success or abs(run.y[0, -1]) > 1e10
    assert run.t[-1] < 1.001
    broken = solve_ivp(lambda t, y: y * np.nan, (0, 1), [1.0], method=method.solver)
    assert not broken.success and len(broken.t) == 1


@adaptive
def test_the_equations_are_not_asked_outside_the_span(method):
    asked = []

    def rhs(t, y):
        asked.append(t)
        return [np.sqrt(4 - t) - y[0]]

    assert solve_ivp(rhs, (1, 4), [0.0], method=method.solver, rtol=1e-6).success
    assert min(asked) >= 1 and max(asked) <= 4


# --- Newton's iteration -------------------------------------------------------------------------------------------------------


def checked(solver, rhs, seen, near=1.0):
    """The solver with a look at each step that it takes: every stage must solve z = h f(t, base + gamma z). The distance is
    measured as the change that Newton's method with a right Jacobian would still make, in units of the tolerance."""
    def look(self, h):
        for i in range(1, len(self.z)):
            state = self.y + self.a[i, :i + 1] @ self.z[:i + 1]
            t = self.t + self.c[i] * h
            f = np.asarray(rhs(t, state), dtype=float)
            jacobian = np.empty((self.n, self.n))
            for j in range(self.n):
                d = 1e-7 * max(abs(state[j]), 1e-6)
                moved = state.copy()
                moved[j] += d
                jacobian[:, j] = (np.asarray(rhs(t, moved)) - f) / d
            rest = np.linalg.solve(np.eye(self.n) - h * self.gamma * jacobian, h * f - self.z[i])
            scale = self.atol + self.rtol * np.abs(self.y)
            seen.append(float(np.sqrt(np.mean((self.gamma * rest / scale) ** 2))))
        super(kind, self)._accepted(h)

    kind = type("Checked", (solver,), {"tableau": solver.tableau, "_accepted": look})
    return kind


@iterated
def test_no_step_is_taken_whose_iteration_did_not_converge(solver):
    seen = []
    run = solve_ivp(van_der_pol, (0, 2000), [2, 0], method=checked(solver, van_der_pol, seen), rtol=1e-4, atol=1e-6)
    assert run.success and len(seen) == (len(run.t) - 1) * (len(solver.tableau.c) - 1)
    assert max(seen) < 0.05


@iterated
def test_with_a_wrong_jacobian_the_step_gets_small_and_the_result_stays_right(solver):
    """The iteration converges only for h * rate < about 1, so the steps are those of an explicit method."""
    seen = []

    def rhs(t, y):
        return -1000 * (y - np.cos(t))

    exact = (1e6 * np.cos(1) + 1e3 * np.sin(1)) / (1e6 + 1)  # what is left after the fast part
    wrong = solve_ivp(rhs, (0, 1), [0.0], method=checked(solver, rhs, seen), rtol=1e-6, atol=1e-8, jac=np.zeros((1, 1)))
    right = solve_ivp(rhs, (0, 1), [0.0], method=solver, rtol=1e-6, atol=1e-8)
    assert wrong.success and max(seen) < 0.05
    assert wrong.y[0, -1] == pytest.approx(exact, rel=1e-5) and right.y[0, -1] == pytest.approx(exact, rel=1e-5)
    assert len(wrong.t) > 3 * len(right.t)
    assert wrong.nlu > right.nlu


@iterated
def test_an_iteration_that_cannot_converge_ends_the_run_with_a_message(solver):
    calls = 0

    def noise(t, y):  # another value at every call: no equation can be solved
        nonlocal calls
        calls += 1
        return [1e30 * (-1) ** calls]

    run = solve_ivp(noise, (1, 2), [1.0], method=solver, first_step=0.1)
    assert not run.success and "step size" in run.message
    assert len(run.t) == 1 and calls < 5000


@iterated
def test_a_stage_without_a_value_makes_the_step_smaller(solver):
    def root(t, y):
        with np.errstate(invalid="ignore"):
            return [-np.sqrt(y[0]) if y[0] >= 0 else np.nan]

    run = solve_ivp(root, (0, 1.9), [1.0], method=solver, first_step=1.9, rtol=1e-7, atol=1e-9)  # (1 - t/2)^2, zero at 2
    assert run.success
    assert run.y[0, -1] == pytest.approx(0.05**2, abs=1e-6)


def test_a_rosenbrock_method_without_the_time_derivative_would_lose_its_order(monkeypatch):
    """Shows that df/dt has a part in the result, so that the measured orders above are a proof of it."""
    def errors():
        found = []
        for count in (20, 40):
            run = fixed_steps(Rodas4, lambda t, y: [np.cos(3 * t) * y[0]], (0, 1), [1.0], count)
            found.append(abs(run.y[0, -1] - np.exp(np.sin(3) / 3)))
        return found

    with_it = errors()
    assert with_it[0] / with_it[1] > 13  # at least order 4; on this simple equation it is 5
    monkeypatch.setattr(implicit, "_time_derivative", lambda fun, t, y, f, h: np.zeros_like(y))
    without = errors()
    assert without[1] > 100 * with_it[1] and without[0] / without[1] < 5


# --- backward Euler -------------------------------------------------------------------------------------------------------------


def test_backward_euler_gives_the_numbers_of_a_textbook():
    run = backward_euler(lambda t, y: -2 * y, [1.0], (0, 1), num_steps=10)
    assert run.y[0] == pytest.approx([1.2**-i for i in range(11)], rel=1e-12)
    assert run.success and run.t == pytest.approx(np.linspace(0, 1, 11)) and run.nfev > 0
    assert np.array_equal(run.y, backward_euler(lambda t, y: -2 * y, [1.0], (0, 1), step_size=0.1).y)
    # y_new = y + h t_new y_new^2, the root near y
    one = backward_euler(lambda t, y: t * y**2, [1.0], (0, 0.2), num_steps=1)
    assert one.y[0, 1] == pytest.approx((1 - math.sqrt(1 - 4 * 0.04)) / 0.08, rel=1e-12)


def test_backward_euler_has_order_one_and_stands_a_stiff_equation():
    errors = [np.abs(backward_euler(coupled, solution(0.2), (0.2, 1), num_steps=n).y[:, -1] - solution(1)).max() for n in (400, 800, 1600)]
    assert -np.polyfit(np.log([400, 800, 1600]), np.log(errors), 1)[0] == pytest.approx(1, abs=0.1)
    # R(z) = 1 / (1 - z), from its tableau A = [[1]], b = [1].
    numerator, denominator = stability_function([[1.0]], [1.0], 1.0)
    assert (numerator, denominator) == ([1, 0], [1, -1])  # zero for z -> infinity: L-stable
    assert_a_stable(numerator, denominator, 1.0)
    run = backward_euler(lambda t, y: -1e6 * (y - np.cos(t)), [0.0], (0, 1), num_steps=20)
    assert run.y[0, 1:] == pytest.approx(np.cos(run.t[1:]), abs=1e-4)


def test_backward_euler_refuses_what_it_cannot_do():
    with pytest.raises(RuntimeError, match="step 1 .*more steps"):
        backward_euler(lambda t, y: y**2, [1.0], (0, 1), num_steps=2)  # 1 - 4 h y < 0: the equation has no solution
    with pytest.raises(ValueError, match="num_steps"):
        backward_euler(lambda t, y: y, [1.0], (0, 1), num_steps=0)
    with pytest.raises(ValueError, match="time span"):
        backward_euler(lambda t, y: y, [1.0], (1, 0), num_steps=3)
