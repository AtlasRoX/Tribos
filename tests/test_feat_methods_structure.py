"""The methods that keep the structure of mechanics: their coefficients, their order, and what they are for."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from functools import cache
from typing import Any

import numpy as np
import pytest
import sympy as sp
from order_conditions import largest_residual, largest_row_error, order_of

from tribos.dynamis.engine import _build_ode_exprs
from tribos.dynamis.fixed_step import MAX_FIXED_STEPS, rk4_integrate
from tribos.dynamis.methods.structure import (
    COLLOCATIONS,
    METHODS,
    NYSTROMS,
    SPLITTINGS,
    separable_pairs,
)

BY_NAME = {m.name: m for m in METHODS}
SEPARABLE = [m.name for m in METHODS if m.needs == "separable"]
GAUSS = [m.name for m in METHODS if not m.needs]
OSCILLATOR = {"x": "v", "v": "-k*x/m"}


def run(name: str, rhs: Any, initial: Any, t_span: tuple[float, float], n: int, pairs: Any = None) -> Any:
    fixed = BY_NAME[name].fixed
    assert fixed is not None
    return fixed(rhs, list(initial), t_span, num_steps=n, pairs=pairs)


# --- The order conditions, from the coefficients alone -----------------------------------------------------------------------


@cache
def _forests(total: int, largest: int) -> tuple[tuple[Any, ...], ...]:
    """Every multiset of trees whose orders, each with one added for the branch, sum up to total. largest bounds the place of a
    tree in the list of all trees, so that no multiset comes twice."""
    if total == 0:
        return ((),)
    found = []
    for place, tree in enumerate(t for q in range(1, total) for t in trees(q)):
        if place > largest:
            break
        if (left := total - _order(tree) - 1) >= 0:
            found += [(tree, *rest) for rest in _forests(left, place)]
    return tuple(found)


@cache
def trees(order: int) -> tuple[Any, ...]:
    """The special Nystrom trees of x' = v, v' = f(x) with this order. A branch passes a node of x' = v, so it counts for one more.
    A tree is (the number of branches that end at that node, tree, tree, ...)."""
    return tuple((leaves, *forest) for leaves in range(order) for forest in _forests(order - 1 - leaves, 10**9))


def _order(tree: Any) -> int:
    return 1 + tree[0] + sum(_order(child) + 1 for child in tree[1:])


def nystrom_defects(c: np.ndarray, a: np.ndarray, p: np.ndarray, b: np.ndarray, order: int) -> Iterator[float]:
    """How far the conditions of this order are missed: those of the velocity for the trees of the order, those of the position
    for the trees with one node less."""

    def grown(tree: Any) -> float:  # f along the exact solution is this times t^(order - 1)
        return math.prod(grown(s) / (_order(s) * (_order(s) + 1)) for s in tree[1:])

    def staged(tree: Any) -> np.ndarray:
        out = np.asarray(c, dtype=float) ** tree[0]
        for s in tree[1:]:
            out = out * (a @ staged(s))
        return out

    for tree in trees(order):
        yield abs(float(b @ staged(tree)) - grown(tree) / order)
    for tree in trees(order - 1) if order > 1 else ():
        yield abs(float(p @ staged(tree)) - grown(tree) / (order * (order - 1)))


def as_nystrom(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if name in NYSTROMS:
        tableau = NYSTROMS[name]
        return tableau.c, tableau.a, tableau.p, tableau.b
    kicks, at = np.array(SPLITTINGS[name].kicks), np.cumsum(SPLITTINGS[name].drifts)
    c = at[:-1]
    return c, np.tril(np.subtract.outer(c, c) * kicks, -1), kicks * (at[-1] - c), kicks


def test_the_trees_are_all_there():
    assert [len(trees(q)) for q in range(1, 10)] == [1, 1, 2, 3, 6, 10, 20, 36, 72]  # Hairer, Norsett, Wanner, II.14


@pytest.mark.parametrize("name", SEPARABLE)
def test_order_conditions_of_the_separable_methods(name):
    tableau, order = as_nystrom(name), BY_NAME[name].order
    assert max(d for q in range(1, order + 1) for d in nystrom_defects(*tableau, q)) < 1e-14
    assert max(nystrom_defects(*tableau, order + 1)) > 1e-7  # it has this order and no higher one
    if name in SPLITTINGS:
        assert len(SPLITTINGS[name].drifts) == len(SPLITTINGS[name].kicks) + 1
        assert abs(math.fsum(SPLITTINGS[name].drifts) - 1) < 1e-15


@pytest.mark.parametrize("name", GAUSS)
def test_order_conditions_of_gauss(name):
    tableau, order = COLLOCATIONS[name], BY_NAME[name].order
    a, b = tableau.a.tolist(), tableau.b.tolist()
    assert largest_residual(a, b, order) < 1e-15
    assert order_of(a, b) == order  # and no higher one
    assert largest_row_error(a, tableau.c.tolist()) < 1e-15


# --- The measured order ------------------------------------------------------------------------------------------------------


def measured(solve: Callable[[int], np.ndarray], exact: np.ndarray, first: int, second: int) -> tuple[float, float]:
    coarse, fine = (float(np.max(np.abs(solve(n) - exact))) for n in (first, second))
    return math.log(coarse / fine) / math.log(second / first), fine


def driven(t: float, y: np.ndarray) -> list[float]:
    """Nonlinear and driven, solved by x = sin(t), z = cos(2t). The states are given as x, vz, z, vx, so pairs matter."""
    x, vz, z, vx = y
    s, c = math.sin(t), math.cos(2 * t)
    return [vx, x * x * z - s * s * c - 4 * c, vz, x * z - s * c - s]


def driven_at(t: float) -> np.ndarray:
    return np.array([math.sin(t), -2 * math.sin(2 * t), math.cos(2 * t), math.cos(t)])


@pytest.mark.parametrize(("name", "first", "second"), [
    ("Verlet", 200, 400), ("ForestRuth4", 60, 120), ("PEFRL4", 40, 80), ("BlanesMoan4", 40, 80), ("Yoshida6", 40, 80),
    ("BlanesMoan6", 12, 24), ("KahanLi8", 12, 20), ("Nystrom5", 40, 80)])
def test_measured_order_of_the_separable_methods(name, first, second):
    order, error = measured(lambda n: run(name, driven, driven_at(0), (0, 3), n, ((0, 3), (2, 1))).y[:, -1], driven_at(3), first, second)
    assert abs(order - BY_NAME[name].order) < 0.5, (order, error)
    assert error < 1e-3


@pytest.mark.parametrize(("name", "first", "second"), [("GaussLegendre4", 20, 40), ("GaussLegendre6", 12, 24)])
def test_measured_order_of_gauss(name, first, second):
    def rhs(t: float, y: np.ndarray) -> list[float]:  # solved by y = 1/(2 - sin(t)), z = exp(sin(t))
        return [y[0] ** 2 * math.cos(t), y[1] * math.cos(t) + y[1] * (y[0] * (2 - math.sin(t)) - 1)]

    exact = np.array([1 / (2 - math.sin(4)), math.exp(math.sin(4))])
    order, error = measured(lambda n: run(name, rhs, [0.5, 1.0], (0, 4), n).y[:, -1], exact, first, second)
    assert abs(order - BY_NAME[name].order) < 0.4, (order, error)
    assert error < 1e-4


# --- Symplecticity -----------------------------------------------------------------------------------------------------------


def structure_defect(solve: Callable[[np.ndarray], np.ndarray], at: np.ndarray, positions: list[int], velocities: list[int]) -> float:
    """How far M^T J M is from J, M being the derivative of one step (by differences of order 6)."""
    size, d = len(at), 5e-3
    m = np.empty((size, size))
    for i in range(size):
        e = np.eye(size)[i] * d
        m[:, i] = sum(w * (solve(at + k * e) - solve(at - k * e)) for k, w in ((1, 45), (2, -9), (3, 1))) / (60 * d)
    j = np.zeros((size, size))
    j[positions, velocities], j[velocities, positions] = 1.0, -1.0
    return float(np.max(np.abs(m.T @ j @ m - j)))


def henon_heiles(t: float, y: np.ndarray) -> list[float]:
    x, z, vx, vz = y
    return [vx, vz, -x - 2 * x * z, -z - x * x + z * z]


HERE = np.array([0.3, -0.2, 0.25, 0.4])


@pytest.mark.parametrize("name", [m.name for m in METHODS])
def test_one_step_is_symplectic_or_says_it_is_not(name):
    defect = structure_defect(lambda y: run(name, henon_heiles, y, (0, 0.8), 1, ((0, 2), (1, 3))).y[:, -1], HERE, [0, 1], [2, 3])
    assert (defect < 1e-9) is BY_NAME[name].symplectic, defect
    if not BY_NAME[name].symplectic:
        assert defect > 1e-6


def test_the_measure_of_symplecticity_finds_rk4_out():
    assert structure_defect(lambda y: rk4_integrate(henon_heiles, list(y), (0, 0.8), num_steps=1).y[:, -1], HERE, [0, 1], [2, 3]) > 1e-4


@pytest.mark.parametrize("name", GAUSS)
def test_gauss_is_symplectic_where_position_and_momentum_are_mixed(name):
    def rhs(t: float, y: np.ndarray) -> list[float]:  # H = p^2 (1 + q^2)/2 + q^4/4
        q, p = y
        return [p * (1 + q * q), -p * p * q - q**3]

    assert structure_defect(lambda y: run(name, rhs, y, (0, 0.5), 1).y[:, -1], np.array([0.6, 0.5]), [0], [1]) < 1e-9


@pytest.mark.parametrize("name", GAUSS)
def test_gauss_keeps_quadratic_quantities(name):
    def euler(t: float, w: np.ndarray) -> list[float]:  # a free rigid body with the moments of inertia 1, 2, 3
        return [-w[1] * w[2], w[0] * w[2], -w[0] * w[1] / 3]

    out = run(name, euler, [1.0, 0.2, 1.5], (0, 150), 1500).y
    inertia = np.array([1.0, 2.0, 3.0])
    for power in (1, 2):  # twice the energy, and the square of the angular momentum
        kept = inertia**power @ out**2
        assert np.max(np.abs(kept / kept[0] - 1)) < 1e-12


# --- A Kepler orbit for a thousand periods -----------------------------------------------------------------------------------


def kepler(t: float, y: np.ndarray) -> list[float]:
    x, z, vx, vz = y.tolist()
    w = -((x * x + z * z) ** -1.5)
    return [vx, vz, w * x, w * z]


def energy(y: np.ndarray) -> np.ndarray:
    return (y[2] ** 2 + y[3] ** 2) / 2 - 1 / np.hypot(y[0], y[1])


def energy_errors(solve: Callable[[list[float], tuple[float, float]], Any], blocks: int, length: float) -> list[float]:
    """The largest relative energy error in each block of periods; a run has at most MAX_FIXED_STEPS steps."""
    y, out = np.array([0.4, 0.0, 0.0, 2.0]), []  # eccentricity 0.6, half axis 1, energy -1/2
    for k in range(blocks):
        part = solve(list(y), (k * length, (k + 1) * length)).y
        out.append(float(np.max(np.abs(energy(part) + 0.5)) / 0.5))
        y = part[:, -1]
    return out


def test_the_energy_of_a_kepler_orbit_stays_bounded_where_rk4_drifts():
    """1000 periods with 256 evaluations each for both methods."""
    pairs, length = ((0, 2), (1, 3)), 50 * 2 * math.pi
    kept = energy_errors(lambda y, span: run("PEFRL4", kepler, y, span, 3200, pairs), 20, length)
    lost = energy_errors(lambda y, span: rk4_integrate(kepler, y, span, num_steps=3200), 20, length)
    assert max(kept) < 1e-3
    assert max(kept[-5:]) < 1.2 * max(kept[:5])
    assert lost[-1] > 100 * max(kept)
    assert lost[-1] > 5 * lost[0]


@pytest.mark.parametrize(("name", "steps", "bound"), [
    ("Verlet", 9000, 4e-3), ("ForestRuth4", 3000, 2e-3), ("BlanesMoan4", 1500, 2e-5), ("Yoshida6", 1500, 2e-3),
    ("BlanesMoan6", 900, 2e-5), ("KahanLi8", 600, 1e-3), ("GaussLegendre4", 1500, 2e-3), ("GaussLegendre6", 900, 2e-3)])
def test_the_others_keep_the_energy_too(name, steps, bound):
    """Sixty periods, about 700 to 900 evaluations of the separable methods in each."""
    errors = energy_errors(lambda y, span: run(name, kepler, y, span, steps, ((0, 2), (1, 3))), 4, 15 * 2 * math.pi)
    assert max(errors) < bound, errors
    assert errors[-1] < 1.3 * errors[0], errors


# --- Which equations are of the form -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("rhs", "parameters", "pairs"), [
    (OSCILLATOR, {"k": 4, "m": 2}, ((0, 1),)),
    ({"v": "-9.81", "h": "v"}, {}, ((1, 0),)),
    ({"theta": "omega", "omega": "-(g/L)*sin(theta)"}, {"g": 9.81, "L": 2}, ((0, 1),)),
    ({"x": "vx", "vy": "-y/(x**2+y**2)**1.5", "y": "vy", "vx": "-x/(x**2+y**2)**1.5"}, {}, ((0, 3), (2, 1))),
    ({"x": "v", "v": "-x - c*v"}, {"c": 0}, ((0, 1),)),  # no damping after all
    ({"x": "p/m", "p": "-x"}, {"m": 1}, ((0, 1),)),
    ({"x": "v", "v": "x"}, {}, ((0, 1),)),
    ({"a": "b", "b": "c", "c": "d", "d": "-a"}, {}, ((0, 1), (2, 3))),
    ({"x": "v", "v": "x", "q": "p", "p": "v"}, {}, ((1, 0), (2, 3))),  # only v as the position fits the force on p
])
def test_pairs_of_separable_equations(rhs, parameters, pairs):
    assert separable_pairs(rhs, list(rhs), parameters) == pairs


@pytest.mark.parametrize(("rhs", "parameters"), [
    ({"x": "v", "v": "-2*z*w*v - w**2*x"}, {"z": 0.15, "w": 2}),  # damped
    ({"x": "v", "v": "mu*(1 - x**2)*v - x"}, {"mu": 1}),  # the product of both
    ({"x": "v", "v": "-abs(v)*v"}, {}),
    ({"x": "p/m", "p": "-x"}, {"m": 2}),
    ({"x": "v + 1", "v": "-x"}, {}),
    ({"x": "v*x", "v": "-x"}, {}),
    ({"x": "v", "y": "v", "v": "-x"}, {}),  # one velocity for two positions
    ({"x": "v", "v": "-x/m", "m": "-1"}, {}),  # the mass has no partner
    ({"x": "v", "v": "a", "a": "-x"}, {}),
    ({"x": "-x"}, {}),
    ({"x": "x"}, {}),
    ({"x": "t", "v": "-x"}, {}),
    ({"vx": "B*vy", "vy": "-B*vx", "x": "vx", "y": "vy"}, {"B": 1}),  # magnetic force
])
def test_no_pairs_for_other_equations(rhs, parameters):
    assert separable_pairs(rhs, list(rhs), parameters) is None


def test_a_driven_oscillator_has_pairs_unless_a_constant_energy_is_wanted():
    rhs = {"x": "v", "v": "-x + cos(2*t)"}
    assert separable_pairs(rhs, ["x", "v"]) == ((0, 1),)
    assert separable_pairs(rhs, ["x", "v"], autonomous=True) is None
    assert separable_pairs(OSCILLATOR, ["x", "v"], {"k": 1, "m": 1}, autonomous=True) == ((0, 1),)


def test_unreadable_equations_are_an_error_and_not_another_form():
    with pytest.raises(ValueError, match="Unresolved"):
        separable_pairs(OSCILLATOR, ["x", "v"], {"k": 1})


@pytest.mark.parametrize("name", SEPARABLE)
def test_a_damped_oscillator_is_refused(name):
    def damped(t: float, y: np.ndarray) -> list[float]:
        return [y[1], -y[0] - 0.1 * y[1]]

    rhs = {"x": "v", "v": "-x - 0.1*v"}
    with pytest.raises(ValueError, match="needs pairs"):
        run(name, damped, [1, 0], (0, 1), 10, separable_pairs(rhs, ["x", "v"]))
    with pytest.raises(ValueError, match="depends on a velocity"):  # also when the pairs are claimed
        run(name, damped, [1, 0], (0, 1), 10, ((0, 1),))
    with pytest.raises(ValueError, match="depends on a velocity"):  # not to be seen at the start, where x = 0
        run(name, lambda t, y: [y[1], -y[0] * y[1]], [0, 1], (0, 1), 10, ((0, 1),))
    with pytest.raises(ValueError, match="not its velocity"):
        run(name, lambda t, y: [2 * y[1], -y[0]], [1, 0], (0, 1), 10, ((0, 1),))


@pytest.mark.parametrize("pairs", [(), ((0, 0),), ((0, 1), (1, 0)), ((0, 2),), ((0, -1),)])
def test_pairs_must_hold_every_state_once(pairs):
    with pytest.raises(ValueError, match="exactly once"):
        run("Verlet", lambda t, y: [y[1], -y[0]], [1, 0], (0, 1), 10, pairs)


def test_from_the_equations_to_the_result():
    names, rhs, parameters = ["v", "x"], OSCILLATOR, {"k": 8.0, "m": 2.0}
    t, symbols, expressions = _build_ode_exprs(rhs, names, parameters)
    function = sp.lambdify((t, symbols), expressions)
    out = run("BlanesMoan6", function, [0, 1], (0, 10), 200, separable_pairs(rhs, names, parameters))
    np.testing.assert_allclose(out.y, [-2 * np.sin(2 * out.t), np.cos(2 * out.t)], atol=1e-11)


# --- Gauss on other equations, and what all of them refuse -------------------------------------------------------------------


@pytest.mark.parametrize("name", GAUSS)
def test_gauss_solves_a_damped_and_a_stiff_system(name):
    out = run(name, lambda t, y: [y[1], -4 * y[0] - 0.4 * y[1]], [1, 0], (0, 5), 1000)
    w = math.sqrt(4 - 0.04)
    np.testing.assert_allclose(out.y[0], np.exp(-0.2 * out.t) * (np.cos(w * out.t) + 0.2 / w * np.sin(w * out.t)), atol=1e-9)
    # On a stiff system the order falls to that of the stages, 2 and 3 here, or one more.
    stiff = [run(name, lambda t, y: [-1e6 * (y[0] - math.cos(t)) - math.sin(t)], [1.0], (0, 5), n) for n in (100, 200)]
    coarse, fine = (float(np.max(np.abs(s.y[0] - np.cos(s.t)))) for s in stiff)
    assert fine < {"GaussLegendre4": 5e-5, "GaussLegendre6": 1e-8}[name]
    assert coarse / fine > 3.5


@pytest.mark.parametrize("name", GAUSS)
def test_gauss_solves_a_reaction_whose_slopes_change_within_the_first_step(name):
    def robertson(t: float, y: np.ndarray) -> list[float]:
        made, back, on = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
        return [back - made, made - back - on, on]

    end = run(name, robertson, [1, 0, 0], (0, 10), 2000).y[:, -1]
    np.testing.assert_allclose(end, [8.41369924e-01, 1.62339094e-05, 1.58613842e-01], rtol=1e-5)  # Radau with rtol 1e-10
    assert abs(end.sum() - 1) < 1e-12


@pytest.mark.parametrize("name", GAUSS)
def test_gauss_refuses_a_step_it_cannot_solve(name):
    with pytest.raises(RuntimeError, match="step 1 .*Take more steps"):  # y = 1/(1 - t) ends at t = 1
        run(name, lambda t, y: [y[0] ** 2], [1.0], (0, 10), 1)
    with pytest.raises(RuntimeError, match="could not be solved"):
        run(name, lambda t, y: [math.nan], [1.0], (0, 1), 3)


@pytest.mark.parametrize("name", [m.name for m in METHODS])
def test_same_rules_and_fields_as_rk4(name):
    def rhs(t: float, y: np.ndarray) -> list[float]:
        return [y[1], -y[0]]

    fixed = BY_NAME[name].fixed
    assert fixed is not None
    out = fixed(rhs, [1.0, 0.0], (1, 2), step_size=0.1, pairs=((0, 1),))
    reference = rk4_integrate(rhs, [1.0, 0.0], (1, 2), step_size=0.1)
    assert vars(out).keys() == vars(reference).keys()
    assert np.array_equal(out.t, reference.t) and out.y.shape == reference.y.shape and out.success
    np.testing.assert_allclose(out.y, reference.y, atol=2e-3)
    for wrong in ({}, {"step_size": 0.3}, {"step_size": -1.0}, {"step_size": 0.1, "num_steps": 9}, {"num_steps": 0}, {"num_steps": True},
                  {"num_steps": MAX_FIXED_STEPS + 1}):
        with pytest.raises(ValueError):
            fixed(rhs, [1.0, 0.0], (1, 2), pairs=((0, 1),), **wrong)
    for initial, span in (([math.nan, 0.0], (0, 1)), ([1.0, 0.0], (1, 1)), ([1.0, 0.0], (0, math.inf))):
        with pytest.raises(ValueError):
            fixed(rhs, initial, span, num_steps=5, pairs=((0, 1),))


@pytest.mark.parametrize("name", SEPARABLE)
def test_a_state_that_is_no_number_is_reported(name):
    with pytest.raises(RuntimeError, match="non-finite"):
        run(name, lambda t, y: [y[1], math.inf if t > 0.5 else 0.0], [1, 0], (0, 1), 10, ((0, 1),))


def test_the_count_of_evaluations_is_the_true_one():
    for name in [m.name for m in METHODS]:
        calls = 0

        def rhs(t: float, y: np.ndarray) -> list[float]:
            nonlocal calls
            calls += 1
            return [y[1], -math.sin(y[0])]

        assert run(name, rhs, [1, 0], (0, 5), 50, ((0, 1),)).nfev == calls
        if name == "Verlet":
            assert calls == 50 + 1 + 4  # one for each step, the first force, and two looks at the form of the equations
