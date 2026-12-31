"""
Fixed-step methods that keep the structure of mechanics.

A Runge-Kutta method of the ordinary kind loses or gains a little energy in every step, always in the same direction: after a
thousand orbits the satellite is on another orbit. A symplectic method solves a system next to the given one exactly, up to
terms that are tiny for a reasonable step, so its energy error goes up and down and does not grow. That holds for equations
that come from an energy, and only while the step stays the same; hence no step size control here.

Two kinds:

- Methods for x' = v, v' = f(t, x), marked needs="separable". The right-hand side is one function of the whole state, so they
  must be told which states belong together: `pairs`, a sequence of (index of the position, index of its velocity) that holds
  every state exactly once. separable_pairs() works it out from the equations and gives None when they are of another form:

      pairs = separable_pairs(rhs, names, parameters)
      if pairs is None: ...another method
      method.fixed(function, initial, t_span, num_steps=n, pairs=pairs)

  Without `pairs` they refuse to run. They also compare the right-hand side at two velocities at the start and at the end, so
  that wrong pairs do not give a wrong result in silence. That is a second look, no proof: the equations decide.
- Gauss-Legendre collocation, for any equations. It takes `pairs` too and ignores it, so that a caller needs no two ways.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..fixed_step import fixed_grid
from .base import Method
from .stages import follow_root, slopes_by_differences, stays_regular

Rhs = Callable[[float, np.ndarray], Any]
Pairs = Sequence[tuple[int, int]]

_EPS = float(np.finfo(np.float64).eps)
_MOST_ITERATIONS = 40
_SLOW = 10  # iterations: beyond it the slopes are worked out anew for the next step
_SHORTER = 0.5  # each change against the one before it, or the iteration may be on its way to another root
_STRAIGHT = 1e-6  # relative change: below it the iteration is at its root
_ROUNDING = 1e-14  # of the terms of the equations: an iteration that gets no better is at rounding accuracy below it


# --- Which states are positions and which are velocities ---------------------------------------------------------------------


def separable_pairs(rhs: Mapping[str, str], names: Sequence[str], parameters: Mapping[str, float] | None = None, *,
                    autonomous: bool = False) -> tuple[tuple[int, int], ...] | None:
    """((index of a position, index of its velocity), ...) in the order of names when the equations are x' = v, v' = f(t, x)
    for every state, otherwise None: with damping, a force that depends on a velocity, or a state that has no partner.

    A force may depend on the time, since every method here handles that; with autonomous=True such a force gives None too (the
    energy is then not constant and there is nothing to keep). x' = p/m counts only when m is 1: write the velocity as the state.
    Raises ValueError, like the other tools, when the equations cannot be read."""
    from ..engine import _build_ode_exprs

    names = list(names)
    t, symbols, expressions = _build_ode_exprs(dict(rhs), names, dict(parameters or {}))
    index = {symbol: i for i, symbol in enumerate(symbols)}
    target: dict[int, int] = {}  # x' = v, as x: v. The other states can only be velocities
    for i, expression in enumerate(expressions):
        free = expression.free_symbols
        if len(free) == 1 and (symbol := next(iter(free))) in index and index[symbol] != i and expression - symbol == 0:
            target[i] = index[symbol]
    velocity_of: dict[int, int] = {}
    left = set(range(len(names)))

    def pair(i: int) -> bool:
        if i not in target or target[i] not in left:
            return False
        velocity_of[i] = target[i]
        left.difference_update((i, target[i]))
        return True

    # A state that is nobody's velocity is a position. Taking it out with its velocity can leave the next one.
    while ends := sorted(left - {target[i] for i in left if i in target}):
        if not pair(ends[0]):
            return None

    def used() -> set[int]:
        return {index[s] for v in velocity_of.values() for s in expressions[v].free_symbols if s in index}

    # What is left goes round in circles, such as x' = v, v' = x, where either can be the position: one that a force needs is.
    while left:
        forced = sorted(left & used())
        if not pair(forced[0] if forced else min(left)):
            return None
        while (after := next((target[v] for v in velocity_of.values() if target.get(v) in left), None)) is not None:
            if not pair(after):
                return None
    if used() - set(velocity_of) or autonomous and any(e.has(t) for e in expressions):
        return None
    return tuple(sorted(velocity_of.items()))


# --- What all of them share --------------------------------------------------------------------------------------------------


def _result(name: str, times: np.ndarray, values: np.ndarray, evaluations: int) -> SimpleNamespace:
    return SimpleNamespace(t=times, y=values, sol=None, success=True, nfev=evaluations,
                           message=f"Completed the requested fixed-step {name} grid.")


class _Mechanics:
    """The right-hand side of x' = v, v' = f(t, x) as the acceleration alone."""

    def __init__(self, name: str, rhs: Rhs, size: int, pairs: Pairs | None) -> None:
        if pairs is None:
            raise ValueError(f"{name} is only for equations x' = v, v' = f(x) and needs pairs, the (position, velocity) indices "
                             "from separable_pairs. When that gives None the equations are of another form: take another method.")
        table = np.array([tuple(p) for p in pairs], dtype=int).reshape(-1, 2)
        if sorted(table.ravel().tolist()) != list(range(size)):
            raise ValueError(f"{name}: pairs must hold the index of every one of the {size} states exactly once.")
        self.name, self.rhs, self.size, self.evaluations = name, rhs, size, 0
        self.positions, self.velocities = table[:, 0], table[:, 1]

    def state(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        y = np.empty(self.size)
        y[self.positions], y[self.velocities] = x, v
        return y

    def slopes(self, t: float, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        self.evaluations += 1
        return np.asarray(self.rhs(t, self.state(x, v)), dtype=np.float64)

    def acceleration(self, t: float, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return self.slopes(t, x, v)[self.velocities]

    def look(self, t: float, y: np.ndarray) -> None:
        """Refuses equations that show another form here. Equality is exact: a force that does not hold the velocity gives the
        same bits for any velocity."""
        x, v = y[self.positions], y[self.velocities]
        other = v + 1.0 + np.abs(v)
        first, second = self.slopes(t, x, v), self.slopes(t, x, other)
        if not np.isfinite(first).all():
            return  # the step reports it
        if not (np.array_equal(first[self.positions], v) and np.array_equal(second[self.positions], other)):
            raise ValueError(f"{self.name} is only for equations x' = v, v' = f(x): here the rate of a position is not its velocity.")
        if not np.array_equal(first[self.velocities], second[self.velocities]):
            raise ValueError(f"{self.name} is only for equations x' = v, v' = f(x): here an acceleration depends on a velocity, as with "
                             "damping. Take another method, such as GaussLegendre6 or an adaptive one.")


Step = Callable[[float, float, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


@np.errstate(over="ignore", invalid="ignore")  # a state that is no number ends the run with a message of its own
def _march(name: str, step_of: Callable[[_Mechanics], Step], rhs: Rhs, initial: Sequence[float], t_span: tuple[float, float], *,
           step_size: float | None = None, num_steps: int | None = None, pairs: Pairs | None = None) -> Any:
    h, count, times, values = fixed_grid(name, initial, t_span, step_size, num_steps)
    system = _Mechanics(name, rhs, len(initial), pairs)
    system.look(float(times[0]), values[:, 0])
    step = step_of(system)
    x, v = values[system.positions, 0], values[system.velocities, 0]
    for i in range(count):
        x, v = step(float(times[i]), h, x, v)
        values[system.positions, i + 1], values[system.velocities, i + 1] = x, v
        if not np.isfinite(values[:, i + 1]).all():
            raise RuntimeError(f"{name} produced a non-finite state at step {i + 1}.")
    system.look(float(times[-1]), values[:, -1])
    return _result(name, times, values, system.evaluations)


# --- Splitting: drifts and kicks ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Splitting:
    """One step: drift, kick, drift, ..., kick, drift. A drift moves the positions with the velocities fixed, and the time with
    them; a kick changes the velocities with the positions fixed. Each of them keeps the structure exactly, so the step does."""

    drifts: tuple[float, ...]  # one more than the kicks; the first and the last can be 0
    kicks: tuple[float, ...]

    def step_of(self, system: _Mechanics) -> Step:
        inner = tuple(zip(self.drifts, self.kicks, np.cumsum(self.drifts)[:-1].tolist(), strict=False))
        last_drift = self.drifts[-1]
        again = self.drifts[0] == 0 == last_drift  # then the last force of a step is the first one of the next
        kept: list[np.ndarray] = []

        def step(t: float, h: float, x: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            for j, (drift, kick, at) in enumerate(inner):
                if drift:
                    x = x + h * drift * v
                force = kept.pop() if j == 0 and kept else system.acceleration(t + at * h, x, v)
                v = v + h * kick * force
            if again:
                kept.append(force)
            elif last_drift:
                x = x + h * last_drift * v
            return x, v

        return step


def _mirrored(outer: Sequence[float], total: float = 1.0) -> tuple[float, ...]:
    """outer, the middle one that makes the sum right, and outer backwards."""
    return (*outer, total - 2 * math.fsum(outer), *reversed(outer))


def _doubled(outer: Sequence[float]) -> tuple[float, ...]:
    """The same with two equal ones in the middle."""
    return _mirrored_pair((*outer, 0.5 - math.fsum(outer)))


def _mirrored_pair(half: Sequence[float]) -> tuple[float, ...]:
    return (*half, *reversed(half))


def _composed(weights: Sequence[float]) -> Splitting:
    """Verlet steps of the lengths w*h one after another, each a half drift, a kick and a half drift."""
    drifts = [weights[0] / 2, *((a + b) / 2 for a, b in zip(weights, weights[1:], strict=False)), weights[-1] / 2]
    return Splitting(tuple(drifts), tuple(weights))


_CUBE = 1 / (2 - 2 ** (1 / 3))
_XI, _LAMBDA, _CHI = 0.1786178958448091, -0.2123418310626054, -0.06626458266981849

SPLITTINGS: dict[str, Splitting] = {
    "Verlet": Splitting((0.0, 1.0, 0.0), (0.5, 0.5)),
    "ForestRuth4": _composed(_mirrored((_CUBE,))),
    "PEFRL4": Splitting(_mirrored((_XI, _CHI)), _mirrored_pair(((1 - 2 * _LAMBDA) / 2, _LAMBDA))),
    "BlanesMoan4": Splitting((0.0, *_doubled((0.245298957184271, 0.604872665711080)), 0.0),
                             _mirrored((0.0829844064174052, 0.396309801498368, -0.0390563049223486))),
    "Yoshida6": _composed(_mirrored((0.784513610477560, 0.235573213359357, -1.17767998417887))),
    "BlanesMoan6": Splitting(
        (0.0, *_mirrored((0.123229775946271, 0.290553797799558, -0.127049212625417, -0.246331761062075, 0.357208872795928)), 0.0),
        _doubled((0.0414649985182624, 0.198128671918067, -0.0400061921041533, 0.0752539843015807, -0.0115113874206879))),
    "KahanLi8": _composed(_mirrored((
        0.13020248308889008088, 0.56116298177510838456, -0.38947496264484728641, 0.15884190655515560090,
        -0.39590389413323757734, 0.18453964097831570709, 0.25837438768632204729, 0.29501172360931029887))),
}


# --- Runge-Kutta-Nystrom -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Nystrom:
    """x_i = x + c_i h v + h^2 sum(a_ij k_j), k_i = f(t + c_i h, x_i); x += h v + h^2 sum(p_i k_i), v += h sum(b_i k_i)."""

    c: np.ndarray
    a: np.ndarray
    p: np.ndarray  # for the position
    b: np.ndarray  # for the velocity

    def step_of(self, system: _Mechanics) -> Step:
        rows = [(float(c), row[:i]) for i, (c, row) in enumerate(zip(self.c, self.a, strict=True))]

        def step(t: float, h: float, x: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            k = np.empty((len(rows), len(x)))
            for i, (c, row) in enumerate(rows):
                k[i] = system.acceleration(t + c * h, x + c * h * v + h * h * (row @ k[:i]), v)
            return x + h * v + h * h * (self.p @ k), v + h * (self.b @ k)

        return step


NYSTROMS: dict[str, Nystrom] = {
    "Nystrom5": Nystrom(
        np.array([0, 1 / 5, 2 / 3, 1]),
        np.array([[0, 0, 0, 0], [1 / 50, 0, 0, 0], [-1 / 27, 7 / 27, 0, 0], [3 / 10, -2 / 35, 9 / 35, 0]]),
        np.array([14, 100, 54, 0]) / 336, np.array([14, 125, 162, 35]) / 336),
}


# --- Gauss-Legendre collocation ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Collocation:
    """An implicit Runge-Kutta method: Y_i = y + h sum(a_ij f(t + c_j h, Y_j)), y += h sum(b_i f(t + c_i h, Y_i))."""

    c: np.ndarray
    a: np.ndarray
    b: np.ndarray


_R3, _R15 = math.sqrt(3), math.sqrt(15)
COLLOCATIONS: dict[str, Collocation] = {
    "GaussLegendre4": Collocation(
        np.array([1 / 2 - _R3 / 6, 1 / 2 + _R3 / 6]),
        np.array([[1 / 4, 1 / 4 - _R3 / 6], [1 / 4 + _R3 / 6, 1 / 4]]), np.array([1 / 2, 1 / 2])),
    "GaussLegendre6": Collocation(
        np.array([1 / 2 - _R15 / 10, 1 / 2, 1 / 2 + _R15 / 10]),
        np.array([[5 / 36, 2 / 9 - _R15 / 15, 5 / 36 - _R15 / 30],
                  [5 / 36 + _R15 / 24, 2 / 9, 5 / 36 - _R15 / 24],
                  [5 / 36 + _R15 / 30, 2 / 9 + _R15 / 15, 5 / 36]]), np.array([5 / 18, 4 / 9, 5 / 18])),
}


class _Stages:
    """Solves the stages of one step to rounding accuracy by Newton's method with a matrix of slopes that is kept as long as it
    serves. Going round in the equations alone would do for an orbit, but never settles for a stiff system. Where the iteration
    does not go straight to its end, stages.follow_root finds the root that belongs to the method."""

    def __init__(self, tableau: Collocation, rhs: Rhs, h: float) -> None:
        self.tableau, self.rhs, self.h, self.evaluations = tableau, rhs, h, 0
        self.slopes = np.empty((0, 0))
        self.inverse = np.empty((0, 0))
        self.current = False  # whether the slopes can serve for the next step
        self.nodes = np.linalg.eigvals(tableau.a)

    def f(self, t: float, y: np.ndarray) -> np.ndarray:
        self.evaluations += 1
        return np.array(self.rhs(t, y), dtype=np.float64).ravel()

    def renew(self, t: float, y: np.ndarray) -> bool:
        here = self.f(t, y)
        slopes = slopes_by_differences(self.f, t, y, here, np.abs(self.h * here))
        if not np.isfinite(slopes).all():
            return False
        if not stays_regular(np.outer(self.nodes, self.h * np.linalg.eigvals(slopes)).ravel(), 0.0, 1.0):
            return False  # part of the solution grows fast: another root may be nearer than the right one
        stages = len(self.tableau.c)
        try:
            self.inverse = np.linalg.inv(np.eye(stages * len(y)) - self.h * np.kron(self.tableau.a, slopes))
        except np.linalg.LinAlgError:
            return False
        self.slopes, self.current = slopes, True
        return True

    def solve(self, t: float, y: np.ndarray) -> np.ndarray | None:
        """Y - y for every stage, or None when the iteration does not get to rounding accuracy."""
        fresh = not self.current
        found = self.iterate(t, y) if not fresh or self.renew(t, y) else None
        if found is None and not fresh and self.renew(t, y):
            found = self.iterate(t, y)
        if found is None:
            # The slopes at the start of the step say little about the rest of it (a reaction whose intermediate is not there yet).
            self.current = False
            found = follow_root(self.f, t, y, self.h, self.tableau.c, self.tableau.a, moves=True)
        return found

    def iterate(self, t: float, y: np.ndarray) -> np.ndarray | None:
        times = (t + self.tableau.c * self.h).tolist()
        moves, last = np.zeros((len(times), len(y))), math.inf
        for count in range(1, _MOST_ITERATIONS + 1):
            rates = np.array([self.f(at, y + move) for at, move in zip(times, moves, strict=True)])
            change = (self.inverse @ (self.h * (self.tableau.a @ rates) - moves).ravel()).reshape(moves.shape)
            moves = moves + change
            if not np.isfinite(moves).all():
                return None
            size, step = np.abs(y) + np.abs(moves).max(axis=0), np.abs(change).max(axis=0)
            settled = bool((step <= _EPS * size).all())
            relative = float(np.max(step / np.where(size > 0, size, 1.0)))
            if not settled and relative >= last:
                # No better than before. The rounding of the terms sets the limit, and they can be far larger than their sum.
                settled = bool((step <= _ROUNDING * (size + self.h * (np.abs(self.slopes) @ size))).all())
            if settled:
                if count > _SLOW:
                    self.current = False
                return moves
            if relative > _SHORTER * last and relative > _STRAIGHT:
                return None
            last = relative
        return None


@np.errstate(over="ignore", invalid="ignore")
def _collocate(name: str, rhs: Rhs, initial: Sequence[float], t_span: tuple[float, float], *, step_size: float | None = None,
               num_steps: int | None = None, pairs: Pairs | None = None) -> Any:
    del pairs  # not needed: any equations will do
    tableau = COLLOCATIONS[name]
    h, count, times, values = fixed_grid(name, initial, t_span, step_size, num_steps)
    stages = _Stages(tableau, rhs, h)
    # y + h sum(b f(Y)) written with Y - y. The f of a stiff system would bring its large rounding errors into the result.
    weights = np.linalg.solve(tableau.a.T, tableau.b)
    for i in range(count):
        y = values[:, i].copy()
        if (moves := stages.solve(float(times[i]), y)) is None:
            raise RuntimeError(f"{name}: the equations of step {i + 1} (t = {times[i]:.6g}, step {h:.3g}) could not be solved to rounding "
                               "accuracy. Nothing was put in their place. Take more steps.")
        values[:, i + 1] = y + weights @ moves
        if not np.isfinite(values[:, i + 1]).all():
            raise RuntimeError(f"{name} produced a non-finite state at step {i + 1}.")
    return _result(name, times, values, stages.evaluations)


# --- The list ----------------------------------------------------------------------------------------------------------------


def _separable(name: str, title: str, order: int, use: str, source: str, aliases: tuple[str, ...] = ()) -> Method:
    scheme: Splitting | Nystrom = SPLITTINGS[name] if name in SPLITTINGS else NYSTROMS[name]
    stages = len(scheme.kicks) if isinstance(scheme, Splitting) else len(scheme.b)
    return Method(name, title, "structure", order, stages, fixed=partial(_march, name, scheme.step_of),
                  symplectic=isinstance(scheme, Splitting), needs="separable", aliases=aliases, use=use, source=source)


def _gauss(name: str, order: int, use: str, aliases: tuple[str, ...]) -> Method:
    # A-stable, but not marked as made for stiff equations: a fast decay is hardly damped, it rings on with changing sign.
    return Method(name, f"Gauss-Legendre collocation of order {order}", "structure", order, order // 2,
                  fixed=partial(_collocate, name), symplectic=True, aliases=aliases, use=use,
                  source="Hairer, Lubich, Wanner, Geometric Numerical Integration, II.1.3")


_BLANES_MOAN = "Blanes, Moan, J. Comput. Appl. Math. 142 (2002) 313"
METHODS = (
    _separable("Verlet", "Velocity Verlet", 2, "Very many particles or steps, where little accuracy is enough.",
               "Swope et al., J. Chem. Phys. 76 (1982) 637", ("velocity-verlet", "stoermer-verlet", "stormer-verlet", "leapfrog")),
    _separable("ForestRuth4", "Forest-Ruth of order 4", 4, "When this method is asked for; PEFRL4 and BlanesMoan4 are more accurate.",
               "Forest, Ruth, Physica D 43 (1990) 105", ("ruth-forest", "forest-ruth", "ruth-forest4", "yoshida4")),
    _separable("PEFRL4", "Position-extended Forest-Ruth-like of order 4", 4, "Long runs without friction with moderate accuracy.",
               "Omelyan, Mryglod, Folk, Comput. Phys. Commun. 146 (2002) 188", ("pefrl",)),
    _separable("BlanesMoan4", "Blanes-Moan SRKN 6b of order 4", 4, "Long runs without friction: orbits, pendulums, lattices.",
               _BLANES_MOAN, ("srkn6b",)),
    _separable("Yoshida6", "Yoshida of order 6, solution A", 6, "When this method is asked for; BlanesMoan6 is more accurate.",
               "Yoshida, Phys. Lett. A 150 (1990) 262"),
    _separable("BlanesMoan6", "Blanes-Moan SRKN 11b of order 6", 6, "Long runs without friction with high accuracy.",
               _BLANES_MOAN, ("srkn11b",)),
    _separable("KahanLi8", "Kahan-Li of order 8", 8, "Long runs without friction where the last digits count.",
               "Kahan, Li, Math. Comp. 66 (1997) 1089"),
    _separable("Nystrom5", "Runge-Kutta-Nystrom of order 5", 5, "Short runs of x'' = f(t, x) with few evaluations; it does not keep the energy.",
               "Hairer, Norsett, Wanner, Solving Ordinary Differential Equations I, II.14", ("rkn5", "runge-kutta-nystrom")),
    _gauss("GaussLegendre4", 4, "Long runs without friction whose equations are not x' = v, v' = f(x).", ("gauss4", "gl4")),
    _gauss("GaussLegendre6", 6, "The same with high accuracy, and quantities such as x^2 + y^2 that must stay constant.", ("gauss6", "gl6")),
)

__all__ = ["COLLOCATIONS", "METHODS", "NYSTROMS", "SPLITTINGS", "Collocation", "Nystrom", "Splitting", "separable_pairs"]
