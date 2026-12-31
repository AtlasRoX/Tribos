"""
Which integration method fits a system of equations, and which one to try when a run failed.

The equations alone do not tell it. A flame is quiet for most of its time, burns up in a moment and is stiff from then on; a look
at the start shows none of that. So the solution is walked through once, roughly and quickly, and the rates of the equations
(the eigenvalues of their Jacobian matrix) are looked at along the way:

1. An explicit method with a rough tolerance goes first. When it arrives in a few hundred steps nothing on the way was stiff, for
   steps that are too long for stability blow up at any tolerance. This is the ordinary case and takes some 10 ms.
2. When it is held back, an implicit method goes on from there. Where that takes far longer steps than an explicit one could, the
   equations are stiff; where it does not, the solution itself moves that fast, and an explicit method is right.

The walk only decides on the method. A wrong decision costs time, not digits: every method still keeps its own tolerance, and
after_failure() names the next one. A walk that cannot decide leaves the present default, RK45.

The numbers in the comments were measured with rtol 1e-8 on the problems of tests/quality/solver_problems.py and on x'' = -w^2 x
and orbits; "error" is that of the final values or, where it says so, the largest one on the way.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import sympy as sp

DEFAULT = "RK45"
FREE = frozenset({"", "auto"})

# Steps that an explicit method would take only to stay stable. One takes about 0.09 ms with its dense output, and the engine
# integrates more than once. A method that was asked for is kept for longer.
TOO_SLOW, TOO_SLOW_ASKED = 3_000, 30_000
_STABLE = 3.3  # step times rate at which the Runge-Kutta methods of order 5 get unstable
_FAR_LONGER = 10  # times the steps an explicit method could take: then the steps of the implicit one show stiffness

# Vern8 was cheaper than RK45 and more accurate at the same tolerance, with dense output and largest error on the way:
# 100 periods of x'' = -w^2 x: 7e-8 in 0.26 s against 8e-7 in 0.68 s; 1000 periods: 7e-7 in 2.3 s against 8e-6 in 6.8 s;
# 10 orbits with e = 0.6: 5e-7 against 8e-6 in the same time; 300 orbits: 4e-4 against 9e-4 in the same time. DOP853 is as quick,
# but had 2e-2 on the 300 orbits, so it does not take the place of RK45 when the methods of Verner are missing.
MANY_PERIODS = 30
# On a rectifier (a capacitor that rests, then a diode that opens within microseconds) Vern8 stepped over the pulse: 20 % error
# against 2e-8 of RK45. Hence only for a motion that swings most of the time and has no rate far above its own.
_ABOVE_THE_SWING = 10
_COARSE_TIME = 1e-10  # distance between two numbers near t times the rate of the motion: far from t = 0 (a time in seconds since
# 1970) the times of the stages are rounded, and the large weights of Vern8 enlarge that: 1e-5 against 1e-8 of RK45 at t = 1e9
_SENSITIVE = 12.0  # exp(12) = 1.6e5: an error of 1e-8, the relative tolerance, grows to 1e-3 along the solution
_TURN = 1e-3  # of the size of a state: a movement back and forth that is smaller is no period of the solution
_CALM = 100.0  # times the start: up to here a solution that will grow without bound has not begun to

_LOOSE = 1e-3  # relative tolerance of the walk
_BLOCK, _EXPLICIT_STEPS, _IMPLICIT_STEPS = 40, 240, 250
_TELLING = 20  # steps of the implicit method, before which the length of its steps says nothing
_CPU_SECONDS = 0.6  # of this thread: a brake three times above what the reference problems need, so that the limits on the steps
# decide and not the speed of the PC
_WALL_SECONDS = 4.0  # the emergency brake
_AT_REST = 3 * _BLOCK  # explicit steps after which a walk that has hardly moved, though stability allows long steps, is on a switch
_FADED = 18.0  # exp(-18) = 1.5e-8: what is left of an oscillation is below the tolerance

_SCIPY = {"rk23": "RK23", "rk45": "RK45", "dop853": "DOP853", "radau": "Radau", "bdf": "BDF", "lsoda": "LSODA",
          "rk4": "RK4"}
_SCIPY_EXPLICIT = frozenset({"RK23", "RK45", "DOP853", "RK4"})
# From the most accurate at one tolerance to the least, for a run whose digits did not agree.
_BY_ACCURACY = ("Vern8", "Vern7", "Radau", "Rodas5P", "RODAS4", "DOP853", "ESDIRK43", "RK45", "LSODA", "BDF", "TR-BDF2")


@dataclass(frozen=True)
class Facts:
    """What the walk along the solution showed. The rates are in 1/(unit of time)."""

    states: int = 0
    jumps: bool = False  # the right-hand side can jump
    corners: bool = False  # it has corners: abs, min, max, a case, or the root of a square
    coarse_time: bool = False  # it depends on t, and t is so large that its rounding shows
    decided: bool = False  # the walk saw enough
    seen_until: float | None = None  # the time up to which it went
    stable_steps: float = 0.0  # steps an explicit method would take over the span only to stay stable
    stiff: bool = False  # and an implicit method can take far longer ones
    fastest_rate: float = 0.0  # the largest rate of a part that does not grow
    fastest_at: float | None = None  # where that was
    rings: bool = False  # the stiff part oscillates more than it fades
    periods: float = 0.0  # of an oscillation of the solution that hardly fades
    even: bool = False  # it swings most of the time and nothing else is much faster
    energy: bool = False  # x' = v, v' = f(x) with a potential: the energy is constant
    going_on: bool = False  # the periods are those of the first part, taken to go on like that
    grows: bool = False  # the solution grew without bound
    stuck: bool = False  # the walk did not get away from a switch, as with dry friction that holds a shaft still
    sensitive: bool = False  # small errors grow along it by many orders of magnitude, as in a chaotic system; only looked at when it is stiff

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Choice:
    """The method to use. `reason` is one sentence for the reader; `changed` says that another method was asked for."""

    method: str
    reason: str
    facts: Facts
    fallbacks: tuple[str, ...] = ()  # in this order, without what was tried
    asked: str = ""
    changed: bool = False
    num_steps: int | None = None  # a proposal, only where the method has fixed steps and was chosen here
    tried: tuple[str, ...] = ()  # methods whose run failed before this one


# --- The methods by name -----------------------------------------------------------------------------------------------------


def _method(name: str) -> Any | None:
    """The entry of the list of methods. None when it has none, also when a family of methods cannot be loaded."""
    try:
        from .methods import method_of

        return method_of(name)
    except Exception:  # noqa: BLE001 - the methods of SciPy are there without the list
        return None


def _name(name: str) -> str | None:
    """The name as the list writes it, or None when there is no such method."""
    found = _method(name)
    return found.name if found is not None else _SCIPY.get(name.strip().lower())


def _present(*names: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(found for n in names if (found := _name(n))))


def _explicit(name: str) -> bool:
    found = _method(name)
    return found.family == "explicit" if found is not None else name in _SCIPY_EXPLICIT


def _fixed(name: str) -> bool:
    found = _method(name)
    return found is not None and not found.adaptive


# --- The walk along the solution ---------------------------------------------------------------------------------------------


class _Enough(Exception):
    """The time for the walk is over."""


@dataclass
class _Look:
    """The rates at one point of the solution."""

    t: float
    held: float  # the largest rate of a part that does not grow: it limits the step of an explicit method
    damped: float  # the same of the parts that fade, without those that hardly do
    swing: float  # the largest rate of an oscillation that hardly fades
    fading: float  # how fast that one fades
    rings: bool
    growing: float = 0.0  # the largest rate at which a small error grows
    size: float = 0.0  # the largest state


class _Walk:
    def __init__(self, function: Callable[[float, np.ndarray], np.ndarray], start: np.ndarray, t_span: tuple[float, float],
                 switches: Sequence[float], limits: tuple[float, float] | None = None, jumps: bool = False) -> None:
        self.function, self.switches, self.jumps = function, list(switches), jumps
        self.t0, self.tf = t_span
        self.t, self.y, self.start = self.t0, start, start
        self.largest = np.abs(start)
        self.calls = 0
        self.cpu, self.wall = limits or (time.thread_time() + _CPU_SECONDS, time.monotonic() + _WALL_SECONDS)
        # Steps from one look to the next. The eigenvalues of a large matrix take longer than an explicit step.
        self.explicit_stride, self.implicit_stride = 2 + len(start) ** 2 // 100, 1 + len(start) ** 2 // 2000
        self.jacobians: list[np.ndarray] = []
        self.looks: list[_Look] = []
        self.steps = 0  # of the implicit method
        self.held = self.damped = self.swung = self.ringing = self.faded = 0.0  # rates times time, added up
        self.swinging = 0.0  # time with an oscillation that hardly fades
        self.held_implicit = 0.0
        self.expanded = 0.0  # the rate at which errors grow times time
        self.path: list[tuple[np.ndarray, np.ndarray]] = []  # times and states of an oscillation, four to a step
        self.counted = self.t0  # up to here the sums go
        self.arrived = self.grows = self.failed = self.accurate = False

    def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
        self.calls += 1
        if time.monotonic() > self.wall or self.calls % 8 == 0 and time.thread_time() > self.cpu:
            raise _Enough
        return self.function(t, y)

    def jacobian(self) -> np.ndarray | None:
        base = self.rhs(self.t, self.y)
        # A state that has just left zero is measured by where it is going: a change of it as it is now is lost in the rounding of f.
        going = np.nan_to_num(1e-6 * (self.tf - self.t0) * np.abs(base), posinf=0.0)
        sizes = np.where(self.largest > 1e-6 * going, self.largest, going)
        whole = float(np.max(sizes, initial=0.0)) or 1.0
        columns = []
        for i, size in enumerate(sizes):
            found = None
            for way in (1.0, -1.0):  # sqrt(1 - x) has no value above x = 1
                # In proportion to the state: 1e-6 is a small step for a temperature and a huge one for the charge of 1 pF.
                moved, h = self.y.copy(), way * 1e-6 * float(size if size > 1e-12 * whole else whole)
                moved[i] += h
                column = (self.rhs(self.t, moved) - base) / (moved[i] - self.y[i])
                # On one side of a jump the difference holds the jump itself, divided by a tiny number, and is no rate.
                if np.isfinite(column).all() and (found is None or np.max(np.abs(column)) < np.max(np.abs(found))):
                    found = column
                if found is not None and not self.jumps:
                    break
            if found is None:
                return None
            columns.append(found)
        return np.array(columns).T

    def look(self) -> None:
        matrix = self.jacobian()
        if matrix is None:
            return
        rates = np.linalg.eigvals(matrix)
        size, across = np.abs(rates), np.abs(rates.imag)
        weak = (np.abs(rates.real) < 0.1 * across) & (size > 0)
        held = (rates.real < 0) | weak
        fastest = int(np.argmax(np.where(held, size, -1.0)))
        self.looks.append(_Look(
            self.t, float(np.max(size[held], initial=0.0)), float(np.max(size[held & ~weak], initial=0.0)),
            float(np.max(across[weak], initial=0.0)), float(-rates.real[np.argmax(np.where(weak, across, -1.0))]) if weak.any() else 0.0,
            # BDF of order 5 is stable for |Im| < 1.27 |Re| only. See _stiff_method for what it does beyond.
            bool(held[fastest] and across[fastest] > 1.2 * abs(rates.real[fastest])),
            float(np.max(rates.real, initial=0.0)), float(np.max(np.abs(self.y), initial=0.0)),
        ))
        if len(self.jacobians) < 6:
            self.jacobians.append(matrix)
        else:
            self.jacobians[-1] = matrix  # the first ones and the latest

    def tolerance(self) -> np.ndarray:
        """In proportion to what each state has reached, for its size is not known at the start."""
        return 0.01 * _LOOSE * np.maximum(self.largest, max(1e-12 * float(np.max(self.largest, initial=0.0)), 1e-30))

    def go(self, kind: Any, most: int, after_block: Callable[[int], bool], *, implicit: bool = False, rtol: float = _LOOSE) -> None:
        """Steps of this method from where the walk is, to the end or until after_block(steps) is true."""
        from .pieces import bounds_of_pieces, inside

        steps = 0
        every = self.implicit_stride if implicit else self.explicit_stride
        bounds = [b for b in bounds_of_pieces((self.t, self.tf), [s for s in self.switches if s > self.t])]
        for k, (start, end) in enumerate(bounds):
            here = inside(self.rhs, start, end, first=k == 0, last=k == len(bounds) - 1) if len(bounds) > 1 else self.rhs
            solver = kind(here, start, self.y, end, rtol=rtol, atol=self.tolerance())
            while solver.status == "running":
                solver.step()
                if solver.status == "failed" or not np.isfinite(solver.y).all():
                    self.failed = True
                    self.grows = float(np.max(np.abs(self.y))) > 100 * max(1.0, float(np.max(np.abs(self.start))))
                    return
                self.t, self.y = float(solver.t), np.array(solver.y)
                self.largest = np.maximum(self.largest, np.abs(self.y))
                solver.atol = self.tolerance()
                steps += 1
                if implicit:
                    self.steps += 1
                elif self.looks[-1].swing:
                    times = np.linspace(solver.t_old, solver.t, 5)[1:]
                    self.path.append((times, solver.dense_output()(times)))
                if steps % every == 0 or solver.status == "finished":
                    last = self.looks[-1]
                    self.look()
                    self.add_up(last, self.looks[-1], implicit)
                if steps % _BLOCK == 0 and after_block(steps) or steps >= most:
                    return
        self.arrived = True

    def add_up(self, last: _Look, now: _Look, implicit: bool) -> None:
        took, self.counted = self.t - self.counted, self.t
        held = took * (last.held + now.held) / 2
        self.held += held
        self.held_implicit += held if implicit else 0.0
        self.damped += took * (last.damped + now.damped) / 2
        self.swung += took * (last.swing + now.swing) / 2
        self.faded += took * (last.fading + now.fading) / 2
        self.ringing += held if now.rings else 0.0
        self.swinging += took if now.swing > 0 else 0.0
        self.expanded += took * (last.growing + now.growing) / 2

    def run(self) -> _Walk:
        """The walk that shows the most: this one, or one with the implicit method alone."""
        from scipy.integrate import RK45, Radau

        self.look()
        if not self.looks:
            raise ValueError("no rates at the start")
        seen = 0.0

        def on_a_switch(steps: int) -> bool:
            """Counted in steps and not in seconds, so that every PC decides alike."""
            return self.jumps and steps >= _AT_REST and self.held < 1.0 and self.t - self.t0 < 1e-3 * (self.tf - self.t0)

        def held_back(steps: int) -> bool:
            """The last block was as slow as stability demands, and there is a long way to go."""
            if on_a_switch(steps):
                return True
            nonlocal seen
            block, seen = self.damped - seen, self.damped
            return block > 0.5 * _STABLE * _BLOCK and self.looks[-1].damped * (self.tf - self.t) / _STABLE > 500

        self.go(RK45, _EXPLICIT_STEPS, held_back)
        if self.arrived or self.failed or on_a_switch(_AT_REST):
            return self
        if not self.looks[-1].swing:
            self.go(Radau, _IMPLICIT_STEPS, lambda steps: False, implicit=True)
            return self
        # A fast oscillation holds the explicit method back whether the solution takes part in it or not, and the errors of the
        # rough tolerance set it going. So the implicit method starts anew: it goes far when the oscillation is not there.
        other = _Walk(self.function, self.start, (self.t0, self.tf), self.switches, (self.cpu, self.wall), self.jumps)
        try:
            other.look()
            other.go(Radau, _IMPLICIT_STEPS, lambda steps: other.held_implicit < 3 * _STABLE * steps, implicit=True)
        except _Enough:
            if other.looks:
                other.add_up(other.looks[-1], other.looks[-1], True)
            if other.steps < _TELLING:
                return self
        if other.held_implicit > _FAR_LONGER * _STABLE * other.steps:
            return other
        self.accurate = True  # it is there, and every method has to follow it
        return self

    def frequency(self) -> tuple[float, float, float] | None:
        """(periods per time, from, to) as the states really move back and forth, or None when none does so twice. The rates say
        how fast an oscillation would be, not whether the solution takes part in it."""
        if not self.path:
            return None
        times, states = np.concatenate([p[0] for p in self.path]), np.concatenate([p[1] for p in self.path], axis=1)
        swing = max(k.swing for k in self.looks)
        # A velocity is measured against what the positions make of it: at rest it is zero up to rounding, and so is its largest value.
        sizes = np.maximum(self.largest, np.abs(self.jacobians[0]) @ self.largest / swing if swing else 0.0)
        best = None
        for row, size in zip(states, sizes, strict=True):
            turns, way, extreme, at = [], 0, row[0], times[0]
            for time_here, value in zip(times.tolist(), row.tolist(), strict=True):
                if way * (value - extreme) >= 0 and way:
                    extreme, at = value, time_here
                elif abs(value - extreme) > _TURN * size:
                    if way:
                        turns.append(at)
                    way, extreme, at = (1 if value > extreme else -1), value, time_here
            if len(turns) > 2 and (best is None or (len(turns) - 1) / 2 / (turns[-1] - turns[0]) > best[0]):
                best = ((len(turns) - 1) / 2 / (turns[-1] - turns[0]), turns[0], turns[-1])
        return best

    def steady_frequency(self) -> float | None:
        """The same for a motion with a constant energy, which goes on like its first periods. Followed more exactly: with the
        rough tolerance a circular orbit loses height and gets faster and faster."""
        from scipy.integrate import RK45

        again = _Walk(self.function, self.start, (self.t0, self.tf), self.switches, (self.cpu + _CPU_SECONDS / 2, self.wall))
        try:
            again.look()
            again.go(RK45, _EXPLICIT_STEPS, lambda steps: False, rtol=1e-6)
        except _Enough:
            pass
        found = again.frequency() if again.looks else None
        return found[0] if found else None

    def linear(self) -> bool:
        first = self.jacobians[0]
        return len(self.jacobians) > 2 and all(np.allclose(j, first, rtol=1e-4, atol=1e-6 * float(np.max(np.abs(first)))) for j in self.jacobians[1:])


def _masses(jacobian: np.ndarray, pairs: Sequence[tuple[int, int]]) -> np.ndarray | None:
    """Masses m with which m_i da_i/dx_j is symmetric, as it is for forces that come from a potential. None without such."""
    at, by = [p[0] for p in pairs], [p[1] for p in pairs]
    slopes = jacobian[np.ix_(by, at)]
    small = 1e-5 * float(np.max(np.abs(slopes), initial=0.0))
    masses = np.zeros(len(at))
    for first in range(len(at)):
        if masses[first]:
            continue
        masses[first], waiting = 1.0, [first]
        while waiting:
            i = waiting.pop()
            for j in range(len(at)):
                if not masses[j] and abs(slopes[i, j]) > small and abs(slopes[j, i]) > small:
                    masses[j] = masses[i] * slopes[i, j] / slopes[j, i]
                    waiting.append(j)
    return masses if (masses > 0).all() and _symmetric(jacobian, pairs, masses) else None


def _symmetric(jacobian: np.ndarray, pairs: Sequence[tuple[int, int]], masses: np.ndarray) -> bool:
    forces = masses[:, None] * jacobian[np.ix_([p[1] for p in pairs], [p[0] for p in pairs])]
    return bool(np.max(np.abs(forces - forces.T)) <= 1e-4 * float(np.max(np.abs(forces), initial=0.0)))


def _keeps_energy(rhs: Mapping[str, str], names: Sequence[str], parameters: Mapping[str, float] | None, jacobians: Sequence[np.ndarray]) -> bool:
    try:
        from .methods.structure import separable_pairs

        pairs = separable_pairs(rhs, names, parameters, autonomous=True)
        if not pairs or (masses := _masses(jacobians[0], pairs)) is None:
            return False
        return all(_symmetric(j, pairs, masses) for j in jacobians[1:])
    except Exception:  # noqa: BLE001 - a fact that is not known is not claimed
        return False


def _root_of_a_square(expression: sp.Expr) -> bool:
    """sqrt(x**2) is abs(x), and (x**2)**0.25 is worse: a corner that no Abs shows. The root of a sum such as x**2 + y**2 is none,
    since both are zero at the same time only for an orbit through the centre."""
    for power in expression.atoms(sp.Pow):
        if not power.exp.is_number or not power.exp.is_real or float(power.exp) % 1 == 0:
            continue
        base = power.base
        if base.is_Add and base.is_polynomial() and base.count_ops() < 40:
            base = sp.factor(base)
        for part in sp.Mul.make_args(base):
            if part.is_Pow and part.exp.is_number and part.exp.is_real and part.base.free_symbols and float(part.exp) % 2 == 0:
                if float(part.exp * power.exp) % 2 != 0:
                    return True
    return False


def _facts(rhs: Mapping[str, str], names: Sequence[str], parameters: Mapping[str, float] | None, initial: Mapping[str, float],
           t_span: Sequence[float], walk: bool) -> Facts:
    from .engine import _build_ode_exprs, has_jumps
    from .limits import ARRAY_MODULES
    from .pieces import switch_times

    facts = Facts(states=len(names))
    try:
        t, symbols, expressions = _build_ode_exprs(dict(rhs), list(names), dict(parameters or {}))
        jumps = has_jumps(expressions)
        facts = replace(facts, jumps=jumps, corners=jumps or any(e.has(sp.Abs, sp.Max, sp.Min) or _root_of_a_square(e) for e in expressions))
        start, end = float(t_span[0]), float(t_span[1])
        driven = any(e.has(t) for e in expressions)
        if not walk or not (math.isfinite(start) and math.isfinite(end) and end > start):
            return facts
        function = sp.lambdify((t, symbols), expressions, modules=ARRAY_MODULES)
        state = np.array([float(initial[n]) for n in names])
        # The time as a number of NumPy: with one of Python 1/(50 - t) in a case that is over raises at t = 50 instead of giving inf.
        way = _Walk(lambda s, y: np.asarray(function(np.float64(s), y), dtype=float).ravel(), state, (start, end), switch_times(expressions, t, (start, end)), jumps=jumps)
    except Exception:  # noqa: BLE001 - the run itself reports what is wrong with the equations
        return facts
    try:
        with np.errstate(all="ignore"):
            way = way.run()
    except _Enough:
        if way.looks:  # what was seen up to here counts
            way.add_up(way.looks[-1], way.looks[-1], way.steps > 0)
    except Exception:  # noqa: BLE001 - as above
        return facts
    if not way.looks:
        return facts
    return _judged(facts, way, driven, lambda: _keeps_energy(rhs, names, parameters, way.jacobians))


def _judged(facts: Facts, way: _Walk, driven: bool, keeps_energy: Callable[[], bool]) -> Facts:
    """The sums of the walk as facts about the whole span."""
    span, gone, last = way.tf - way.t0, way.t - way.t0, way.looks[-1]
    fastest = max(way.looks, key=lambda k: k.held)
    left = 0.0 if way.arrived or way.grows else way.tf - way.t
    stable_steps = (way.held + left * last.held) / _STABLE
    if way.steps >= _TELLING or way.arrived or way.accurate or way.failed:
        stiff = way.held_implicit > _FAR_LONGER * _STABLE * max(1, way.steps)
    else:  # out of time, as with hundreds of states: then the rate alone decides
        stiff = last.damped > 0
    rings = way.ringing > 0.5 * way.held if gone else last.rings
    share = span / gone if way.accurate and gone else 1.0  # an oscillation that was followed for a while and goes on
    # What has faded swings no more, though the rates stay the same.
    alive = min(1.0, _FADED / (way.faded * share)) if way.faded > 0 else 1.0
    periods = way.swung * share * alive / (2 * math.pi)
    if way.accurate and way.linear():
        # The oscillation dies out: from then on only stability makes an explicit method follow it.
        rates = np.linalg.eigvals(way.jacobians[-1])
        fading = [(abs(r) * (span - _FADED / -r.real), abs(r.imag) > 1.2 * abs(r.real)) for r in rates
                  if r.real < -1e-9 * abs(r) and _FADED / -r.real < 0.5 * span]
        if fading and max(fading)[0] / _STABLE > 100 * _EXPLICIT_STEPS and not any(r.real >= -1e-9 * abs(r) and abs(r.imag) > 0.1 * max(abs(rates)) for r in rates):
            stable_steps, rings, stiff, periods = max(fading)[0] / _STABLE, max(fading)[1], True, 0.0
    typical = way.swung / way.swinging if way.swinging else 0.0
    even = way.swinging > 0.5 * gone and max(k.damped for k in way.looks) <= _ABOVE_THE_SWING * typical
    going_on = not way.arrived
    if periods and way.path:
        if moving := way.frequency():
            periods = moving[0] * span * alive
        elif way.swung > 4 * math.pi:
            # Two periods were there to be seen, and nothing moved to and fro: a solution at rest, or one that only creeps.
            periods = 0.0
    many = periods >= MANY_PERIODS
    stiff = stiff and stable_steps > TOO_SLOW
    if stiff and way.grows:
        # Near a singularity every rate goes to infinity with the solution. Only what was there before it began is stiffness.
        calm = [k for k in way.looks if k.size <= _CALM * max(way.looks[0].size, 1e-30)]
        before = sum((b.t - a.t) * (a.held + b.held) / 2 for a, b in zip(calm, calm[1:], strict=False))
        stiff = before / _STABLE > TOO_SLOW
    energy = many and not stiff and not facts.corners and keeps_energy()
    if energy and (steady := way.steady_frequency()):
        periods, going_on = steady * span, False
    expected = way.expanded * (span / gone if gone and not way.arrived and not way.failed else 1.0)
    stuck = facts.jumps and not way.arrived and not way.grows and way.steps < _TELLING and gone < 1e-3 * span and len(way.looks) > _TELLING
    return replace(facts, stuck=stuck, decided=way.grows or way.arrived or way.accurate or stiff, seen_until=way.t, stable_steps=stable_steps,
                   stiff=stiff, fastest_rate=fastest.held, fastest_at=fastest.t, rings=rings, periods=0.0 if stiff else periods,
                   even=even, energy=energy, going_on=going_on, grows=way.grows, sensitive=expected > _SENSITIVE and not way.grows,
                   coarse_time=driven and float(np.spacing(max(abs(way.t0), abs(way.tf)))) * typical > _COARSE_TIME)


# --- The choice --------------------------------------------------------------------------------------------------------------


def _stiff_method(facts: Facts) -> tuple[str, tuple[str, ...], str]:
    """(method, what to try after it, why this one). Measured on ten stiff problems from chemistry, electronics and biology:

    - LSODA took 8 to 144 ms with errors up to 4e-7, Radau 0.05 to 1.3 s with errors up to 3e-9, BDF 0.05 to 0.7 s and was no more
      accurate than LSODA. LSODA is compiled, reads the change between stiff and not stiff by itself, and has been used here all along.
    - Where the stiff part rings (x'' = -w^2 (x - cos t) - 2 d w v with w = 1e4 over 50 s, d from 0 to 0.5) LSODA, BDF, Rodas5P and
      ESDIRK43 had not arrived after 3 s, and Radau needed 2.2 s with errors below 2e-9.
    """
    if facts.jumps:
        # On a motor held by friction, 87.7821 A: LSODA and ESDIRK43 give 87.7821, Radau and BDF 93.83.
        return "LSODA", _present("ESDIRK43", "TRBDF2", DEFAULT), "LSODA takes long steps there and still sees a sudden switch in the equations"
    if facts.rings:
        return "Radau", _present("Rodas5P", "RODAS4", "LSODA"), "Radau is the method that stays stable on such a fast oscillation without following it"
    return "LSODA", _present("Radau", "Rodas5P", "RODAS4", "BDF"), "LSODA can take long steps there"


def _about(number: float) -> str:
    """Two digits, written out: 3,400,000."""
    return f"{float(f'{number:.2g}'):,.0f}" if number < 1e9 else f"{number:.1e}"


def _speed(facts: Facts) -> str:
    where = "" if facts.fastest_at is None else f" near t = {facts.fastest_at:.3g}"
    return f"a rate of {facts.fastest_rate:.3g}{where} makes an explicit method take about {_about(facts.stable_steps)} steps only to stay stable"


_STUCK = "The solution stays on a switch of the equations, where no method gets on"


def _free_choice(facts: Facts) -> Choice:
    """The method for these facts when none was asked for."""
    others = _present("LSODA", "ESDIRK43", "TRBDF2") if facts.jumps else _present("LSODA", "Radau", "Vern8", "Vern7")
    if facts.stiff and facts.sensitive and facts.stable_steps <= TOO_SLOW_ASKED and not facts.rings:
        # The Lorenz equations with a fast decay beside them, over 20 units of time: 2e-3 with LSODA, 9e-6 with RK45 in less time.
        return Choice(DEFAULT, f"Small errors grow fast along this solution, so accuracy counts more than long steps; {DEFAULT} takes about "
                               f"{_about(facts.stable_steps)} steps to stay stable on its fast decay, which is affordable.", facts, others)
    if facts.stiff:
        method, after, why = _stiff_method(facts)
        return Choice(method, f"The equations are stiff ({_speed(facts)}); {why}.", facts, after)
    if facts.stuck:
        return Choice("LSODA", f"{_STUCK}; LSODA notices that soonest.", facts, _present("ESDIRK43", "TRBDF2", DEFAULT))
    if facts.grows:
        return Choice(DEFAULT, "The solution seems to grow without bound; RK45 follows it with ever smaller steps up to that time.", facts, others)
    if facts.jumps:
        return Choice(DEFAULT, "The equations switch between cases; RK45 makes its step small at a switch that it meets.", facts, others)
    if not facts.decided:
        return Choice(DEFAULT, "A quick look at the equations did not single out a special method; RK45 is the standard one.", facts, others)
    if facts.periods >= MANY_PERIODS and facts.even and not facts.corners and not facts.coarse_time and (best := _present("Vern8", "Vern7")):
        kept = " and has a constant energy" if facts.energy else " if it goes on as in its first part" if facts.going_on else ""
        return Choice(best[0], f"The solution swings through about {_about(facts.periods)} periods{kept}; {best[0]}, a Runge-Kutta method of high order, "
                               "takes fewer steps over them than RK45 and usually keeps the error that adds up smaller.", facts, _present("DOP853", "LSODA", "Radau"))
    return Choice(DEFAULT, "The equations are not stiff and do not jump; RK45 is the standard method for that.", facts, others)


def _for_energy(facts: Facts, t_span: Sequence[float]) -> Choice | None:
    """A symplectic method, only when the energy itself is what is asked for.

    With the 9999 steps that a fixed-step run may have, BlanesMoan6 kept the energy of 100 periods to 4e-14 and of 1000 periods to
    2e-8 (Vern8: 1e-7 and 1e-6). On 300 orbits with e = 0.6 the steps are too long near the centre and it is the worse one, 7e-6
    against 1e-7. For the state itself Vern8 was better from 1000 periods on. Hence the limit of a fifth of a radian per step."""
    from .fixed_step import MAX_FIXED_STEPS

    best = _present("BlanesMoan6", "Yoshida6", "PEFRL4")
    angle = facts.fastest_rate * (float(t_span[1]) - float(t_span[0]))
    if not (facts.energy and best and 0 < angle < 0.2 * MAX_FIXED_STEPS):
        return None
    steps = min(MAX_FIXED_STEPS, max(1000, math.ceil(angle / 0.05)))
    return Choice(best[0], f"The energy of this motion is constant and is what counts here; {best[0]} with {steps} equal steps keeps it from "
                           f"drifting over the {_about(facts.periods)} periods.", facts, _present("Vern8", "Vern7", "DOP853", DEFAULT), num_steps=steps)


def _kept(name: str, facts: Facts, fallbacks: Sequence[str], asked: str) -> Choice:
    held = f"; it takes about {_about(facts.stable_steps)} steps only to stay stable, which is slow but right" if facts.stiff and _explicit(name) else ""
    return Choice(name, f"{name} was asked for, and nothing in the equations {'forbids' if held else 'speaks against'} it{held}.", facts, tuple(f for f in fallbacks if f != name), asked)


def choose(rhs: Mapping[str, str], names: Sequence[str], parameters: Mapping[str, float] | None, initial: Mapping[str, float],
           t_span: Sequence[float], *, asked: str, purpose: str | None = None) -> Choice:
    """The method for x' = rhs over t_span. asked "auto" or "" leaves the choice free; any other method is kept unless it is wrong
    or very slow on these equations, and the reason then says so. purpose "energy": the constant energy of a motion without
    friction is wanted rather than its state, which allows a method with fixed steps (`num_steps`); every other purpose is ignored.

    Never raises. Equations that cannot be read or evaluated come back with the method asked for, or RK45: the run reports them."""
    wanted = str(asked or "").strip()
    free = wanted.lower() in FREE
    try:
        return _choose(rhs, list(names), parameters, initial, t_span, wanted, free, str(purpose or "").strip().lower())
    except Exception:  # noqa: BLE001 - a choice that fails must not take the run with it
        if free:
            return Choice(DEFAULT, "A quick look at the equations did not single out a special method; RK45 is the standard one.", Facts(), ("LSODA",))
        return Choice(wanted, f"{wanted} was asked for.", Facts(), (), wanted)


def _choose(rhs: Mapping[str, str], names: list[str], parameters: Mapping[str, float] | None, initial: Mapping[str, float],
            t_span: Sequence[float], wanted: str, free: bool, purpose: str) -> Choice:
    if free:
        facts = _facts(rhs, names, parameters, initial, t_span, True)
        return (_for_energy(facts, t_span) if purpose == "energy" else None) or _free_choice(facts)
    name = _name(wanted)
    if name is None:
        return Choice(wanted, f"{wanted} was asked for; it is not in the list of methods.", Facts(states=len(names)), (), wanted)
    if _fixed(name) or name == "RK4":
        return _fixed_choice(rhs, names, parameters, initial, t_span, name, wanted)
    # The other implicit methods are stable on every stiff system; only these can be held back or go wrong.
    facts = _facts(rhs, names, parameters, initial, t_span, _explicit(name) or name in ("LSODA", "BDF"))
    if facts.jumps and name != "LSODA" and not _explicit(name):
        return Choice("LSODA", f"{name} can step over a sudden switch in the equations; LSODA was used.", facts,
                      tuple(f for f in _present("ESDIRK43", "TRBDF2", DEFAULT) if f != name), wanted, True)
    if facts.stuck and _explicit(name):
        return replace(_free_choice(facts), reason=f"{_STUCK}, so LSODA was used instead of {name}; it notices that soonest.", asked=wanted, changed=True)
    if facts.stiff and facts.stable_steps > TOO_SLOW_ASKED:
        method, after, why = _stiff_method(facts)
        if _explicit(name):
            return Choice(method, f"The equations are stiff ({_speed(facts)}), so {method} was used instead of {name}; {why}.", facts, after, wanted, True)
        if method == "Radau":
            return Choice(method, f"The equations hold a fast oscillation that hardly shows in the solution (a rate of {facts.fastest_rate:.3g}), on which {name} "
                                  f"gets very slow; Radau was used.", facts, tuple(f for f in after if f != name), wanted, True)
    own = _free_choice(facts)
    return _kept(name, facts, (own.method, *own.fallbacks), wanted)


def _fixed_choice(rhs: Mapping[str, str], names: list[str], parameters: Mapping[str, float] | None, initial: Mapping[str, float],
                  t_span: Sequence[float], name: str, wanted: str) -> Choice:
    """Fixed steps are asked for on purpose, to see that method. Only one that does not hold for the equations is replaced."""
    facts = _facts(rhs, names, parameters, initial, t_span, False)
    after = _present("LSODA", DEFAULT, "ESDIRK43") if facts.jumps else _present("LSODA", "Radau", DEFAULT)
    entry = _method(name)
    if entry is not None and entry.needs == "separable":
        from .methods.structure import separable_pairs

        try:
            fits = separable_pairs(rhs, names, parameters) is not None
        except ValueError:
            fits = True  # unreadable equations: the run says what is wrong with them
        if not fits:
            others = _present(*(("GaussLegendre4", "GaussLegendre6") if entry.order <= 4 else ("GaussLegendre6", "GaussLegendre4")))
            method = (others or _present(DEFAULT) or (DEFAULT,))[0]
            return Choice(method, f"{name} holds only for x' = v, v' = f(x), which these equations are not; {method} was used.", facts,
                          tuple(f for f in after if f != method), wanted, True)
    return _kept(name, facts, after, wanted)


# --- After a run that failed -------------------------------------------------------------------------------------------------


def after_failure(choice: Choice, error: BaseException | str | None = None) -> Choice | None:
    """The next method to try, or None when no other method can help or all have been tried. Every method comes up once at most:
    pass the choice that failed, and then the one that this returned.

    error: the exception of the run or its text; a text with "converge", "agree" or "differ" means digits that did not settle."""
    from .engine import FiniteTimeBlowUp
    from .stepping import IntegrationStopped, StandsStill

    text = str(error or "").lower()
    tried = (*choice.tried, choice.method)
    if isinstance(error, FiniteTimeBlowUp) or "blows up" in text:
        return None  # a property of the solution
    of_the_method = (isinstance(error, np.linalg.LinAlgError) or "infs or nans" in text or "is only for equations" in text
                     or "must be strictly increasing" in text)  # SciPy, about a step after which the time was the same number
    if isinstance(error, (MemoryError, ValueError, TypeError)) and not of_the_method:
        return None  # the equations or the request are at fault, and every method would say the same
    left = [f for f in choice.fallbacks if f not in tried]
    out_of_time = isinstance(error, IntegrationStopped) and not isinstance(error, StandsStill) or "time limit" in text
    inexact = re.search(r"converge|agree|\bdiffer\b", text) is not None
    if out_of_time or not inexact:
        # Methods of one kind are held back by the same thing. A run across jumps is different: there only few methods are right.
        if _explicit(choice.method) and (out_of_time or not choice.facts.jumps):
            left = [f for f in left if not _explicit(f)]
        elif out_of_time:
            return None  # an implicit method that is too slow leaves nothing quicker
    if inexact:
        left.sort(key=lambda f: _BY_ACCURACY.index(f) if f in _BY_ACCURACY else len(_BY_ACCURACY))
    if not left:
        return None
    what = ("ran into its time limit" if out_of_time else "did not give digits that hold" if inexact else
            "stood still" if isinstance(error, StandsStill) or "stands still" in text else "failed")
    why = ("it is more accurate at the same tolerance" if inexact and _more_accurate(left[0], choice.method) else
           "it stays stable with long steps" if _explicit(choice.method) and not _explicit(left[0]) else "it works in another way")
    # Where an explicit method came to a halt, another one would too: the second run is then left to an implicit one, with all its time.
    halted = (out_of_time or what == "stood still") and _explicit(choice.method) and not _explicit(left[0])
    facts = replace(choice.facts, stiff=choice.facts.stiff or halted)
    return replace(choice, method=left[0], reason=f"{choice.method} {what}, so {left[0]} was used: {why}.", fallbacks=tuple(left[1:]),
                   changed=choice.asked.lower() not in FREE, num_steps=None, tried=tried, facts=facts)


def _more_accurate(name: str, than: str) -> bool:
    return name in _BY_ACCURACY and than in _BY_ACCURACY and _BY_ACCURACY.index(name) < _BY_ACCURACY.index(than)


__all__ = ["DEFAULT", "MANY_PERIODS", "TOO_SLOW", "TOO_SLOW_ASKED", "Choice", "Facts", "after_failure", "choose"]
