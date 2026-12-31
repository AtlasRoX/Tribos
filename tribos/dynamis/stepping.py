"""
Watching an integration while it steps: it ends at the condition that was asked for, and a run that stands still says so.

An adaptive solver has no idea of giving up. A tank that drains has the terms sqrt(h) and 1/h; near h = 0 the steps fall
to 1e-10 s, and the run would need years for the rest of its time span. A longer limit does not help such a run, and
the tool that waited for it reported only that it took too long. Here the pace is measured: a run that cannot arrive is
stopped with the time it reached and the quantity that is nearly zero there, which is what is needed to put it right.
"""

from __future__ import annotations

import time
from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np
from scipy import optimize

from tribos.config.settings import get_float

from .methods import method_of, solver_of
from .pieces import bounds_of_pieces, inside, lsoda_turn

BLOCK = 5_000  # accepted steps between two looks at the pace
MAX_STEPS = 1_000_000  # every step keeps its interpolant, about 1 kB
MAX_STEPS_AHEAD = 10_000_000  # at the pace of the last block; ten times the limit, since a run can get faster again
_VANISHED = 1e-8  # of the largest value of a state
_ARRIVED = 1e-6  # of the largest value of a condition: where the run cannot go on, or turns back, this is its zero
_CLEAR = 3e-5  # of it: this far from zero before and after, a condition has touched zero and does not only fade away
_ROUNDED_OFF = 1e-8  # of it: below this the sign of a condition is that of the error of the solver
_LOOKS = 8  # within each step: a condition can dip through zero and be back before the step ends
_SHARES = np.linspace(0.0, 1.0, _LOOKS + 1)

STEPS_AHEAD_ON_A_SWITCH = 100_000  # with switches in the equations: at this pace it is worth trying another way to solve them

_deadline: ContextVar[float | None] = ContextVar("tribos_solver_deadline", default=None)
_steps_ahead: ContextVar[int] = ContextVar("tribos_solver_steps_ahead", default=MAX_STEPS_AHEAD)


def time_limit() -> float:
    return float(get_float("TRIBOS_SOLVER_TIMEOUT_S"))


@contextmanager
def one_time_limit() -> Iterator[None]:
    """All integrations inside this block share one time limit (a parameter scan is many)."""
    token = _deadline.set(time.monotonic() + time_limit())
    try:
        yield
    finally:
        _deadline.reset(token)


@contextmanager
def time_limit_since(begun: float) -> Iterator[None]:
    """The time limit that is already counting, or that of a run which began then (time.monotonic): for a second attempt."""
    if _deadline.get() is not None:
        yield
        return
    token = _deadline.set(begun + time_limit())
    try:
        yield
    finally:
        _deadline.reset(token)


@contextmanager
def patience(steps_ahead: int) -> Iterator[None]:
    """How many steps, at the pace of the last block, may still lie ahead before a run counts as standing still."""
    token = _steps_ahead.set(steps_ahead)
    try:
        yield
    finally:
        _steps_ahead.reset(token)


class IntegrationStopped(RuntimeError):
    """The run cannot arrive at the end of its time span, or not within its time limit."""


class StandsStill(IntegrationStopped):
    """The steps are so small that the end is out of reach."""


def refuse_undefined_start(slopes: np.ndarray, names: Sequence[str]) -> None:
    """Without this SciPy chooses a first step of NaN and then tries it for ever."""
    if bad := [n for n, v in zip(names, np.ravel(slopes), strict=True) if not np.isfinite(v)]:
        raise ValueError(f"The equation of {' and '.join(bad)} has no real, finite value at the start. Check it with the initial "
                         "values: a root or logarithm of a negative number, or a division by zero.")


class Watch:
    """Called with every accepted step. Raises IntegrationStopped."""

    def __init__(self, names: Sequence[str], t_span: tuple[float, float]) -> None:
        self.names, self.t0, self.tf = list(names), float(t_span[0]), float(t_span[1])
        self.steps, self.t, self.block_start = 0, self.t0, self.t0
        self.y: np.ndarray | None = None
        self.largest = np.zeros(len(self.names))
        limit = _deadline.get()
        self.steps_ahead = _steps_ahead.get()
        self.deadline = time.monotonic() + time_limit() if limit is None else limit

    def __call__(self, t: float, y: np.ndarray) -> float:
        self.steps += 1
        self.t, self.y = float(t), np.array(y, dtype=float)
        self.largest = np.fmax(self.largest, np.abs(self.y))
        if self.steps % 256 == 0 and time.monotonic() > self.deadline:
            raise IntegrationStopped(f"The integration was stopped at its time limit, {self.where()}. The limit is TRIBOS_SOLVER_TIMEOUT_S.")
        if self.steps % BLOCK == 0:
            pace, self.block_start = (self.t - self.block_start) / BLOCK, self.t
            if self.steps >= MAX_STEPS or (self.tf - self.t) > pace * self.steps_ahead:
                raise StandsStill(
                    f"The integration stands still {self.where()}: its steps are down to {pace:.1e}, so more time does not help. "
                    + self.advice())
        return 1.0  # as an event of solve_ivp: never zero, so it never triggers

    def vanished(self) -> list[str]:
        if self.y is None:
            return []
        return [n for n, v, size in zip(self.names, np.abs(self.y), self.largest, strict=True) if size and v < _VANISHED * size]

    def where(self) -> str:
        return f"at t = {self.t:.7g} of {self.tf:g} after {self.steps} steps"

    def advice(self) -> str:
        if not self.steps:
            return "Not even the first step was possible. Check the equations with the initial values."
        if names := self.vanished():
            return (f"{' and '.join(names)} is nearly zero there, where the equations stop to hold. End the run before it: give "
                    f"stop_when, such as \"{names[0]} - <value>\", or a shorter t_span.")
        return "Use method \"Radau\" if the equations are stiff, or a shorter t_span."


TOLERANCE = 1e-10  # absolute, for a state of the size 1 or more
_MORE_WORK, _FREE_WORK = 20, 150_000  # evaluations: times the first run, and in any case, for the run that knows how small the states are
_MORE_TIME, _FREE_SECONDS = 3.0, 10.0  # the same in time: three times the first run, but never less than ten seconds
_ROUNDING = 1e-15  # of the largest state: a smaller state is the rounding error of the others


class _TooMuchWork(RuntimeError):
    pass


def sized_tolerances(run: Callable[[Any, Callable[[Any], Any]], tuple[Any, np.ndarray]], starts: np.ndarray | None = None) -> tuple[Any, np.ndarray]:
    """run(atol, counted) with an absolute tolerance that fits the size of each state, and that tolerance. run returns its
    result and the largest value of each state; it has to wrap the right-hand side in counted.

    With 1e-10 for every state the charge of a 1 pF capacitor, 5e-12 C, is all tolerance: it came out as 0. A state that is
    only rounding noise cannot meet a tolerance of its own size; the first result then stands.

    starts: the initial values. A population that begins with 1e-30 of its final size grows by a rate that acts on 1e-30: under a
    tolerance that fits its final size a solver may take the start for nothing."""
    begin = np.zeros(1) if starts is None else np.abs(np.asarray(starts, dtype=float))
    used, limit, until = 0, None, None

    def counted(function: Any) -> Any:
        def call(t: float, y: np.ndarray) -> Any:
            nonlocal used
            used += 1
            if limit is not None and (used > limit or (used % 64 == 0 and time.monotonic() > until)):
                raise _TooMuchWork
            return function(t, y)
        return call

    begun = time.monotonic()
    result, sizes = run(TOLERANCE, counted)
    until = time.monotonic() + max(_FREE_SECONDS, _MORE_TIME * (time.monotonic() - begun))
    tolerance = np.full(len(sizes), TOLERANCE)
    for _ in range(4):
        fitting = TOLERANCE * np.where(sizes > _ROUNDING * np.max(sizes, initial=0.0), np.minimum(sizes, 1.0), 1.0)
        if not np.any(tolerance > 100 * fitting):
            fitting = np.where((begin > 0) & (begin < tolerance), TOLERANCE * begin, tolerance)
            if not np.any(tolerance > 100 * fitting):
                break
        limit, used = _MORE_WORK * used + _FREE_WORK, 0
        try:
            result, sizes = run(np.minimum(tolerance, fitting), counted)
        except RuntimeError:
            break
        tolerance = np.minimum(tolerance, fitting)
    return result, tolerance


def run_until(
    function: Callable[[float, np.ndarray], np.ndarray], condition: Callable[..., Any], initial: Sequence[float], t_span: tuple[float, float],
    method: str, names: Sequence[str], *, rtol: float, switches: Sequence[float] = (),
) -> tuple[float | None, str]:
    """The first time after the start at which condition(*state) is zero, or None. Nothing is integrated beyond the step in
    which it changes its sign: the equations need not hold there. A zero that is only touched (1 + cos(t) at pi) counts when the
    condition has moved away from it again. The second value says how: "crosses", "touches", or "ends" when the equations do;
    without a time "fades" when the condition came nearer to zero than the solver can tell."""
    solver = solver_of(method)

    def run(atol: Any, counted: Callable[[Any], Any]) -> tuple[tuple[float | None, str], np.ndarray]:
        with lsoda_turn(method_of(method).name):
            return _run_until(counted(function), condition, initial, t_span, solver, names, rtol, atol, switches)

    return sized_tolerances(run, np.asarray(initial, dtype=float))[0]


def _run_until(
    function: Callable[[float, np.ndarray], np.ndarray], condition: Callable[..., Any], initial: Sequence[float], t_span: tuple[float, float],
    kind: type[Any], names: Sequence[str], rtol: float, atol: Any, switches: Sequence[float],
) -> tuple[tuple[float | None, str], np.ndarray]:
    t0, tf = float(t_span[0]), float(t_span[1])
    refuse_undefined_start(function(t0, np.asarray(initial, dtype=float)), names)
    watch, reached = Watch(names, t_span), t0
    watch.largest = np.abs(np.asarray(initial, dtype=float))
    zeros = _Zeros(condition, abs(float(condition(*np.asarray(initial, dtype=float)))))

    def arrived() -> bool:
        """Whether the condition is zero where the run cannot go on: a tank that drains by sqrt(h) has no equation below h = 0."""
        return watch.y is not None and abs(float(condition(*watch.y))) <= _ARRIVED * zeros.largest

    state, pieces_of_t = np.asarray(initial, dtype=float), bounds_of_pieces((t0, tf), switches)
    for k, (start, end) in enumerate(pieces_of_t):
        here = inside(function, start, end, first=k == 0, last=k == len(pieces_of_t) - 1) if switches else function
        solver = kind(here, start, state, end, rtol=rtol, atol=atol)
        while solver.status == "running":
            message = solver.step()
            if solver.status == "failed":
                if zeros.touched is not None:
                    return (zeros.touched, "touches"), watch.largest
                if arrived():
                    return (reached, "ends"), watch.largest
                raise RuntimeError(f"ODE integration failed ({message}) {watch.where()}, before the condition was met. {watch.advice()}")
            before, reached = reached, solver.t
            try:
                watch(solver.t, solver.y)
            except StandsStill:
                if arrived():
                    return (reached, "ends"), watch.largest
                raise
            # At a switch LSODA can return without having moved.
            if reached != before and (found := zeros.look(before, reached, solver.dense_output())) is not None:
                return found, watch.largest
        state = solver.y
    if not np.isfinite(zeros.values).all():
        raise ValueError("stop_when has no real value along the whole trajectory.")
    late = zeros.settled(np.asarray(state, dtype=float), 10 * rtol, atol)
    if late is None and zeros.doubtful is not None:
        return (None, "fades"), watch.largest
    return (reached if late is None and zeros.entry and zeros.values[-1] == 0 else late, "crosses"), watch.largest


class _Zeros:
    """Where the condition is zero, looked for within every step: the signs at the ends of the steps do not show a zero that is
    only touched, nor two within one step."""

    def __init__(self, condition: Callable[..., Any], start: float) -> None:
        self.condition = condition
        self.t, self.values, self.largest = np.empty(0), np.empty(0), start
        self.pieces: list[tuple[float, float, Any]] = []
        self.entry: tuple[float, float] | None = None  # the last time that was clear of zero, and how fast it went down there
        self.touched: float | None = None
        self.doubtful: tuple[float, float] | None = None  # a change of sign that may be the rounding of a value that fades away

    def at(self, t: float) -> float:
        """The condition at this time, which lies in the last two steps or since the entry."""
        k = max(0, bisect_right(self.pieces, t, key=lambda p: p[0]) - 1)
        return float(self.condition(*self.pieces[k][2](t)))

    def look(self, start: float, end: float, piece: Any) -> tuple[float, str] | None:
        """After a step: the time of the first zero, and whether the condition "crosses" or only "touches" it, or None."""
        if self.entry is None or len(self.pieces) > 1 and self.pieces[1][1] <= self.entry[0]:
            since = self.entry[0] if self.entry else end
            self.pieces = [p for p in self.pieces[:-1] if p[1] >= since] + self.pieces[-1:]
        self.pieces.append((start, end, piece))
        inner = start + (end - start) * _SHARES[1 if len(self.t) else 0:]
        inner[-1] = end
        there = np.empty(len(inner))
        there[:] = self.condition(*piece(inner))
        self.t, self.values = np.concatenate((self.t[-2:], inner)), np.concatenate((self.values[-2:], there))
        size, sides = np.abs(self.values), np.sign(self.values)
        least, most = float(size.min()), float(size.max())
        self.largest = max(self.largest, most if np.isfinite(most) else float(np.max(size[np.isfinite(size)], initial=0.0)))
        clear, last = _CLEAR * self.largest, len(size) - 1
        if (self.entry is not None and self.touched is None and self.doubtful is None and clear < least and most < 4 * least
                and abs(float(sides.sum())) == last + 1):  # far from zero all the time: only the entry has to be kept up to date
            if len(rising := np.flatnonzero(size[1:-1] <= size[2:])):
                self._enter(int(rising[-1]) + 1)
            return None
        for k in range(1, last + 1):
            before, here = float(self.t[k - 1]), float(self.t[k])
            if size[k - 1] > clear and (self.entry is None or size[k] <= clear or sides[k] != sides[k - 1] or k < last and size[k] <= size[k + 1]):
                self._enter(k)
            if self.entry is None:
                continue  # still at the zero it started from
            if self.touched is not None and size[k] > clear:
                return self.touched, "touches"
            if self.doubtful is not None and size[k] > _ROUNDED_OFF * self.largest:
                if sides[k] == self.doubtful[1]:
                    return self.doubtful[0], "crosses"
                self.doubtful = None
            if sides[k - 1] * sides[k] < 0:
                if self.doubtful is None and (found := self._crossing(before, here, sides[k])):
                    return found
                continue
            if k == last or self.touched is not None or self.doubtful is not None or not size[k] <= min(size[k - 1], size[k + 1]):
                continue
            if size[k] == 0 and sides[k - 1] != 0:
                if sides[k - 1] != sides[k + 1]:
                    return here, "crosses"
                self.touched = here
            elif sides[k - 1] == sides[k + 1] and size[k - 1] + size[k + 1] > 2 * size[k]:
                side, after = sides[k], float(self.t[k + 1])
                low = optimize.minimize_scalar(lambda t, s=side: s * self.at(t), bounds=(before, after), method="bounded", options={"xatol": 1e-9 * (after - before)})
                if low.fun < -_ARRIVED * self.largest:
                    if found := self._crossing(before, float(low.x), -side):
                        return found
                elif low.fun <= _ARRIVED * self.largest and self._turns(float(low.x)):
                    self.touched = float(low.x)
        return None

    def _enter(self, k: int) -> None:
        before, width = float(self.t[k - 1]), 1e-4 * float(self.t[k] - self.t[k - 1])
        self.entry = (before, abs(self.at(before + width) / self.values[k - 1] - 1) / width)

    def settled(self, state: np.ndarray, rtol: float, atol: Any) -> float | None:
        """At the end of the run: the time of a doubtful change of sign that proved to be one, or None. N - 1 for N = 1e12*exp(-t)
        ends at -1, far more than the error of N there, but x itself for exp(-t) ends within the error of the solver."""
        end = float(self.values[-1]) if len(self.values) else 0.0
        if self.doubtful is None or np.sign(end) != self.doubtful[1]:
            return None

        def error(widths: np.ndarray) -> float:
            return float(sum(abs(float(self.condition(*(state + step))) - end) for step in np.diag(widths)))

        if not abs(end) > error(rtol * np.abs(state)):
            return None
        later = [self.at(t) for t in np.linspace((self.doubtful[0] + float(self.t[-1])) / 2, float(self.t[-1]), _LOOKS)]
        rests = all(abs(v - end) <= 0.5 * abs(end) for v in later)
        return self.doubtful[0] if abs(end) > (3 if rests else 10) * error(np.broadcast_to(atol, state.shape)) else None

    def _turns(self, t: float) -> bool:
        """exp(-t) comes as near to zero as one likes without reaching it. A curve that reaches zero goes down at 1/(time left)
        before it, and one that turns there at 2/(time left). With 4/(time left), as (1 + cos(t))^2 has it, the way down tells:
        a zero has lost all but 1/4^4 at three quarters of it, a decay all but exp(-3)."""
        if self.entry is None:
            return False
        left = t - self.entry[0]
        order = left * self.entry[1]
        return order <= 3 or abs(self.at(t - left / 4)) <= abs(self.at(self.entry[0])) * np.exp(-1.07 * order)

    def _crossing(self, left: float, right: float, side: float) -> tuple[float, str] | None:
        time = float(optimize.brentq(self.at, left, right, xtol=1e-13, rtol=1e-13, maxiter=10_000))
        if self._turns(time):
            return time, "crosses"
        self.doubtful = (time, float(side))
        return None


__all__ = ["MAX_STEPS_AHEAD", "STEPS_AHEAD_ON_A_SWITCH", "IntegrationStopped", "StandsStill", "Watch", "one_time_limit", "patience", "refuse_undefined_start", "run_until", "sized_tolerances", "time_limit", "time_limit_since"]
