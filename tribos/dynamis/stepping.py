"""
Watching an integration while it steps: it ends at the condition that was asked for, and a run that stands still says so.

An adaptive solver has no idea of giving up. A tank that drains has the terms sqrt(h) and 1/h; near h = 0 the steps fall
to 1e-10 s, and the run would need years for the rest of its time span. A longer limit does not help such a run, and
the tool that waited for it reported only that it took too long. Here the pace is measured: a run that cannot arrive is
stopped with the time it reached and the quantity that is nearly zero there, which is what is needed to put it right.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np
from scipy import integrate

from tribos.config.settings import get_float

from .pieces import bounds_of_pieces, inside, lsoda_turn

SOLVERS: dict[str, Any] = {"RK23": integrate.RK23, "RK45": integrate.RK45, "DOP853": integrate.DOP853,
                           "Radau": integrate.Radau, "BDF": integrate.BDF, "LSODA": integrate.LSODA}
BLOCK = 5_000  # accepted steps between two looks at the pace
MAX_STEPS = 1_000_000  # every step keeps its interpolant, about 1 kB
MAX_STEPS_AHEAD = 10_000_000  # at the pace of the last block; ten times the limit, since a run can get faster again
_VANISHED = 1e-8  # of the largest value of a state
_ARRIVED = 1e-6  # of the largest value of a condition: where the run cannot go on, this is its zero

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
_MORE_WORK = 20  # times the first run, for the run that knows how small the states are
_MORE_TIME, _FREE_SECONDS = 3.0, 10.0  # the same in time: three times the first run, but never less than ten seconds
_ROUNDING = 1e-15  # of the largest state: a smaller state is the rounding error of the others


class _TooMuchWork(RuntimeError):
    pass


def sized_tolerances(run: Callable[[Any, Callable[[Any], Any]], tuple[Any, np.ndarray]]) -> tuple[Any, np.ndarray]:
    """run(atol, counted) with an absolute tolerance that fits the size of each state, and that tolerance. run returns its
    result and the largest value of each state; it has to wrap the right-hand side in counted.

    With 1e-10 for every state the charge of a 1 pF capacitor, 5e-12 C, is all tolerance: it came out as 0. A state that is
    only rounding noise cannot meet a tolerance of its own size; the first result then stands."""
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
            break
        limit, used = _MORE_WORK * used + 20_000, 0
        try:
            result, sizes = run(np.minimum(tolerance, fitting), counted)
        except RuntimeError:
            break
        tolerance = np.minimum(tolerance, fitting)
    return result, tolerance


def run_until(
    function: Callable[[float, np.ndarray], np.ndarray], condition: Callable[..., Any],
    first_crossing: Callable[[Any, Any, float, float], float | None], initial: Sequence[float], t_span: tuple[float, float],
    method: str, names: Sequence[str], *, rtol: float, switches: Sequence[float] = (),
) -> tuple[float | None, bool]:
    """The first time after the start at which condition(*state) changes its sign, or None. Nothing is integrated beyond the
    step in which that happens: the equations need not hold there. The second value is True when they end at that time."""
    def run(atol: Any, counted: Callable[[Any], Any]) -> tuple[tuple[float | None, bool], np.ndarray]:
        with lsoda_turn(method):
            return _run_until(counted(function), condition, first_crossing, initial, t_span, method, names, rtol, atol, switches)

    return sized_tolerances(run)[0]


def _run_until(
    function: Callable[[float, np.ndarray], np.ndarray], condition: Callable[..., Any],
    first_crossing: Callable[[Any, Any, float, float], float | None], initial: Sequence[float], t_span: tuple[float, float],
    method: str, names: Sequence[str], rtol: float, atol: Any, switches: Sequence[float],
) -> tuple[tuple[float | None, bool], np.ndarray]:
    kind = next((v for k, v in SOLVERS.items() if k.upper() == method.upper()), None)
    if kind is None:
        raise ValueError(f"Unknown method {method!r}. Available: {', '.join(SOLVERS)}.")
    t0, tf = float(t_span[0]), float(t_span[1])
    refuse_undefined_start(function(t0, np.asarray(initial, dtype=float)), names)
    watch, times, side = Watch(names, t_span), [t0], 0.0
    watch.largest = np.abs(np.asarray(initial, dtype=float))
    largest = abs(float(condition(*np.asarray(initial, dtype=float))))
    pieces: list[Any] = []

    def crossing() -> float | None:
        path = integrate.OdeSolution(times, pieces, alt_segment=kind in (integrate.BDF, integrate.LSODA))
        return first_crossing(_Path(path), condition, t0, times[-1])

    def arrived() -> bool:
        """Whether the condition is zero where the run cannot go on: a tank that drains by sqrt(h) has no equation below h = 0."""
        return watch.y is not None and abs(float(condition(*watch.y))) <= _ARRIVED * largest

    state, pieces_of_t = np.asarray(initial, dtype=float), bounds_of_pieces((t0, tf), switches)
    for k, (start, end) in enumerate(pieces_of_t):
        here = inside(function, start, end, first=k == 0, last=k == len(pieces_of_t) - 1) if switches else function
        solver = kind(here, start, state, end, rtol=rtol, atol=atol)
        while solver.status == "running":
            message = solver.step()
            if solver.status == "failed":
                if arrived():
                    return (times[-1], True), watch.largest
                raise RuntimeError(f"ODE integration failed ({message}) {watch.where()}, before the condition was met. {watch.advice()}")
            if solver.t != times[-1]:  # at a switch LSODA can return without having moved
                times.append(solver.t)
                pieces.append(solver.dense_output())
            try:
                watch(solver.t, solver.y)
            except StandsStill:
                if arrived():
                    return (times[-1], True), watch.largest
                raise
            now = float(condition(*solver.y))
            largest = max(largest, abs(now)) if np.isfinite(now) else largest
            now = float(np.sign(now))
            if side and now != side and (found := crossing()) is not None:
                return (found, False), watch.largest
            side = now or side
        state = solver.y
    return (crossing(), False), watch.largest


class _Path:
    def __init__(self, sol: Any) -> None:
        self.sol = sol


__all__ = ["MAX_STEPS_AHEAD", "STEPS_AHEAD_ON_A_SWITCH", "IntegrationStopped", "StandsStill", "Watch", "one_time_limit", "patience", "refuse_undefined_start", "run_until", "sized_tolerances", "time_limit"]
