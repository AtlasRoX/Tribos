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

SOLVERS: dict[str, Any] = {"RK23": integrate.RK23, "RK45": integrate.RK45, "DOP853": integrate.DOP853,
                           "Radau": integrate.Radau, "BDF": integrate.BDF, "LSODA": integrate.LSODA}
BLOCK = 5_000  # accepted steps between two looks at the pace
MAX_STEPS = 1_000_000  # every step keeps its interpolant, about 1 kB
MAX_STEPS_AHEAD = 10_000_000  # at the pace of the last block; ten times the limit, since a run can get faster again
_VANISHED = 1e-8  # of the largest value of a state

_deadline: ContextVar[float | None] = ContextVar("tribos_solver_deadline", default=None)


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


class IntegrationStopped(RuntimeError):
    """The run cannot arrive at the end of its time span, or not within its time limit."""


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
        self.deadline = time.monotonic() + time_limit() if limit is None else limit

    def __call__(self, t: float, y: np.ndarray) -> float:
        self.steps += 1
        self.t, self.y = float(t), np.array(y, dtype=float)
        self.largest = np.fmax(self.largest, np.abs(self.y))
        if self.steps % 256 == 0 and time.monotonic() > self.deadline:
            raise IntegrationStopped(f"The integration was stopped at its time limit, {self.where()}. The limit is TRIBOS_SOLVER_TIMEOUT_S.")
        if self.steps % BLOCK == 0:
            pace, self.block_start = (self.t - self.block_start) / BLOCK, self.t
            if self.steps >= MAX_STEPS or (self.tf - self.t) > pace * MAX_STEPS_AHEAD:
                raise IntegrationStopped(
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


def run_until(
    function: Callable[[float, np.ndarray], np.ndarray], condition: Callable[..., Any],
    first_crossing: Callable[[Any, Any, float, float], float | None], initial: Sequence[float], t_span: tuple[float, float],
    method: str, names: Sequence[str], *, rtol: float, atol: float,
) -> float | None:
    """The first time after the start at which condition(*state) changes its sign, or None. Nothing is integrated beyond the
    step in which that happens: the equations need not hold there."""
    kind = next((v for k, v in SOLVERS.items() if k.upper() == method.upper()), None)
    if kind is None:
        raise ValueError(f"Unknown method {method!r}. Available: {', '.join(SOLVERS)}.")
    t0, tf = float(t_span[0]), float(t_span[1])
    refuse_undefined_start(function(t0, np.asarray(initial, dtype=float)), names)
    solver = kind(function, t0, np.asarray(initial, dtype=float), tf, rtol=rtol, atol=atol)
    watch, times, side = Watch(names, t_span), [t0], 0.0
    pieces: list[Any] = []

    def crossing() -> float | None:
        path = integrate.OdeSolution(times, pieces, alt_segment=kind in (integrate.BDF, integrate.LSODA))
        return first_crossing(_Path(path), condition, t0, times[-1])

    while solver.status == "running":
        message = solver.step()
        if solver.status == "failed":
            raise RuntimeError(f"ODE integration failed ({message}) {watch.where()}, before the condition was met. {watch.advice()}")
        watch(solver.t, solver.y)
        times.append(solver.t)
        pieces.append(solver.dense_output())
        now = float(np.sign(float(condition(*solver.y))))
        if side and now != side and (found := crossing()) is not None:
            return found
        side = now or side
    return crossing()


class _Path:
    def __init__(self, sol: Any) -> None:
        self.sol = sol


__all__ = ["IntegrationStopped", "Watch", "one_time_limit", "refuse_undefined_start", "run_until", "time_limit"]
