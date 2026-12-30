"""
The equations of one implicit step of a given size, solved on the right root.

Y_i = y + h sum(a_ij f(t + c_j h, Y_j)) is nonlinear when f is, and can have several solutions. Only one belongs to the method:
the one that grows out of Y = y when the step grows from 0 to h. Newton's iteration from Y = y finds it as long as the step is
small. With a larger one it can end at another root, whose residual is just as small: A + B -> C then went on with negative
concentrations that the method itself does not give. A small residual therefore proves that a root was found, not which one.

Here a root counts under two conditions. Every change of the iteration is at least ten times shorter than the one before it:
then it is the only root near the start. And the matrix of the iteration does not come near a singular one between the start and
the end of the step: two roots meet where it is singular, and beyond that the one nearby is another one. Where either does not
hold, the step is made in parts, each from the root of the part before it.
A method that chooses its own step has no use for this; it takes a smaller step.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

_EPS = float(np.finfo(float).eps)
_ROOT_EPS = _EPS**0.5
_ITERATIONS = 14
_SHORTER = 0.1  # each change against the one before it
_NEARER = 0.7  # to a singular matrix than where the part begins, with the slopes of every iteration
_ON_THE_WAY = 1e-6  # relative change that is enough for a part of the step
_TRACE = 1e-6  # of the largest state: a product that is only just appearing grows by any factor from one iteration to the next
_ROUNDED = 1e-11  # relative change below which no shorter one can be asked for
_ROUNDING = 16 * _EPS  # of the terms of an equation
_PARTS = 400
_SMALLEST_PART = 1e-5  # of the way done: where it takes less, the root ends there (the step has no solution)


def slopes_by_differences(fun: Callable[[float, np.ndarray], np.ndarray], t: float, y: np.ndarray, f: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """df/dy at (t, y). reach: how large each state has been or how far it moves in the step.

    The increment has to fit the state as it is now: a density that has fallen from 1e20 to 1e9 is changed beyond recognition
    by a millionth of 1e20. A state that only passes through zero needs the increment of its reach instead, since the change of
    f is lost in the rounding otherwise. Which of the two it is shows in f, for each equation on its own."""
    out = np.empty((len(f), len(y)))
    whole = float(np.max(np.abs(y), initial=0.0)) or 1.0
    for i, value in enumerate(np.abs(y)):
        wide = max(value, float(reach[i])) or whole
        near = wide if wide <= 100 * value or value == 0 else value

        def column(size: float, i: int = i) -> tuple[np.ndarray, np.ndarray]:
            for way in (1.0, -1.0):  # sqrt(1 - y) has no value above 1
                moved = y.copy()
                moved[i] += way * _ROOT_EPS * size
                change = fun(t, moved) - f
                if np.isfinite(change).all():
                    break
            return change, change / (moved[i] - y[i])

        change, out[:, i] = column(near)
        if near != wide and (lost := np.abs(change) <= 1e3 * _EPS * np.abs(f)).any():
            out[lost, i] = column(wide)[1][lost]
    return out


def stays_regular(rates: np.ndarray, begin: float, end: float) -> bool:
    """Whether 1 - s * rate keeps clear of zero for every s from begin to end. rates: eigenvalues of the matrix K in I - s K."""
    size = np.abs(rates) ** 2
    nearest = np.clip(np.divide(rates.real, size, out=np.full(size.shape, begin), where=size > 0), begin, end)
    return bool((np.abs(1 - nearest * rates) >= _NEARER * np.abs(1 - begin * rates)).all())


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def follow_root(fun: Callable[[float, np.ndarray], np.ndarray], t: float, y: np.ndarray, h: float, c: np.ndarray, a: np.ndarray, *,
                moves: bool) -> np.ndarray | None:
    """The stages Y (stages x states) of the step from (t, y), or None when they cannot be solved to rounding accuracy.
    moves: give and work with Y - y, which keeps the digits of a small change; otherwise with Y, which keeps those of a state
    that has all but vanished at the end of the step."""
    stages, n = len(c), len(y)
    origin = y if moves else np.zeros(n)
    offset, one = y - origin, np.eye(stages * n)

    def solve(begin: float, share: float, unknown: np.ndarray) -> np.ndarray | None:
        step, before, scale = share * h, np.inf, np.ones(1)
        for count in range(_ITERATIONS):
            states = origin + unknown
            rates = np.array([fun(t + at * step, state) for at, state in zip(c, states, strict=True)])
            if not np.isfinite(rates).all():
                return None
            reach = np.fmax(np.abs(y), np.abs(step * rates).max(axis=0))
            slopes = [slopes_by_differences(fun, t + at * step, state, rate, reach) for at, state, rate in zip(c, states, rates, strict=True)]
            matrix = np.block([[a[i, j] * slopes[j] for j in range(stages)] for i in range(stages)])
            if not np.isfinite(matrix).all() or not stays_regular(np.linalg.eigvals(h * matrix), begin, share):
                return None
            rest = offset + step * (a @ rates) - unknown
            try:
                change = np.linalg.solve(one - step * matrix, rest.ravel()).reshape(unknown.shape)
            except np.linalg.LinAlgError:
                return None
            terms = np.array([np.abs(s) @ np.abs(state) for s, state in zip(slopes, states, strict=True)]) + np.abs(rates)
            unknown = unknown + change
            if (np.abs(rest) <= _ROUNDING * (np.abs(offset) + np.abs(unknown) + abs(step) * (np.abs(a) @ terms))).all():
                return unknown
            if count == 0:
                scale = np.abs(states) + np.abs(change)
                scale = np.maximum(scale, _TRACE * float(np.max(scale))) + np.finfo(float).tiny
            size = float(np.max(np.abs(change) / scale))
            if not size <= _SHORTER * before:
                return unknown if (np.abs(change) <= _ROUNDED * np.abs(states)).all() else None
            if share < 1 and size <= _ON_THE_WAY:
                return unknown
            before = size
        return None

    done, part, unknown = 0.0, 1.0, np.tile(y - origin, (stages, 1))
    for _ in range(_PARTS):
        share = min(1.0, done + part)
        found = solve(done, share, unknown)
        if found is None:
            part = (share - done) / 8
            if not part > max(_SMALLEST_PART * done, 1e-30):
                return None
            continue
        if share == 1.0:
            return found
        done, part, unknown = share, 4 * part, found
    return None


__all__ = ["follow_root", "slopes_by_differences", "stays_regular"]
