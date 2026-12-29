"""
Finding a minimum, and saying so only where it is one.

A gradient method stops where the slope is zero. Started at x = 0 it returned the maximum of cos(x) as its minimum and the
top of x^4 - 3x^2 between its two valleys, both marked as converged. Here every run starts from several points, the best end
point counts, and it counts only when no feasible point next to it is lower.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import optimize

STARTS = 16
_FEASIBLE = 1e-6
_FAR = 1e8


def _violation(x: np.ndarray, bounds: Sequence[tuple[float | None, float | None]], constraints: Sequence[dict[str, Any]]) -> float:
    """How far the point is outside what is allowed; 0 inside, infinite where a constraint has no value."""
    worst = 0.0
    for value, (low, high) in zip(x, bounds, strict=True):
        worst = max(worst, (low - value) if low is not None else 0.0, (value - high) if high is not None else 0.0)
    for c in constraints:
        value = float(c["fun"](x))
        if not np.isfinite(value):
            return float("inf")
        worst = max(worst, abs(value) if c["type"] == "eq" else -value)
    return worst


def _starts(first: np.ndarray, bounds: Sequence[tuple[float | None, float | None]]) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    out = [first]
    for k in range(STARTS):
        point = []
        size = 10.0 ** (k % 4 - 1)
        for value, (low, high) in zip(first, bounds, strict=True):
            if low is not None and high is not None:
                point.append(rng.uniform(low, high))
            elif low is not None:
                point.append(low + size * max(1.0, abs(low)) * rng.uniform(0.05, 1.0))
            elif high is not None:
                point.append(high - size * max(1.0, abs(high)) * rng.uniform(0.05, 1.0))
            else:
                point.append(value + size * max(1.0, abs(value)) * rng.normal())
        out.append(np.array(point))
    return out


def _scaled(constraint: dict[str, Any], starts: list[np.ndarray]) -> dict[str, Any]:
    """The constraint in units of its usual size: a stress limit of 1e8 Pa cannot be met to 1e-6 Pa."""
    sizes = [abs(float(constraint["fun"](x))) for x in starts]
    size = float(np.median([s for s in sizes if np.isfinite(s) and s > 0] or [1.0]))
    return {**constraint, "fun": lambda x, _fn=constraint["fun"]: _fn(x) / size}


def _is_lowest_nearby(value: Callable[[np.ndarray], float], x: np.ndarray, bounds: Any, constraints: Any) -> bool:
    if any(c["type"] == "eq" for c in constraints):
        return True  # the points next to it are not allowed
    here, rng = value(x), np.random.default_rng(1)
    away = [value(x + side * max(1.0, abs(x[i])) * unit) - here for i, unit in enumerate(np.eye(len(x))) for side in (1, -1)]
    size = max(abs(here), float(np.median([abs(a) for a in away if np.isfinite(a)] or [0.0])))
    slack = (1e-5 if constraints else 1e-9) * size  # a constraint is met only to the digits of the solver
    for step, least in ((1e-2, 1.0), (1e-2, 1e-3), (1e-3, 1e-3)):
        for _ in range(20 * len(x)):
            near = x + step * np.maximum(np.abs(x), least) * rng.normal(size=len(x))
            near = np.array([min(max(v, lo if lo is not None else v), hi if hi is not None else v) for v, (lo, hi) in zip(near, bounds, strict=True)])
            if _violation(near, bounds, constraints) > 0:
                continue
            there = value(near)
            if np.isfinite(there) and here - there > slack + 1e-300:
                return False
    return True


def minimise(value: Callable[[np.ndarray], float], slope: Callable[[np.ndarray], np.ndarray], first: np.ndarray, *, method: str,
             bounds: Sequence[tuple[float | None, float | None]] | None, constraints: Sequence[dict[str, Any]], options: dict[str, Any]) -> dict[str, Any]:
    """{"x", "found", "message", "iterations", "note"} of the lowest minimum that the starts lead to."""
    limits = list(bounds) if bounds else [(None, None)] * len(first)
    starts, as_given = _starts(first, limits), constraints
    with np.errstate(all="ignore"):
        constraints = [_scaled(c, starts) for c in constraints]
    ends: list[tuple[float, np.ndarray, Any]] = []
    unbounded, nearest = False, None
    with np.errstate(all="ignore"):
        for k, start in enumerate(starts):
            if not np.isfinite(value(start)) or not np.isfinite(slope(start)).all():
                continue
            try:
                run = optimize.minimize(value, start, jac=slope, method=method, bounds=bounds, constraints=constraints or (), options=options)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                continue
            x = np.asarray(run.x, dtype=float)
            end = float(run.fun)
            if not np.isfinite(x).all():
                unbounded = unbounded or end == -np.inf
                continue
            outside = _violation(x, limits, constraints)
            if nearest is None or outside < nearest[0]:
                nearest = (outside, x, run)
            if outside > _FEASIBLE * max(1.0, float(np.max(np.abs(x)))):
                continue
            if unbounded and len(ends) == 0 and k > 4:
                break
            if end == -np.inf or (np.max(np.abs(x)) > _FAR * max(1.0, float(np.max(np.abs(start)))) and end < value(start)):
                unbounded = True
                continue
            ends.append((end, x, run))
        ends.sort(key=lambda e: e[0])
        agreeing = sum(abs(e - ends[0][0]) <= 1e-6 * max(1.0, abs(ends[0][0])) for e, _x, _r in ends) if ends else 0
        if ends and not agreeing > 2 and not ends[0][2].success:
            lower = [value(ends[0][1] * factor) for factor in (1e2, 1e4)]  # x^3: the line search gave up on the way down
            unbounded = unbounded or (_violation(ends[0][1] * 1e4, limits, constraints) == 0 and lower[1] < 10 * lower[0] < 10 * ends[0][0] < 0)
        for end, x, run in ends:
            # A line search that finds nothing lower at the last digits reports a failure at the minimum itself.
            if np.isfinite(end) and _is_lowest_nearby(value, x, limits, constraints) and (run.success or _flat(slope, x, value, limits, constraints) or (agreeing > 2 and x is ends[0][1])):
                others = [e for e, y, _ in ends if e > end + 1e-6 * max(1.0, abs(end)) and np.max(np.abs(y - x)) > 1e-3 * max(1.0, float(np.max(np.abs(x))))]
                notes = ["the objective has no lower limit further away, so this is a local optimum only"] if unbounded else []
                if others and not unbounded:
                    notes.append(f"the best of the end points of {len(ends)} runs from different starts; other starts end elsewhere")
                return {"x": x, "found": True, "message": str(run.message) if run.success else "Optimum found; the last step could not lower it any more.",
                        "iterations": int(getattr(run, "nit", 0)), "note": "; ".join(notes)}
    if unbounded:
        message = "The objective has no limit in the allowed range, so there is no optimum. Give bounds or constraints that close the range."
    elif ends:
        message = "No optimum was found: the runs stopped at points that have a better one next to them. Give another initial_guess or bounds."
    elif nearest is not None and constraints:
        message = (f"No point was found that meets all bounds and constraints; the nearest one misses them by {_violation(nearest[1], limits, as_given):.3g}. "
                   "Check whether they contradict each other.")
    else:
        message = "The objective has no real, finite value at the points that were tried. Give an initial_guess or bounds where it has one."
    x, run = (ends[0][1], ends[0][2]) if ends else (nearest[1], nearest[2]) if nearest else (first, None)
    return {"x": x, "found": False, "message": message, "iterations": int(getattr(run, "nit", 0)), "note": ""}


def _flat(slope: Callable[[np.ndarray], np.ndarray], x: np.ndarray, value: Callable[[np.ndarray], float], limits: Any, constraints: Any) -> bool:
    """Whether the slope is zero to the digits of the objective, along every variable that is not at its bound."""
    if constraints:
        return False
    free = np.array([not ((lo is not None and v <= lo and g >= 0) or (hi is not None and v >= hi and g <= 0))
                     for v, g, (lo, hi) in zip(x, slope(x), limits, strict=True)])
    gain = np.abs(slope(x)) * np.maximum(np.abs(x), 1e-3) * free
    return bool(np.max(gain, initial=0.0) <= 1e-6 * max(abs(value(x)), 1e-12))


__all__ = ["STARTS", "minimise"]
