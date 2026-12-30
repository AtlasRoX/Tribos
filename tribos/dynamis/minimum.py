"""
Finding a minimum, and saying so only where it is one.

A gradient method stops where the slope is zero. Started at x = 0 it returned the maximum of cos(x) as its minimum and the
top of x^4 - 3x^2 between its two valleys, both marked as converged. Here every run starts from several points, the best end
point counts, and it counts only when no feasible point next to it is lower. When the starts end in different valleys, the
whole range is searched several times with different random numbers. Only when all searches end at the same value is it called
the lowest one found; otherwise it is a local optimum. Neither is a proof. exp(-x) has no minimum at all: a point from which the
objective goes on falling towards a limit is not reported as one.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import mpmath
import numpy as np
from scipy import optimize

STARTS = 16
_FEASIBLE = 1e-6
_FAR = 1e8
SEARCHES = 3
SEARCH_SECONDS = 12.0  # for all searches together
_HOPS = 60  # jumps in a row that find nothing lower
_TAIL_DIGITS = 1000  # 1 - exp(-x) differs from 1 far beyond the digits of a float
_OUTWARD = (0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0)  # times as far out
_STRICT = 4  # of them have to be lower than the one before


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


def _size_nearby(value: Callable[[np.ndarray], float], x: np.ndarray) -> float:
    here = value(x)
    away = [value(x + side * max(1.0, abs(x[i])) * unit) - here for i, unit in enumerate(np.eye(len(x))) for side in (1, -1)]
    return max(abs(here), float(np.median([abs(a) for a in away if np.isfinite(a)] or [0.0])))


def _is_lowest_nearby(value: Callable[[np.ndarray], float], x: np.ndarray, bounds: Any, constraints: Any) -> bool:
    if any(c["type"] == "eq" for c in constraints):
        return True  # the points next to it are not allowed
    here, rng = value(x), np.random.default_rng(1)
    slack = (1e-5 if constraints else 1e-9) * _size_nearby(value, x)  # a constraint is met only to the digits of the solver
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


def _search(value: Callable[[np.ndarray], float], local: Callable[[np.ndarray], Any], first: np.ndarray, box: np.ndarray, seed: int,
            allowed: Callable[[np.ndarray], bool], constrained: bool, seconds: float) -> tuple[float, np.ndarray, Any] | None:
    """The lowest end point of one random search of the box: a population over all of it, then jumps from its best point."""
    deadline, rng = time.monotonic() + seconds, np.random.default_rng(seed)
    low, width = box[:, 0], box[:, 1] - box[:, 0]
    best: tuple[float, np.ndarray, Any] | None = None

    def down(start: np.ndarray) -> None:
        nonlocal best
        try:
            run = local(start)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return
        x, end = np.asarray(run.x, dtype=float), float(run.fun)
        if np.isfinite(end) and np.isfinite(x).all() and allowed(x) and (best is None or end < best[0]):
            best = (end, x, run)

    if constrained:
        for start in low + width * rng.random((STARTS, len(first))):
            if time.monotonic() < deadline:
                down(start)
    else:
        def finite(x: np.ndarray) -> float:
            there = value(x)
            return there if np.isfinite(there) else 1e300

        if len(first) == 1:  # one variable: every valley can be looked at, first of the whole range and then around the best one
            for share in (1.0, 0.1, 0.01):
                left = float(np.clip((best[1][0] if best and share < 1 else low[0]) - (share * width[0] / 2 if share < 1 else 0.0), low[0], low[0] + width[0]))
                line = np.minimum(left + share * width[0] * (np.arange(2000) + rng.random()) / 2000, low[0] + width[0])
                heights = np.array([finite(np.array([v])) for v in line])
                floors = np.flatnonzero((heights <= np.append(np.inf, heights[:-1])) & (heights <= np.append(heights[1:], np.inf)))
                for k in floors[np.argsort(heights[floors])][:20]:
                    down(line[[k]])
        else:
            down(optimize.differential_evolution(finite, [tuple(b) for b in box], seed=seed, popsize=15, maxiter=300, tol=1e-8, polish=False,
                                                 callback=lambda *_a, **_k: time.monotonic() > deadline).x)
    missed = 0
    while missed < _HOPS and time.monotonic() < deadline:
        before = best[0] if best else np.inf
        size = (0.5, 0.15, 0.05)[missed % 3]
        chosen = rng.random(len(first)) < (1.0 if missed % 2 else max(0.3, 1.0 / len(first)))
        start = (best[1] if best else first) + size * width * rng.uniform(-1, 1, len(first)) * chosen
        down(np.clip(start, low, low + width))
        missed = 0 if best and best[0] < before - 1e-9 * abs(before if np.isfinite(before) else 0.0) else missed + 1
    return best


def _goes_on(exact: Callable[..., Any], first: np.ndarray, x: np.ndarray, bounds: Sequence[tuple[float | None, float | None]],
             constraints: Sequence[dict[str, Any]]) -> str:
    """"approaches" or "falls" when the objective only goes down on a way from x to far outside, towards a limit or without
    one; "" otherwise. A way runs along a variable without a bound on that side, or on along the line from the start value. The
    objective is worked out with so many digits that a slow approach differs from a constant."""
    ways = [side * max(1.0, abs(x[i])) * unit for i, unit in enumerate(np.eye(len(x))) for side in (1, -1)]
    if len(x) > 1 and np.any(x != first):
        ways.append(x - first)
    for way in ways:
        points = [x + k * way for k in (0.0, *_OUTWARD)]
        if any(_violation(p, bounds, constraints) > 0 for p in points[1:]):
            continue
        with mpmath.workdps(_TAIL_DIGITS):
            heights: list[Any] = []
            for k, point in enumerate(points):
                try:
                    here = mpmath.mpmathify(exact(*(mpmath.mpf(float(v)) for v in point)))
                except Exception:  # noqa: BLE001 - no value there, or a function that mpmath does not have
                    break
                # Further out even these digits can be used up: tanh(3000) is then 1.
                if not isinstance(here, mpmath.mpf) or not mpmath.isfinite(here) or (heights and not (here < heights[-1] or k > _STRICT and here == heights[-1])):
                    break
                heights.append(here)
            else:
                return "approaches" if heights[-3] - heights[-2] >= 1.5 * (heights[-2] - heights[-1]) else "falls"
    return "approaches" if any(_faded(exact, base, x, bounds, constraints) for base in (first, np.zeros(len(x)))) else ""


def _faded(exact: Callable[..., Any], base: np.ndarray, x: np.ndarray, bounds: Sequence[tuple[float | None, float | None]],
           constraints: Sequence[dict[str, Any]]) -> bool:
    """Whether x lies so far out that the value soon equals the limit to all digits, as for 1 - exp(-x) at 2000. On the way there
    from base the rest falls to 1e-800 of what it was; a floor that is really reached, as by max(0, 1 - x), comes at a finite pace."""
    way = x - base
    if not np.any(way) or any(_violation(x + k * way, bounds, constraints) > 0 for k in _OUTWARD):
        return False
    with mpmath.workdps(_TAIL_DIGITS):
        try:
            def rest(share: float) -> Any:
                return exact(*(mpmath.mpf(float(b)) + share * mpmath.mpf(float(w)) for b, w in zip(base, way, strict=True))) - end

            end = mpmath.mpf(0)
            end = rest(1.0 + _OUTWARD[-1])
            least = abs(end) * mpmath.mpf(10) ** (10 - _TAIL_DIGITS)
            rests = [rest(k) for k in (0.0, 1.0, *(1.0 + k for k in _OUTWARD))]
            if any(b > a + least for a, b in zip(rests, rests[1:], strict=False)) or not rests[0] > least or rests[-2] > least:
                return False
            low, high = 0.0, 1.0 + _OUTWARD[-2]
            for _ in range(25):
                middle = (low + high) / 2
                low, high = (low, middle) if abs(rest(middle)) <= least else (middle, high)
            return bool(0 < rest(0.8 * low) < mpmath.mpf(10) ** -50 * rest(0.0))
        except Exception:  # noqa: BLE001 - no real value there, or a function that mpmath does not have
            return False


def _on_a_flat_top(value: Callable[[np.ndarray], float], x: np.ndarray, bounds: Any, constraints: Any) -> bool:
    """Nothing next to x is lower on the upper side of a falling S-curve either. Along one variable it then goes down somewhere
    without having gone up before; from a minimum the way leads up first."""
    if constraints:
        return False
    here = value(x)
    slack = 1e-9 * _size_nearby(value, x)
    for i, unit in enumerate(np.eye(len(x))):
        for side in (1, -1):
            for step in np.logspace(-6, 1, 29):
                near = x + side * step * max(1.0, abs(x[i])) * unit
                there = value(near) if _violation(near, bounds, ()) == 0 else np.nan
                if not np.isfinite(there) or there > here + slack:
                    break
                if there < here - slack:
                    return True
    return False


def _box(limits: Sequence[tuple[float | None, float | None]], points: list[np.ndarray]) -> np.ndarray:
    """The range to search: the bounds, and for an open side well beyond every point that the starts led to."""
    out = []
    for i, (low, high) in enumerate(limits):
        seen = [float(p[i]) for p in points]
        beyond = max(max(seen) - min(seen), 10.0 * max(1.0, abs(max(seen, key=abs))))
        out.append((low if low is not None else min(seen) - beyond, high if high is not None else max(seen) + beyond))
    return np.array(out, dtype=float)


def minimise(value: Callable[[np.ndarray], float], slope: Callable[[np.ndarray], np.ndarray], first: np.ndarray, *, method: str,
             bounds: Sequence[tuple[float | None, float | None]] | None, constraints: Sequence[dict[str, Any]], options: dict[str, Any],
             exact: Callable[..., Any] | None = None) -> dict[str, Any]:
    """{"x", "found", "kind", "message", "iterations", "note"} of the lowest minimum that the starts lead to. The kind is
    "lowest_found", or "local" when a lower one exists or may exist elsewhere. exact is the objective for mpmath numbers."""
    limits = list(bounds) if bounds else [(None, None)] * len(first)
    starts, as_given = _starts(first, limits), constraints
    with np.errstate(all="ignore"):
        constraints = [_scaled(c, starts) for c in constraints]
        heights = [value(x) for x in starts]
        known = [abs(h) for h in heights if np.isfinite(h) and h != 0]
        # The solver stops at a slope of 1e-8. An energy in picojoules is flatter than that everywhere.
        spread = [abs(h - heights[0]) for h in heights if np.isfinite(h) and np.isfinite(heights[0]) and h != heights[0]]
        unit = float(np.median(spread)) if spread else 1.0
        if 0 < unit < 1e-3:
            raw_value, raw_slope = value, slope
            value, slope = (lambda x: raw_value(x) / unit), (lambda x: raw_slope(x) / unit)
            known = [k / unit for k in known]
    zero = 1e-14 * float(np.median(known or [1.0]))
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
            far = np.max(np.abs(x)) > _FAR * max(1.0, float(np.max(np.abs(start)))) and end < value(start)
            if end == -np.inf or far and not (exact is not None and _goes_on(exact, first, x, limits, constraints) == "approaches"):
                unbounded = True
                continue
            ends.append((end, x, run))
        ends.sort(key=lambda e: e[0])
        agreeing = sum(abs(e - ends[0][0]) <= 1e-6 * max(1.0, abs(ends[0][0])) for e, _x, _r in ends) if ends else 0
        if ends and not agreeing > 2 and not ends[0][2].success:
            lower = [value(ends[0][1] * factor) for factor in (1e2, 1e4)]  # x^3: the line search gave up on the way down
            unbounded = unbounded or (_violation(ends[0][1] * 1e4, limits, constraints) == 0 and lower[1] < 10 * lower[0] < 10 * ends[0][0] < 0)
        limit: tuple[float, np.ndarray] | None = None  # a value that is only approached
        for end, x, run in ends:
            if exact is not None and (further := _goes_on(exact, first, x, limits, constraints)):
                limit, unbounded = limit or (end, x), unbounded or further == "falls"
                continue
            if _on_a_flat_top(value, x, limits, constraints):
                continue
            kind = "local" if unbounded else "lowest_found"
            # A line search that finds nothing lower at the last digits reports a failure at the minimum itself.
            if np.isfinite(end) and _is_lowest_nearby(value, x, limits, constraints) and (run.success or _flat(slope, x, value, limits, constraints) or (agreeing > 2 and x is ends[0][1])):
                others = [e for e, y, _ in ends if e > end + 1e-6 * max(abs(e), abs(end)) + zero and np.max(np.abs(y - x)) > 1e-3 * float(np.max(np.abs([x, y])))]
                notes = ["the objective has no lower limit further away, so this is a local optimum only"] if unbounded else []
                if limit and not unbounded and end > limit[0] + 1e-6 * max(abs(end), abs(limit[0])) + zero:
                    kind = "local"
                    notes.append("this is a local optimum only: the objective is still better far out, where it approaches a limit without reaching it")
                elif others and not unbounded:
                    def local(start: np.ndarray) -> Any:
                        return optimize.minimize(value, start, jac=slope, method=method, bounds=bounds, constraints=constraints or (), options=options)

                    def allowed(point: np.ndarray) -> bool:
                        return _violation(point, limits, constraints) <= _FEASIBLE * max(1.0, float(np.max(np.abs(point))))

                    box = _box(limits, [first, *(y for _e, y, _r in ends)])
                    found = [_search(value, local, x, box, seed, allowed, bool(constraints), SEARCH_SECONDS / SEARCHES) for seed in range(SEARCHES)]
                    lowest = min((f for f in found if f is not None), key=lambda f: f[0], default=None)
                    if lowest is not None and lowest[0] < end - 1e-9 * abs(end) - zero and _is_lowest_nearby(value, lowest[1], limits, constraints) and not (
                            exact is not None and _goes_on(exact, first, lowest[1], limits, constraints)):
                        end, x, run = lowest
                    agree = all(f is not None and abs(f[0] - end) <= 1e-6 * max(abs(f[0]), abs(end)) + zero for f in found)
                    if agree:
                        notes.append(f"other starts end elsewhere; {SEARCHES} separate searches of the range ended at this one, the best found, "
                                     "which is not a proof that no better one exists")
                    else:
                        kind = "local"
                        notes.append("this is a local optimum: there are others, and separate searches of the range ended at different ones, so a better "
                                     "one may exist. Give narrower bounds or an initial_guess to search a part of the range")
                return {"x": x, "found": True, "kind": kind, "message": str(run.message) if run.success else "Optimum found; the last step could not lower it any more.",
                        "iterations": int(getattr(run, "nit", 0)), "note": "; ".join(notes)}
    if unbounded:
        message = "The objective has no limit in the allowed range, so there is no optimum. Give bounds or constraints that close the range."
    elif limit:
        return {"x": limit[1], "found": False, "kind": "", "iterations": int(getattr(ends[0][2], "nit", 0)),
                "message": "The objective has no optimum in the allowed range.",
                "note": "there is no optimum: the objective approaches the value at this point without reaching it, and is better still further out. "
                        "Report the value as a limit, or give bounds"}
    elif ends:
        message = "No optimum was found: the runs stopped at points that have a better one next to them. Give another initial_guess or bounds."
    elif nearest is not None and constraints:
        message = (f"No point was found that meets all bounds and constraints; the nearest one misses them by {_violation(nearest[1], limits, as_given):.3g}. "
                   "Check whether they contradict each other.")
    else:
        message = "The objective has no real, finite value at the points that were tried. Give an initial_guess or bounds where it has one."
    x, run = (ends[0][1], ends[0][2]) if ends else (nearest[1], nearest[2]) if nearest else (first, None)
    return {"x": x, "found": False, "kind": "", "message": message, "iterations": int(getattr(run, "nit", 0)), "note": ""}


def _flat(slope: Callable[[np.ndarray], np.ndarray], x: np.ndarray, value: Callable[[np.ndarray], float], limits: Any, constraints: Any) -> bool:
    """Whether the slope is zero to the digits of the objective, along every variable that is not at its bound."""
    if constraints:
        return False
    free = np.array([not ((lo is not None and v <= lo and g >= 0) or (hi is not None and v >= hi and g <= 0))
                     for v, g, (lo, hi) in zip(x, slope(x), limits, strict=True)])
    gain = np.abs(slope(x)) * np.maximum(np.abs(x), 1e-3) * free
    return bool(np.max(gain, initial=0.0) <= 1e-6 * max(abs(value(x)), 1e-12))


__all__ = ["STARTS", "minimise"]
