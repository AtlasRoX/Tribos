"""
A second integration of the same equations, by another method and to a tighter tolerance.

An integration can finish without an error and still be wrong in the digits it shows: the tolerance was too loose, the
fixed step too large, or the system is chaotic and no digit at a late time can be relied on. Two runs that share neither
method nor tolerance agree only in what the equations determine. The check says nothing about the equations themselves.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from .pieces import solve_pieces

# The second method for each first one: explicit for explicit, implicit for implicit, never the same.
OTHER_METHOD = {"RK45": "DOP853", "RK23": "DOP853", "RK4": "DOP853", "DOP853": "LSODA", "RADAU": "LSODA", "BDF": "LSODA",
                "LSODA": "Radau"}
TOLERANCES = {"DOP853": (1e-11, 1e-13), "LSODA": (1e-10, 1e-12), "Radau": (1e-9, 1e-11)}
AGREE = 1e-3  # relative difference up to which two runs give the same value: the reader sees three or four digits
_NEAR_ZERO = 1e-2  # of the largest value; below it the difference is measured against that share, not the value itself
MAX_SECONDS = 5.0
MAX_EVALUATIONS = 400_000


class _TooLong(RuntimeError):
    pass


def differs(first: float, second: float, size: float = 0.0) -> bool:
    """The two values are not the same result. size: the largest value of the quantity in the run."""
    return abs(first - second) > AGREE * max(abs(first), abs(second), _NEAR_ZERO * abs(size))


def second_integration(
    rhs: Callable[[float, np.ndarray], np.ndarray], initial: list[float], t_span: tuple[float, float], method: str,
    names: list[str], summary: Mapping[str, Mapping[str, float]], extrema: Mapping[str, Mapping[str, float]],
    jumps: bool = False, switches: Sequence[float] = (), sizes: Any = 1.0,
) -> dict[str, Any]:
    """Compare the final values, and the extremes where the first run has a dense output, with a second run.
    "agrees" is None when the second run did not finish in its limits; the first result is then unchecked, not wrong.
    sizes: what the absolute tolerance is multiplied by, per state, for states far smaller than 1."""
    other = OTHER_METHOD.get(str(method).upper(), "DOP853")
    if jumps and other == "Radau":
        other = "DOP853"  # Radau steps over a jump of the equations and would contradict a right result
    rtol, atol = TOLERANCES[other]
    report: dict[str, Any] = {"method": other, "rtol": rtol, "atol": atol, "agrees": None, "differences": []}
    deadline, calls = time.monotonic() + MAX_SECONDS, 0

    def limited(t: float, y: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls > MAX_EVALUATIONS or (calls % 256 == 0 and time.monotonic() > deadline):
            raise _TooLong
        return rhs(t, y)

    try:
        run = solve_pieces(limited, t_span, initial, switches, method=other, rtol=rtol, atol=atol * np.asarray(sizes), dense_output=True)
    except Exception as exc:  # noqa: BLE001 - whatever stops the check, the first result stands unchecked
        report["note"] = "the second run took too long" if isinstance(exc, _TooLong) else f"the second run failed: {str(exc)[:160]}"
        return report
    if not run.success or not np.isfinite(run.y).all():
        report["note"] = f"the second run failed: {str(run.message)[:160]}"
        return report
    from .engine import _dense_times

    largest = 0.0
    looked_at = _dense_times(run.sol, float(t_span[0]), float(t_span[1]), 20_001)
    for i, name in enumerate(names):
        low, high = summary[name]["min"], summary[name]["max"]
        size = max(abs(low), abs(high))
        rows = [("final", summary[name]["final"], float(run.y[i, -1]))]
        grid = extrema.get(name, {}).get("dense_grid_points")
        if grid:
            dense = run.sol(looked_at)[i]
            rows += [("min", extrema[name]["dense_min"], float(np.min(dense))),
                     ("max", extrema[name]["dense_max"], float(np.max(dense)))]
        for what, first, second in rows:
            scale = max(abs(first), abs(second), _NEAR_ZERO * size)
            largest = max(largest, abs(first - second) / scale if scale else 0.0)
            if differs(first, second, size):
                report["differences"].append({"state": name, "what": what, "first": first, "second": second})
    report["largest_relative_difference"] = largest
    report["agrees"] = not report["differences"]
    return report


__all__ = ["AGREE", "OTHER_METHOD", "differs", "second_integration"]
