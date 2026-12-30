"""
A second integration of the same equations, by another method and to a tighter tolerance.

An integration can finish without an error and still be wrong in the digits it shows: the tolerance was too loose, the
fixed step too large, or the system is chaotic and no digit at a late time can be relied on. Two runs that share neither
method nor tolerance agree only in what the equations determine. The check says nothing about the equations themselves.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .methods import method_of
from .pieces import lsoda_within, solve_pieces

# The methods that check each family, always of SciPy and never of the same family where the first of them can finish: BDF and
# LSODA share their formulas, and so do the Runge-Kutta methods of one kind the way they choose their steps. The next one is
# taken when a run fails or takes too long: LSODA cannot begin with sqrt(h) at h = 0, and Radau needs very many steps on an
# oscillation.
CHECKS = {"explicit": ("LSODA", "DOP853"), "structure": ("DOP853", "LSODA"), "implicit": ("LSODA", "BDF"), "rosenbrock": ("LSODA", "BDF"),
          "multistep": ("DOP853", "Radau")}
# While another simulation holds LSODA, which runs once per process: a run of minutes must not keep all the others waiting.
WHILE_LSODA_IS_BUSY = {"explicit": "Radau", "implicit": "BDF", "rosenbrock": "BDF"}
TOLERANCES = {"DOP853": (1e-11, 1e-13), "RK45": (1e-10, 1e-12), "LSODA": (1e-10, 1e-12), "Radau": (1e-9, 1e-11), "BDF": (1e-9, 1e-11)}
AGREE = 1e-3  # relative difference up to which two runs give the same value: the reader sees three or four digits
_NEAR_ZERO = 1e-2  # of the largest value; below it the difference is measured against that share, not the value itself
_PLACES = 2_001  # where the curves of both runs are compared
MAX_SECONDS = 10.0  # twice what a stiff problem needed on a laptop at three quarters of its clock rate
MAX_SECONDS_NEEDED = 20.0  # where the first result does not count without this check
_AT_LEAST = 2.0  # seconds for the second attempt
MAX_WAIT = 0.5
MAX_EVALUATIONS = 400_000
_EVALUATIONS = 20  # times those of the first run, and 20,000: a check that needs more has got stuck


class _TooLong(RuntimeError):
    pass


def differs(first: float, second: float, size: float = 0.0) -> bool:
    """The two values are not the same result. size: the largest value of the quantity in the run."""
    return abs(first - second) > AGREE * max(abs(first), abs(second), _NEAR_ZERO * abs(size))


def _checks(method: str, jumps: bool, stiff: bool) -> list[str]:
    entry = method_of(method)
    others = ["Radau"] if stiff and not jumps and entry.family == "multistep" else list(CHECKS[entry.family])
    if jumps:  # Radau and BDF step over a jump of the equations and would contradict a right result
        others = [o for o in others if o not in ("Radau", "BDF")] or ["DOP853"]
    return [o if o != entry.name else "RK45" for o in others]


def other_method(method: str, jumps: bool = False, stiff: bool = False) -> str:
    """The method that checks this one first."""
    return _checks(method, jumps, stiff)[0]


def _curves_apart(first: Any, second: Any, t_span: tuple[float, float], names: list[str], sizes: list[float]) -> list[dict[str, Any]]:
    """Where the first curve lies outside the second one, per state at most the worst place. The ends of steps can all be right and
    the curve between them wrong. A value counts as the same when the second curve has it within a thousandth of the span: a
    steep front that comes a little later is no other result. sizes: the largest value of each state, which can lie between the
    places compared here."""
    times = np.linspace(*t_span, _PLACES)
    a, b = first(times), second(times)
    low, high = minimum_filter1d(b, 5, axis=1, mode="nearest"), maximum_filter1d(b, 5, axis=1, mode="nearest")
    outside = np.maximum(np.maximum(low - a, a - high), 0.0)
    size = np.maximum(np.abs(a).max(axis=1), sizes)[:, None]
    share = outside / np.maximum(np.maximum(np.abs(a), np.abs(b)), np.maximum(_NEAR_ZERO * size, np.finfo(float).tiny))
    rows = []
    for i, name in enumerate(names):
        k = int(np.argmax(share[i]))
        if share[i, k] > AGREE:
            rows.append({"state": name, "what": f"at t = {times[k]:.6g}", "first": float(a[i, k]), "second": float(b[i, k])})
    return rows


def second_integration(
    rhs: Callable[[float, np.ndarray], np.ndarray], initial: list[float], t_span: tuple[float, float], method: str,
    names: list[str], summary: Mapping[str, Mapping[str, float]], extrema: Mapping[str, Mapping[str, float]],
    jumps: bool = False, switches: Sequence[float] = (), sizes: Any = 1.0, *, stiff: bool = False, calls: int | None = None, path: Any = None,
    needed: bool = False,
) -> dict[str, Any]:
    """Compare the final values, and the curve with its extremes where the first run has a dense output, with a second run.
    "agrees" is None when no second run finished in its limits; the first result is then unchecked, not wrong.
    sizes: what the absolute tolerance is multiplied by, per state, for states far smaller than 1. stiff: the equations are, as
    far as is known. calls: evaluations of the first run. path: its dense output. needed: the first result is thrown away
    unless it is confirmed, so the check gets more time."""
    most = MAX_EVALUATIONS if calls is None else min(MAX_EVALUATIONS, _EVALUATIONS * calls + 20_000)
    begun, report, most_seconds = time.monotonic(), {}, MAX_SECONDS_NEEDED if needed else MAX_SECONDS
    for k, other in enumerate(_checks(method, jumps, stiff)):
        seconds = most_seconds if k == 0 else max(_AT_LEAST, begun + most_seconds - time.monotonic())
        with lsoda_within(MAX_WAIT) if other == "LSODA" else contextlib.nullcontext(True) as free:
            if not free:
                if jumps:
                    continue  # to the next one, which needs no turn
                other = WHILE_LSODA_IS_BUSY.get(method_of(method).family, "Radau")
            tried, run = _run(rhs, initial, t_span, other, switches, sizes, seconds, most)
        if run is not None:
            tried = _compared(tried, run, t_span, names, summary, extrema, path)
            if tried["agrees"] or other != "DOP853" or method_of(method).family != "multistep":
                return tried if tried["agrees"] or report.get("agrees") is None else report
            # DOP853 can step over a short pulse (the current of a diode) whatever its tolerance. Radau decides who is right.
        report = report if report.get("agrees") is False or report and tried["agrees"] is None else tried
    return report


def _run(rhs: Callable[[float, np.ndarray], np.ndarray], initial: list[float], t_span: tuple[float, float], other: str,
         switches: Sequence[float], sizes: Any, seconds: float, most: int) -> tuple[dict[str, Any], Any]:
    rtol, atol = TOLERANCES[other]
    report: dict[str, Any] = {"method": other, "rtol": rtol, "atol": atol, "agrees": None, "differences": []}
    deadline, calls = time.monotonic() + seconds, 0

    def limited(t: float, y: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls > most or (calls % 256 == 0 and time.monotonic() > deadline):
            raise _TooLong
        return rhs(t, y)

    try:
        run = solve_pieces(limited, t_span, initial, switches, method=other, rtol=rtol, atol=atol * np.asarray(sizes), dense_output=True)
    except Exception as exc:  # noqa: BLE001 - whatever stops the check, the first result stands unchecked
        # LSODA is compiled and gives the exception of a function back as another one.
        too_long = isinstance(exc, _TooLong) or calls > most or time.monotonic() > deadline
        report["note"] = "the second run took too long" if too_long else f"the second run failed: {str(exc)[:160]}"
        return report, None
    if not run.success or not np.isfinite(run.y).all():
        report["note"] = f"the second run failed: {'it gave no finite values' if run.success else str(run.message)[:160]}"
        return report, None
    return report, run


def _compared(report: dict[str, Any], run: Any, t_span: tuple[float, float], names: list[str], summary: Mapping[str, Mapping[str, float]],
              extrema: Mapping[str, Mapping[str, float]], path: Any) -> dict[str, Any]:
    from .engine import _dense_times

    largest, all_sizes = 0.0, []
    looked_at = _dense_times(run.sol, float(t_span[0]), float(t_span[1]), 20_001)
    curves = run.sol(looked_at) if any(e.get("dense_grid_points") for e in extrema.values()) else None  # once for all states
    for i, name in enumerate(names):
        # A short event can lie between all output samples; the dense output has it.
        low, high = extrema.get(name, {}).get("dense_min", summary[name]["min"]), extrema.get(name, {}).get("dense_max", summary[name]["max"])
        size = max(abs(low), abs(high))
        all_sizes.append(size)
        rows = [("final", summary[name]["final"], float(run.y[i, -1]))]
        if curves is not None and extrema.get(name, {}).get("dense_grid_points"):
            rows += [("min", extrema[name]["dense_min"], float(np.min(curves[i]))),
                     ("max", extrema[name]["dense_max"], float(np.max(curves[i])))]
        for what, first, second in rows:
            scale = max(abs(first), abs(second), _NEAR_ZERO * size)
            largest = max(largest, abs(first - second) / scale if scale else 0.0)
            if differs(first, second, size):
                report["differences"].append({"state": name, "what": what, "first": first, "second": second})
    if path is not None and not report["differences"]:
        report["differences"] += _curves_apart(path, run.sol, (float(t_span[0]), float(t_span[1])), names, all_sizes)
    report["largest_relative_difference"] = largest
    report["agrees"] = not report["differences"]
    return report


__all__ = ["AGREE", "CHECKS", "differs", "other_method", "second_integration"]
