"""
Integrating between the times at which the equations switch.

"1000 if 50 < t < 50.01 else 0" is a force that acts for 10 ms. A system at rest lets an adaptive solver take ever longer
steps, and the step that goes from t = 40 to t = 90 meets the force at none of its stages: the run ends without an error, at
rest, and a second method agrees. The times of such switches are written in the equations, so the run is split there.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import sympy as sp
from scipy import integrate, optimize

MAX_SWITCHES = 2_000
_LOOKS = 20_001
_ROUNDED = (sp.floor, sp.ceiling)


def switch_times(expressions: Iterable[sp.Expr], t: sp.Symbol, t_span: tuple[float, float]) -> list[float]:
    """The times inside the span at which a condition on t alone changes. Conditions on the states are found by the solver."""
    changes: set[sp.Expr] = set()
    for expression in expressions:
        changes |= {r.lhs - r.rhs for r in expression.atoms(sp.core.relational.Relational)}
        changes |= {f.args[0] for f in expression.atoms(sp.Heaviside, sp.sign)}
        changes |= {sp.sin(sp.pi * f.args[0]) for f in expression.atoms(*_ROUNDED)}
        changes |= {sp.sin(sp.pi * f.args[0] / f.args[1]) for f in expression.atoms(sp.Mod)}
        # The peak of a bell-shaped pulse, exp(-((t - 50)/0.1)^2), is stepped over in the same way.
        changes |= {sp.diff(f.args[0], t) for f in expression.atoms(sp.exp) if f.args[0].is_polynomial(t) and sp.degree(f.args[0], t) > 1}
    found: set[float] = set()
    for change in changes:
        if change.free_symbols == {t}:
            found |= set(_zeros(change, t, *map(float, t_span)))
    low, high = float(t_span[0]), float(t_span[1])
    apart = 1e-12 * max(abs(low), abs(high))
    times: list[float] = []
    for time in sorted(found):
        if low + apart < time < high - apart and (not times or time - times[-1] > apart):
            times.append(time)
    return times if len(times) <= MAX_SWITCHES else []


def _zeros(change: sp.Expr, t: sp.Symbol, low: float, high: float) -> list[float]:
    if change.is_polynomial(t) and sp.degree(change, t) == 1:
        slope, offset = sp.Poly(change, t).all_coeffs()
        return [float(-offset / slope)]  # exact, however short the pulse is
    try:
        value = sp.lambdify(t, change, modules=["scipy", "numpy"])
        looks = np.linspace(low, high, _LOOKS)
        values = np.broadcast_to(np.asarray(value(looks), dtype=float), looks.shape)
        signs = np.sign(values)
        out = [float(x) for x in looks[signs == 0]]
        for i in np.flatnonzero(signs[1:] * signs[:-1] < 0)[: MAX_SWITCHES + 1]:
            out.append(float(optimize.brentq(lambda x: float(value(x)), looks[i], looks[i + 1])))
        return out
    except Exception:  # noqa: BLE001 - then the solver has to find the switch itself
        return []


def bounds_of_pieces(t_span: tuple[float, float], switches: Sequence[float]) -> list[tuple[float, float]]:
    ends = [float(t_span[0]), *switches, float(t_span[1])]
    return list(zip(ends[:-1], ends[1:], strict=True))


def inside(function: Callable[[float, np.ndarray], Any], start: float, end: float, *, first: bool, last: bool) -> Callable[[float, np.ndarray], Any]:
    """The function with a time on a switch moved just inside the piece, so that both ends have the piece's own side."""
    margin = 8 * float(np.spacing(max(abs(start), abs(end))))
    low, high = start if first else start + margin, end if last else end - margin
    return lambda t, y: function(min(max(t, low), high), y)


_LSODA_IN_USE = threading.RLock()


def lsoda_turn(method: str) -> contextlib.AbstractContextManager[Any]:
    """Held for a whole integration. SciPy's LSODA keeps its state in the library, one for the process: of two runs at the
    same time the first one fails ("can be used to solve only a single problem at a time"). The other methods need no turn."""
    return _LSODA_IN_USE if method.upper() == "LSODA" else contextlib.nullcontext()


def solve_pieces(function: Callable[[float, np.ndarray], Any], t_span: tuple[float, float], initial: Sequence[float],
                 switches: Sequence[float] = (), *, method: str, t_eval: np.ndarray | None = None, dense_output: bool = False,
                 **options: Any) -> Any:
    """scipy's solve_ivp, started again at each switch. The result has the same fields."""
    with lsoda_turn(method):
        return _solve_pieces(function, t_span, initial, switches, method=method, t_eval=t_eval, dense_output=dense_output, **options)


def _solve_pieces(function: Callable[[float, np.ndarray], Any], t_span: tuple[float, float], initial: Sequence[float],
                  switches: Sequence[float], *, method: str, t_eval: np.ndarray | None, dense_output: bool, **options: Any) -> Any:
    if not switches:
        return integrate.solve_ivp(function, t_span, initial, method=method, t_eval=t_eval, dense_output=dense_output, **options)
    pieces = bounds_of_pieces(t_span, switches)
    state = np.asarray(initial, dtype=float)
    times, values, grid, paths, evaluations = [], [], [float(t_span[0])], [], 0
    for k, (start, end) in enumerate(pieces):
        last = k == len(pieces) - 1
        wanted = None
        if t_eval is not None:
            wanted = t_eval[(t_eval >= start) & ((t_eval <= end) if last else (t_eval < end))]
            wanted = wanted if wanted.size and wanted[-1] == end else np.append(wanted, end)
        part = integrate.solve_ivp(inside(function, start, end, first=k == 0, last=last), (start, end), state, method=method,
                                   t_eval=wanted, dense_output=dense_output, **options)
        evaluations += part.nfev
        if dense_output and part.sol is not None:
            grid.extend(part.sol.ts[1:])
            paths.extend(part.sol.interpolants)
        if part.success:
            state = part.y[:, -1]
        keep = len(part.t) if last or not part.success else len(part.t) - 1  # the end is the start of the next piece
        times.append(np.asarray(part.t, dtype=float)[:keep])
        values.append(np.asarray(part.y, dtype=float).reshape(len(state), -1)[:, :keep])
        if not part.success:
            break
    part.t, part.y, part.nfev = np.concatenate(times), np.concatenate(values, axis=1), evaluations
    if dense_output and paths:
        part.sol = integrate.OdeSolution(grid, paths, alt_segment=method.upper() in ("BDF", "LSODA"))
    return part


__all__ = ["bounds_of_pieces", "inside", "lsoda_turn", "solve_pieces", "switch_times"]
