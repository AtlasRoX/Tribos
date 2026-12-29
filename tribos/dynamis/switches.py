"""
Equations that switch back and forth without end.

Dry friction is written as a case: "Tload if omega > 0 or K*i > Tload else 0". While the shaft is held, the smallest
speed switches the friction on, it turns the shaft back, which switches it off, and so on: the exact solution stays on
the switch (a sliding mode, in the sense of Filippov), and a solver that wants to step across it takes steps of 1e-14 s
for ever. Such a system is solved here with every switch spread over a band of 1e-6 of its size. As the band gets
narrower this tends to the sliding solution. Whether it is narrow enough is not assumed: a second run with a band ten
times narrower, and with another solver, must give the same values, or there is no result.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import sympy as sp

from .cross_check import differs

BAND = 1e-6  # of the size of the quantity that is compared
_SEEN = 1e3  # a compared quantity that stays within this many bands of its switch may be small, or be held there
_ROUNDS = 4


class _NotSpread(ValueError):
    """A case that has no narrow band: an equality, a case without an "otherwise"."""


def _spread(expression: sp.Expr, moving: set[sp.Symbol], band: Any) -> sp.Expr:
    """The expression with each switch on a moving quantity as a steep, smooth step. band(difference) is its width."""

    def step(difference: sp.Expr) -> sp.Expr:
        return (1 + sp.tanh(difference / band(difference))) / 2

    def share(condition: Any) -> sp.Expr:
        if condition in (sp.true, True):
            return sp.Integer(1)
        if condition in (sp.false, False):
            return sp.Integer(0)
        if isinstance(condition, sp.And):
            return sp.Mul(*[share(c) for c in condition.args])
        if isinstance(condition, sp.Or):
            return 1 - sp.Mul(*[1 - share(c) for c in condition.args])
        if isinstance(condition, sp.Not):
            return 1 - share(condition.args[0])
        if isinstance(condition, (sp.StrictGreaterThan, sp.GreaterThan)):
            return step(condition.lhs - condition.rhs)
        if isinstance(condition, (sp.StrictLessThan, sp.LessThan)):
            return step(condition.rhs - condition.lhs)
        raise _NotSpread(str(condition))

    def visit(node: Any) -> Any:
        if not isinstance(node, sp.Basic) or not node.args:
            return node
        if isinstance(node, sp.Piecewise):
            if not any(c.free_symbols & moving for _e, c in node.args):  # a switch at a given time is crossed once
                return sp.Piecewise(*[(visit(e), c) for e, c in node.args])
            if node.args[-1][1] not in (sp.true, True):
                raise _NotSpread(str(node))
            total, left = sp.Integer(0), sp.Integer(1)
            for value, condition in node.args:
                part = share(condition)
                total, left = total + visit(value) * left * part, left * (1 - part)
            return total
        if isinstance(node, sp.sign) and node.free_symbols & moving:
            return 2 * step(visit(node.args[0])) - 1
        if isinstance(node, sp.Heaviside) and node.free_symbols & moving:
            return step(visit(node.args[0]))
        return node.func(*[visit(a) for a in node.args])

    return visit(expression)


def solve_with_narrow_switches(
    simulate: Any, rhs: Mapping[str, str], initial_state: Mapping[str, float], parameters: Mapping[str, float] | None,
    **run: Any,
) -> dict[str, Any] | None:
    """The simulation with every switch spread over a narrow band, or None when that does not apply or does not settle."""
    from ..axiom.engine import safe_parse_expr

    names, numbers = list(rhs), {str(k): float(v) for k, v in (parameters or {}).items()}
    symbols = {n: sp.Symbol(n) for n in ("t", *names, *numbers)}
    written = {n: safe_parse_expr(str(e), local_dict=symbols) for n, e in rhs.items()}
    moving = {symbols[n] for n in names}
    values = {symbols[k]: v for k, v in numbers.items()}
    sizes: dict[sp.Expr, float] = {}

    def band(difference: sp.Expr, narrower: float) -> sp.Float:
        if difference not in sizes:
            at_zero = difference.subs(values).subs(dict.fromkeys((symbols["t"], *moving), 0))
            size = abs(float(at_zero)) if at_zero.is_number and at_zero.is_finite else 0.0
            sizes[difference] = size or 1.0
        return sp.Float(BAND * narrower * sizes[difference], 6)

    def solve(narrower: float, method: str) -> dict[str, Any]:
        equations = {n: str(_spread(e, moving, lambda d: band(d, narrower))) for n, e in written.items()}
        done = simulate(rhs=equations, initial_state=dict(initial_state), parameters=dict(numbers), method=method, check_again=False, **run)
        return {**done, "solved_rhs": equations}

    try:
        if all(_spread(e, moving, lambda d: sp.Integer(1)) == e for e in written.values()):
            return None
        before: dict[sp.Expr, tuple[float, float]] = {}  # size and reach of a quantity before its band was made ten times narrower
        held: set[sp.Expr] = set()
        for _ in range(_ROUNDS):
            first = solve(1.0, "LSODA")
            again = False
            for difference, size in list(sizes.items()):
                if difference in held:
                    continue
                quantity = sp.lambdify((symbols["t"], [symbols[n] for n in names]), difference.subs(values), "numpy")
                reached = float(np.max(np.abs(quantity(np.array(first["t"]), [np.array(first["trajectories"][n]) for n in names]))))
                if not reached or reached >= _SEEN * BAND * size:
                    continue
                if difference in before and reached < 0.3 * before[difference][1]:
                    sizes[difference] = before[difference][0]  # it follows the band: the switch holds it at zero
                    held.add(difference)
                else:  # it may only be a small quantity, which the band would hide
                    before[difference], sizes[difference] = (size, reached), size / 10
                again = True
            if not again:
                break
        else:
            return None
        second = solve(0.1, "Radau")
    except (ValueError, RuntimeError, TypeError, ArithmeticError):
        return None
    largest = 0.0
    if (first.get("stopped") is None) != (second.get("stopped") is None):
        return None
    if first.get("stopped") and differs(first["stopped"]["t"], second["stopped"]["t"], first["t_span"][1] - first["t_span"][0]):
        return None
    for n in names:
        if symbols[n] in held or -symbols[n] in held:
            continue  # zero, in both runs, up to the width of the band
        a, b, size = first["extrema"][n], second["extrema"][n], max(abs(first["extrema"][n][k]) for k in ("dense_min", "dense_max"))
        for x, y in ((first["summary"][n]["final"], second["summary"][n]["final"]), (a["dense_min"], b["dense_min"]), (a["dense_max"], b["dense_max"])):
            if differs(x, y, size):
                return None
            scale = max(abs(x), abs(y), 1e-2 * size)
            largest = max(largest, abs(x - y) / scale if scale else 0.0)
    for a, b in zip(first.get("at") or [], second.get("at") or [], strict=False):
        for n in names:
            size = max(abs(first["extrema"][n][k]) for k in ("dense_min", "dense_max"))
            if symbols[n] not in held and -symbols[n] not in held and differs(a[n], b[n], size):
                return None
    first["switches"] = {
        "rhs": first.pop("solved_rhs"), "band": BAND, "largest_relative_difference": largest,
        "note": "The equations switch back and forth without end (as dry friction does while it holds a shaft still), which no solver can "
                f"step through. Each switch was spread over {BAND:g} of its size. A second run with a band ten times narrower and "
                f"another solver gives the same values within {max(largest, 1e-12):.1e}.",
    }
    first["cross_check"] = {"method": "Radau", "rtol": 1e-8, "atol": 1e-10, "agrees": True, "differences": [],
                            "largest_relative_difference": largest, "note": "with the switches ten times narrower"}
    return first


__all__ = ["BAND", "solve_with_narrow_switches"]
