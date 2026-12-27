"""
Compares the results of a run with each other, without a model call.

Running a script a second time finds numerical errors only: a wrong formula gives the same wrong number twice. In the live
run of 2026-12-27 a script gave the range with drag (109.635 m), the range without drag (195.391 m) and, as the reduction,
71.79 % instead of 43.89 %; the second run confirmed all three. Two comparisons find this:

- a percentage by which something changes has to follow from the two values that the same results give;
- a result has to agree with the value that the Python session of the same question printed for it.

A comparison that is not clear says nothing.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .engineering_gates import convert_unit

_CHANGE = re.compile(r"\b(?:reduc|decreas|shorten|lower|drop|cut|los[ts]|loss|sav|increas|gain|rais|rise|chang)\w*", re.I)
_PERCENT = ("%", "percent", "per cent", "pct")
# Of two values of one quantity, the words that say which is the case to compare with.
_CASE = re.compile(r"\b(?:without|with|no|ideal|initial|final|original|baseline|reference|before|after|undamped|isothermal|vacuum)\b", re.I)
_FILLER = frozenset(("percentage percent fraction relative with without from that this which when where after before initial final "
                     "value total above below under over").split())
_PRINTED = re.compile(r"(?P<label>[A-Za-z][^:=\n;|]{1,90}?)\s*[:=]\s*(?P<value>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?![\w.])"
                      r"\s*(?P<unit>%|°\s?C?|[A-Za-zµΩ][\w/^·*²³⁻¹]*)?")
_LABEL_UNIT = re.compile(r"[(\[]\s*(%|percent|[A-Za-zµΩ°][\w/^·*²³⁻¹ ]{0,12})\s*[)\]]|\b(percent)(?:age)?\b", re.I)
_SAME = 0.005  # a value is printed with three digits or more


def _stems(name: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]{4,}", re.sub(r"_", " ", name.lower())) if w not in _FILLER}


def _unit(row: Mapping[str, Any]) -> str:
    unit = str(row.get("unit") or "").strip()
    return "%" if unit.lower() in _PERCENT else "" if unit in ("1", "-", "none", "dimensionless") else unit


def _numbers(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, float, str]]:
    out = []
    for row in rows:
        value = row.get("value")
        try:
            number = float(value) if not isinstance(value, bool) and value is not None else math.nan
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out.append((str(row.get("quantity") or "result")[:120], number, _unit(row)))
    return out


def changes_that_do_not_follow(rows: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    """(quantity, what is wrong) for each percentage of change that the two values it compares do not give. Only when exactly
    two results are values of the changed quantity and one of them names its case ("without drag")."""
    numbers, out = _numbers(rows), []
    for name, value, unit in numbers:
        if unit != "%" or not _CHANGE.search(name):
            continue
        wanted = _stems(_CHANGE.sub(" ", name))
        for stem in sorted(wanted):
            of_it = [(n, v, u) for n, v, u in numbers if u not in ("%", "") and stem in _stems(n)]
            if len(of_it) != 2 or of_it[0][2] != of_it[1][2] or not any(_CASE.search(n) for n, _v, _u in of_it):
                continue
            (first, a, shared), (second, b, _u) = of_it
            if a * b <= 0:
                continue
            gap = 100 * abs(a - b)
            follows = (gap / max(abs(a), abs(b)), gap / min(abs(a), abs(b)))
            if any(abs(abs(value) - f) <= max(0.06, 0.01 * f) for f in follows):
                break
            out.append((name, f"{value:g} % does not follow from {first} = {a:g} {shared} and {second} = {b:g} {shared}, which give "
                              f"{follows[0]:.4g} % of the larger or {follows[1]:.4g} % of the smaller value"))
            break
    return out


def _printed(cells: Sequence[Mapping[str, Any]]) -> list[tuple[str, float, str]]:
    out = []
    for cell in cells:
        if cell.get("status") != "ok":
            continue
        for m in _PRINTED.finditer(str(cell.get("stdout") or "")[:20_000]):
            named = _LABEL_UNIT.search(m["label"])
            unit = (m["unit"] or (named and (named.group(1) or named.group(2))) or "").strip()
            out.append((m["label"].strip(), float(m["value"]), "%" if unit.lower() in _PERCENT else unit))
    return out


def _is(value: float, unit: str, other: float, other_unit: str) -> bool | None:
    """Whether two values are the same; None when their units cannot be compared."""
    if unit == other_unit or not unit or not other_unit:
        here: float | None = other
    elif "%" in (unit, other_unit):
        return None
    else:
        here = convert_unit(other, other_unit, unit)
    return None if here is None else abs(here - value) <= _SAME * max(abs(value), abs(here), 1e-12)


def against_session(rows: Sequence[Mapping[str, Any]], cells: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """{agree, of, differ: [{quantity, value, unit, session}]}: the results next to what the Python session printed. None when the
    session did not solve the same problem, that is when it gives fewer than two of the results or fewer than half."""
    numbers, printed = _numbers(rows), _printed(cells)
    same = [any(_is(v, u, x, xu) for _label, x, xu in printed) for _name, v, u in numbers]
    if sum(same) < 2 or 2 * sum(same) < len(numbers):
        return None
    differ = []
    for (name, value, unit), found in zip(numbers, same, strict=True):
        words = _stems(name)
        if found or len(words) < 2:
            continue
        rivals = []
        for label, x, xu in printed:
            shared = words & _stems(label)
            # The unit has to be known on both sides, and a number that is another result of the list is not this one.
            if (len(shared) >= 2 and unit and xu and _is(value, unit, x, xu) is False
                    and not any(_is(v, u, x, xu) for n, v, u in numbers if n != name)):
                rivals.append((len(shared), x, xu))
        best = [r for r in rivals if r[0] == max(rivals)[0]]
        if best and all(_is(best[0][1], best[0][2], x, xu) for _n, x, xu in best):
            differ.append({"quantity": name, "value": value, "unit": unit, "session": f"{best[-1][1]:g} {best[-1][2]}"})
    return {"agree": sum(same), "of": len(numbers), "differ": differ}


__all__ = ["against_session", "changes_that_do_not_follow"]
