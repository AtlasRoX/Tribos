"""
Deterministic checks of an engineering tool loop (tribos/agentic/engineering_loop.py), made before its results reach
the writer. No model is involved.

- Traceability: every result names the step it comes from, and that step's output holds the number, in that unit.
- Independent check: a value from a script the model wrote itself is confirmed by another step. The built-in
  calculators implement cited methods and need none.
- Completeness: each numbered part of the question has a result, or a reason why it has none.
- Flags: a failed utilisation check or a method used outside its validity is passed on, so the answer states it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

# Tools that run a script or an expression the model wrote: the arithmetic is right, the formula may not be.
OWN_CODE_TOOLS = frozenset({"calcula_run_python", "analysis_run_python", "calcula_run_sagemath", "axiom_sagemath"})
# Tools that look a value up or check units. They compute no value of a system that changes in time.
LOOKUP_TOOLS = frozenset({"physis_units", "physis_fluid_properties", "substrate_material_lookup"})
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_MAX_NUMBERS = 4000


@dataclass
class Review:
    problems: list[str] = field(default_factory=list)  # what the model has to fix before it may finish
    results: list[dict[str, Any]] = field(default_factory=list)  # the results a step confirms
    unconfirmed: list[str] = field(default_factory=list)  # quantities left out because no step gives them


def numbers_in(value: Any, unit: str | None = None) -> Iterator[tuple[float, str | None]]:
    """(number, unit) pairs of a tool's output; the unit is None where the output does not state one. The inputs a
    tool echoes back are left out: they are not results."""
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        if math.isfinite(value):
            yield float(value), unit
    elif isinstance(value, str):
        for m in _NUMBER.finditer(value[:20_000]):
            yield float(m.group(0)), None
    elif isinstance(value, Mapping):
        own = value.get("unit") if isinstance(value.get("unit"), str) else None
        shown = value.get("display_unit") if isinstance(value.get("display_unit"), str) else None
        for key, item in value.items():
            if key in ("inputs", "parameters", "unit", "display_unit"):
                continue
            yield from numbers_in(item, shown if key == "display_value" else own if key == "value" else None)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from numbers_in(item, unit)


def _tolerance(value: float) -> float:
    """How far a stated value may lie from the computed one: half a unit of its last digit, between 0.5 % and 5 %."""
    size = abs(value)
    exponent = Decimal(repr(value)).normalize().as_tuple().exponent
    half = 0.5 * 10.0 ** min(exponent, 0) if isinstance(exponent, int) else 0.0
    return min(max(half, 0.005 * size), 0.05 * size) if size else 1e-12


def convert_unit(value: float, unit: str, to: str) -> float | None:
    """`value` in another unit; None when the units do not convert or cannot be read."""
    from ..engcalc.core import _normalise_unit_text, get_unit_registry

    try:
        ureg = get_unit_registry()
        quantity = ureg.Quantity(value, ureg.parse_units(_normalise_unit_text(unit)))
        return float(quantity.to(ureg.parse_units(_normalise_unit_text(to))).magnitude)
    except Exception:  # noqa: BLE001 - an unreadable or incompatible unit
        return None


def _base(value: float, unit: str) -> float | None:
    from ..engcalc.core import _normalise_unit_text, get_unit_registry

    try:
        ureg = get_unit_registry()
        return float(ureg.Quantity(value, ureg.parse_units(_normalise_unit_text(unit))).to_base_units().magnitude)
    except Exception:  # noqa: BLE001
        return None


def trace(value: float, unit: str, data: Any) -> str | None:
    """None when the step's output holds this value; otherwise what is wrong with it."""
    near = _tolerance(value)
    base = _base(value, unit) if unit else None
    other_unit = None
    for i, (number, given) in enumerate(numbers_in(data)):
        if i >= _MAX_NUMBERS:
            break
        if given and unit:
            converted = convert_unit(number, given, unit)
            if converted is not None and abs(converted - value) <= near:
                return None
            if abs(number - value) <= near:
                if _base(1.0, given) is None or base is None:
                    return None  # one of the units cannot be read: the number itself agrees
                other_unit = given
            continue
        if abs(number - value) <= near or (base is not None and abs(number - base) <= near * abs(base / value if value else 1)):
            return None
    if other_unit:
        return f"that step gives {value:g} {other_unit}, not {value:g} {unit}"
    return f"{value:g} {unit}".strip() + " is not in that step's output"


def flags(data: Any) -> list[str]:
    """What a calculation says against its own result: a failed check, or a method outside its range."""
    if not isinstance(data, Mapping):
        return []
    out = []
    for row in data.get("validity") or []:
        if isinstance(row, Mapping) and row.get("ok") is False:
            out.append(f"Outside the method's range: {row.get('detail') or row.get('name')}")
    for row in data.get("checks") or []:
        if isinstance(row, Mapping) and row.get("ok") is False:
            out.append(f"Check not met: {row.get('name')}: {row.get('detail')}".rstrip(": "))
    return [str(f)[:300] for f in out]


def _rows(value: Any) -> list[dict[str, Any]]:
    return [r for r in value if isinstance(r, dict)] if isinstance(value, list) else []


def review_finish(finish: Mapping[str, Any], steps: Mapping[str, tuple[str, Any]], parts: Sequence[str] = (),
                  *, simulation: bool = False) -> Review:
    """Check the results a loop wants to hand over. steps: id -> (tool, output) of the steps that succeeded; parts: the
    question's numbered parts; simulation: the value asked for belongs to a system that changes in time, so a table or a
    unit check cannot give it."""
    out = Review()
    rows = _rows(finish.get("results"))
    if not steps:
        out.problems.append("No calculation has succeeded yet, so there is nothing to base a result on.")
        return out
    if not rows:
        out.problems.append("The finish lists no results: give each requested quantity with its value, unit and step.")
    own_code: set[str] = set()
    for row in rows:
        name = str(row.get("quantity") or "result")[:120]
        step = str(row.get("from") or "")
        unit = str(row.get("unit") or "").strip()
        unit = "" if unit in ("1", "-", "none", "dimensionless") else unit
        if step not in steps:
            out.problems.append(f"{name}: names no successful step (from: {step or 'missing'}).")
            out.unconfirmed.append(name)
            continue
        try:
            value = float(row["value"])
        except (KeyError, TypeError, ValueError):
            if str(row.get("value") or "").strip():
                out.results.append(dict(row))  # a conclusion in words ("turbulent"): nothing to compare
            else:
                out.problems.append(f"{name}: has no value.")
                out.unconfirmed.append(name)
            continue
        tool, data = steps[step]
        if simulation and tool in LOOKUP_TOOLS:
            out.problems.append(f"{name}: {step} ({tool}) looks something up and simulates nothing.")
            out.unconfirmed.append(name)
            continue
        wrong = trace(value, unit, data) if math.isfinite(value) else "the value is not a finite number"
        if wrong:
            out.problems.append(f"{name}: {wrong} ({step}).")
            out.unconfirmed.append(name)
            continue
        out.results.append(dict(row))
        if tool in OWN_CODE_TOOLS:
            own_code.add(step)
    checked_by = set(re.findall(r"\b[A-Za-z]\w*\b", str(finish.get("check") or ""))) & set(steps)
    if own_code and not checked_by - own_code and not (len(own_code) > 1 and checked_by):
        out.problems.append(
            f"{', '.join(sorted(own_code))} is your own script and nothing confirms its formula: run one independent "
            "check (another method, a limiting case, a force, energy or mass balance) and name that step in \"check\".")
    answered = {str(r.get("part") or "") for r in out.results} | {str(r.get("part") or "") for r in _rows(finish.get("not_done"))}
    missing = [p for p in parts if p not in answered]
    if len(parts) > 1 and missing:
        out.problems.append(f"Part(s) {', '.join(missing)} of the question have no result and no reason in \"not_done\".")
    return out


__all__ = ["LOOKUP_TOOLS", "OWN_CODE_TOOLS", "Review", "convert_unit", "flags", "numbers_in", "review_finish", "trace"]
