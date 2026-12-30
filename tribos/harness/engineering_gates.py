"""
Deterministic checks of an engineering tool loop (tribos/agentic/engineering_loop.py), made before its results reach
the writer. No model is involved.

- Traceability: every result names the step it comes from, and that step's output holds the number, in that unit.
- Independent check: a value from a script the model wrote itself is confirmed by another step. The built-in
  calculators implement cited methods and need none.
- Completeness: each numbered part of the question has a result, or a reason why it has none.
- Agreement: for a simulation, the step named as the check gives the same value, and the numbers of the question are the
  ones that were used.
- Flags: a failed utilisation check, a method used outside its validity or a second run that gives another value is passed on, so
  the answer states it.
"""

from __future__ import annotations

import json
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
# Where a simulator puts the values it was asked for. They are looked at before the whole field, which may fill the limit.
_ASKED_FOR = ("probes", "summary", "final", "result")
# What a simulation repeats from its input or says about the run itself: no independent value.
_INPUT_KEYS = frozenset({"spec", "initial_state", "solver", "code", "runtime_manifest", "policy", "timings", "validation",
                         "job_id", "reproducibility_bundle", "canonical_id", "exit_code", "seconds", "cross_check"})
# A number of the question that carries a unit or is set equal to something.
_GIVEN = re.compile(
    r"(?P<head>=\s*)?(?<![\w.^])(?P<value>\d+(?:\.\d+)?)(?:\s*(?:[x×·*]|\\times)\s*10\s*\^?\s*\{?(?P<power>[-−]?\d+)\}?)?"
    r"(?P<unit>\s?(?:%|°\s?[CF]?|(?:mm|cm|km|m|kg|mg|g|t|s|ms|h|min|K|N|kN|W|kW|V|A|J|kJ|Pa|kPa|MPa|GPa|bar|Hz|rpm|"
    r"seconds?|minutes?|hours?|days?|deg(?:rees)?)(?![A-Za-z])(?:/\S+)?))?")


@dataclass
class Review:
    problems: list[str] = field(default_factory=list)  # what the model has to fix before it may finish
    results: list[dict[str, Any]] = field(default_factory=list)  # the results a step confirms
    unconfirmed: list[str] = field(default_factory=list)  # quantities left out because no step gives them
    unagreed: list[str] = field(default_factory=list)  # what the answer has to say about a check that gives another value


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
            if key in ("inputs", "parameters", "unit", "display_unit", "cross_check"):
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
    if isinstance(data, Mapping):
        data = {**{k: data[k] for k in _ASKED_FOR if k in data}, **data}  # the same entries, these first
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


def _numbers_of(used: Sequence[Any]) -> list[float]:
    return [abs(float(n)) for item in used for n in _NUMBER.findall(item if isinstance(item, str) else json.dumps(item, default=str))]


def _given(question: str) -> Iterator[tuple[str, float, list[float]]]:
    """(as written, value, the forms it may take in a calculation) of each quantity of the question."""
    for m in _GIVEN.finditer(question or ""):
        if not m["unit"] and not m["head"] or not float(m["value"]):
            continue
        unit = (m["unit"] or "").strip()
        mantissa = float(m["value"])
        value = mantissa * 10.0 ** int((m["power"] or "0").replace("−", "-"))
        forms = [value, mantissa, *(value * 10.0 ** p for p in (-9, -6, -3, -2, 2, 3, 6, 9))]
        if unit.startswith(("deg", "°")):
            forms += [math.radians(value), value + 273.15]
        if unit.startswith(("min", "h", "d")):
            forms += [value * f for f in (60.0, 3600.0, 86400.0)]
        if re.search(r"\bdiameter\b[^.,;]{0,25}$", question[max(0, m.start() - 40):m.start()], re.I):
            forms += [f / 2 for f in forms]
        # "3.5×10^-6 m²/s" is no length: the rest of its unit belongs to it.
        rest = re.match(r"[²³⁴⁻¹^·*/][^\s,;]*", question[m.end():])
        yield (m.group(0) + (rest.group(0) if rest and unit else "")).lstrip("= ").strip(" ."), value, forms


def given_quantities(question: str) -> list[tuple[str, float, str]]:
    """(as written, value, unit) of each quantity of the question that has a unit."""
    return [(text, value, unit) for text, value, _forms in _given(question) if (unit := re.sub(r"^[\d.\s]+", "", text))]


def _among(form: float, numbers: Sequence[float]) -> bool:
    return any(abs(n - form) <= 2e-3 * form for n in numbers)


def uses_all_quantities(question: str, used: Sequence[Any]) -> bool:
    there, given = _numbers_of(used), list(_given(question))
    return len(given) >= 3 and all(any(_among(f, there) for f in forms) for _text, _value, forms in given)


def unused_quantities(question: str, used: Sequence[Any]) -> list[str]:
    """The one quantity of the question that a calculation did not use, as the question writes it. used: the arguments and
    scripts of its steps. A number may appear in another unit (40 mm as 0.04), and a diameter as a radius. Two or more
    missing numbers say nothing: they were combined beforehand (450 and 12 in Bi = 1.5)."""
    there, found, missing = _numbers_of(used), 0, []
    for text, _value, forms in _given(question):
        if any(_among(f, there) for f in forms):
            found += 1
        else:
            missing.append(text)
    return missing if len(missing) == 1 and found >= 2 else []


_METRES = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "km": 1e3}


def halved_quantities(question: str, used: Sequence[Any]) -> list[str]:
    """Where a calculation uses half or twice a length and never the length itself: "0.02, half of the 40 mm". That is how
    "40 mm on each side" is misread as 40 mm in all, or a radius as a diameter. Only lengths, in metres: other quantities
    are not misread this way, and a mesh of 20 points is not half of 40 mm."""
    return [f"{other:g}, {word} of the {text}" for text, _length, other, word in _halved(question, used)]


def _halved(question: str, used: Sequence[Any]) -> list[tuple[str, float, float, str]]:
    """(the length as written, in metres, the number used instead of it, "half" or "twice")."""
    there, given, out = _numbers_of(used), list(_given(question)), []
    for text, value, forms in given:
        unit = re.sub(r"^[\d.\s]+", "", text)
        if unit not in _METRES or any(_among(f, there) for f in forms):
            continue
        for word, factor in (("half", 0.5), ("twice", 2.0)):
            other = value * _METRES[unit] * factor
            if _among(other, there) and not any(_among(f, [other]) for name, _v, fs in given if name != text for f in fs):
                out.append((text, value * _METRES[unit], other, word))
                break
    return out


# The question's own words against taking half of a length, or twice of it. "40 mm thick on each side of its mid-plane" is no
# total; "40 mm thick, cooled on both faces" may well be halved, so nothing is said there. Nor is a radius: half of it is the
# volume of a cylinder over its surface, a length that heat transfer uses.
_NOT_HALVED_AFTER = re.compile(r"\s*(?:thick|wide|long|deep|high)?,?\s*(?:(?:on|to) (?:each|either) side\b|per side\b|"
                               r"(?:away )?from (?:its|the) (?:mid|cent))[-\w]*(?: of (?:its|the) [-\w]+)?", re.I)
_NOT_HALVED_BEFORE = re.compile(r"\bhalf[- ](?:thickness|width|length|height)\b[^.,;\d]{0,20}$", re.I)
_NOT_DOUBLED_AFTER = re.compile(r"\s*(?:thick|wide|long|deep|high)?,?\s*(?:in total|in all|overall|in diameter)\b", re.I)
_NOT_DOUBLED_BEFORE = re.compile(r"\b(?:diameter|(?:total|overall|full) (?:thickness|width|length|height))\b[^.,;\d]{0,20}$", re.I)
_SETTINGS = frozenset({"dt", "rtol", "atol", "max_step"})


def misread_lengths(question: str, used: Sequence[Any]) -> list[tuple[str, float, float]]:
    """(the question's words, the length in metres, the number used instead) where the words rule out the half or the double."""
    return [(words, length, other) for text, length, other, word in _halved(question, used) if (words := _ruled_out(question, text, word))]


def _ruled_out(question: str, text: str, word: str) -> str:
    """The question's words around a length that rule out its half or its double; "" when they do not."""
    before, after = (_NOT_HALVED_BEFORE, _NOT_HALVED_AFTER) if word == "half" else (_NOT_DOUBLED_BEFORE, _NOT_DOUBLED_AFTER)
    for m in re.finditer(rf"(?<![\d.]){re.escape(text)}(?!\w)", question):
        lead, tail = before.search(question[max(0, m.start() - 40):m.start()]), after.match(question[m.end():])
        if lead or tail:
            return f"{lead[0] if lead else ''}{text}{tail[0] if tail else ''}"
    return ""


def worded_lengths(question: str) -> list[tuple[str, float, float]]:
    """(the question's words, the length in metres, the half or double that these words rule out)."""
    out, given = [], list(_given(question))
    for text, value, _forms in given:
        unit = re.sub(r"^[\d.\s]+", "", text)
        for word, factor in (("half", 0.5), ("twice", 2.0)) if unit in _METRES else ():
            other, words = value * _METRES[unit] * factor, _ruled_out(question, text, word)
            if words and not any(_among(f, [other]) for name, _v, forms in given if name != text for f in forms):
                out.append((words, value * _METRES[unit], other))
    return out


def lengths_as_worded(question: str, used: Sequence[Any]) -> list[tuple[str, float, float]]:
    """The same, for the lengths that a calculation did use as the question gives them."""
    there = _numbers_of(used)
    return [row for row in worded_lengths(question) if any(_among(row[1] * f, there) for f in (1.0, 1e2, 1e3))
            and not misread_lengths(question, used)]


def with_number(args: Any, old: float, new: float) -> Any:
    """The arguments or script of a step with one number put in the place of another, its sign kept. Solver settings stay."""
    def swap(x: float) -> float:
        return math.copysign(new, x) if x and math.isclose(abs(x), old, rel_tol=1e-6) else x

    if isinstance(args, Mapping):
        return {k: v if k in _SETTINGS else with_number(v, old, new) for k, v in args.items()}
    if isinstance(args, (list, tuple)):
        return [with_number(v, old, new) for v in args]
    if isinstance(args, bool) or not isinstance(args, (int, float, str)):
        return args
    if isinstance(args, str):
        return _NUMBER.sub(lambda m: m[0] if swap(float(m[0])) == float(m[0]) else f"{swap(float(m[0])):.12g}", args)
    return swap(args)


def _second_run_flags(data: Mapping[str, Any]) -> list[str]:
    """What a simulator's own second run, or its mesh study, says against the result."""
    out = []
    check = data.get("cross_check")
    if isinstance(check, Mapping) and check.get("agrees") is False:
        rows = [f"{r.get('state')} ({r.get('what')}) {r.get('first'):.6g} and then {r.get('second'):.6g}" for r in _rows(check.get("differences"))[:3]]
        out.append(f"The simulation was run a second time with {check.get('method')} at tighter tolerances and gave another result: "
                   + "; ".join(rows) + ". Only the digits that both share are reliable")
    if data.get("equation") and isinstance(data.get("convergence"), Mapping):
        out += [str(w) for w in data.get("warnings") or []]
    return out


def flags(data: Any) -> list[str]:
    """What a calculation says against its own result: a failed check, a method outside its range, a second run that
    gives another value."""
    if not isinstance(data, Mapping):
        return []
    out = _second_run_flags(data)
    for row in data.get("validity") or []:
        if isinstance(row, Mapping) and row.get("ok") is False:
            out.append(f"Outside the method's range: {row.get('detail') or row.get('name')}")
    for row in data.get("checks") or []:
        if isinstance(row, Mapping) and row.get("ok") is False:
            out.append(f"Check not met: {row.get('name')}: {row.get('detail')}".rstrip(": "))
    return [str(f)[:300] for f in out]


def _gives(value: float, unit: str, data: Any) -> bool:
    """Another step computed this value. For a moment in time it is enough that a simulation was run up to it."""
    if not isinstance(data, Mapping):
        return trace(value, unit, data) is None
    outputs = {k: v for k, v in data.items() if k not in _INPUT_KEYS and not (k in ("t_span", "t") and unit not in _TIME_UNITS)}
    return trace(value, unit, outputs) is None


_AT_TIME = re.compile(r"\b(?:at|after)\s+(?:t\s*=\s*|time\s+)?(\d+(?:\.\d+)?(?:e[-+]?\d+)?)\s*(ms|s|sec|seconds?|min|minutes?|h|hr|hours?)\b", re.I)
_SECONDS = {"ms": 1e-3, "s": 1.0, "sec": 1.0, "second": 1.0, "seconds": 1.0, "min": 60.0, "minute": 60.0, "minutes": 60.0,
            "h": 3600.0, "hr": 3600.0, "hour": 3600.0, "hours": 3600.0}


def _after_the_end(quantity: str, data: Any) -> str:
    """Why a run that a condition ended cannot give a value at the time the quantity names; "" when it can."""
    stopped, asked = data.get("stopped") if isinstance(data, Mapping) else None, _AT_TIME.search(quantity)
    if not isinstance(stopped, Mapping) or not isinstance(stopped.get("t"), (int, float)) or asked is None:
        return ""
    unit = _SECONDS.get(str((data.get("units") or {}).get("t") or "s").lower(), 1.0)
    end, wanted = float(stopped["t"]) * unit, float(asked[1]) * _SECONDS[asked[2].lower()]
    if wanted <= end * (1 + 1e-3):
        return ""
    return (f"the run ended at t = {end:.4g} s, when {stopped.get('when')}, and says nothing about t = {wanted:g} s. Run the next phase "
            f"from the final values of this one, with a t_span that ends at t = {wanted:g} s")


_TIME_UNITS = frozenset({"s", "ms", "min", "h", "d", "day", "days", "second", "seconds", "minutes", "hours", "hr"})


_VALUE_TEXT = re.compile(r"[≈~=\s]*(?P<value>[-+−]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
                         r"(?:\s*[x×·*]\s*10\s*\^?\s*\{?(?P<power>[-+−]?\d+)\}?)?\s*(?P<unit>[^\d\s].*)?")


def _as_number(row: dict[str, Any]) -> dict[str, Any]:
    """The row with a value written as text ("28.1 mm", "1,250") as a number and its unit, so that it is compared like any
    other. Text that is more than one value ("turbulent", "2 or 3") stays as it is."""
    found = _VALUE_TEXT.fullmatch(row["value"].strip()) if isinstance(row.get("value"), str) else None
    if found is None:
        return row
    unit = (found["unit"] or "").strip()
    if unit and unit != "%" and _base(1.0, unit) is None:
        return row
    number = float(found["value"].replace(",", "").replace("−", "-")) * 10.0 ** int((found["power"] or "0").replace("−", "-"))
    return {**row, "value": number, "unit": unit or row.get("unit")}


def _single_values(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row for each value: a row that lists several ([1.2, 3.4], {"x": 1.2}) is taken apart."""
    out: list[dict[str, Any]] = []
    for row in rows:
        value = row.get("value")
        items = list(value.items()) if isinstance(value, Mapping) else list(enumerate(value, 1)) if isinstance(value, (list, tuple)) else []
        if items and len(items) <= 12 and not any(isinstance(v, (Mapping, list, tuple)) for _key, v in items):
            name = str(row.get("quantity") or "result")[:100]
            out += [_as_number({**row, "quantity": f"{name} ({key})", "value": v}) for key, v in items]
        else:
            out.append(_as_number(row))
    return out


def _rows(value: Any) -> list[dict[str, Any]]:
    return [r for r in value if isinstance(r, dict)] if isinstance(value, list) else []


def review_finish(finish: Mapping[str, Any], steps: Mapping[str, tuple[str, Any]], parts: Sequence[str] = (),
                  *, simulation: bool = False) -> Review:
    """Check the results a loop wants to hand over. steps: id -> (tool, output) of the steps that succeeded; parts: the
    question's numbered parts; simulation: the value asked for belongs to a system that changes in time, so a table or a
    unit check cannot give it."""
    out = Review()
    rows = _single_values(_rows(finish.get("results")))
    if not steps:
        out.problems.append("No calculation has succeeded yet, so there is nothing to base a result on.")
        return out
    if not rows:
        out.problems.append("The finish lists no results: give each requested quantity with its value, unit and step.")
    own_code: set[str] = set()
    scripted: list[tuple[str, float, str, str]] = []  # (quantity, value, unit, step) from the model's own scripts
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
        if wrong and math.isfinite(value) and len(re.sub(r"\D", "", repr(value)).strip("0")) >= 4:
            # The right value under the wrong id. Four digits do not agree with another step by chance.
            source = next((s for s, (t, d) in steps.items() if t not in LOOKUP_TOOLS and _gives(value, unit, d)), None)
            if source is not None:
                step, wrong, row = source, None, {**row, "from": source}
                tool = steps[step][0]
        if wrong:
            out.problems.append(f"{name}: {wrong} ({step}).")
            out.unconfirmed.append(name)
            continue
        late = _after_the_end(name, data)
        if late:
            out.problems.append(f"{name}: {late} ({step}).")
            out.unconfirmed.append(name)
            continue
        out.results.append(dict(row))
        if tool in OWN_CODE_TOOLS:
            own_code.add(step)
            scripted.append((name, value, unit, step))
    from .result_consistency import changes_that_do_not_follow

    for name, wrong in changes_that_do_not_follow(out.results):
        # Not handed over: the writer takes a confirmed result as the final one.
        out.problems.append(f"{name}: {wrong}. Find out which of the three is wrong and compute it again.")
        out.unconfirmed.append(name)
        out.results = [r for r in out.results if str(r.get("quantity") or "result")[:120] != name]
        scripted = [s for s in scripted if s[0] != name]
    checked_by = set(re.findall(r"\b[A-Za-z]\w*\b", str(finish.get("check") or ""))) & set(steps)
    if own_code and not checked_by - own_code and not (len(own_code) > 1 and checked_by):
        out.problems.append(
            f"{', '.join(sorted(own_code))} is your own script and nothing confirms its formula: run one independent "
            "check (another method, a limiting case, a force, energy or mass balance) and name that step in \"check\".")
    elif simulation and scripted:
        # The first result is the one asked for. A check that gives another number, or none, confirms nothing.
        name, value, unit, step = scripted[0]
        others = sorted(checked_by - {step})
        if others and not any(_gives(value, unit, steps[o][1]) for o in others):
            said = f"{name}: {step} gives {f'{value:g} {unit}'.strip()}, and the check ({', '.join(others)}) does not give this value"
            out.unagreed.append(said)
            out.problems.append(said + ". Compute the same quantity by the other method. If the two differ, find out which one is "
                                       "wrong: read the equations and the question's numbers again.")
    answered = {str(r.get("part") or "") for r in out.results} | {str(r.get("part") or "") for r in _rows(finish.get("not_done"))}
    missing = [p for p in parts if p not in answered]
    if len(parts) > 1 and missing:
        out.problems.append(f"Part(s) {', '.join(missing)} of the question have no result and no reason in \"not_done\".")
    return out


__all__ = ["LOOKUP_TOOLS", "OWN_CODE_TOOLS", "Review", "convert_unit", "flags", "numbers_in", "review_finish", "halved_quantities", "trace", "unused_quantities",
           "uses_all_quantities"]
