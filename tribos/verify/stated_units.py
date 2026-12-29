"""
Units an answer states next to its numbers, for the check of its mathematical statements (math_claims).

"P = 8.2765 hp" followed by "P = 8.2765 x 0.74570 = 6.1718 kW" is one quantity in two units, not a contradiction. The
statement parser only reads the units it can use inside an expression (m, kg, kW, ...); every other word ends the
statement. So the unit of a value is read here, from the tokens after its number, and only used to compare quantities:

- `same_quantity`: two values in different units of one dimension that are the same quantity;
- `off_by_conversion`: two numbers whose ratio is a conversion factor of a unit that was stated for one of them;
- `unit_expr`: a unit as a factor of a term ("(1.7 kg/s)(4180 J/(kg K))"), its size times its base dimensions;
- `celsius_tokens`: every way to write "°C" as one word. As a factor it is one kelvin, which is right for differences and
  in "J/(kg °C)"; math_claims looks after the offset of the scale where a temperature itself is stated in both.

A unit is looked up in Pint by name. Text that does not look like a unit is never handed over.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import sympy as sp

from .latex_math import Tok

# Conversion factors are printed with three or four digits ("0.746 kW/hp", "6.89 kPa/psi").
CONVERSION_TOL = 1e-3
CELSIUS = "°C"
CELSIUS_OFFSET = 273.15
DIMENSION = "_unit_"  # prefix of the symbols of the base dimensions
_UNIT_NAME = r"[A-Za-zµμΩ]{1,12}(?:\^-?[1-9])?"
_UNIT_TEXT_RE = re.compile(rf"{_UNIT_NAME}(?:[*/]{_UNIT_NAME}){{0,3}}(?:/\({_UNIT_NAME}(?:\*{_UNIT_NAME}){{0,3}}\))?")
_CELSIUS_RE = re.compile(r"(?:°|℃|\^\s*\{?\s*\\circ\s*\}?)\s*C\b|℃")
_BARE_CELSIUS_RE = re.compile(rf"\s*(?:{_CELSIUS_RE.pattern})\s*")
_ALIASES = {"gpm": "gallon/minute", "Btu": "BTU", "lbs": "lb", "ohms": "ohm"}


_TURN_RE = re.compile(r"rev|revolutions?|turns?")


@dataclass(frozen=True)
class Quantity:
    """A value as the answer stated it: its size in base units, and the unit."""

    base: float
    unit: str


@lru_cache(maxsize=512)
def _parsed(text: str, ratio: bool = False) -> Any:
    """The Pint unit, or None for text that is no unit, a pure number (rad, %) or a unit with an offset. `ratio` allows a
    conversion factor ("kW/hp"), which has no dimension but a size."""
    if not _UNIT_TEXT_RE.fullmatch(text):
        return None
    from ..physis.units import get_unit_registry

    registry = get_unit_registry()
    try:
        unit = registry.Unit(re.sub(r"[A-Za-zµμΩ]+", lambda m: _ALIASES.get(m.group(0), m.group(0)), text))
        plain_number = unit.dimensionless and not (ratio and "/" in text)
        # A turn is a plain number too, but one of another size than the radian: "180.8 rad = 28.78 revolutions".
        if (plain_number and not _TURN_RE.fullmatch(text)) or registry.Quantity(0, unit).to_base_units().magnitude != 0:
            return None
    except Exception:  # noqa: BLE001 - Pint raises many types for text that is no unit
        return None
    return unit


def factor(unit: str) -> float | None:
    """Base units in one `unit`."""
    parsed = _parsed(unit)
    if parsed is None:
        return None
    from ..physis.units import get_unit_registry

    return float(get_unit_registry().Quantity(1.0, parsed).to_base_units().magnitude)


def celsius_tokens(tokens: list[Tok], letter: bool = True) -> list[Tok]:
    """`tokens` with "^\\circ C", "°C" and "℃" as the word "°C". `letter`: also where the C is in italics, which can be
    an angle times C in mathematics."""
    out: list[Tok] = []
    i = 0
    while i < len(tokens):
        values = [t.value for t in tokens[i:i + 5]]
        sign = next((n for n, start in ((1, ["°"]), (2, ["^", "circ"]), (4, ["^", "{", "circ", "}"]))
                     if values[:n] == start), 0)
        end = i + sign
        if tokens[i].value == "℃" or (tokens[i].kind == "word" and _BARE_CELSIUS_RE.fullmatch(tokens[i].value)):
            out.append(Tok("word", CELSIUS))
            i += 1
        elif sign and end < len(tokens) and tokens[end].value == "C" and (letter or tokens[end].kind == "word"):
            if out and out[-1].value == "~":
                out.pop()
            out.append(Tok("word", CELSIUS))
            i = end + 1
        else:
            out.append(tokens[i])
            i += 1
    return out


def _plain(text: str) -> str:
    """A unit as Pint reads it: "J/(kg·K)" is "J/(kg*K)", "m^{3}/s" is "m^3/s"."""
    text = _CELSIUS_RE.sub("kelvin", text)
    text = re.sub(r"\s*(?:·|⋅|\\cdot|\*|\s)\s*", "*", text.strip())
    return text.replace("²", "^2").replace("³", "^3").replace("{", "").replace("}", "").replace("Ω", "ohm")


@lru_cache(maxsize=512)
def unit_expr(text: str) -> sp.Expr | None:
    """The size of a unit in base units times one symbol per base dimension, or None when `text` is no unit."""
    parsed = _parsed(_plain(text), ratio=True)
    if parsed is None:
        return None
    from ..physis.units import get_unit_registry

    base = get_unit_registry().Quantity(1.0, parsed).to_base_units()
    out: sp.Expr = sp.Rational(repr(float(base.magnitude)))
    for name, power in base.unit_items():
        out = out * sp.Symbol(DIMENSION + name, positive=True) ** sp.Rational(str(power))
    return out


def same_dimensions(a: sp.Expr, b: sp.Expr) -> bool:
    """Whether two dimensions of `dimensions` agree. An angle and a count are plain numbers: 2 pi (60 Hz) is 377 rad/s,
    and (5 rad/s)(2 m) is 10 m/s."""
    ratio = sp.simplify(a / b)
    return bool(ratio.xreplace({sp.Symbol(DIMENSION + name, positive=True): sp.Integer(1) for name in ("radian", "count")}) == 1)


# A term as signs: "#" a number, "!" the number 1, "~" the number 10, "@" a unit; the rest as written.
_POWER = r"\^(?:\{-?[#!~]\}|-?[#!~])"
_NEEDS_NO_UNIT_RE = re.compile(rf"(?:times|cdot)~{_POWER}|{_POWER}|frac\{{!\}}\{{#\}}|[#!](?=pi)")
_WITHOUT_UNIT_RE = re.compile(r"[#!~](?!@)")


def states_every_unit(tokens: list[Tok]) -> bool:
    """Whether each number of a term has its unit, so that the units of the term are the ones its author means. In
    "2 x 3 m/s^2 = 6 N" and "2 kg x 9.81 = 19.6 N" one is left out, which is no error. Exponents, powers of ten, a factor
    1/2 and the 2 of 2 pi need none. A single number has its unit after the formula."""
    signs = "".join({"1": "!", "10": "~"}.get(t.value, "#") if t.kind == "num" else "@" if t.kind == "word" else t.value
                    for t in tokens)
    signs = _NEEDS_NO_UNIT_RE.sub("", signs)
    return signs in ("#", "!", "~") or not _WITHOUT_UNIT_RE.search(signs)


def dimensions(value: sp.Expr) -> tuple[sp.Expr, sp.Expr] | None:
    """(number, dimensions) of a value read with `unit_expr`; None when it is a sum of unlike terms or has a variable.
    The dimensions are 1 when the units cancel."""
    if not value.free_symbols:
        return (value, sp.Integer(1)) if value.is_number else None
    if any(not str(s).startswith(DIMENSION) for s in value.free_symbols):
        return None
    number, dims = sp.factor_terms(sp.expand(value)).as_independent(*value.free_symbols, as_Add=False)
    return (number, dims) if number.is_number and not dims.has(sp.Add) else None


def read_unit(tokens: list[Tok], start: int) -> str:
    """The unit written from tokens[start] on ("ft", "ft^3/s"), or "" when there is none."""
    if start >= len(tokens) or tokens[start].kind != "word":
        return ""
    text = ""
    for tok in tokens[start:]:
        if tok.kind == "word":
            if text and text[-1] not in "*/":
                break
            text += _plain(tok.value)
        elif tok.kind == "sym" and tok.value in ("^", "/", "-"):
            text += tok.value
        elif tok.kind == "num" and text.endswith(("^", "^-")):
            text += tok.value
        elif tok.kind == "cmd" and tok.value == "cdot":
            text += "*"
        elif not (tok.kind == "sym" and tok.value in ("{", "}")):
            break
    text = text.rstrip("*/^-")
    return text if _parsed(text) is not None else ""


def unit_after(tokens: list[Tok], part: list[Tok]) -> str:
    """The unit of the last value of `part`, a run of `tokens`. A unit the parser knows is inside the part; any other
    one is the word that ended it."""
    if not part:
        return ""
    end = next((i for i, tok in enumerate(tokens) if tok is part[-1]), len(tokens)) + 1
    after = read_unit(tokens, end)
    if after:
        return after
    first = end - len(part)
    for i in range(end - 1, max(first, 0), -1):
        if tokens[i].kind == "word" and tokens[i - 1].kind == "num":
            return read_unit(tokens[:end], i)
        if tokens[i].kind == "num" and tokens[i - 1].value != "^":
            return ""
    return ""


def same_quantity(old: Quantity, new: Quantity) -> bool:
    """Whether `new` is `old` converted to another unit of the same dimension."""
    a, b = _parsed(old.unit), _parsed(new.unit)
    if a is None or b is None or a == b or a.dimensionality != b.dimensionality:
        return False
    return math.isclose(old.base, new.base, rel_tol=CONVERSION_TOL)


def off_by_conversion(left: float, right: float, unit: str) -> bool:
    """Whether two unequal numbers differ by the conversion of `unit` to its SI unit, with or without a prefix (hp to W
    or kW). A unit that is itself an SI unit with a prefix only explains its own prefix."""
    size = factor(unit)
    if size is None or not left or not right or (left > 0) != (right > 0):
        return False
    ratio = abs(left / right)
    power = math.log10(size) / 3
    prefixed_si = math.isclose(power, round(power), abs_tol=1e-9)
    if prefixed_si and round(power) == 0:
        return False
    for k in (0,) if prefixed_si else (0, 1, 2, -1, -2):
        expected = size * 10.0 ** (3 * k)
        if any(math.isclose(r, expected, rel_tol=CONVERSION_TOL) for r in (ratio, 1 / ratio)):
            return True
    return False


__all__ = [
    "CELSIUS",
    "CELSIUS_OFFSET",
    "CONVERSION_TOL",
    "DIMENSION",
    "Quantity",
    "celsius_tokens",
    "dimensions",
    "factor",
    "off_by_conversion",
    "read_unit",
    "same_quantity",
    "unit_after",
    "unit_expr",
]
