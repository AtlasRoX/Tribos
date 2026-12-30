"""Read "name = number unit" in a line of a paper.

Papers write numbers in many ways ("12,500 N", "12 500 N", "−5 K", "1.2 × 10⁻³ m", "5 ± 0.1 kN", "40 %", "4.186 kJ/(kg K)"). A
number that is read only in part is worse than one that is not read: "12,500 N" as 12 makes a right result look wrong. So
what stands directly behind the number must be understood as well, or the value is reported as not readable.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

_MINUS = r"\-−–"  # inside a character class
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_NAME_RE = re.compile(r"(?<![\w.])([A-Za-z][A-Za-z0-9_]*(?:\([^()=]*\))?)\s*=\s*")
_SPACED = r"[1-9]\d{0,2}(?: \d{3})+(?!\d|,\d)"
_MANTISSA_RE = re.compile(rf"([+{_MINUS}]?) ?((?:[1-9]\d{{0,2}}(?:,\d{{3}})+(?!\d|,\d)|{_SPACED}|\d+)(?:\.\d*)?|\.\d+)")
_POWER_RE = re.compile(
    rf"\s*(?:[eE]([+{_MINUS}]?\d+)(?!\w)|(?:[x×·⋅*]|\\times|\\cdot)\s*10\s*(?:\^|\*\*)\s*[{{(]?\s*([+{_MINUS}]?\d+)\s*[)}}]?|"
    rf"(?:[x×]|\\times)\s*10([+{_MINUS}]?\d+)|(?:[x×·⋅*]|\\times|\\cdot)\s*10([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))")
# "(20 ± 1) mm", "(1.42 ± 0.03) x 10^-3 m"
_BRACKET_RE = re.compile(rf"\(\s*{_MANTISSA_RE.pattern}\s*(?:(?:±|\+/-|\\pm)\s*\d+(?:\.\d+)?|\(\d+\))?\s*\)")
_ONLY_NUMBERS_RE = re.compile(rf"[+{_MINUS}]?\s*(?:\(\s*[+{_MINUS}]?[\d.][\d\s.,;±+{_MINUS}]*\)|\(\s*[+{_MINUS}]?[\d.][^()]*(?:±|\+/-|\\pm|(?:[x×·⋅*]|\\times|\\cdot)\s*10|\d[eE])[^()]*\)|"
                              r"\[\s*[\d.][^\[\]]*(?:±|\+/-|\\pm)[^\[\]]*\])")
_SPREAD_RE = re.compile(r"\(\d+\)(?=\s|$)|\s*(?:±|\+/-|\\pm)\s*\d+(?:\.\d+)?")  # 1.42(3) and 5 ± 0.1

_ATOM = rf"[A-Za-zµμΩ°℃Å%‰][A-Za-zµμΩ°]*(?:(?:\^|\*\*)?[{{(]?[{_MINUS}]?\d(?:\.\d+)?[)}}]?(?![\d.]\d|\d)|[⁻⁺]?[¹²³⁴⁵⁶]+)?"
_GROUP = rf"\(\s*{_ATOM}(?:\s*[/·⋅*.]\s*{_ATOM}|[ \-]{_ATOM})*\s*\)(?:(?:\^|\*\*)[{{(]?[{_MINUS}]?\d[)}}]?)?"
_PART = rf"(?:{_GROUP}|{_ATOM})"
_UNIT_RE = re.compile(rf"(?:1\s?/\s?)?{_PART}(?:\s?[/·⋅*]\s?{_PART}|[.\-](?=[A-Za-z]){_PART}|(?<=[²³2])(?:K|°C)(?!\w))*")
_NEXT_RE = re.compile(rf" ({_ATOM}(?:\s?[/·⋅*]\s?{_PART})*)(?![\w(])(?!\s*=)")
_FORMULA_RE = re.compile(rf"\s*(?:[*/^+·⋅×{_MINUS}]\s*(?:[A-Za-z(√π]|\\)|\\(?!%)|[√π∞]|\()|[A-Za-z]\w*\(")
_MORE_RE = re.compile(rf"\s*(?:[*/^+·⋅×±:{_MINUS}]\s*\d|\d|,\s?\d|(?:to|and|or)\s+\d|x\s*\d)|[,.]\d")

# "760 mm Hg" is a pressure, not a length.
_COLUMN_RE = re.compile(r"(mm|cm|m|in|inch|ft)\.?\s?(?:(Hg)|H[2₂]O|W\.?[CG]\.?)(?!\w)")
_COLUMN_OF_RE = re.compile(r"(?:mm|cm|m|in|inch|inches|ft)\.?\s+(?:of\s+(?:mercury|water|Hg|H[2₂]O)\b|mercury\b|\((?:Hg|H[2₂]O)\))")

# Words that Pint takes for units: "at" is an atmosphere, "a" a year, "mass" a milliarcsecond.
_WORDS = frozenset("a an are as at has mass unit units".split())
# Counted things. Pint makes 2 pi of a turn, but a coil with 100 turns has N = 100.
_COUNTED = frozenset("count counts cycle cycles turn turns point points particle particles dot dots link links hand hands chain "
                     "chains grade grades sample samples".split())
_CONSTANTS = frozenset("k c e R u".split())  # names of constants in Pint, of variables in a formula


@dataclass(frozen=True)
class Quantity:
    name: str
    value: float
    unit: str
    text: str
    start: int
    end: int
    problem: str = ""  # what could not be read; the value must then not be used


def number(sign: str, digits: str, power: str = "") -> float:
    mantissa = float(digits.replace(",", "").replace(" ", "")) * (-1.0 if sign in ("-", "−", "–") else 1.0)
    exponent = re.sub(f"[{_MINUS}]", "-", power.translate(_SUPERSCRIPTS))
    return float(f"{mantissa!r}e{int(exponent)}") if exponent and abs(int(exponent)) < 300 else mantissa


def tidy_unit(text: str) -> str:
    """The unit in the notation the unit registry reads. A "·" stays: "W/m·K" is W/(m K), and "W/m*K" is not."""
    unit = text.strip().strip(".,;:")
    unit = re.sub(r"\{([^{}]*)\}", r"\1", unit)
    for old, new in (("−", "-"), ("–", "-"), ("⋅", "·"), ("µ", "u"), ("μ", "u"), ("℃", "°C"), ("°C", "degC"), ("°F", "degF"), ("Ω", "ohm")):
        unit = unit.replace(old, new)
    return re.sub(r"\s+", " ", unit)


@lru_cache(maxsize=2048)
def is_unit(unit: str) -> bool:
    if not unit or unit in _CONSTANTS or unit in _WORDS:
        return False
    try:
        from tribos.physis.units import get_unit_registry

        get_unit_registry().Quantity(1.0, unit).to_base_units()
        return True
    except Exception:  # noqa: BLE001 - Pint has many error types for text that is no unit
        return False


def _unit_at(rest: str) -> tuple[str, int, str]:
    """(unit, characters it takes, problem) for the text behind a number; ("", 0, "") where a sentence goes on."""
    lead = len(rest) - len(rest.lstrip())
    m = _UNIT_RE.match(rest, lead)
    if not m:
        return "", 0, "" if re.match(r"\s*(?:$|[,.;:)\]]|\()", rest) else "what follows the number"
    if column := _COLUMN_RE.match(rest, lead):
        if re.match(r"\s*[/·⋅*^]", rest[column.end():]):
            return "", 0, "the unit"
        unit = {"inch": "in"}.get(column[1], column[1])
        return (f"{unit}Hg" if column[2] else f"{unit}H2O"), column.end(), ""
    if _COLUMN_OF_RE.match(rest, lead):
        return "", 0, "whether this is a length or a pressure"
    text, end = m.group(0), m.end()
    word = re.match(r"[A-Za-z]+(?![\w^/·⋅*%°²³⁻(])", rest[lead:])
    if word and (word.group(0) in _WORDS or word.group(0).lower() in _COUNTED):  # "2 A" is a current, "2 a" is not
        return "", 0, ""
    if word and word.group(0) == "in":  # five inches, or 300 in the tank
        after = rest[lead + 2:]
        if re.match(r"\s*(?:[,.;)×]|(?:and|or|x|by|long|wide|thick|high|deep)\b)", after):
            return "in", lead + 2, ""
        return "", 0, "" if re.match(r"\s+(?:the|an?|this|these|that|our|all|each|every|both|some|air|water|vacuum|which|order|case)\b", after) else (
            "whether 'in' means inch")
    if word and word.group(0) == "per":
        return "", 0, "the unit"
    unit = tidy_unit(text)
    if not is_unit(unit) and is_unit(unit.lower()) and len(unit) > 3 and unit.isalpha():
        unit = unit.lower()  # Kelvin
    if not is_unit(unit):
        if word and len(word.group(0)) > 2 and (word.group(0).islower() or word.group(0).istitle()):
            return "", 0, ""  # the sentence goes on
        return "", 0, f"the unit '{text}'"
    # "W m^-2 K^-1", "N m": more units behind a space, unless the text goes on ("F = 5 N L = 3 m", "m = 2 kg a day").
    while more := _NEXT_RE.match(rest, end):
        joined, follows = f"{unit} {tidy_unit(more.group(1))}", more.group(1)
        per_kelvin = follows in ("K", "°C") and re.match(r"[kMGmu]?[JW]/", unit)  # W/m K is W/(m K)
        if not re.search(r"[\d⁻²³]", follows) and not per_kelvin and not (follows in ("m", "s", "h", "K") and re.search(r"(?:^|[ ·])[kMGmµu]?(?:N|Pa|W|A|V|kg|J|ohm|C)$", unit)):
            break
        if follows in _WORDS or not is_unit(joined):
            break
        unit, end = joined, more.end()
    # "m 2" and "m s −2" are how raised numbers often come out of a PDF.
    if re.match(rf"[\w(/^*·⋅{{%°√]|\s*[/·⋅*^]|(?: [A-Za-zµΩ°]{{1,3}})? [{_MINUS}]\d(?!\w)| \d(?![\d.]*\w)", rest[end:]):
        return "", 0, f"the unit '{(text + rest[end:]).split(',')[0].strip()[:30]}'"
    return unit, end, ""


def quantities(line: str) -> Iterator[Quantity]:
    """Every "name = number unit" of the line. "T = 2*pi*sqrt(m/k)" and "f = 1/T" are formulas and give nothing."""
    for head in _NAME_RE.finditer(line):
        m = _MANTISSA_RE.match(line, head.end()) or _BRACKET_RE.match(line, head.end())
        if not m:
            # "b = (20, 25) mm" is no value that can be used, but it is one that the paper states.
            if (numbers := _ONLY_NUMBERS_RE.match(line, head.end())) and not _FORMULA_RE.match(line, numbers.end()) and not _MORE_RE.match(line, numbers.end()):
                shown = line[head.start():numbers.end() + 20].strip()
                yield Quantity(head.group(1), 0.0, "", shown, head.start(), numbers.end(), "the number in brackets")
            continue
        sign, digits, end, problem = m.group(1), m.group(2), m.end(), ""
        spaced = " " in digits
        power = _POWER_RE.match(line, end)
        exponent = next((g for g in power.groups() if g), "") if power else ""
        end = power.end() if power else end
        if spread := _SPREAD_RE.match(line, end):
            end = spread.end()
        rest = line[end:]
        one_over = re.match(r"\s*1\s?/", rest)  # k = 0.5 1/s
        unit, taken = "", 0
        if _FORMULA_RE.match(rest) and not re.match(r"\s+\(", rest) and not re.match(r"\s*[A-Za-z]+\(", rest):
            continue
        if re.match(r"\s*[A-Za-z]\w*\(", rest):
            continue  # 3 sin(x)
        if _MORE_RE.match(rest) and not one_over:
            problem = "what follows the number"
        else:
            unit, taken, problem = _unit_at(rest)
            if not unit and (letter := re.match(r"\s*([b-zB-Z])(?![\w%°])", rest)) and not is_unit(letter.group(1)):
                continue  # y = 3 k
        if spaced and not problem and not unit and not re.match(rf"\s*(?:[,.;)]|(?:{'|'.join(sorted(_COUNTED))})\b)", rest):
            problem = "whether these are one number or two"  # 12 500 at the end of a line of a table
        if unit in ("degC", "degF") and re.match(r"(?:d|D|[Dd]elta_?)[TtΘθ]", head.group(1)):
            unit = "K" if unit == "degC" else "delta_degF"  # a difference of 10 °C is 10 K, not 283 K
        stop = end + taken
        shown = line[head.start():stop if not problem else min(len(line), stop + 20)].strip()
        yield Quantity(head.group(1), number(sign, digits, exponent), unit, shown, head.start(), stop, problem)


def letters_of_paper(text: str, names: Any) -> dict[str, Any]:
    """The names in the equation that the parser would read as something else, although they are quantities of the paper: the
    current I, Young's modulus E, the eccentricity e or the ratio gamma. names are the quantities that the paper gives."""
    import sympy as sp

    from tribos.axiom.safe_expr import SAFE_NAMES, quantity_letters

    out: dict[str, Any] = dict(quantity_letters(text))
    for name in {str(n) for n in names} & set(SAFE_NAMES) - {"pi"}:
        if name == "e":  # e^(-t/T) has Euler's number as its base, 1 - e^2 an eccentricity
            other = re.search(r"(?<!\w)e\s*(?:\^|\*\*)\s*(?!\d+(?![\w.]))", text)
        else:
            other = name not in ("E", "I") and re.search(rf"(?<!\w){name}\(", text)  # a function that is called
        if not other:
            out[name] = sp.Symbol(name)
    return out


__all__ = ["Quantity", "is_unit", "letters_of_paper", "number", "quantities", "tidy_unit"]
