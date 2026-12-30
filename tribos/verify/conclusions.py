r"""Conclusions in words that contradict the working beside them.

Equations are re-evaluated by math_claims; the sentence that states the result in words was not compared with anything:
"$F = ma = 6$ N. Therefore, the force is 60 N." passed. Four checks, all on what the answer itself says:

- `value_conflicts`: the value of a concluding sentence that no equation of the answer ends in;
- `number_conflicts`: the same for a named quantity without a unit (an efficiency, a Reynolds number);
- `list_conflicts`: a value in the list of results at the end that the answer above it does not give;
- `phase_conflicts`: "the current lags the voltage" in a circuit the same answer calls capacitive (or works out to be).

A value can come from a step that was not written down, so a conflict is called false only where nothing else explains it (a
slipped power of ten, a flipped sign, another value for the same named quantity). Otherwise it is left open, which is enough to
keep the answer from being reported as fully checked."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .digit_groups import join_digit_groups
from .stated_units import dimensions, unit_expr
from .statements import listed_results

FALSE, OPEN = "failed", "inconclusive"
Segment = tuple[int, str, bool]

_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)"
_POWER = r"(?:\s*(?:\\times|\\cdot|×|\*)\s*10\^\{?([-+]?\d+)\}?|[eE]([-+]?\d+))?"
_UNIT = r"[A-Za-zµμΩ°][A-Za-zµμΩ°0-9²³/*·^()\-]*"
_VALUE_UNIT = re.compile(rf"(?<![\w.^])({_NUMBER}){_POWER}\s*({_UNIT})")
_MARKUP = re.compile(r"\\rm(?![A-Za-z])|\*\*|\$|\\[()\[\]]|\\(?:left|right|quad|qquad)(?![A-Za-z])|\\[,;:! ]|~")
_UPRIGHT = re.compile(r"\\(?:text|mathrm|textrm|boxed|operatorname)\s*\{([^{}]*)\}")
_SENTENCE_END = re.compile(r"(?<=[.!?:])\s+(?=[A-Z$\\*#])|\n+")
_CONCLUDES = re.compile(r"(?i)^\W*(?:therefore|thus|hence|so|consequently|finally|in conclusion|wait|(?:the\s+)?(?:final\s+)?answer)\b")
_STATES = re.compile(rf"(?i)\b(?:is|are|equals|be|answer:?)\s+(?:then\s+|about\s+|approximately\s+|roughly\s+)?({_NUMBER}{_POWER}\s*{_UNIT})")
# The value of something else than the quantity worked out: a share, a total, a margin, a condition.
_OTHER_QUANTITY = re.compile(
    r"(?i)\b(?:per|each|every|both|total|combined|sum|twice|double|half|times|remaining|left|allowable|safe|difference|if|would|"
    r"not|never|instead|unlike|without|other|another|additional|extra|more|less|than|at least|at most|limit|rated)\b")
_UNSIGNED = re.compile(r"(?i)\b(?:magnitude|size|absolute|opposite|reaction|toward\w*|direction|upward\w*|downward\w*|left|right)\b")
# Words that Pint also reads as units (inch, year, technical atmosphere, ...).
_WORDS = {"in", "a", "at", "as", "are", "is", "and", "or", "for", "of", "to", "the", "with", "on", "by", "per", "so", "if", "which",
          "min", "times", "point", "count", "degree"}
_NAMES = {
    "force": "F", "energy": "E", "work": "W", "power": "P", "pressure": "p", "speed": "v", "velocity": "v", "acceleration": "a",
    "current": "I", "voltage": "V", "resistance": "R", "mass": "m", "time": "t", "temperature": "T", "charge": "Q", "stress": "sigma",
    "distance": "d", "momentum": "p", "torque": "tau", "frequency": "f", "volume": "V", "area": "A",
}
# Quantities without a unit, with the symbols they are written with.
_PURE = {
    "efficiency": ("eta", "e"), "probability": ("P", "p"), "strain": ("varepsilon", "epsilon"), "power factor": ("cosphi", "cosvarphi", "PF", "pf"),
    "factor of safety": ("n", "N", "SF", "FS", "FOS"), "safety factor": ("n", "N", "SF", "FS", "FOS"), "refractive index": ("n",),
    "friction factor": ("f",), "coefficient of friction": ("mu",), "coefficient of performance": ("COP",), "reynolds number": ("Re",),
    "mach number": ("M", "Ma"), "biot number": ("Bi",), "nusselt number": ("Nu",), "prandtl number": ("Pr",), "froude number": ("Fr",),
}
_STATES_PURE = re.compile(
    rf"(?i)\bthe\s+(?:resulting\s+|required\s+|overall\s+)?({'|'.join(_PURE)})\s+(?:is|equals)\s+(?:then\s+|about\s+|approximately\s+|"
    rf"roughly\s+)?({_NUMBER}){_POWER}\s*(\\?%)?\s*(?=[.,;:!]?\s*$)")
_PURE_END = re.compile(rf"({_NUMBER}){_POWER}\s*(\\?%)?")


@dataclass(frozen=True)
class _Value:
    number: float  # in base units
    dims: Any
    text: str
    signed: str  # the sign as written: "", "+" or "-"
    head: str = ""
    position: int = -1


def _plain(text: str) -> str:
    text = join_digit_groups(text)
    for _ in range(2):  # \boxed{6\,\text{N}}
        text = _UPRIGHT.sub(r"\1", text)
    return _MARKUP.sub(" ", text).replace("−", "-").replace("{-}", "-")


def _read(found: re.Match[str], first: int = 1) -> _Value | None:
    number, tex_power, e_power, unit = (found[first + k] for k in range(4))
    unit = unit.rstrip(".-(*^/")
    if unit.count(")") > unit.count("("):
        unit = unit.rstrip(")")
    if not unit or unit.lower() in _WORDS:
        return None
    size = unit_expr(unit)
    parts = dimensions(size) if size is not None else None
    if parts is None or parts[1] == 1:
        return None
    value = float(number) * 10.0 ** int(tex_power or e_power or 0) * float(parts[0])
    return _Value(value, parts[1], found[0].strip(), number[0] if number[0] in "+-" else "")


def _results(text: str, segments: Iterable[Segment]) -> list[_Value]:
    """The value each equation of the answer ends in, with its unit inside the formula or right after it."""
    out = []
    for pos, body, _table in segments:
        close = text.find(body, pos) + len(body)
        after = re.match(r"(?:\$+|\\[)\]])?\s*([^\s$,;]{1,16})", text[close:close + 24])
        parts = re.split(r"\\approx|≈|\\simeq|=", body)
        if len(parts) < 2:
            continue
        end = _plain(parts[-1]).strip(" .,;")
        found = _VALUE_UNIT.fullmatch(end) or _VALUE_UNIT.match(f"{end} {after[1]}" if after else end)
        value = _read(found) if found else None
        if value is not None:
            head = re.sub(r"[\\{}\s$&]", "", parts[0])
            out.append(_Value(value.number, value.dims, value.text, value.signed, head, pos))
    return out


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 0.01 * max(abs(a), abs(b))


def _names_it(sentence: str, head: str) -> bool:
    """"the force is" for the symbol F of the equation, with no word that makes it another force."""
    found = re.search(r"(?i)\bthe\s+(?:resulting\s+|required\s+)?([a-z]+)\s+(?:is|equals)\b", sentence)
    return found is not None and _NAMES.get(found[1].lower()) == re.split(r"[_(]", head)[0]


def value_conflicts(text: str, segments: Iterable[Segment], question: str = "") -> list[dict[str, Any]]:
    """[{"statement", "reason", "status", "position"}] for each concluding value that the working does not end in."""
    results = _results(text, segments)
    if not results:
        return []
    given = [v for m in _VALUE_UNIT.finditer(_plain(question)) if (v := _read(m)) is not None]
    out = []
    start = 0
    for end in [*(m.end() for m in _SENTENCE_END.finditer(text)), len(text)]:
        raw, begin = text[start:end], start
        start = end
        sentence = " ".join(_plain(raw).split())
        if not _CONCLUDES.match(sentence) or "=" in sentence or "|" in sentence:
            continue
        stated = [v for m in _VALUE_UNIT.finditer(sentence) if (v := _read(m)) is not None]
        found = _STATES.search(sentence)
        inner = _VALUE_UNIT.match(found[1]) if found else None
        value = _read(inner) if inner else None
        if value is None or len(stated) != 1 or value.number == 0:
            continue
        # Any number of the same kind elsewhere in the answer or the question explains it.
        alike = [r for r in results if r.dims == value.dims]
        elsewhere = [v for m in _VALUE_UNIT.finditer(_plain(text[:begin] + "\n" + text[end:])) if (v := _read(m)) is not None]
        known = [v for v in (*alike, *elsewhere, *given) if v.dims == value.dims]
        if not alike or any(_same(v.number, value.number) for v in known):
            continue
        last = alike[-1]
        item = {"statement": sentence[:200], "position": begin}
        if any(_same(abs(v.number), abs(value.number)) for v in known):
            if value.signed != "+" or _UNSIGNED.search(sentence):
                continue  # "the force is 20 N" for F = -20 N gives its size
            out.append({**item, "status": FALSE, "reason": f"the sentence says {value.text}, the working gives {last.text}"})
            continue
        ratio = math.log10(abs(value.number / last.number)) if last.number else 0.5
        slipped = round(ratio) != 0 and abs(ratio - round(ratio)) < 0.002
        only = len({round(v.number, 12) for v in alike}) == 1
        false = only and not _OTHER_QUANTITY.search(sentence) and (slipped or _names_it(sentence, last.head))
        out.append({**item, "status": FALSE if false else OPEN, "reason": (
            f"the sentence says {value.text}, the working gives {last.text}" if false
            else f"{value.text} is not the result of any equation in the answer")})
    return out


def _pure(found: re.Match[str], first: int) -> float:
    number, tex_power, e_power, percent = (found[first + k] for k in range(4))
    return float(number) * 10.0 ** int(tex_power or e_power or 0) * (0.01 if percent else 1.0)


# Units that Pint does not count as a dimension, by what a list and a text write for them.
_BARE_UNITS = (("%", r"\\?%|percent"), ("deg", r"\^?\s*\{?\s*\\circ\s*\}?(?!\s*\\?(?:text|mathrm|rm)?\s*\{?\s*[CF]\b)|°(?!\s*[CF])|deg(?:rees?)?\b"), ("dB", r"dB\b"))
_NUMBERS = re.compile(rf"(?<![\w.])({_NUMBER}){_POWER}")
# "d = 0.04947" and 49.5 mm, 0.3517 and 35.17 %: a number of the working whose unit is not written.
_MULTIPLES = (*(10.0 ** (3 * k) for k in range(-4, 5)), 100.0, 0.01, 10.0, 0.1)


def _written(text: str) -> list[tuple[float, float, str]]:
    """(value, half a unit of its last digit, what follows) for each number of a text, without its unit."""
    out = []
    for m in _NUMBERS.finditer(text):
        scale = 10.0 ** int(m[2] or m[3] or 0)
        out.append((abs(float(m[1])) * scale, 0.5 * 10.0 ** -len(m[1].partition(".")[2]) * scale, text[m.end():m.end() + 24]))
    return out


def _gives(value: float, half: float, stated: float, stated_half: float) -> bool:
    """Whether a value of the working is the stated one, up to the rounding of the two. One digit rounds to nearly anything."""
    allowed = max(stated_half, half if half <= 0.006 * value else 0.0)
    return abs(value - stated) <= 1.02 * allowed + 1e-9 * stated


def _bare_unit(after: str) -> str:
    return next((name for name, pattern in _BARE_UNITS if re.match(rf"\s*(?:{pattern})", after)), "")


def _unit_name(after: str) -> str:
    found = re.match(rf"\s*({_UNIT}|\^?\s*\{{?\s*\\circ\s*\}}?\s*[CF]|°\s*[CF])", after)
    return re.sub(r"[\s{}^\\]|circ|°|[.()-]+$", "", found[1]) if found else ""


def listed_values(text: str) -> dict[str, float]:
    """The value of each part in the list at the end, in base units; the parts whose unit is not read are left out."""
    read = {item.part: _VALUE_UNIT.search(_plain(item.text)) for item in listed_results(text)}
    return {part: value.number for part, found in read.items() if found and (value := _read(found)) is not None}


def list_conflicts(text: str, question: str = "") -> list[dict[str, Any]]:
    """Each value of the list "(a) = 20.67 kN" at the end that no number of the answer above it gives, in any multiple of its unit.
    It is false where the answer has another value of the same kind for that part, and open where it has none."""
    listed = listed_results(text)
    if not listed:
        return []
    above = _plain(text[:listed[0].position])
    numbers = _written(above)
    known = numbers + _written(_plain(question))
    values = [v for m in _VALUE_UNIT.finditer(above) if (v := _read(m)) is not None]
    out = []
    for item in listed:
        stated = _plain(item.text)
        found = _written(stated)
        if len(found) != 1 or not found[0][0]:
            continue
        number, half, after = found[0]
        unit = _VALUE_UNIT.search(stated)
        read = _read(unit) if unit else None
        bare = _bare_unit(after)
        size = abs(read.number) / number if read is not None else 1.0  # of the unit
        if any(_gives(value * scale, other * scale, number, half) for value, other, rest in known
               for scale in ((1.0,) if re.match(r"\s*[A-Za-zµΩ]", rest) else _MULTIPLES)):
            continue
        same_kind = [v for v in values if read is not None and v.dims == read.dims]
        if any(_gives(abs(v.number) / size, _written(v.text)[0][1] * abs(v.number) / (_written(v.text)[0][0] or 1.0) / size, number, half) for v in same_kind):
            continue
        if bare == "deg" and any(_gives(value * 180 / math.pi, other * 180 / math.pi, number, half) for value, other, _rest in numbers):
            continue
        alike = [v.text for v in same_kind if 0.5 <= abs(v.number / read.number) <= 2]  # type: ignore[union-attr]
        alike += [f"{value:g} {bare}" for value, _half, rest in numbers if bare and _bare_unit(rest) == bare and 0.5 <= value / number <= 2]
        name = _unit_name(after)  # a unit that is also a word (min, A) or that Pint does not read
        alike += [f"{value:g} {name}" for value, _half, rest in numbers if name and _unit_name(rest) == name and 0.5 <= value / number <= 2]
        said = f"the list at the end gives {item.text} for part ({item.part}), and no value of the answer is that"
        out.append({"statement": f"({item.part}) = {item.text}", "position": item.position, "status": FALSE if alike else OPEN,
                    "reason": said + (f"; the working gives {alike[-1]}" if alike else "")})
    return out


def number_conflicts(text: str, segments: Iterable[Segment], question: str = "") -> list[dict[str, Any]]:
    """The same for a named quantity without a unit: "$\\eta = 0.42$. Therefore, the efficiency is 0.24." Only a value that
    stands nowhere else in the answer or the question, as a number or as a percentage, contradicts the working."""
    ends: list[tuple[str, float]] = []
    for _pos, body, _table in segments:
        parts = re.split(r"\\approx|≈|\\simeq|=", body)
        found = _PURE_END.fullmatch(_plain(parts[-1]).strip(" .,;")) if len(parts) > 1 else None
        if found:
            ends.append((re.split(r"[_(]", re.sub(r"[\\{}\s$&]", "", parts[0]))[0], _pure(found, 1)))
    out: list[dict[str, Any]] = []
    start = 0
    for end in [*(m.end() for m in _SENTENCE_END.finditer(text)), len(text)] if ends else []:
        raw, begin = text[start:end], start
        start = end
        sentence = " ".join(_plain(raw).split())
        stated = _STATES_PURE.search(sentence) if _CONCLUDES.match(sentence) and "=" not in sentence and "|" not in sentence else None
        if stated is None or _OTHER_QUANTITY.search(sentence):
            continue
        value = _pure(stated, 2)
        alike = [v for head, v in ends if head in _PURE[stated[1].lower()]]
        rest = _plain(text[:begin] + "\n" + text[end:] + "\n" + question)
        known = [*(v for _h, v in ends), *(float(m[0]) for m in re.finditer(r"(?<![\w.])\d+\.?\d*", rest))]
        if not alike or len({round(v, 12) for v in alike}) != 1 or not value:
            continue
        # Half a unit of the last written digit: 0.42 for 0.4238.
        digits = stated[2].partition(".")[2]
        margin = 0.51 * abs(value / float(stated[2])) * 10.0 ** -len(digits) if float(stated[2]) else 0.0
        if any(abs(k * scale - value) <= max(margin, 0.01 * abs(value)) for k in known for scale in (1.0, 0.01, 100.0)):
            continue
        out.append({"statement": sentence[:200], "position": begin, "status": FALSE,
                    "reason": f"the sentence says {stated[2]}{'%' if stated[5] else ''}, the working gives {alike[-1]:.6g}"})
    return out


_KIND = re.compile(
    r"(?i)\b(?:circuit|load|network|impedance)\s+is\s+(?:\w+\s+){0,2}?(capacitive|inductive)\b"
    r"|\b(?:net|overall|predominantly|mainly)\s+(capacitive|inductive)\b"
    r"|\b(capacitive|inductive)\s+(?:circuit|load|network|impedance)\b"
    r"|\b(capacitive|inductive)\s+reactance\s+(?:dominates|is\s+(?:larger|greater|dominant))")
_LEAD_LAG = re.compile(
    r"(?i)\b(current|voltage)\s+(?:phasor\s+)?(?:therefore\s+|thus\s+|also\s+)?(lags|leads)\s+(?:behind\s+)?(?:the\s+)?"
    r"(?:(?:source|supply|applied|driving|line|total)\s+)?(current|voltage)\b")
# One element's own current or voltage, a general rule, or another case.
_OTHER_CASE = re.compile(r"(?i)\b(?:across|through|inductor|capacitor|purely|pure|ideal|if|when|whenever|would|not|never|whereas|"
                         r"above|convention)\b|n't\b")
_REACTANCE = re.compile(rf"X_\{{?([LC])\}}?\s*=[^$]*?({_NUMBER})\s*(?:\\,|\\;|\\ |\s)*(?:\\(?:text|mathrm)\s*\{{\s*)?(?:\\Omega|Ω|ohm)")


def _circuit_kind(question: str, text: str) -> str:
    said = {next(g for g in m.groups() if g).lower() for m in _KIND.finditer(text)}
    if len(said) == 1:
        return said.pop()
    both = f"{question} {text}".lower()
    if said or "parallel" in both or "series" not in both:
        return ""
    values: dict[str, set[float]] = {"L": set(), "C": set()}
    for m in _REACTANCE.finditer(text):
        values[m[1]].add(abs(float(m[2])))
    if len(values["L"]) != 1 or len(values["C"]) != 1:
        return ""
    of_l, of_c = values["L"].pop(), values["C"].pop()
    return "" if _same(of_l, of_c) else "inductive" if of_l > of_c else "capacitive"


def phase_conflicts(text: str, question: str = "") -> list[dict[str, Any]]:
    """Sentences that have the current lag in a capacitive circuit, or lead in an inductive one."""
    if not _LEAD_LAG.search(text or ""):
        return []
    kind = _circuit_kind(question, text)
    if not kind:
        return []
    out = []
    start = 0
    for end in [*(m.end() for m in _SENTENCE_END.finditer(text)), len(text)]:
        sentence, begin = text[start:end], start
        start = end
        for m in _LEAD_LAG.finditer(sentence):
            if m[1].lower() == m[3].lower() or _OTHER_CASE.search(sentence):
                continue
            current_leads = (m[1].lower() == "current") == (m[2].lower() == "leads")
            if current_leads != (kind == "capacitive"):
                out.append({"statement": m[0], "position": begin + m.start(), "status": FALSE, "reason": (
                    f"the circuit is {kind}, so the current {'leads' if kind == 'capacitive' else 'lags'} the voltage")})
    return out
