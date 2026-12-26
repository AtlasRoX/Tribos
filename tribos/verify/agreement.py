r"""Sentences that claim two results agree while the answer itself gives different values.

"This agrees with an RK45 integration, which gives $x(1) = -0.0190$ m", below "$x(1) = \dots = -5.54\times10^{-4}$ m". The
second value came from a run of another system. It matched that run's output, so nothing else reported it."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from .digit_groups import join_digit_groups

_AGREES = re.compile(r"(?i)\b(?:agree(?:s|ing|ment)?|match(?:es|ing)?|coincides?|consistent with|confirm(?:s|ed|ing)?|"
                     r"in line with|verif(?:y|ies|ied))\b")
_DENIED = re.compile(r"(?i)\b(?:not|never|no|cannot|disagree\w*|unlike|instead of|differ\w*|contradict\w*|fail(?:s|ed)?)\b|n't\b")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z$\\*#])|\n\s*\n")
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)"
_VALUE = re.compile(rf"({_NUMBER})(?:(?:\\times|\\cdot|×|\*)10\^\{{?([-+]?\d+)\}}?)?")
_POINT = re.compile(rf"([A-Za-z]\w*(?:_\{{\w+\}})?'*)\(({_NUMBER})\)")
_WORD = re.compile(r"\\(?:text|mathrm|textrm|operatorname)\s*\{[^{}]*\}")
_SPACE = re.compile(r"\\[,;:! ]|\\(?:left|right|quad|qquad)(?![A-Za-z])|[\s~$]")
# Methods that only approximate each other may be said to agree. A tenth apart is no agreement by any reading.
TOLERANCE = 0.1


def _point_value(body: str) -> tuple[str, float, str] | None:
    """("x(1)", value, text) of "x(1) = ... = -5.54\\times10^{-4} m": a named point and the number its chain ends in."""
    text = _SPACE.sub("", _WORD.sub("", join_digit_groups(body))).replace("−", "-").replace("{-}", "-").rstrip(".,;:")
    parts = re.split(r"\\approx|≈|\\simeq|=", text)
    point = _POINT.fullmatch(parts[0].lstrip("&"))
    value = _VALUE.fullmatch(re.sub(r"(?<=\d)[A-Za-z/]{1,6}$", "", parts[-1])) if point and len(parts) > 1 else None
    if point is None or value is None:
        return None
    number = float(value[1]) * 10.0 ** int(value[2] or 0)
    return f"{point[1]}({float(point[2]):g})", number, body.strip()


def _apart(a: float, b: float) -> bool:
    size = max(abs(a), abs(b))
    if abs(a - b) <= TOLERANCE * size:
        return False
    if a * b > 0:
        power = math.log10(abs(a / b)) / 3
        if round(power) and abs(power - round(power)) < 0.015:
            return False  # the same quantity in m and in mm
    return True


def false_agreements(text: str, segments: Iterable[tuple[int, str, bool]]) -> list[dict[str, Any]]:
    """[{"statement", "reason", "position"}] for each value said to agree that differs from every other value the answer
    gives at the same point."""
    values = [(pos, *found) for pos, body, _table in segments if (found := _point_value(body))]
    if len(values) < 2:
        return []
    out: list[dict[str, Any]] = []
    start = 0
    for end in [*(m.end() for m in _SENTENCE_END.finditer(text)), len(text)]:
        sentence = text[start:end]
        inside = [v for v in values if start <= v[0] < end]
        if inside and _AGREES.search(sentence) and not _DENIED.search(sentence):
            for pos, name, number, body in inside:
                others = [v[2] for v in values if v[1] == name and v[0] != pos]
                if others and all(_apart(number, other) for other in others):
                    out.append({"statement": body, "position": pos, "reason": (
                        f"the sentence says the results agree, but {name} is {number:g} here and {others[0]:g} elsewhere "
                        "in the answer")})
        start = end
    return out
