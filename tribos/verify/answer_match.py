"""
Whether two answers to one question reach the same final result.

Used to compare an answer with an independent solution of the same question (tribos.agents.orchestration.second_solve).
The comparison has three outcomes: the same, different, or undecided. Undecided covers whatever cannot be read reliably
(prose, a formula, a unit given two ways); it is never reported as a disagreement.
"""

from __future__ import annotations

import re

from ..harness.engineering_gates import convert_unit
from .calculator_claims import _plain

_LETTER = re.compile(r"(?i)\banswer\s*(?:is\s*)?[:\-]?\s*\**\s*\(?([A-H])\)?(?![A-Za-z])")
_NUMBER = re.compile(r"(?<![\w.^_])([-+−]?\d+(?:\.\d+)?)(?:e([-+]?\d+))?\s*(%|[A-Za-zµμΩ°][A-Za-zµμΩ°0-9^/*·²³⁴⁻¹()-]*)?")
_FRACTION = re.compile(r"([-−]?)\s*\\[dt]?frac\s*\{\s*(\d+(?:\.\d+)?)\s*\}\s*\{\s*(\d+(?:\.\d+)?)\s*\}")
_YES_NO = re.compile(r"\b(yes|no|true|false)\b", re.I)
REL_TOL = 0.02  # two solutions that round differently on the way


def boxed(text: str) -> str:
    """The content of the last \\boxed{...}, braces balanced; "" when there is none."""
    start = (text or "").rfind("\\boxed")
    if start < 0:
        return ""
    i = text.find("{", start)
    if i < 0:
        return ""
    depth = 0
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i + 1:j].strip()
    return ""


def unboxed(text: str) -> str:
    """The text with each \\boxed{...} replaced by what it holds: the value stays, the claim that it is final goes."""
    out = text or ""
    while (start := out.rfind("\\boxed")) >= 0:
        held = boxed(out)
        whole = re.match(r"\\boxed\s*\{\s*", out[start:])
        end = start + (whole.end() if whole else 0) + len(held)
        close = out.find("}", end)
        if not whole or not held or close < 0:
            break
        out = out[:start] + held + out[close + 1:]
    return out


def _last_line(text: str) -> str:
    lines = [x.strip() for x in (text or "").splitlines() if x.strip()]
    return lines[-1] if lines else ""


def results(text: str) -> list[tuple[str, int, str]]:
    """(digits as written, power of ten, unit) of the results a final statement gives. In "m = 9/13 = 0.692" only the
    last form counts."""
    plain = _FRACTION.sub(lambda m: f" {m.group(1)}{float(m.group(2)) / float(m.group(3)):.10g} " if float(m.group(3)) else m.group(0),
                          text or "")
    plain = _plain(plain).replace("−", "-")
    out = []
    for part in re.split(r"\\qquad|\\quad|[;,]\s|\band\b", plain):
        found = list(_NUMBER.finditer(re.split(r"\\approx|\\simeq|≈|=", part)[-1]))
        if found:
            m = found[0]
            unit = (m.group(3) or "").rstrip("-(*/^·").strip()
            out.append((m.group(1), int(m.group(2) or 0), unit))
    return out


def values(text: str) -> list[tuple[float, str]]:
    """(number, unit) of the results a final statement gives."""
    return [(float(digits) * 10.0 ** power, unit) for digits, power, unit in results(text)]


def _same_value(a: tuple[float, str], b: tuple[float, str]) -> bool | None:
    (x, ux), (y, uy) = a, b
    if ux and uy and ux != uy:
        converted = convert_unit(x, ux, uy)
        if converted is None:
            return True if abs(x - y) <= REL_TOL * max(abs(x), abs(y)) else None
        x = converted
    if abs(x - y) <= REL_TOL * max(abs(x), abs(y)):
        return True
    if x and y and x * y > 0:
        ratio = max(x / y, y / x)
        for ten in (1e2, 1e3, 1e6, 1e9):
            if abs(ratio / ten - 1.0) <= REL_TOL and not (ux and uy):
                return None  # the same digits in another unit, or as a percentage
    return False


def _stated_in(answer: str, second: str) -> bool | None:
    """The comparison for an answer that opens with its result instead of ending with a box."""
    wanted = values(boxed(second) or _last_line(second))
    lead = next((p for p in re.split(r"\n\s*\n", (answer or "").strip()) if p.strip()), "")
    end = boxed(second) or _last_line(second)
    said = [_YES_NO.search(re.sub(r"\\text\s*\{", " ", t)) for t in (lead, end)]
    if not wanted:
        same = {"true": "yes", "false": "no"}
        return same.get(said[0][1].lower(), said[0][1].lower()) == same.get(said[1][1].lower(), said[1][1].lower()) \
            if said[0] and said[1] else None
    plain = _plain(_FRACTION.sub(" ", answer or "")).replace("−", "-")
    stated = [(float(m[1]) * 10.0 ** int(m[2] or 0), (m[3] or "").rstrip("-(*/^·.").strip()) for m in _NUMBER.finditer(plain)]
    if all(any(_same_value(v, s) is True for s in stated) for v in wanted):
        return True
    # A disagreement needs one clear result to disagree with: the same kind of quantity in the opening sentence.
    opening = _plain(_FRACTION.sub(" ", lead)).replace("−", "-")
    kind = [(float(m[1]) * 10.0 ** int(m[2] or 0), (m[3] or "").rstrip("-(*/^·.").strip()) for m in _NUMBER.finditer(opening)]
    value, unit = wanted[0]
    like = [v for v in kind if unit and v[1] and convert_unit(1.0, v[1], unit) is not None]
    if len(wanted) == 1 and like and all(_same_value(wanted[0], v) is False for v in like):
        return False
    return None


def same_answer(first: str, second: str, letters: str = "") -> bool | None:
    """True: the same final result. False: another one. None: undecided. letters: the options of a choose-one question."""
    if letters:
        picked = [[x.upper() for x in _LETTER.findall(t or "") if x.upper() in letters][-1:] for t in (first, second)]
        return picked[0] == picked[1] if picked[0] and picked[1] else None
    if not boxed(first):
        return _stated_in(first, second)
    ends = [boxed(t) or _last_line(t) for t in (first, second)]
    if not all(ends):
        return None
    words = [_YES_NO.search(re.sub(r"\\text\s*\{", " ", e)) for e in ends]
    if words[0] and words[1]:
        said = [{"true": "yes", "false": "no"}.get(w.group(1).lower(), w.group(1).lower()) for w in words if w]
        return said[0] == said[1]
    a, b = (values(e) for e in ends)
    if not a or not b or bool(words[0]) != bool(words[1]):
        return None
    # The shorter statement decides: one solution may add a value the question did not ask for.
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    verdicts = []
    for value in short:
        against = [_same_value(value, other) for other in long]
        verdicts.append(True if True in against else None if None in against else False)
    return True if all(v is True for v in verdicts) else False if False in verdicts else None


def final_result(text: str, letters: str = "") -> str:
    """The final result as written, for display."""
    if letters:
        return next((x.upper() for x in reversed(_LETTER.findall(text or "")) if x.upper() in letters), "")
    return boxed(text) or _last_line(text)


__all__ = ["boxed", "final_result", "results", "same_answer", "unboxed", "values"]
