r"""What the values of an answer are said to be, read in one place for the checks.

math_claims, units_audit and the verifier each compare the numbers of an answer with something. Before that they have to know what
a number is: "(b) = 0.0144 mV/N" is the result of part (b) and no quantity b, and in "from $X = 0$ at $t = 0$ to the final
conversion $X = 0.9$" the 0 is where X starts. Each check used its own patterns for this and made its own mistakes. Here are the
readings that they share:

- `listed_results`: the list of results that ends an answer, with the part, the value and the unit of each line;
- `as_read`: the text without the words that look like a quantity, the label of such a line and the "4 degrees" of freedom;
- `role_of_value`: whether a value is called the first, last, largest, smallest, mean or steady one."""

from __future__ import annotations

import re
from dataclasses import dataclass

_LABEL = r"\((?:[a-z]|[ivx]{1,4}|\d{1,2})\)"
_LABEL_AS_NAME_RE = re.compile(rf"(?m)^([ \t]*(?:[-*•]\s+)?\**\$?)({_LABEL}\**\s*=)(?=\s*\$?\s*[-−+]?\d)")
_FREEDOM_RE = re.compile(r"\bdegrees?[ \t]+of[ \t]+freedom\b", re.I)
# "(a) = 20.67 kN", "- **(b)** d = 47.9 mm", "(c) efficiency: 35.17 %": one label and one value on a line.
_LISTED_RE = re.compile(rf"^[ \t]*(?:[-*•]\s+)?\**\$?({_LABEL})\**\s*(?:[^=≈:|\d]{{0,60}}(?:_\{{?\w{{1,8}}\}}?)?[^=≈:|\d]{{0,20}})?(?:=|≈|:|\\approx)\s*(?P<value>.*)$")
_NUMBER_RE = re.compile(r"[-−+]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*(?:\\times|×|\\cdot|·)\s*10\s*\^?\s*\{?\s*[-−+]?\d+\}?|[eE][-+]?\d+)?")


@dataclass(frozen=True)
class Listed:
    part: str  # "a"
    text: str  # the value as written, with its unit
    number: str
    position: int  # of the line
    end: int


def as_read(text: str) -> str:
    """A list of results writes "(b) = 0.0144 mV/N" for the result of part (b); no quantity b is meant. And "4 degrees of freedom"
    are no angle. Both become blanks, so that every position stays."""
    text = _LABEL_AS_NAME_RE.sub(lambda m: m[1] + " " * len(m[2]), text or "")
    return _FREEDOM_RE.sub(lambda m: " " * len(m[0]), text)


def listed_results(text: str) -> list[Listed]:
    """The lines of the list that ends an answer, one value for each part; [] for an answer without such a list."""
    found: list[Listed] = []
    end = len(text or "")
    for line in reversed((text or "").splitlines(keepends=True)):
        start = end - len(line)
        if line.strip():
            listed = _LISTED_RE.match(line.rstrip())
            numbers = list(_NUMBER_RE.finditer(re.sub(r"\^\{?[-−+]?\d+\}?", lambda m: " " * len(m[0]), listed["value"]))) if listed else []
            if listed is None or len(numbers) != 1 or "=" in listed["value"] or "≈" in listed["value"]:
                if re.search(r"\w", line):
                    break
            else:
                found.append(Listed(listed[1].strip("()"), listed["value"].strip(" $*.;,"), numbers[0][0], start, end))
        end = start
    labels = [f.part for f in found]
    return found[::-1] if len(found) > 1 and len(set(labels)) == len(labels) else []


_ROLES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("equilibrium", re.compile(r"\b(?:steady[\s\-]*state|equilibri(?:um|a)|fixed\s+point)\b", re.I)),
    ("final", re.compile(r"\b(?:final(?:ly)?|at\s+the\s+end|end\s+of|ends?\b|ended|settles?\s+(?:at|to)|after\s+the\s+run)\b", re.I)),
    ("initial", re.compile(r"\b(?:initial(?:ly)?|starts?\s+(?:at|from)|starting|at\s+\$?t\s*=\s*0\b)", re.I)),
    ("max", re.compile(r"\b(?:peak|peaks|maximum|max|highest|largest)\b", re.I)),
    ("min", re.compile(r"\b(?:minimum|min|lowest|smallest|trough)\b", re.I)),
    ("mean", re.compile(r"\b(?:mean|average|averaged)\b", re.I)),
)
_ANOTHER_VALUE_RE = re.compile(r"(?:=|≈|\\approx|\bis|\bat|\bto|\bof)\s*\$?\s*[-−+]?\d")


# The "min" of "1.39 min", "3 L/min" and "the time in min" is a minute, not a minimum.
_MINUTES_RE = re.compile(r"(?:\d[\s\\,;~$*]*(?:\\(?:text|mathrm|textrm|mbox|rm)\s*\{?[\s\\,~]*)?|/\s*|\b(?:per|in)\s+)min\b(?!\s*\()")


def without_minutes(text: str) -> str:
    """The text with every "min" that means minutes blanked out; all other characters keep their place."""
    return _MINUTES_RE.sub(lambda m: " " * len(m.group(0)), text)


def role_of_value(before: str, after: str) -> str:
    """What the words around a value say that it is: "initial", "final", "max", "min", "mean", "equilibrium", or "range" when they
    say nothing. The nearest word decides. A word behind the next value belongs to that one."""
    before, after = without_minutes(before), without_minutes(after)
    best, role = 1e9, "range"
    for name, pattern in _ROLES:
        for m in pattern.finditer(before):
            distance = len(before) - m.end() + (60 if _ANOTHER_VALUE_RE.search(before[m.end():]) else 0)
            if distance < best:
                best, role = distance, name
        m = pattern.search(after)
        if m is not None and not _ANOTHER_VALUE_RE.search(after[:m.start()]) and 1.5 * m.start() < best:
            best, role = 1.5 * m.start(), name
    return role


__all__ = ["Listed", "as_read", "listed_results", "role_of_value", "without_minutes"]
