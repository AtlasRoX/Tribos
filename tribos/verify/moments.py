"""Names whose value changes with time: a value stated for one belongs to an instant, not to the whole answer.

"The integration stops at y = 0; at t = 2.068 s the height is y = 25.218 m" gives y at two instants. Read as one constant,
the second value looks like a contradiction of the first.
"""

from __future__ import annotations

import re

_GREEK = (r"\\(?:var)?(?:alpha|beta|gamma|delta|epsilon|zeta|eta|theta|kappa|lambda|mu|nu|xi|rho|sigma|tau|phi|chi|psi|omega|"
          r"Gamma|Delta|Theta|Lambda|Xi|Sigma|Phi|Psi|Omega)(?![A-Za-z])")
_NAME = r"(?:" + _GREEK + r"|[A-Za-z])(?:_(?:\{[A-Za-z0-9]+\}|[A-Za-z0-9]))?"
# \dot y, \ddot{x}, \dot{v}_x, \dot{v_x}
_DOT_RE = re.compile(r"\\d{1,2}ot\s*(?:\{\s*(" + _NAME + r")\s*\}|(" + _GREEK + r"|[A-Za-z]))(_(?:\{[A-Za-z0-9]+\}|[A-Za-z0-9]))?")
# dy/dt, \frac{dv_x}{dt}, \frac{d^2 y}{dt^2}
_RATE_RE = re.compile(r"(?<![A-Za-z\\])(?:\\mathrm\{d\}|d)(?:\^\{?2\}?)?\s*(" + _NAME + r")\s*\}?\s*(?:/|\{)\s*(?:\\mathrm\{d\}|d)\s*t(?![A-Za-z])")
# y(t), v_x(0)
_CALL_RE = re.compile(r"(?<![A-Za-z\\_])(" + _NAME + r")\s*\(\s*(?:t|0)\s*\)")
# "The ground is at y = 0": a place on an axis, not the value of the coordinate.
_PLACE_RE = re.compile(r"(?i)\b(?:is|are|lies?|sits?|located|placed|fixed|mounted)\s+at\s+(?:a\s+(?:height|position|distance)\s+)?\$?\s*([xyz])\s*=")
# A dot over these is a flow rate (mass flow, heat flow, power), not the rate of a quantity the answer also states.
_FLOWS = frozenset("mnqQWVHES")
_TIME_RE = re.compile(r"(?<![A-Za-z\\_])t(?:_(?:\{[^{}]*\}|[A-Za-z0-9]))?\s*(?:=|\\approx|≈)\s*(\d+(?:\.\d+)?)")
_AT_TIME_RE = re.compile(r"(?i)\b(?:at|when)\s+(?:time\s+)?[\s$(\\]*" + _TIME_RE.pattern)
_SENTENCE_END_RE = re.compile(r"[.!?;](?=\s)|\n\s*\n")


def plain_name(name: str) -> str:
    """"v_{x}" and "v_x" are one name, and so are "\\omega" and "omega"."""
    return re.sub(r"[{}\s\\]", "", name)


def places(question: str) -> set[str]:
    """Coordinates for which the question states a place ("the ground is at y = 0")."""
    return {m.group(1) for m in _PLACE_RE.finditer(question or "")}


def changing_names(*texts: str) -> set[str]:
    """Names that a text differentiates with respect to time or writes as a function of time."""
    found: set[str] = set()
    for text in texts:
        for m in _DOT_RE.finditer(text or ""):
            name = plain_name((m.group(1) or m.group(2)) + (m.group(3) or ""))
            if name.split("_")[0] not in _FLOWS:
                found.add(name)
        found.update(plain_name(m.group(1)) for pattern in (_RATE_RE, _CALL_RE) for m in pattern.finditer(text or ""))
    return found - {"t", "d"}


def event_times(text: str) -> set[float]:
    """The times at which a text says something happens: "at t = 2.068 s". A bare "t = 300 s" is a duration or a given."""
    return {float(m.group(1)) for m in _AT_TIME_RE.finditer(text or "")}


def instant(before: str, after: str) -> float | None:
    """The time the sentence gives for a value: "at t = 2 s, y = 5 m" or "y = 5 m at t = 2 s"."""
    stated = _TIME_RE.findall(_SENTENCE_END_RE.split(before or "")[-1])
    if stated:
        return float(stated[-1])
    follows = re.match(r"[\s$)\\]*(?:at|when)\s+(?:time\s+)?[\s$(\\]*" + _TIME_RE.pattern, after or "")
    return float(follows.group(1)) if follows else None
