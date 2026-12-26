"""An effect that the question names but gives no value for, and that the answer quietly leaves out.

"A block slides down a rough incline. What is its speed?" has no friction coefficient. The answer "7.0 m/s", with "for a
frictionless incline" further down, answers another question. The value that is missing belongs in the opening, with the
result as a formula in it; a number for an assumed value may follow. Only friction and drag are covered: for them the
words of the question and of the assumption are clear enough to be sure."""

from __future__ import annotations

import re
from dataclasses import dataclass

_NUMBER = r"\d+(?:\.\d+)?"


@dataclass(frozen=True)
class _Effect:
    missing: str
    named: re.Pattern[str]  # the question has the effect
    excluded: re.Pattern[str]  # the question itself leaves it out
    given: re.Pattern[str]  # the question gives a value for it
    assumed_absent: re.Pattern[str]  # the answer works without it
    acknowledged: re.Pattern[str]  # the opening says so


_EFFECTS = (
    _Effect(
        missing="friction coefficient",
        named=re.compile(r"(?i)\brough\s+(?:[\w°.-]+\s+){0,4}?(?:surface|incline|plane|slope|ramp|floor|table|track|wedge|ground)\b"
                         r"|\bfriction\b"),
        excluded=re.compile(r"(?i)\bfrictionless\b|\b(?:no|without|neglect\w*|ignor\w*|negligible)\s+(?:\w+\s+){0,2}?friction\b"
                            r"|\bfriction\s+(?:is|can be|may be)\s+(?:neglect\w*|ignor\w*|negligible)"),
        given=re.compile(rf"(?i)(?:μ|\\?\bmu\b|\bcoefficients?\b|\bfriction(?:al)?\b)[^.?!\d]{{0,60}}{_NUMBER}"
                         rf"|{_NUMBER}\s*(?:k?N|newtons?)\s+(?:\w+\s+){{0,3}}?friction"),
        assumed_absent=re.compile(r"(?i)\bfrictionless\b|\b(?:no|without|neglecting|ignoring|zero)\s+friction\b"
                                  r"|(?:μ|\\mu)(?:_\{?\w+\}?)?\s*=\s*0(?![.\d])"),
        acknowledged=re.compile(r"(?i)friction|μ|\\mu\b|\bcoefficient\b"),
    ),
    _Effect(
        missing="drag coefficient",
        named=re.compile(r"(?i)\b(?:with|against|including|considering|due to)\s+(?:the\s+)?(?:air (?:resistance|drag)|drag)\b"),
        excluded=re.compile(r"(?i)\b(?:no|without|neglect\w*|ignor\w*|negligible)\s+(?:\w+\s+){0,2}?(?:air resistance|drag)\b"),
        given=re.compile(rf"(?i)\b(?:drag|resistance|terminal|C_?d|k|b)\b[^.?!\d]{{0,60}}{_NUMBER}"),
        assumed_absent=re.compile(r"(?i)\b(?:no|without|neglecting|ignoring|zero)\s+(?:air resistance|drag)\b"),
        acknowledged=re.compile(r"(?i)\bdrag\b|air resistance|\bcoefficient\b"),
    ),
)
_VALUE = re.compile(rf"{_NUMBER}(?:\s|\\[,;: ]|~|\$|\\(?:text|mathrm)\s*\{{|\{{)*(?:[a-zA-Zµμ°])")


def left_out(question: str, answer: str) -> str | None:
    """The value the question leaves out, when the answer opens with a number that holds only without the effect."""
    opening = next((p for p in re.split(r"\n\s*\n", (answer or "").strip()) if not p.lstrip().startswith(("#", ">"))), "")
    if not _VALUE.search(opening):
        return None
    for effect in _EFFECTS:
        if (effect.named.search(question or "") and not effect.excluded.search(question) and not effect.given.search(question)
                and effect.assumed_absent.search(answer) and not effect.acknowledged.search(opening)):
            return effect.missing
    return None


__all__ = ["left_out"]
