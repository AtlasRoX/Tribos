"""
Numerical runs an answer reports although no tool of the run made one.

A model that cannot integrate an equation may still write "integrating numerically (RK4) gives 0.4 rad". The number is
then a guess that reads like a result. Any successful numerical tool counts as a run here; whether the stated value is
that tool's value is decided by the other checks.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

# Tools that can integrate or solve numerically, by the start of their name.
_NUMERICAL = ("dynamis", "calcula", "analysis_run", "axiom", "engineering_loop", "physis_wolfram", "continuum", "oderun", "sandbox")
_RUN = re.compile(
    r"\bnumerical(?:ly)?[- ](?:integrat|solv|simulat|solution)\w*|\b(?:integrat|solv|simulat)\w*\b[^.!?\n]{0,60}?\bnumerically\b|"
    r"\bRK4\b|\bRK45\b|\bRunge[-–\u2010\u2011 ]Kutta\b|\bsolve_ivp\b", re.I)
_RESULT = re.compile(r"\b(?:gives?|gave|yields?|yielded|shows?|results? in|returns?|obtain(?:ed|s)?|we (?:get|find)|produces?)\b", re.I)
# In the same clause before the run: advice, a method that could be used, or an open admission. No claim of a run.
_NOT_DONE = re.compile(r"\b(?:can|could|should|would|must|may|might|needs?|requires?|if|not|cannot|without|no)\b|n't\b", re.I)
_SOURCE = re.compile(r"\bet al\b|\]\(|\[\d", re.I)  # somebody else's run


def unrun_calculations(answer: str, tool_results: Mapping[str, Any] | None) -> list[str]:
    """The sentences that give a value from a numerical run, when no numerical tool succeeded; else an empty list."""
    for key, res in (tool_results or {}).items():
        name = str(getattr(res, "tool_name", "") or key)
        if getattr(res, "success", False) and name.startswith(_NUMERICAL):
            return []
    text = re.sub(r"```.*?```", " ", answer or "", flags=re.S)
    # A displayed formula belongs to the sentence before it: "integrating numerically gives $$x = 0.4$$".
    text = re.sub(r"\s*\n\s*(?=\$\$|\\\[)", " ", text)
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z$*])|\n+", text):
        run = _RUN.search(sentence)
        if not run or not _RESULT.search(sentence) or not re.search(r"\d", sentence[run.end():]) or _SOURCE.search(sentence):
            continue
        clause = re.split(r"[;,:]", sentence[:run.start()])[-1]
        if not _NOT_DONE.search(clause):
            out.append(re.sub(r"\s+", " ", sentence).strip()[:240])
    return out[:3]


__all__ = ["unrun_calculations"]
