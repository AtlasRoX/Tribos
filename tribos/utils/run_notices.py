"""The notices a run puts in the place of an answer it could not write, and how to recognise them.

They are shown to the user as text, so code that grades or compares answers must tell them apart from an answer: "time
budget of 300s used" in a notice is not the result 300.
"""

from __future__ import annotations

import re

RUN_INCOMPLETE = "> ⚠️ **Run Incomplete (Synthesis Error)**: "  # computed results follow, for diagnosis only
RUN_FAILED = "> ⚠️ **Run Failed (Synthesis Error)**: "


def missing_answer(response: str) -> str:
    """The notice itself when `response` is one of the notices above, or "" when it is an answer."""
    text = (response or "").lstrip()
    for start in (RUN_INCOMPLETE, RUN_FAILED):
        if text.startswith(start):
            return re.sub(r"\s+", " ", text[len(start) :].split("\n", 1)[0]).strip() or "no reason given"
    return ""


__all__ = ["RUN_FAILED", "RUN_INCOMPLETE", "missing_answer"]
