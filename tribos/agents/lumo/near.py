"""
Sentences that are word for word the same over most of their length and differ in a few places.

That is what an edited copy looks like, and it needs no understanding of the sentence: count how many words of the shorter
sentence stand in the longer one in the same order, in runs of at least two. Extra words around a copy do not hide it,
since only the shorter sentence is measured. Such a pair proves nothing. It is a reason to look.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from .text import STOP, stem

NEAR_SHARE = 0.8  # of the shorter sentence's words, in runs of two or more
NEAR_WORDS = 6  # shorter sentences are too easily alike
SAID_WORDS = 12  # of each side that are reported
_WORD = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+(?:['-][^\W\d_]+)*")
_BRACKET = re.compile(r"-[lr][rcs]b-", re.I)  # brackets as some corpora write them


def _norm(word: str) -> str:
    return word.replace(",", "") if word[0].isdigit() else stem(word.lower())


def near(a: str, b: str, share: float = NEAR_SHARE) -> tuple[str, str] | None:
    """What two almost equal sentences say in the places where they differ, or None. Both sides have to say something of
    their own there: a sentence that only adds to the other one is no variant of it."""
    wa, wb = _WORD.findall(_BRACKET.sub(" ", a)), _WORD.findall(_BRACKET.sub(" ", b))
    short = min(len(wa), len(wb))
    if short < NEAR_WORDS:
        return None
    x, y = [_norm(w) for w in wa], [_norm(w) for w in wb]
    if len(set(x) & set(y)) < 0.5 * min(len(set(x)), len(set(y))):
        return None
    match = SequenceMatcher(None, x, y, autojunk=False)
    if sum(m.size for m in match.get_matching_blocks() if m.size > 1) < share * short:
        return None
    left: list[str] = []
    right: list[str] = []
    for op, i, j, k, n in match.get_opcodes():
        if op == "replace":
            p, q = ([w for w in side if w.lower() not in STOP] for side in (wa[i:j], wb[k:n]))
            if p and q:
                left += p
                right += q
    return (" ".join(left[:SAID_WORDS]), " ".join(right[:SAID_WORDS])) if left else None


def names_apart(a: str, b: str, title_a: str, title_b: str) -> bool:
    """Whether the words that differ are those in which the titles differ: "Mukachevo radar station was ..." and
    "Sevastopol radar station was ..." on the pages of the two stations are two facts and no edited copy."""
    x, y, s, t = ({_norm(w) for w in _WORD.findall(v) if w.lower() not in STOP} for v in (a, b, title_a, title_b))
    return bool((x - y) & (s - t)) and bool((y - x) & (t - s))


__all__ = ["NEAR_SHARE", "names_apart", "near"]
