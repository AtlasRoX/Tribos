"""
What a sentence is about when it does not say so itself.

"The population was 4,297" is a fact about the town its passage describes. Cut out of the passage it looks like a
contradiction of the same sentence about another town. A sentence that points outside itself ("it", "this", "the lake")
is therefore compared with others only when both passages are about the same thing, which their titles tell.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .text import STOP, normalize, stem

_FRONT = re.compile(r"^\W*(?:(?:In|At|On|As of|By|During|After|Before|Since|From|Until|For|With|Under|Over|Between|When|While|Although|Though|If|However|Also|"
                    r"Additionally|Moreover|Then|Later|Today|Currently|There)\b[^,]{0,80},\s*|(?:However|Moreover|Then|Later|Today|Also|Thus|Therefore)\s)", re.I)
_POINTS = re.compile(r"^\W*(?:it|he|she|they|this|these|those|that|his|her|hers|its|their|theirs|we|our|i|my|such|both|all|each|some|another|one|there|"
                     r"many|most|several|other|others)\b", re.I)
_DEFINITE = re.compile(r"^\W*(?:the|an?)\s+(.*)$", re.I)
_PRONOUN = re.compile(r"\b(?:he|she|him|it|they|them)\b", re.I)
_VERB = re.compile(r"\s(?:is|are|was|were|be|been|has|have|had|can|could|may|might|must|will|would|should|does|do|did|cannot|"
                   r"[a-z]{2,}(?:ed|[^s\W]s)(?=\s(?:the|an?|its|their|his|her|at|in|on|to|by|with|from|into|when|as|for|over|under|about|up|\d+)\b))\b")
_NAMED = re.compile(r"(?<!^)(?<![.!?:]\s)(?:\b[A-Z][\w-]*|\b\w*\d\w*[A-Za-z]\w*|\b[A-Za-z]+-?\d\w*)")
_OF_KIND = re.compile(r"\b(?:of|in|for)\s(?!the\b|an?\b|this\b|these\b|those\b|its\b|their\b|his\b|her\b|all\b|each\b|about\b|which\b|\d)[a-z]{3,}", re.I)


@lru_cache(maxsize=8192)
def points_outside(sentence: str) -> frozenset[str] | None:
    """The content words of the subject when the sentence needs its passage to be understood ("The lake covers 92 acres":
    {"lake"}; "It melts": nothing), None when it stands alone ("Copper melts at 1085 degC", "The density of water is ...")."""
    text = normalize(sentence)
    for _ in range(2):
        text = _FRONT.sub("", text, count=1)
    if _POINTS.match(text):
        return frozenset()
    m = _DEFINITE.match(text)
    verb = _VERB.search(text)
    subject = text[: verb.start()] if verb else " ".join(text.split()[:8])
    if not m:
        return frozenset() if _PRONOUN.search(subject) else None
    if _NAMED.search(subject) or _OF_KIND.search(subject):
        return None
    return frozenset(stem(w) for w in re.findall(r"[a-zA-Z][a-zA-Z-]+", subject) if w.lower() not in STOP)


@lru_cache(maxsize=4096)
def title_words(title: str) -> tuple[frozenset[str], frozenset[str]]:
    """(stems of the words, numbers) of a title without the name of the site."""
    text = re.split(r"\s[|\u2013\u2014-]\s(?=[^|\u2013\u2014-]*$)", normalize(title))[0].lower()
    return (frozenset(stem(w) for w in re.findall(r"[a-z][a-z]+", text) if w not in STOP), frozenset(re.findall(r"\d+", text)))


def one_of_a_series(a: str, b: str) -> bool:
    """"2009 Minnesota Vikings season" / "2010 Minnesota Vikings season": the same words with other numbers."""
    (words_a, numbers_a), (words_b, numbers_b) = title_words(a), title_words(b)
    shared = len(words_a & words_b)
    return bool(numbers_a and numbers_b) and not numbers_a & numbers_b and shared >= 0.6 * max(len(words_a), len(words_b), 1)


def same_subject(a: str, b: str, title_a: str, title_b: str) -> bool:
    """Whether two sentences from passages with these titles can be compared. Without titles they are taken as they stand."""
    if not title_a and not title_b:
        return True
    if title_a and title_b and one_of_a_series(title_a, title_b):
        return False
    out_a, out_b = points_outside(a), points_outside(b)
    if out_a is None and out_b is None:
        return True
    (words_a, numbers_a), (words_b, numbers_b) = title_words(title_a), title_words(title_b)
    if not words_a or not words_b or numbers_a != numbers_b:
        return title_a == title_b
    if words_a <= words_b or words_b <= words_a:
        return True
    subject = (out_a or frozenset()) | (out_b or frozenset())
    return bool(subject) and subject <= words_a & words_b


__all__ = ["one_of_a_series", "points_outside", "same_subject", "title_words"]
