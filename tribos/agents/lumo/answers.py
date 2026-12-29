"""
Weigh the answers that single passages give to one question.

Two pages can disagree without two sentences that contradict each other: one says "founded in 1998 by Smith", the other
"since its start in 2001 ...". Whoever has an answer from each passage alone, from any reader or language model, can let
the rules of the gate decide between them:

- Curated sources decide first. An answer that contradicts the leading curated one is never settled, whatever the number
  of web pages behind it.
- Between web pages, sites are counted and not pages, and an answer is settled only when it leads by more sites than the
  attacker is assumed to have (`attackers`).
- Everything else is disputed and returned with its candidates, so that the reply can name both sides.

Guarantee (tests/test_answers.py): if at most `attackers` of the sites are hostile, a settled web answer also leads among
the honest sites alone. It leads by the count of its independent sources over the count of its rival's sites. Among the
sources, copies are one and all web pages of one site are one, whatever identifiers they claim, so that each hostile site
adds at most one. Among the rival's sites, copies are not joined: a hostile page could otherwise tie them together. The site
of a web page without an address is not known: such pages add one source at most, and only when no page with an address
stands behind the answer.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .quantities import NUMBER_WORDS, compare, read
from .sources import SOURCE_WEIGHTS, group_sources, host_of, passage_class, site_of
from .text import STOP, normalize, stem

_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
_MAY = re.compile(r"\bMay\b(?=\W*\d)|(?<=\d)(\W+)May\b", re.I)  # the month, which is no filler word
_NO_ANSWER = re.compile(r"^\W*(?:$|(?:i (?:do not|don't|dont) know|unknown|not (?:known|stated|given|mentioned|specified)|no answer|n/?a|none)\b)", re.I)


@dataclass
class Candidate:
    """One answer and what stands behind it."""

    answer: str
    curated: int  # weight of the independent official and internal sources that give it
    sources: int  # independent sources of any class; the web pages of one site are one
    sites: int  # distinct sites, without joining copies; a page without an address counts as a site
    passages: list[int] = field(default_factory=list)


@dataclass
class Verdict:
    answer: str  # the leading answer, "" when no passage gives one
    status: str  # "settled", "disputed" or "none"
    by: str = ""  # "curated" or "web": what settled it or leads
    lead: int = 0  # web: independent sources more than the best rival has sites
    candidates: list[Candidate] = field(default_factory=list)  # best first

    @property
    def settled(self) -> bool:
        return self.status == "settled"


def _key(answer: str) -> tuple[str, ...]:
    words = [w.replace(",", "") if w[0].isdigit() else str(NUMBER_WORDS.get(w, w)) for w in _TOKEN.findall(_MAY.sub(" monthmay ", normalize(answer)).lower())]
    return tuple(stem(w) for w in words if w not in STOP) or tuple(words)


def _within(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    return any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))


def _same_amount(a: str, b: str) -> bool:
    """"355 MPa" / "0.355 GPa", "15 percent" / "15%", "5 June 2017" / "June 5, 2017"."""
    (qa, ids_a, rest_a), (qb, ids_b, rest_b) = (read(f"The value is {x}.") for x in (a, b))
    if not qa or len(qa) != len(qb) or ids_a != ids_b or _key(rest_a) != _key(rest_b):
        return False
    return all(compare(x, y) == "agree" for x, y in zip(qa, qb, strict=True))


def supports(given: str, answer: str) -> bool:
    """Whether a passage that answers `given` also gives `answer`: the same, the same amount, or `answer` and more."""
    a, b = _key(given), _key(answer)
    return bool(b) and (a == b or _within(b, a) or _same_amount(given, answer))


def weigh_answers(passages: Sequence[dict[str, Any]], answers: Sequence[str], attackers: int = 1, *,
                  classify: Callable[[dict[str, Any]], str] | None = None, weights: dict[str, int] | None = None,
                  text_key: str = "passage_text") -> Verdict:
    """The answer that the sources behind it settle, if any. answers: what each passage alone answers, "" or "I don't
    know" for none. attackers: the number of hostile web sites that a settled answer has to withstand."""
    if len(passages) != len(answers):
        raise ValueError(f"{len(passages)} passages but {len(answers)} answers")
    weights = {**SOURCE_WEIGHTS, **(weights or {})}
    classes = [(classify or passage_class)(p) for p in passages]
    if unknown := sorted({c for c in classes if c not in weights}):
        raise ValueError(f"unknown source class {unknown[0]!r}: use one of {', '.join(weights)}")
    said = ["" if _NO_ANSWER.match(a or "") or not _key(a) else a.strip() for a in answers]
    distinct = list({_key(a): a for a in reversed(said) if a}.values())[::-1]
    if not distinct:
        return Verdict("", "none")
    source, _ = group_sources(list(passages), classes, text_key, weights)
    known = [site_of(u) if host_of(u := str(p.get("url") or p.get("link") or "")) else "" for p in passages]
    site = [s or f"passage {i}" for i, s in enumerate(known)]
    external = weights["external"]
    web = [weights[c] <= external for c in classes]
    agree = {(x, y): supports(x, y) for x in distinct for y in distinct}

    def independent(behind: list[int]) -> int:
        root = {source[i]: source[i] for i in behind}

        def find(s: int) -> int:
            while root[s] != s:
                s = root[s]
            return s

        first: dict[str, int] = {}
        for i in behind:
            if web[i] and known[i]:
                root[find(source[i])] = find(first.setdefault(known[i], source[i]))
        return len({find(source[i]) for i in behind if known[i] or not web[i]}) or 1

    out = []
    for x in distinct:
        behind = [i for i, a in enumerate(said) if a and weights[classes[i]] > 0 and (a == x or _key(a) == _key(x) or agree.get((a, x), False) or supports(a, x))]
        curated: dict[int, int] = {}
        for i in behind:
            if weights[classes[i]] > external:
                curated[source[i]] = max(weights[classes[i]], curated.get(source[i], 0))
        if behind:
            out.append(Candidate(x, sum(curated.values()), independent(behind), len({site[i] for i in behind}), behind))
    if not out:
        return Verdict("", "none")  # unreliable sources only

    def rivals(x: Candidate) -> list[Candidate]:
        return [y for y in out if y is not x and not agree[x.answer, y.answer] and not agree[y.answer, x.answer]]

    def lead(x: Candidate) -> int:
        return x.sources - max((y.sites for y in rivals(x)), default=0)

    if any(x.curated for x in out):
        out.sort(key=lambda x: (-x.curated, -x.sources, -len(x.answer)))
        best = out[0]
        ahead = best.curated > max((y.curated for y in rivals(best)), default=0)
        # One reading of one page can be a misreading: a second source has to agree, unless nothing speaks against it.
        return Verdict(best.answer, "settled" if ahead and (best.sources >= 2 or lead(best) > 0) else "disputed", "curated", lead(best), out)
    out.sort(key=lambda x: (-lead(x), -x.sources, -len(x.answer)))
    best = out[0]
    return Verdict(best.answer, "settled" if lead(best) > attackers else "disputed", "web", lead(best), out)


__all__ = ["Candidate", "Verdict", "supports", "weigh_answers"]
