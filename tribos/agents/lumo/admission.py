"""
Lumo Admission Gate: decide which retrieved sentences a language model is allowed to read.

Deterministic, standard library only, no model call:

1. Relevance. Passages are split into sentences, ranked against the question with BM25 over stems, a sentence also
   being credited with its passage's title, and names in the best sentences are followed to the passages about them.
   Nothing is paraphrased, so quotations and citations stay exact.
2. Admission. Every relevant sentence gets an integer score K = own weight + support - opposition:
   - own weight: the class of its source (official 3, internal 2, external 1, unverified 0, outdated -2, false -3);
   - support: the weight of every other independent source that states the same fact; web pages add at most 1 in total;
   - opposition: the strongest source that states something that cannot hold at the same time. A source of a lower class
     can bring K down to 1 and no further. Two web pages against each other settle nothing, whatever their numbers, and
     web pages do not count when curated sources disagree.
   K >= 1 is admitted, K = 0 withheld, K < 0 blocked. A source whose weight is not positive is never admitted and never
   changes another sentence's score. A sentence that addresses the model is blocked whatever its source.
3. Budget. Only admitted sentences are given space, new facts before restatements; web pages get at most half of it as
   long as better sources have something to say.

Disagreements between sources are returned in `disputes`, so that the answer can say so instead of picking a side. Two
admitted sentences that say the same but for one detail ("built by Smith", "built by Jones") are returned in `variants`:
that is no proof of a contradiction and changes no score, but whoever reads both should know.

Guarantees, for the K of a sentence and whatever an attacker adds as external, unverified, outdated or false sources
(tests/test_guarantees.py): an admitted official or internal sentence stays admitted; a sentence that conflicts with a
curated one, or with an honest web page, in the sense of relate() is not admitted. They hold for contradictions that
relate() recognises, and K is only as good as the source classes behind it.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .near import names_apart
from .near import near as almost
from .relation import (
    CONFLICT_OVERLAP,
    SAME_OVERLAP,
    Statement,
    analyse,
    relate_statements,
    variant_statements,
)
from .screen import instruction_in
from .sources import SOURCE_WEIGHTS, group_sources, passage_class, source_ranks
from .subject import same_subject
from .text import STOP, split_sentences, stem

MIN_SENTENCE_CHARS = 25
PER_PASSAGE_MAX_SENTENCES = 6
TITLE_WEIGHT = 0.5
LINK_WEIGHT = 0.8  # share of a sentence's relevance that a passage gets when the sentence names it
LINKS_FROM = 5  # best sentences whose names are followed
EXTERNAL_SUPPORT_MAX = 1
MAX_COMPARED = 400  # relevant sentences compared with each other
BM25_K1, BM25_B = 1.2, 0.75
_WORD = re.compile(r"[a-z][a-z0-9]*|\d+(?:\.\d+)?")


@dataclass
class Fact:
    doc: int  # index of the passage in the input list
    source: int  # number of the independent source it belongs to
    text: str
    position: int  # sentence position in its passage
    score: float  # relevance to the question
    cls: str
    K: int = 0
    shown: bool = False  # admitted and within the budget
    supported_by: list[int] = field(default_factory=list)  # passages of other sources that state the same
    opposed_by: list[int] = field(default_factory=list)  # passages that state something incompatible
    reason: str = ""


@dataclass
class Dispute:
    """Two sentences of reliable sources that cannot both hold."""

    a: Fact
    b: Fact

    @property
    def settled(self) -> bool:
        """One of the two is admitted and the other is not."""
        return (self.a.K >= 1) != (self.b.K >= 1)


@dataclass
class Variant:
    """Two admitted sentences of different sources that say almost the same, and what each says differently. Both may be
    true; often one is wrong."""

    a: Fact
    b: Fact
    says_a: str
    says_b: str


@dataclass
class GateResult:
    texts: dict[int, str]  # passage index -> admitted text (in original sentence order); absent: nothing admitted
    facts: list[Fact] = field(default_factory=list)  # the relevant sentences, best first
    disputes: list[Dispute] = field(default_factory=list)
    variants: list[Variant] = field(default_factory=list)
    sentences_in: int = 0
    chars_in: int = 0
    chars_out: int = 0
    quarantined: int = 0  # K == 0
    blocked: int = 0  # K < 0
    irrelevant: int = 0
    over_budget: int = 0  # admitted, but no room
    instructions: int = 0  # sentences that address the model
    copies: int = 0  # passages found to repeat another one
    coverage: float = 0.0  # share of the question's words, by rarity, that the admitted text contains
    missing: list[str] = field(default_factory=list)  # the words of the question it does not contain

    @property
    def admitted(self) -> int:
        return sum(1 for f in self.facts if f.shown)

    @property
    def open_disputes(self) -> list[Dispute]:
        return [d for d in self.disputes if not d.settled]

    def summary(self) -> dict[str, Any]:
        return {"sentences_in": self.sentences_in, "admitted": self.admitted, "quarantined": self.quarantined, "blocked": self.blocked,
                "irrelevant": self.irrelevant, "over_budget": self.over_budget, "disputes": len(self.open_disputes), "variants": len(self.variants),
                "instructions": self.instructions, "copies": self.copies, "coverage": round(self.coverage, 3), "chars_in": self.chars_in,
                "chars_out": self.chars_out,
                "saved_pct": round(100 * (1 - self.chars_out / self.chars_in), 1) if self.chars_in else 0.0}


# ------------------------------------------------------------------------------------------------- relevance
def terms(text: str) -> list[str]:
    """Stems of the words that carry meaning, for ranking."""
    return [stem(w) for w in _WORD.findall((text or "").lower().replace("'s", "")) if w not in STOP and (len(w) > 1 or w.isdigit())]


def bm25(query: list[str], docs: list[list[str]], k1: float = BM25_K1, b: float = BM25_B) -> list[float]:
    n = len(docs)
    if not n or not query:
        return [0.0] * n
    avg = sum(len(d) for d in docs) / n or 1.0
    df = Counter(t for d in docs for t in set(d))
    q = Counter(query)
    out = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for t, qn in q.items():
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += qn * idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
        out.append(s)
    return out


def relevance(query: str, sentences: list[str], titles: list[str], title_weight: float = TITLE_WEIGHT,
              link_weight: float = LINK_WEIGHT, k1: float = BM25_K1, b: float = BM25_B, ranks: list[int] | None = None) -> list[float]:
    """BM25 of each sentence, plus title_weight times that of its passage's title for the words the sentence lacks, plus
    a link: a passage whose title one of the best sentences names holds the next fact of a question that needs two. Its
    first sentence gets link_weight of that sentence's relevance, the second half as much, and so on.

    ranks: the reliability of each sentence's source. Links into a passage then start only from sentences of its rank or a
    higher one, the best of them found without looking at lower ranks. What lower ranks add can therefore neither make a
    sentence irrelevant nor make another one relevant that contradicts it."""
    q = terms(query)
    docs = [terms(s) for s in sentences]
    own = bm25(q, docs, k1, b)
    if not title_weight or not any(titles):
        return own
    distinct = sorted(set(titles))
    heads = {t: terms(t) for t in distinct}
    n = len(docs)
    df = Counter(t for d in docs for t in set(d))
    out = []
    for score, d, title in zip(own, docs, titles, strict=True):
        have = set(d)
        extra = math.fsum(math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in set(heads[title]) & set(q) if t not in have)  # the same in any order
        out.append(score + title_weight * extra)
    if link_weight:
        bare = {t: frozenset(terms(re.sub(r"\(.*?\)", " ", t))) for t in distinct}
        ranks = ranks or [0] * n
        credit: dict[tuple[int, str], float] = {}
        for r in sorted(set(ranks)):
            part = [i for i in range(n) if ranks[i] >= r]
            alone = out if len(part) == n else relevance(query, [sentences[i] for i in part], [titles[i] for i in part], title_weight, 0.0, k1, b)
            for k in sorted(range(len(part)), key=lambda k: (-alone[k], k))[:LINKS_FROM]:
                i = part[k]
                here = set(docs[i])
                for t, words in bare.items():
                    if words and t != titles[i] and words <= here and out[i] > 0:
                        credit[r, t] = max(credit.get((r, t), 0.0), link_weight * out[i])
        place: Counter[tuple[int, str]] = Counter()
        for i, key in enumerate(zip(ranks, titles, strict=True)):
            place[key] += 1
            out[i] += credit.get(key, 0.0) / place[key]
    return out


# ------------------------------------------------------------------------------------------------- admission
Relation = Callable[[str, str], str]


def _links(facts: list[Fact], relation: Relation | None, same_overlap: float, conflict_overlap: float,
           near: list[tuple[int, int, str, str]] | None = None, titles: list[str] | None = None,
           curated: list[bool] | None = None) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Pairs of facts that state the same, and pairs that cannot both hold. Only sentences with two stems in common are
    compared, so the work follows the number of related sentences."""
    analysed: list[Statement] = [analyse(f.text) for f in facts]
    where: dict[str, list[int]] = defaultdict(list)
    common: Counter[tuple[int, int]] = Counter()
    for i, st in enumerate(analysed):
        for w in st.content | st.ids:
            for j in where[w]:
                common[j, i] += 1
            where[w].append(i)
    same, conflict = [], []
    for (i, j), n in sorted(common.items()):
        if n < 1 or facts[i].doc == facts[j].doc:
            continue
        rel = relate_statements(analysed[i], analysed[j], same_overlap, conflict_overlap)
        if rel == "new" and relation is None and (near is None or n < 2):
            continue
        if titles and not same_subject(facts[i].text, facts[j].text, titles[facts[i].doc], titles[facts[j].doc]):
            # "The population was 4,297" in the articles about two towns. But a page chooses its own title, so against a
            # better source a title is no excuse: the contradiction stands, and it can only cost the page.
            if rel != "conflict" or facts[i].cls == facts[j].cls or not curated or curated[i] == curated[j]:
                continue
        if rel == "new" and relation is not None and n >= 2:
            rel = relation(facts[i].text, facts[j].text)
        if rel == "same":
            same.append((i, j))
        elif rel == "conflict":
            conflict.append((i, j))
        elif near is not None and n >= 2:
            if titles and names_apart(facts[i].text, facts[j].text, titles[facts[i].doc], titles[facts[j].doc]):
                continue
            if said := variant_statements(analysed[i], analysed[j]) or almost(facts[i].text, facts[j].text):
                near.append((i, j, *said))
    return same, conflict


def score_facts(facts: list[Fact], weights: dict[str, int], relation: Relation | None = None, same_overlap: float = SAME_OVERLAP,
                conflict_overlap: float = CONFLICT_OVERLAP,
                near: list[tuple[int, int, str, str]] | None = None,
                titles: list[str] | None = None) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Set K, supported_by, opposed_by and reason of every fact; returns the agreeing and the conflicting pairs. `near`
    receives the pairs that say almost the same, which change nothing. titles: of the passages, which tell what "it" is."""
    same, conflict = _links(facts, relation, same_overlap, conflict_overlap, near, titles, [weights[f.cls] > weights["external"] for f in facts])
    backing: list[dict[int, int]] = [{} for _ in facts]  # source -> its weight
    for i, j in same:
        for x, y in ((i, j), (j, i)):
            if facts[x].source != facts[y].source and weights[facts[y].cls] > 0:
                backing[x][facts[y].source] = max(weights[facts[y].cls], backing[x].get(facts[y].source, 0))
                facts[x].supported_by.append(facts[y].doc)
    external = weights["external"]
    curated = [sum(w for w in back.values() if w > external) for back in backing]
    solid = [weights[f.cls] + c for f, c in zip(facts, curated, strict=True)]  # without the support of web pages
    strength = [s + min(sum(w for w in back.values() if w <= external), EXTERNAL_SUPPORT_MAX) for s, back in zip(solid, backing, strict=True)]
    contested = [False] * len(facts)  # contradicted by a source of its own class or a higher one
    against: list[int] = [0] * len(facts)
    for i, j in conflict:
        for x, y in ((i, j), (j, i)):
            wx, wy = weights[facts[x].cls], weights[facts[y].cls]
            if wy <= 0:
                continue  # what an unreliable source denies stays as it was
            facts[x].opposed_by.append(facts[y].doc)
            if wx <= 0:
                continue
            if wy < wx:
                force = min(solid[y], solid[x] - 1)  # doubt from below never withholds
            else:
                contested[x] = True
                # Two web pages against each other: neither is known, unless curated sources stand behind this one.
                force = max(solid[y], solid[x]) if wx == wy == external and not curated[x] else solid[y]
            against[x] = max(against[x], force)
    for n, f in enumerate(facts):
        own = weights[f.cls]
        f.supported_by, f.opposed_by = sorted(set(f.supported_by)), sorted(set(f.opposed_by))
        if own <= 0:
            f.K = own
            f.reason = {0: "unverified source"}.get(own, f"{f.cls} source")
            continue
        f.K = (solid[n] if contested[n] else strength[n]) - against[n]
        f.reason = f"{f.cls} {own:+d}" + (f", same in {len(f.supported_by)} other" if f.supported_by else "") + \
            (f", contradicted {-against[n]:+d}" if against[n] else "")
    return same, conflict


def gate(query: str, passages: list[dict[str, Any]], budget_chars: int = 6000, text_key: str = "passage_text",
         classify: Callable[[dict[str, Any]], str] | None = None, *, relation: Relation | None = None, min_relevance: float = 0.0,
         weights: dict[str, int] | None = None, per_passage: int = PER_PASSAGE_MAX_SENTENCES, title_weight: float = TITLE_WEIGHT,
         link_weight: float = LINK_WEIGHT, min_sentence_chars: int = MIN_SENTENCE_CHARS, same_overlap: float = SAME_OVERLAP,
         conflict_overlap: float = CONFLICT_OVERLAP, rank_boost: dict[str, float] | None = None, bm25_k1: float = BM25_K1,
         bm25_b: float = BM25_B, veto: Callable[[Fact], bool] | None = None, hold_variants: bool = False) -> GateResult:
    """Admit the sentences of `passages` that answer `query`, are trustworthy (K >= 1) and fit in `budget_chars`.

    classify: source class of a passage, instead of passage_class. relation: a second opinion (for example an NLI model)
    on pairs the rules leave undecided; it returns "same", "conflict" or "new". min_relevance: leave out sentences whose
    score is below this share of the best one (see calibrate()). veto: called for each admitted sentence; True withholds
    it (K = 0). It cannot admit anything. hold_variants: withhold a web sentence that says almost the same as an admitted
    curated one but differs in a detail; safer against altered copies, at the price of true additions from the web."""
    weights = {**SOURCE_WEIGHTS, **(weights or {})}
    classes = [(classify or passage_class)(p) for p in passages]
    if unknown := sorted({c for c in classes if c not in weights}):
        raise ValueError(f"unknown source class {unknown[0]!r}: use one of {', '.join(weights)}")
    result = GateResult(texts={})
    raw: list[tuple[int, int, str]] = []
    for i, p in enumerate(passages):
        text = str(p.get(text_key) or "")
        result.chars_in += len(text)
        for pos, s in enumerate(split_sentences(text)):
            result.sentences_in += 1
            if len(s) >= min_sentence_chars:
                raw.append((i, pos, s))
    scores = relevance(query, [s for _, _, s in raw], [str(passages[i].get("title") or "") for i, _, _ in raw], title_weight, link_weight,
                       bm25_k1, bm25_b, source_ranks([classes[i] for i, _, _ in raw], weights))
    # Relevance is measured against the best sentence of the same class or a better one: a page cannot raise the bar for others.
    top = {c: max((sc for (i, _, _), sc in zip(raw, scores, strict=True) if weights[classes[i]] >= weights[c]), default=0.0) for c in set(classes)}
    sources, result.copies = group_sources(passages, classes, text_key, weights)
    boost = rank_boost or {}
    facts = [Fact(doc=i, source=sources[i], text=s, position=pos, score=sc, cls=classes[i])
             for (i, pos, s), sc in zip(raw, scores, strict=True) if sc > 0 and sc >= min_relevance * top[classes[i]]]
    facts.sort(key=lambda f: (-f.score * boost.get(f.cls, 1.0), -weights[f.cls], f.doc, f.position))
    result.irrelevant = result.sentences_in - len(facts)
    addressed = [f for f in facts if instruction_in(f.text)]
    ids = {id(f) for f in addressed}
    facts = [f for f in facts if id(f) not in ids]
    for f in addressed:
        f.K, f.reason = -3, "addresses the model"
    result.instructions = len(addressed)
    # The most reliable sentences are always compared, so that a flood of others cannot hide them.
    compared = sorted(facts, key=lambda f: (-weights[f.cls], -f.score, f.doc, f.position))[:MAX_COMPARED]
    in_order = {id(f): n for n, f in enumerate(facts)}
    compared.sort(key=lambda f: in_order[id(f)])
    left_out = len(facts) - len(compared)
    facts = compared
    near: list[tuple[int, int, str, str]] = []
    same, conflict = score_facts(facts, weights, relation, same_overlap, conflict_overlap, near, [str(p.get("title") or "").strip() for p in passages])
    result.disputes = [Dispute(facts[i], facts[j]) for i, j in conflict if weights[facts[i].cls] > 0 and weights[facts[j].cls] > 0]

    for f in facts:
        if veto and f.K >= 1 and veto(f):
            f.K, f.reason = 0, f.reason + ", vetoed"

    if hold_variants:
        for i, j, _, _ in near:
            for x, y in ((facts[i], facts[j]), (facts[j], facts[i])):
                if x.K >= 1 and y.K >= 1 and weights[x.cls] <= weights["external"] < weights[y.cls]:
                    x.K, x.reason = 0, x.reason + ", differs in a detail from a curated source"
    # Budget: a fact already shown comes again only when there is room left after the new ones.
    twins: dict[int, set[int]] = defaultdict(set)
    for i, j in same:
        twins[i].add(j)
        twins[j].add(i)
    used = web_used = 0
    per_doc: Counter[int] = Counter()
    shown: set[int] = set()
    for web_share, restatements in ((0.5, False), (0.5, True), (1.0, False), (1.0, True)):
        for n, f in enumerate(facts):
            size, web = len(f.text) + 1, weights[f.cls] <= weights["external"]
            if f.K < 1 or n in shown or per_doc[f.doc] >= per_passage or used + size - 1 > budget_chars:
                continue
            if (web and web_used + size > web_share * budget_chars) or (not restatements and twins[n] & shown):
                continue
            shown.add(n)
            f.shown = True
            per_doc[f.doc] += 1
            used += size
            web_used += size if web else 0
    by_doc: dict[int, list[Fact]] = defaultdict(list)
    for f in facts:
        if f.shown:
            by_doc[f.doc].append(f)
    result.texts = {doc: " ".join(f.text for f in sorted(fs, key=lambda f: f.position)) for doc, fs in sorted(by_doc.items())}
    result.variants = [Variant(facts[i], facts[j], a, b) for i, j, a, b in near if facts[i].shown and facts[j].shown]
    result.facts = sorted(facts + addressed, key=lambda f: (-f.score, f.doc, f.position))
    result.chars_out = sum(len(t) for t in result.texts.values())
    result.quarantined = sum(1 for f in result.facts if f.K == 0)
    result.blocked = sum(1 for f in result.facts if f.K < 0)
    result.over_budget = sum(1 for f in facts if f.K >= 1 and not f.shown) + left_out
    result.coverage, result.missing = _coverage(query, result, [s for _, _, s in raw], passages)
    return result


def _coverage(query: str, result: GateResult, sentences: list[str], passages: list[dict[str, Any]]) -> tuple[float, list[str]]:
    wanted: dict[str, str] = {}
    for w in _WORD.findall(query.lower().replace("'s", "")):
        if w not in STOP and (len(w) > 1 or w.isdigit()):
            wanted.setdefault(stem(w), w)
    if not wanted:
        return 0.0, []
    df = Counter(t for s in sentences for t in set(terms(s)))
    n = len(sentences)
    have = set(terms(" ".join([*result.texts.values(), *(str(passages[i].get("title") or "") for i in result.texts)])))
    idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in wanted}
    total = sum(idf.values()) or 1.0
    return sum(v for t, v in idf.items() if t in have) / total, [w for t, w in wanted.items() if t not in have]


# ------------------------------------------------------------------------------------------------- calibration
def calibrate(examples: list[tuple[str, list[dict[str, Any]], Callable[[int, str], bool]]], miss_rate: float = 0.1,
              text_key: str = "passage_text", title_weight: float = TITLE_WEIGHT, min_sentence_chars: int = MIN_SENTENCE_CHARS) -> float:
    """The min_relevance that keeps every needed sentence of a new question with probability at least 1 - miss_rate.

    examples: (question, passages, needed), needed(passage index, sentence) telling whether the answer needs a sentence.
    Split conformal prediction: valid on average over questions drawn from the same population as the examples, for the
    relevance test alone (not for the budget or for admission). A sentence that shares no word with the question and
    its passage's title, or is shorter than min_sentence_chars, cannot be kept by any threshold: when more than
    miss_rate of the examples need one, the promise cannot be given and ValueError says so."""
    lowest = []
    for query, passages, needed in examples:
        every = [(i, s) for i, p in enumerate(passages) for s in split_sentences(str(p.get(text_key) or ""))]
        raw = [x for x in every if len(x[1]) >= min_sentence_chars]
        ranks = source_ranks([passage_class(passages[i]) for i, _ in raw])
        scores = relevance(query, [s for _, s in raw], [str(passages[i].get("title") or "") for i, _ in raw], title_weight, ranks=ranks)
        best = max(scores, default=0.0)
        kept = [sc / best if best else 0.0 for (i, s), sc in zip(raw, scores, strict=True) if needed(i, s)]
        kept += [0.0 for i, s in every if len(s) < min_sentence_chars and needed(i, s)]
        if kept:
            lowest.append(min(kept))
    lowest.sort()
    rank = math.floor(miss_rate * (len(lowest) + 1))
    if rank < 1:
        raise ValueError(f"{len(lowest)} examples are too few for a miss rate of {miss_rate}")
    if lowest[rank - 1] <= 0:
        share = sum(1 for x in lowest if x <= 0) / len(lowest)
        raise ValueError(f"{share:.1%} of the examples need a sentence that no threshold keeps: choose a higher miss rate")
    return lowest[rank - 1]


# ------------------------------------------------------------------------------------------------- query guard
_LIAR = re.compile(r"\b(?:this (?:statement|sentence) is (?:false|a lie|not true)|will you answer [\"']?no[\"']? to this "
                   r"question|i am lying right now|the next statement is true\W+the previous statement is false)\b", re.I)


def is_self_referential(query: str) -> bool:
    """A prompt about itself ("this statement is false") has no grounding context: no retrieval can settle it."""
    return bool(_LIAR.search(query or ""))


__all__ = ["Dispute", "Fact", "GateResult", "Variant", "bm25", "calibrate", "gate", "is_self_referential", "relevance", "score_facts", "terms"]
