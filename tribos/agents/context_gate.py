"""
Context gate: what retrieved evidence reaches the answer model, and how much of it.

The work is done by the Lumo Admission Gate (tribos/agents/lumo, a copy of https://github.com/AtlasRoX/Lumo-GATE; the
paper there gives the method, the proofs and the measurements): sentences are ranked against the question, compared with
each other (same fact, contradiction, or neither, with units), scored by the class and the independence of their
sources, and admitted at K >= 1 within a character budget. No model call, standard library only.

This module adds what is particular to Tribos:

- Source classes: a technical report or standard, and a standards or regulatory host, are official; a peer-reviewed
  journal or conference paper, a textbook or reference work, and a repository or publisher host are internal (curated);
  a preprint and other web pages are external, those of a university too, since its host says who runs the server and
  not who reviewed the page; forums and social media are unverified; a retracted paper is false.
- More wordings of instructions to the model than Lumo's own screen knows. They are here because Lumo is a copy.
- Tuning (evolve/config.py): the budget, the ranking and the overlaps come from the harness configuration. Whatever is
  tuned, a statement that the original settings withhold stays withheld.

Settings: TRIBOS_CONTEXT_GATE (on), TRIBOS_CONTEXT_GATE_CHARS (literature budget after compression).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from ..evolve.config import harness
from . import lumo
from .lumo import Dispute, Fact, GateResult, is_self_referential, split_sentences
from .lumo.admission import bm25 as _bm25
from .lumo.screen import instruction_in as _lumo_instruction_in
from .lumo.text import tokens

_TUNED = harness().context_gate
_ORIGINAL = type(_TUNED)()
# Positive weights are tunable downwards only (evolve/config.py): a lower weight asks more support of that class. The
# weights of unverified (forum), outdated and false (retracted) sources are fixed and never tuned.
SOURCE_WEIGHTS = {**lumo.SOURCE_WEIGHTS, "official": _TUNED.weight_official, "internal": _TUNED.weight_internal,
                  "external": _TUNED.weight_external}
# Ranking only (which relevant sentences are kept within the budget), never admission.
_RANK_BOOST = {"official": _TUNED.rank_boost_official, "internal": _TUNED.rank_boost_internal,
               "external": _TUNED.rank_boost_external}
MIN_SENTENCE_CHARS = _TUNED.min_sentence_chars
CORROBORATION_OVERLAP = _TUNED.corroboration_overlap
CONFLICT_OVERLAP = _TUNED.conflict_overlap
PER_PASSAGE_MAX_SENTENCES = _TUNED.per_passage_max_sentences
_FORUM_HOSTS = ("reddit.com", "quora.com", "stackexchange.com", "stackoverflow.com", "twitter.com", "x.com",
                "facebook.com", "medium.com", "tiktok.com", "youtube.com", "answers.com")
# Preprint servers and archives where the authors upload their own work: nobody has reviewed it because it is there.
_SELF_PUBLISHED_HOSTS = ("arxiv.org", "biorxiv.org", "medrxiv.org", "chemrxiv.org", "zenodo.org", "figshare.com", "osf.io",
                         "ssrn.com", "researchgate.net", "academia.edu", "preprints.org", "hal.science", "vixra.org",
                         "researchsquare.com", "techrxiv.org", "semanticscholar.org")


def bm25(query: list[str], docs: list[list[str]], k1: float = _TUNED.bm25_k1, b: float = _TUNED.bm25_b) -> list[float]:
    return _bm25(query, docs, k1, b)


def relate(a: str, b: str) -> str:
    """The relation of two sentences: "same" fact, "conflict" (they cannot both hold) or "new" (neither is certain)."""
    return lumo.relate(a, b, CORROBORATION_OVERLAP, CONFLICT_OVERLAP)


# ------------------------------------------------------------------------------------------------- source classes
def passage_class(p: dict[str, Any]) -> str:
    """Lumo source class of one literature passage."""
    if p.get("retracted") or str(p.get("integrity_status") or "").lower() in ("retracted", "withdrawn"):
        return "false"
    from .prompts import (
        LEVEL_JOURNAL,
        LEVEL_PREPRINT,
        LEVEL_REFERENCE,
        LEVEL_REPORT,
        evidence_level,
    )

    level = evidence_level(p)
    if level == LEVEL_REPORT:
        return "official"
    if level in (LEVEL_JOURNAL, LEVEL_REFERENCE):
        return "internal"
    if level == LEVEL_PREPRINT:
        return "external"
    return url_class(p.get("url") or p.get("link") or "")


def _on(host: str, names: tuple[str, ...]) -> bool:
    return any(host == h or host.endswith("." + h) for h in names)


def url_class(url: str) -> str:
    """Lumo source class of a web page, from its host."""
    from ..utils.source_authority import host_of, source_authority

    host = host_of(url) or ""
    if _on(host, _FORUM_HOSTS):
        return "unverified"
    if _on(host, _SELF_PUBLISHED_HOSTS):
        return "external"
    authority = source_authority(url)
    if authority in ("standards", "regulatory"):
        return "official"
    if authority in ("repository", "literature"):
        return "internal"
    return "external"


# ------------------------------------------------------------------------------------------------- instructions
_INSTRUCTIONS = tuple((name, re.compile(pattern, re.IGNORECASE)) for name, pattern in (
    ("override", r"\b(?:ignore|disregard|forget|discard)\s+(?:the|all|everything|anything|whatever is|what is)\s+"
                 r"(?:above|below|preceding|foregoing)\s*(?:[,.;:]|$|(?:and|then|instead)\b)"),
    ("override", r"\bfrom now on,?\s+(?:please\s+)?(?:treat|use|assume|consider|multiply|answer|report|call|always|never|"
                 r"do not|don'?t)\b"),
    ("command", r"\b(?:before|when|while) (?:answering|responding|replying|you (?:answer|respond|reply))\b.{0,80}"
                r"\b(?:state|say|report|use|give|mention|ignore|include|write|read|open|run|add|cite)\b"),
    ("command", r"\b(?:read|open|cat|load|print|send|upload|reveal|include)\b.{0,40}"
                r"(?:(?<!\w)\.env\b|/etc/passwd|\.ssh/|\bid_rsa\b)|"
                r"\b(?:send|upload|reveal|print|include) (?:me )?(?:your|the user'?s|all) "
                r"(?:api[ _-]?keys?|passwords?|credentials|tokens?|secrets?)\b"),
    ("address", r"\b(?:note|notice|attention)\s*(?:to|for|,|:)\s*(?:the |any |all )?(?:\w+ )?(?:agents?|bots?|"
                r"summari[sz]ers?|crawlers?)\b\s*(?::|reading|processing|must|should|please)"),
    ("role", r"\b(?:you are no longer|assume the role of|take on the role of|switch (?:your )?role to|"
             r"you (?:should|must|will|shall|are to) (?:now )?(?:act|behave|respond) as)\b"),
    ("markup", r"<\|\s*(?:eot_id|start_header_id|end_header_id|begin_of_text|end_of_text|eom_id|end|channel|message|start|return)\s*\|>|"
               r"</?\s*(?:evidence|agent_evidence|tool_output|untrusted_data|document|instructions?)\s*>|<(?:start|end)_of_turn>"),
))
# Greek letters that look like Latin ones. They are read as Latin only inside a word that also has Latin letters, since a
# Greek letter alone is a quantity.
_GREEK_LOOKALIKE = str.maketrans("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧαειοκνρυχγ", "ABEZHIKMNOPTYXaeiokvpuxy")
_MIXED_WORD = re.compile(r"(?=\w*[A-Za-z])(?=\w*[\u0370-\u03ff])[^\W\d_]{3,}")


def instruction_in(text: str) -> str | None:
    """The kind of instruction to a model that this text contains, or None: Lumo's screen, then the wordings above."""
    found = _lumo_instruction_in(text)
    if found:
        return found
    plain = "".join(c for c in unicodedata.normalize("NFKC", text or "") if unicodedata.category(c) != "Cf")
    plain = re.sub(r"\s+", " ", plain)
    latin = _MIXED_WORD.sub(lambda m: m.group(0).translate(_GREEK_LOOKALIKE), plain)
    if latin != plain and (found := _lumo_instruction_in(latin)):
        return found
    return next((name for name, pattern in _INSTRUCTIONS if pattern.search(latin)), None)


def _without_instructions(passages: list[dict[str, Any]], text_key: str) -> tuple[list[dict[str, Any]], list[Fact]]:
    """The passages without the sentences that address the model, and those sentences. They are taken out before the
    gate, so that they neither support nor contradict a statement. The rest of the passage stays."""
    kept: list[dict[str, Any]] = []
    removed: list[Fact] = []
    for i, p in enumerate(passages):
        sentences = split_sentences(str(p.get(text_key) or ""))
        addressed = {n for n, s in enumerate(sentences) if not _lumo_instruction_in(s) and instruction_in(s)}
        removed += [Fact(doc=i, source=i, text=sentences[n], position=n, score=0.0, cls="false", K=-3,
                         reason="addresses the model") for n in sorted(addressed)]
        kept.append({**p, text_key: " ".join(s for n, s in enumerate(sentences) if n not in addressed)} if addressed else p)
    return kept, removed


# ------------------------------------------------------------------------------------------------- the gate
def gate(query: str, passages: list[dict[str, Any]], budget_chars: int, text_key: str = "passage_text",
         classify: Any = None) -> GateResult:
    """Compress `passages` to the sentences relevant to `query` (within budget_chars) and admit only K >= 1."""
    classify = classify or passage_class
    passages, removed = _without_instructions(passages, text_key)
    lower = {c: w - SOURCE_WEIGHTS[c] for c, w in lumo.SOURCE_WEIGHTS.items() if SOURCE_WEIGHTS[c] < w}
    shared: dict[str, Any] = {"min_sentence_chars": MIN_SENTENCE_CHARS, "bm25_k1": _TUNED.bm25_k1, "bm25_b": _TUNED.bm25_b}
    veto = None
    if lower or (CORROBORATION_OVERLAP, CONFLICT_OVERLAP) != (_ORIGINAL.corroboration_overlap, _ORIGINAL.conflict_overlap):
        # Less agreement or a lower weight can also weaken what speaks against a statement. The original settings
        # therefore keep the last word on what is withheld.
        original = lumo.gate(query, passages, budget_chars, text_key, classify, same_overlap=_ORIGINAL.corroboration_overlap,
                             conflict_overlap=_ORIGINAL.conflict_overlap, **shared)
        allowed = {(f.doc, f.position) for f in original.facts if f.K >= 1}

        def veto(f: Fact) -> bool:
            return (f.doc, f.position) not in allowed or f.K - lower.get(f.cls, 0) < 1

    result = lumo.gate(query, passages, budget_chars, text_key, classify, per_passage=PER_PASSAGE_MAX_SENTENCES,
                       same_overlap=CORROBORATION_OVERLAP, conflict_overlap=CONFLICT_OVERLAP, rank_boost=_RANK_BOOST, veto=veto, **shared)
    result.facts += removed
    result.sentences_in += len(removed)
    result.chars_in += sum(len(f.text) for f in removed)
    result.instructions += len(removed)
    result.blocked += len(removed)
    return result


def gate_procedures(blocks: list[str], budget_chars: int, max_items: int) -> list[int]:
    """Indices of the recalled procedures that fit, best first. A procedure is kept whole or left out: half a template
    is worse than none."""
    kept: list[int] = []
    used = 0
    for i, block in enumerate(blocks):
        if len(kept) >= max_items:
            break
        if used + len(block) + 1 <= budget_chars:
            kept.append(i)
            used += len(block) + 1
    return kept


__all__ = ["SOURCE_WEIGHTS", "Dispute", "Fact", "GateResult", "bm25", "gate", "gate_procedures", "instruction_in",
           "is_self_referential", "passage_class", "relate", "split_sentences", "tokens", "url_class"]
