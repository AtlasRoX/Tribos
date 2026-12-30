"""
Whether a revision is still the whole answer.

A revision is asked to correct a few statements and to return the complete answer. A model sometimes returns the
corrected line alone, or a remark ("I corrected part (c); the rest is unchanged"). Such a text passes every check of its
claims, because it hardly makes any, and would replace the parts that were right. `lost_from` compares it with the draft:
the parts, the length and the results of the sentences that nobody found fault with. It says nothing about whether the
revision is right.

A part is still there when the revision has its label or heading and says something of its size under it, or when most of
its sentences stand elsewhere in the revision.

An answer can also lose its end before it is ever revised: the model reached its output limit and could not go on
(`RunContext.cut_off`). `cut_off_note` says so under the answer.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from ...writer.edit_guard import Quantity, plain, quantities

if TYPE_CHECKING:
    from .context import RunContext


class IncompleteRevision(RuntimeError):
    """A revision left out a part of the answer that it was not asked to change; the draft before it stands."""


MIN_SHARE = 0.6  # of the draft's words that no defect concerns
MIN_SHARE_OPEN = 0.35  # when a defect concerns the answer as a whole: then more of it may rightly go
MIN_PART_SHARE = 1 / 3  # of the words of one part, when it had at least MIN_PART_WORDS
MIN_PART_WORDS = 8

_LABEL = r"\d{1,2}[a-h]|[a-z]|i{1,3}|iv|vi{0,3}|\d{1,2}"
_LEAD = r"^[ \t]*(?:>[ \t]*)*(?P<mark>#{1,6}[ \t]+|[-*+][ \t]+)?(?:\*\*|__)?"
# "(a)", "a)", "**(b)**", "1(a)", "Part 2:", and "### 1. Title": a number at the start of a plain line only orders a list.
_PART_RE = re.compile(rf"{_LEAD}(?:(?:part|task|question|problem)\s+\(?(?P<word>{_LABEL})\b\)?|\((?P<both>{_LABEL})\)|"
                      rf"(?P<two>\d{{1,2}}[ ]?\([a-h])\)|(?P<one>[a-z]|i{{1,3}}|iv|vi{{0,3}})\)|(?P<dot>{_LABEL})[.):])(?=[\s:.*_]|$)", re.I)
_HEADING_RE = re.compile(r"^[ \t]*(?:#{1,6}[ \t]+(?P<hash>.+?)[ \t]*#*|\*\*(?P<bold>[^*\n]{2,80})\*\*[ \t]*:?)[ \t]*$")
_BOLD_LEAD_RE = re.compile(r"(?m)^[ \t]*(?:[-*+][ \t]+)?\*\*([^*\n]{2,80})\*\*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])[)\]\"'*_]*\s+|(?<=[。！？।])\s*|\n+")
_CODE_RE = re.compile(r"^[ \t]*```.*?(?:^[ \t]*```[ \t]*$|\Z)", re.S | re.M)  # numbers in a program are no results
# Chinese and Japanese put no spaces between words: each character counts as one. In every other script a word is a run
# without digits, punctuation and mathematical signs; [^\W\d_] would break a word at the vowel signs of Indian scripts.
_CJK = r"\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"
_WORD_RE = re.compile(rf"[{_CJK}]|[^\s\d\x00-\x40\x5b-\x60\x7b-\xbf×÷\u2000-\u2bff\u3000-\u303f\uff00-\uff20।॥{_CJK}]+")
_CJK_RE = re.compile(f"[{_CJK}]")
_SMALL_WORDS = frozenset(
    "a an the of in on at to for from by with and or but as is are was were be it its this that these those which there "
    "here then thus so hence we you therefore value result part answer".split())
# What a model writes about its revision instead of the answer.
_REMARK_RE = re.compile(
    r"\bI(?:\s+have|['’]ve)?\s+(?:only\s+)?(?:corrected|revised|fixed|updated|changed|recomputed|recalculated)\b|"
    r"\b(?:rest|others?|remaining|everything\s+else|parts?|sections?|remainder)\b[^.\n]{0,60}"
    r"\b(?:unchanged|as\s+before|not\s+changed|the\s+same\s+as)\b", re.I)
# What stands in the place of a part that was left out: "(unchanged)", "See above.", "No change needed."
_UNSAID_RE = re.compile(
    r"\b(?:unchanged|omitted|identical)\b|\b(?:no|not|without)\s+(?:further\s+|been\s+|any\s+)?(?:chang|correct|revis|modif)\w*|"
    r"\bas\s+(?:(?:it\s+)?(?:was|is)\s+)?(?:before|above|stated|given|written|shown|previously|in\s+(?:the|my|your)\s+(?:\w+\s+)?(?:draft|answer|version))\b|"
    r"\bsame\s+(?:as|content|text)\b|\bsee\s+(?:above|before|(?:the\s+|my\s+)?(?:draft|previous|original|earlier))\b|"
    r"\b(?:remains?|stays?|is|was)\s+(?:still\s+)?(?:correct|right|valid|the\s+same)\b", re.I)
# Factors between a unit and its usual multiples, for units that the unit reader does not reduce (N mm, minutes, hours).
_FACTORS = tuple(f for p in (1.0, 1e3, 1e6, 1e9, 60.0, 3600.0) for f in (p, 1 / p))


def _key(text: str) -> str:
    """`text` without LaTeX commands, markup, spaces and case, to find a quoted statement in the answer again."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", re.sub(r"\\[A-Za-z]+", "", text or "")).lower())


def _exact(text: str) -> str:
    """`text` without emphasis, list marks and spacing: equal for a sentence that was only copied."""
    return " ".join(re.sub(r"\*\*|__|^\s*(?:[-*+>#]+\s+)+", " ", text).split())


def _words(text: str) -> set[str]:
    words = (w.lower() for w in _WORD_RE.findall(text))
    return {re.sub(r"(?:ing|ed|es|s|ly)$", "", w) if len(w) > 4 else w for w in words if w not in _SMALL_WORDS}


def _long_words(text: str) -> set[str]:
    """The words without the symbols of formulas, which every part of a calculation shares."""
    return {w for w in _words(_plain(text)) if len(w) > 2 or _CJK_RE.match(w)}


def _size(text: str) -> int:
    """How many words `text` has."""
    text = _plain(text)
    return len(text.split()) + len(_CJK_RE.findall(text))


def _sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_RE.split(text or "") if s.strip()]


def _readable(text: str) -> str:
    """Table rows as plain lines: read one at a time, a row would be taken for a table's header."""
    return re.sub(r"(?m)^[ \t]*\|(.*)\|[ \t]*$", lambda m: " ; ".join(m.group(1).split("|")), text)


def _plain(text: str) -> str:
    return plain(_readable(text))


def _quantities(text: str) -> list[Quantity]:
    return quantities(_readable(text))


def flagged_sentences(draft: str, defects: Iterable[Any]) -> tuple[list[str], bool]:
    """(the sentences of the draft that the defects are about, whether every defect was found in one)."""
    sentences = [(s, _key(s)) for s in _sentences(draft)]
    found: list[str] = []
    all_found = True
    for d in defects:
        quoted = [getattr(d, "sentence", None), getattr(d, "claim", None)]
        if not any(quoted):
            description = str(getattr(d, "description", "") or "")
            quoted = [*re.findall(r"[\"“']([^\"”']{3,})[\"”']", description), *description.split(": ", 1)[1:]]
        hits: list[str] = []
        for q in quoted:
            # An identifier is quoted with its kind ("DOI 10.1234/x"), which the text may write in another way.
            wanted = _key(re.sub(r"^(?:doi|pmid|arxiv)[\s:]+", "", str(q or ""), flags=re.I))
            if len(wanted) >= 2:
                hits += [s for s, key in sentences if wanted in key or (len(key) >= 6 and key in wanted)]
        found += hits
        all_found = all_found and bool(hits)
    return list(dict.fromkeys(found)), all_found


def _units(q: Quantity) -> tuple[tuple[str, int], ...]:
    """The unit without its prefixes: "kPa" and "MPa" name one kind of value."""
    return _without_prefixes(q.unit)


@lru_cache(maxsize=512)
def _without_prefixes(unit: tuple[tuple[str, int], ...]) -> tuple[tuple[str, int], ...]:
    from ...verify.verifier import cased_unit_key

    return tuple(sorted((str(cased_unit_key(name)[0]), power) for name, power in unit))


def _same_value(a: Quantity, b: Quantity) -> bool:
    """One value, whatever its rounding and the multiple of the unit it is given in."""
    if a.unit and b.unit and _units(a) != _units(b) and min(a.digits, b.digits) < 3:
        return False  # "5 kN" is not "5 A"
    return any(abs(a.value - f * b.value) <= max(0.5 * a.ulp, 0.5 * f * b.ulp) * 1.000001 for f in _FACTORS
               if f == 1.0 or (a.unit and b.unit) or ((a.unit or b.unit) and min(a.digits, b.digits) >= 2))


def _stated_before(a: Quantity, b: Quantity) -> bool:
    """Whether `a` repeats `b`. The "2" of a formula, "wL^2/8", is no earlier statement of "100 MPa" or of "2.5"."""
    return _units(a) == _units(b) and (b.digits >= 2 or a.digits == b.digits) and _same_value(a, b)


def _finder(values: list[Quantity], same: Callable[[Quantity, Quantity], bool] = _same_value) -> Callable[[Quantity], bool]:
    """Whether a value is one of `values` (`same`). An answer can list a thousand of them: all are compared at once,
    and only what is near is looked at."""
    import numpy as np

    factors = np.array(_FACTORS)
    scaled = np.outer([q.value for q in values], factors)
    widths = np.outer([q.ulp for q in values], factors)

    def find(q: Quantity) -> bool:
        near = np.abs(scaled - q.value) <= 0.50001 * np.maximum(widths, q.ulp)
        return any(same(q, values[i]) for i in np.flatnonzero(near.any(axis=1)))

    return find


def _is_result(q: Quantity, sentence: str) -> bool:
    """A number that states something: with a unit, after an equals sign, or of three digits. Not a year or a count."""
    if q.unit:
        return True
    if re.search(rf"[=≈]\s*\{{?\s*{re.escape(q.number)}", _plain(sentence)):
        return True
    return q.digits >= 3 and not re.fullmatch(r"(?:19|20)\d\d", q.number)


def _lost_quantity(kept_sentences: list[str], flagged: list[str], revised: str, question: str) -> str | None:
    """A result of a sentence without a defect that the revision neither repeats nor replaces by a new value for the same
    thing (a value that rests on a corrected one changes with it)."""
    given = _finder(_quantities(question))
    known = _finder([q for s in flagged for q in _quantities(s) if _is_result(q, s) and not given(q)])
    after = _quantities(revised)
    there = _finder(after)
    copied = {_exact(s) for s in _sentences(revised)}
    has_table = bool(re.search(r"(?m)^[ \t]*\|.*\|[ \t]*$", revised))
    windows: list[tuple[set[str], list[Quantity]]] = []
    is_new = given  # until a value is missed for the first time
    for sentence in kept_sentences:
        if _exact(sentence) in copied:
            continue
        stated = _quantities(sentence)
        if any(q.digits >= 2 and known(q) for q in stated):
            continue  # it uses a value that was found wrong: it may go with it
        words = _words(_plain(sentence))
        if len(words) < 2 and not (sentence.lstrip().startswith("|") and not has_table):
            continue  # a line of a derivation, or a row of a table that is still there: nothing says what its number is
        for q in stated:
            if not _is_result(q, sentence) or there(q) or given(q):
                continue
            if not windows:
                old = _finder([b for s in (*kept_sentences, *flagged) for b in _quantities(s)], _stated_before)
                is_new = _finder([a for a in after if not old(a)])
                single = [(_words(_plain(s)), _quantities(s)) for s in _sentences(revised)]
                # A sentence may have been split in two.
                windows = [*single, *((a[0] | b[0], a[1] + b[1]) for a, b in zip(single, single[1:], strict=False))]
            others = [o for o in stated if o is not q and _units(o) == _units(q)]
            if not words or not any(len(words & w) >= 0.5 * len(words)
                                    and any(_units(r) == _units(q) and (is_new(r) or any(_same_value(r, o) for o in others))
                                            for r in found)
                                    for w, found in windows):
                return q.text
    return None


def _label(line: str) -> str:
    m = _PART_RE.match(line)
    if m is None or (m.group("dot") and not (m.group("mark") or "").startswith("#") and not _HEADING_RE.match(line)):
        return ""
    label = next(g for g in (m.group("word"), m.group("both"), m.group("two"), m.group("one"), m.group("dot")) if g)
    return re.sub(r"\W", "", label).lower()


@dataclass
class _Part:
    """"(a)", "Part 2", "### Method", or a lead in bold: "**Stress.** The largest ..."."""

    label: str
    title: str
    text: str  # with the first line, unless that is a heading


def _parts(text: str, leads: bool = False) -> list[_Part]:
    """The parts of an answer. What comes before the first one is not a part. `leads`: a lead in bold opens one too."""
    out: list[tuple[str, str, list[str]]] = []
    fenced = False
    for line in (text or "").splitlines():
        fence = line.lstrip().startswith(("```", "~~~"))
        fenced = fenced != fence
        heading = None if fenced or fence else _HEADING_RE.match(line)
        label = "" if fenced or fence else _label(line)
        lead = _BOLD_LEAD_RE.match(line) if leads and not (fenced or fence or heading) else None
        if heading or label or lead:
            title = (heading.group("hash") or heading.group("bold") or "") if heading else lead.group(1) if lead else ""
            out.append((label, title, [] if heading else [line]))
        elif out:
            out[-1][2].append(line)
    return [_Part(label, title, "\n".join(lines)) for label, title, lines in out]


def _title_words(title: str) -> set[str]:
    """The words of a title; of "The result" and "Answer" the small words too, because there are no others."""
    return _words(title) or {w.lower() for w in _WORD_RE.findall(title)}


def _partners(before: list[_Part], after: list[_Part]) -> list[int | None]:
    """For each part of the draft the part of the revision that takes its place: the one with its label, its title, or most
    words of its title. A label or a title that the draft has twice needs two partners."""
    names = [{n for n in (p.label, _key(p.title) or p.title) if n} for p in after]
    copied = [{_exact(s) for s in _sentences(p.text)} for p in after]
    places: dict[str, list[int]] = {}
    for j, own in enumerate(names):
        for name in own:
            places.setdefault(name, []).append(j)
    title_words = [_title_words(p.title) | {w.lower() for w in _WORD_RE.findall(p.title)} for p in after]
    out: list[int | None] = [None] * len(before)
    used: set[int] = set()
    for need_sentence in (True, False):  # first the parts that can be told by a sentence they kept
        for i, part in enumerate(before):
            if out[i] is not None:
                continue
            title = _key(part.title) or part.title
            same = [j for j in places.get(part.label or title, []) if j not in used]
            if part.label and title:  # "1. Stress" in the place of "2. Stress": the title says which part it is
                same = [j for j in same if title in names[j]] or [j for j in places.get(title, []) if j not in used] or same
            if need_sentence:
                sentences = {_exact(s) for s in _sentences(part.text)}
                same = [j for j in same if sentences & copied[j]]
            if same:
                out[i] = same[0]
                used.add(same[0])
    titles = {_key(p.title) or p.title for p in before if p.title}
    for i, part in enumerate(before):
        if out[i] is None and (named := _title_words(part.title)):
            # A heading that another part of the draft has too stands for that part only.
            out[i] = next((j for j, words in enumerate(title_words) if len(named & words) >= 0.6 * len(named)
                           and not (j in used and titles & names[j])), None)
    return out


def _states(text: str) -> bool:
    """Whether `text` gives a formula or a result."""
    return bool(re.search(r"[=≈<>≤≥]", text)) or any(_is_result(q, text) for q in _quantities(text))


def _says_nothing(text: str, draft: str, sure: str = "") -> bool:
    """Nothing but dots, or a remark in the place of the content that the draft has. "The pressure stays the same" is
    content when the draft says no more than that about the pressure. A remark can be worded in many ways: a few words that
    have nothing in common with a part that gave a formula or a result are one too. `sure`: the sentences of the draft that
    do not rest on a wrong value, because "It fails" may well replace a result that did."""
    first, _, more = text.strip().partition("\n")
    if lead := _BOLD_LEAD_RE.match(first):
        first = first[lead.end():]
    elif mark := _PART_RE.match(first):
        first = first[mark.end():]
    text = f"{first}\n{more}"
    if not re.search(r"\w", text):
        return True
    if _size(text) > 15 or _states(text):
        return False
    other = not _long_words(text) & _long_words(draft)
    return (other or _states(draft)) if _UNSAID_RE.search(text) else other and _states(sure)


def _lost_part(draft: str, flagged: list[str], revised: str, labelled_only: bool) -> str | None:
    """A part of the draft that the revision left out, or kept in name only."""
    after = _parts(revised, leads=True)
    gone = {_key(s) for s in flagged}
    wrong = _finder([q for s in flagged for q in _quantities(s) if _is_result(q, s)])
    copied = {_exact(s) for s in _sentences(revised)}
    keys, values = _key(revised), _finder(_quantities(revised))
    content: list[set[str]] = []

    def stands(sentence: str) -> bool:
        """Whether the revision says this somewhere: a formula by its text or its values, a sentence by its words."""
        if _exact(sentence) in copied:
            return True
        words = _long_words(sentence)
        if len(words) >= 2:
            content[:] = content or [_long_words(s) for s in _sentences(revised)]
            return any(len(words & other) >= 0.8 * len(words) for other in content)
        results = [q for q in _quantities(sentence) if _is_result(q, sentence)]
        return all(values(q) for q in results) if results else len(key := _key(sentence)) >= 3 and key in keys

    def moved(sentences: list[str]) -> bool:
        said = [s for s in sentences if len(_long_words(s)) >= 2] or sentences
        return sum(1 for s in said if stands(s)) >= MIN_SHARE * len(said)

    for leads in (False, True):
        before = _parts(draft, leads)
        partners = _partners(before, after)
        taken = sorted({j for j in partners if j is not None})
        until = dict(zip(taken, [*taken[1:], len(after)], strict=False))
        for part, partner in zip(before, partners, strict=True):
            rest = [s for s in _sentences(part.text) if _key(s) not in gone]
            if sum(map(_size, rest)) < 3 and not any(map(_states, rest)):
                continue  # an empty heading, or a part that held nothing but the statement at fault
            name = f"({part.label})" if part.label else f"\"{part.title}\""
            if partner is None:
                if not leads and (part.label or not labelled_only) and not moved(rest):
                    return name
                continue
            # Headings that only the revision has belong to the part before them.
            now = "\n".join(p.text if p is after[partner] else f"{p.title}\n{p.text}" for p in after[partner:until[partner]])
            # What rests on a wrong value may go with it.
            free = [s for s in rest if not any(q.digits >= 2 and wrong(q) for q in _quantities(s))]
            size = sum(map(_size, free))
            if _says_nothing(now, "\n".join(rest), "\n".join(free)):
                if (now.strip() or part.label or size >= MIN_PART_WORDS) and not moved(rest):
                    return name
            elif (size >= MIN_PART_WORDS and _size(now) < MIN_PART_SHARE * size and (part.label or not labelled_only)
                  and not moved(free)):
                return name
    return None


def lost_from(draft: str, revised: str, defects: Iterable[Any] | None = None, question: str = "") -> str | None:
    """What a revision has lost of the draft, in words, or None when it is still the whole answer.

    `defects`: what the revision was asked to correct; their sentences may change or go. None: it was asked to improve the
    answer as a whole."""
    if not (draft or "").strip():
        return None
    if not (revised or "").strip():
        return "the revision is empty"
    flagged, all_found = flagged_sentences(draft, defects) if defects is not None else ([], False)
    keys = {_key(s) for s in flagged}
    kept = [s for s in _sentences(draft) if _key(s) not in keys]
    prose = [s for s in _sentences(_CODE_RE.sub("\n", draft)) if _key(s) not in keys]
    size = _size(revised)
    if _REMARK_RE.search(revised) and (size < MIN_SHARE * _size(draft)
                                       or (_quantities(draft) and not _quantities(revised))):
        return "it describes the change instead of giving the answer"
    if part := _lost_part(draft, flagged, revised, labelled_only=not all_found):
        return f"part {part} is missing"
    if all_found and (value := _lost_quantity(prose, flagged, _CODE_RE.sub("\n", revised), question)):
        return f"{value} is missing"
    if size < (MIN_SHARE if all_found else MIN_SHARE_OPEN) * sum(map(_size, kept)):
        return "most of the answer is missing"
    return None


MIN_NEW_WORDS = 4  # of a sentence after the cut that counts as more of the answer


def _goes_on(before: str, after: str) -> bool:
    """Whether `after` says more beyond the place where `before` stopped: not only an end for the broken sentence, but a
    whole new sentence. False when that place is not found."""
    old, new = _sentences(before), _sentences(after)
    known = {_exact(s) for s in old}
    # The broken sentence itself, else the one before it; then the next sentence is the broken one with its end.
    for back, sentence in enumerate(reversed(old[-2:])):
        key, words = _key(sentence), _long_words(sentence)
        for i in range(len(new) - 1, -1, -1):
            if (len(key) >= 6 and _key(new[i]).startswith(key)) or (
                    len(words) >= 2 and len(words & _long_words(new[i])) >= 0.8 * len(words)):
                return any(_exact(s) not in known and _size(s) >= MIN_NEW_WORDS for s in new[i + 1 + back:])
    return False


def settle_cut_off(run: RunContext, before: str, after: str) -> None:
    """After a new text replaced an answer without its end: the mark goes only when the text shows that the end is there now.
    It names every part the question asks for, and the old text did not, or it goes on after the place of the cut."""
    if not getattr(run, "cut_off", ""):
        return
    from ...writer.outline import task_outline

    asked = {label.lower() for label, _ask in run.answer_outline or task_outline(run.resolved_query or run.query or "")}
    had, there = _named_parts(before), _named_parts(after)
    if asked & there and asked - there:
        return
    if (asked and not asked - there and asked - had) or _goes_on(before, after):
        run.cut_off = ""


def _named_parts(text: str) -> set[str]:
    """The labels of an answer; "(b)" below "2." counts as "b" and as "2b", "(i)" below "(b)" as "i" and as "bi"."""
    out: set[str] = set()
    number = letter = ""
    for part in _parts(text):
        if not part.label or (part.text.strip() and _says_nothing(part.text, "")):
            continue
        out.add(part.label)
        if part.label.isdigit():
            number, letter = part.label, ""
            continue
        out |= {number + part.label, letter + part.label, number + letter + part.label}
        if not re.fullmatch(r"[ivx]+", part.label):
            letter = part.label
    return out


def cut_off_note(run: RunContext) -> str:
    """The answer, with a last paragraph that says why its end is missing. An answer whose exact form the user fixed stays
    as it is: the task status carries the reason."""
    text = run.candidate_response or ""
    contract = getattr(run, "output_contract", None)
    if not getattr(run, "cut_off", "") or not text.strip() or (contract is not None and contract.strict_form):
        return text
    return (f"{text.rstrip()}\n\n> **The end of this answer is missing**: {run.cut_off}. "
            "Ask again, or ask for the missing part on its own.")


__all__ = ["IncompleteRevision", "cut_off_note", "flagged_sentences", "lost_from", "settle_cut_off"]
