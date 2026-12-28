"""
What a copy-edit may not change: quantities, polarity and caveats.

The copy editor (tribos.writer.editor) is a language model asked to change presentation only. These checks compare its text
with the draft and name the first change of content. They are deterministic and strict: an edit they cannot follow is
refused, and the cleaned draft stays.

- Quantities: every signed number of the draft is in the edit with its unit, and the other way round, equal or rounded to
  at least three significant digits. Two values may not change places.
- Polarity: what the draft negates stays negated, nothing else becomes negated, and a word is not replaced by its opposite.
- Caveats: every sentence with a negation, a limitation or an uncertainty keeps a counterpart that says the same.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

# ---------------------------------------------------------------------------------------------------------
# One spelling for what presentation may change
# ---------------------------------------------------------------------------------------------------------
IDENT_RE = re.compile(r"10\.\d{4,9}/[^\s)\]>\"']+|arXiv:\s?\d{4}\.\d{4,5}(?:v\d+)?|https?://[^\s)\]>\"']+", re.I)
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = tuple((re.compile(p, f), r) for p, r, f in (
    (r"</?[a-z][^<>\n]*>", " ", re.I),
    (r"^[ \t]*(?:>[ \t]*)+", "", re.M),
    # Numbers that only order the text: "### 1. Title", "2) item", "[q1]", "Task 3".
    (r"^[ \t]*(?:[-*+][ \t]+)?(?:#{1,6}[ \t]*)?(?:\*\*)?(?:\(?\d{1,2}[.)]|\[q\d+\])(?=[ \t*])", " ", re.M),
    (r"^[ \t]*#{1,6}[ \t]*", "", re.M),
    (r"\b(?:step|task|part|section|question|item)\s+\d{1,2}\b(?!\s*[.·*/^]?\d)", " ", re.I),
    (r"[−–](?=\d)|−", "-", 0), (r"[⋅∙]", "·", 0), (r"µ", "μ", 0),
    (r"(?<=[\w)])\*\*(?=[\d(-])", "^", 0), (r"\*\*", " ", 0),
    (r"_(?:\{[^{}]*\}|[A-Za-z0-9]+)", "", 0),
    (r"\\(?:mathrm|text|operatorname|mathbf|textbf|textit|rm)\s*\{([^{}]*)\}", r"\1", 0),
    (r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", 0),
    (r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", 0),
    (r"(?<=\d)(?:,|\{,\}|\\,)(?=\d{3}(?!\d))", "", 0),
    (r"\\(?:cdot|times)\b|(?<=\d)\s*[×x]\s*(?=10\^)|\*", "·", 0), (r"\\pm\b|\+/-", "±", 0),
    (r"\\(?:leqslant|leq|le)\b|<=", "≤", 0), (r"\\(?:geqslant|geq|ge)\b|>=", "≥", 0), (r"\\lt\b", "<", 0),
    (r"\\gt\b", ">", 0), (r"\\neq?\b|!=", "≠", 0), (r"\\(?:approx|simeq)\b", "≈", 0),
    (r"\\Omega\b", "Ω", 0), (r"\\mu\b", "μ", 0), (r"\^?\s*\{?\\circ\b\}?", "°", 0), (r"\\%", "%", 0),
    (r"\\[,;:! ]|\\(?:left|right|quad|qquad)\b|[~$`]", " ", 0),
    (r"\^\s*\{\s*([^{}]*?)\s*\}", r"^\1", 0),
    (r"([=(≈<>≤≥,:|])[ \t]*-[ \t]+(?=\d)", r"\1 -", 0),
))
_TABLE_ROW_RE = re.compile(r"^\s*\|(.*)\|\s*$")
_HEADER_UNIT_RE = re.compile(r"[(\[]\s*([^()\[\]]+?)\s*[)\]]\s*$")


def plain(text: str) -> str:
    """`text` without markup, ordering numbers, identifiers and LaTeX spelling, so that only content differs. A table cell
    becomes a line of its own that carries its row name, its column name and the unit of the column's header."""
    out = IDENT_RE.sub(" ", text or "")
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + m.group(0).translate(_SUPERSCRIPTS), out)
    for pattern, new in _REWRITES:
        out = pattern.sub(new, out)
    lines: list[str] = []
    header: list[str] | None = None
    for line in out.splitlines():
        row = _TABLE_ROW_RE.match(line)
        if not row:
            header = None
            lines.append(line)
            continue
        cells = [c.strip() for c in row.group(1).split("|")]
        if header is None:
            header = cells
            continue
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        for name, cell in zip(header, cells):
            unit = _HEADER_UNIT_RE.search(name)
            unit_text = unit.group(1) if unit and re.search(r"\d$", cell) else ""
            title = name[:unit.start()] if unit else name
            lead = "" if cell is cells[0] else cells[0]
            lines.append(f"{lead} {title} {cell} {unit_text}.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------
# Quantities
# ---------------------------------------------------------------------------------------------------------
_NUMBER_RE = re.compile(r"(?<![\w.])(?P<sign>(?<![)\]])-)?(?P<whole>\d+)(?:\.(?P<frac>\d+))?"
                        r"(?:[eE](?P<e>[+-]?\d+)|\s*·\s*10\^(?P<p>[+-]?\d+))?(?!\.?\d)")
_UNIT_WORDS = {
    "percent": "%", "second": "s", "seconds": "s", "sec": "s", "minute": "min", "minutes": "min", "mins": "min",
    "hour": "h", "hours": "h", "hr": "h", "hrs": "h", "days": "day", "weeks": "week", "months": "month", "years": "year",
    "metre": "m", "metres": "m", "meter": "m", "meters": "m", "kelvin": "K", "volts": "V", "volt": "V", "watts": "W",
    "watt": "W", "newtons": "N", "newton": "N", "joules": "J", "joule": "J", "pascals": "Pa", "pascal": "Pa",
    "degree": "°", "degrees": "°", "deg": "°", "ohm": "Ω", "ohms": "Ω", "radians": "rad", "litres": "L", "liters": "L",
}
_UNIT_TOKEN = (
    r"(?:(?:da|[pnuμmcdkMGTP])?(?:eV|Hz|Pa|Wb|Bq|Gy|Sv|mol|cd|lm|lx|bar|cal|Wh|rad|m|s|g|A|K|N|J|W|C|V|F|T|H|S|L|l|Ω)|"
    r"°[CF]?|%|atm|dB|rpm|ppm|ppb|psi|ksi|ft|lbf?|mph|Å|h|min|day|week|month|year|"
    + "|".join(sorted(_UNIT_WORDS, key=len, reverse=True)) + r")"
)
_UNIT_RE = re.compile(rf"(?P<sep>\s*[/·]\s*|\s+|)(?P<unit>{_UNIT_TOKEN})(?![A-Za-zμΩ])(?:\^(?P<exp>-?\d))?")
_RELATION_RE = re.compile(r"([<>≤≥≠±])\s*$")
_SHARES_UNIT_RE = re.compile(r"\s*(?:,|and|or|to|vs\.?|versus|-|±|,\s*and)\s*", re.I)
_WORD_RE = re.compile(r"[A-Za-zΑ-Ωα-ω][A-Za-zΑ-Ωα-ω'’]*")
_CLAUSE_END_RE = re.compile(r"[.;!?]\s|\n")
_STOPWORDS = frozenset(
    "a an the of in on at to for from by with and or but as is are was were be been being has have had it its this that these "
    "those which there here then thus so hence we you they he she i our your their his her than into over under per so since "
    "because while where when if also both each about approximately roughly equals equal gives give giving becomes value "
    "values result results respectively only very not no nor".split())


@dataclass
class Quantity:
    value: float
    ulp: float  # one unit in the last written place
    digits: int  # significant digits
    number: str
    text: str
    unit: tuple[tuple[str, int], ...] = ()
    shared_unit: tuple[tuple[str, int], ...] = ()  # of the next value: "5 and 7 MPa"
    relation: str = ""
    label: frozenset[str] = frozenset()

    def __str__(self) -> str:
        return self.text


def _unit_after(text: str, pos: int) -> tuple[tuple[tuple[str, int], ...], int]:
    powers: dict[str, int] = {}
    first = True
    while m := _UNIT_RE.match(text, pos):
        sep = m.group("sep").strip()
        if first and sep:  # "5 / s" and "2·g" are products, not a value with a unit
            break
        name = _UNIT_WORDS.get(m.group("unit"), m.group("unit"))
        power = int(m.group("exp") or 1)
        powers[name] = powers.get(name, 0) + (-power if sep == "/" else power)
        pos, first = m.end(), False
    return tuple(sorted((n, p) for n, p in powers.items() if p)), pos


def rounds_to(shown: Quantity, source: Quantity) -> bool:
    """Whether `shown` is `source`, or `source` rounded to at least three significant digits. Signs count."""
    if math.isclose(shown.value, source.value, rel_tol=1e-9, abs_tol=1e-300):
        return True
    return (shown.digits >= 3 and shown.ulp > source.ulp * 1.5
            and abs(shown.value - source.value) <= 0.5 * shown.ulp * 1.000001)


def quantities(text: str) -> list[Quantity]:
    """The signed numbers of `text` with their units, the relation written before them and the words that name them."""
    source = plain(text)
    out: list[Quantity] = []
    previous_end = 0
    for m in _NUMBER_RE.finditer(source):
        if m.start() < previous_end:  # the power of a unit: "m s^-1"
            continue
        frac, power = m.group("frac") or "", int(m.group("e") or m.group("p") or 0)
        try:
            value = float(f"{m.group('sign') or ''}{m.group('whole')}.{frac or 0}e{power}")
            ulp = 10.0 ** (power - len(frac))
        except (ValueError, OverflowError):
            continue
        unit, end = _unit_after(source, m.end())
        before = _CLAUSE_END_RE.split(source[previous_end:m.start()])[-1]
        words = _content_words(before)
        if not words:
            words = _content_words(re.split(r"[.;!?,\n\d]", source[end:end + 80])[0])
        relation = _RELATION_RE.search(source[max(0, m.start() - 6):m.start()])
        if out and not out[-1].unit and _SHARES_UNIT_RE.fullmatch(source[previous_end:m.start()]):
            out[-1].shared_unit = unit
        out.append(Quantity(value, ulp, len((m.group("whole") + frac).lstrip("0")), m.group(0).strip(),
                            source[m.start():end].strip(), unit,
                            relation=relation.group(1) if relation else "", label=frozenset(words)))
        previous_end = end
    return out


def _same(a: Quantity, b: Quantity) -> bool:
    """One is the other or a rounding of it, with the same unit and relation."""
    units = a.unit == b.unit or bool(a.shared_unit and a.shared_unit == b.unit) or bool(b.shared_unit and b.shared_unit == a.unit)
    return units and a.relation == b.relation and (rounds_to(a, b) or rounds_to(b, a))


def _swapped(draft: list[Quantity], edited: list[Quantity]) -> str | None:
    """A value that the edit gives the name of another value, whatever the units: "a thickness of 145.2 MPa"."""
    names: dict[tuple[float, tuple[tuple[str, int], ...]], set[str]] = {}
    for q in draft:
        names.setdefault((q.value, q.unit), set()).update(q.label)
    distinct = _distinct(draft)
    own_keys: dict[tuple[float, float, tuple[tuple[str, int], ...]], set[tuple[float, tuple[tuple[str, int], ...]]]] = {}
    for e in edited:
        shown = (e.value, e.ulp, e.unit)
        if shown not in own_keys:
            own_keys[shown] = {(q.value, q.unit) for q in distinct if _same(e, q)}
        own = own_keys[shown]
        if len(own) != 1 or not e.label:
            continue
        mine = names[next(iter(own))]
        for key, other in names.items():
            if key not in own and e.label & (other - mine) and not e.label & (mine - other):
                return e.text
    return None


def _distinct(found: list[Quantity]) -> list[Quantity]:
    return list({(q.value, q.ulp, q.unit, q.shared_unit, q.relation): q for q in found}.values())


def _states_fact(shown: Quantity, fact: Quantity, known: tuple[Quantity, ...]) -> bool:
    """Whether the edit states a computed result as it is. Most computed results are plain numbers: the unit it is given
    must then be one that the draft or the question uses, and "> 5" is no way to state a computed 5."""
    if not rounds_to(shown, fact) or shown.relation not in ("", fact.relation):
        return False
    if fact.unit or not shown.unit:
        return shown.unit == fact.unit
    return any(shown.unit in (q.unit, q.shared_unit) for q in known)


def changed_quantities(draft: str, edited: str, question: str, computed: str) -> str | None:
    """The first quantity the edit changes, drops, adds or swaps, in words."""
    before, after = quantities(draft), quantities(edited)
    distinct_before, distinct_after = _distinct(before), _distinct(after)
    for q in distinct_before:
        if not any(_same(e, q) for e in distinct_after):
            return f"the edit changes or drops {q.text}"
    asked, facts = quantities(question), quantities(computed)
    for e in distinct_after:
        if not any(_same(e, q) for q in (*distinct_before, *asked)) and not any(
                _states_fact(e, f, (*distinct_before, *asked)) for f in facts):
            return f"the edit introduces numbers not in the draft or the computed results: {e.text}"
    swapped = _swapped(before, after)
    return f"the edit gives {swapped} the name of another value" if swapped else None


# ---------------------------------------------------------------------------------------------------------
# Polarity and caveats
# ---------------------------------------------------------------------------------------------------------
_NEGATOR_RE = re.compile(r"\b(?:not|no|never|cannot|without|neither|nor|unable\s+to|fail(?:s|ed)?\s+to|lacks?|none)\b|n['’]t\b", re.I)
_HEDGE_RE = re.compile(
    r"\b(?:may|might|could|possibly|perhaps|probably|likely|unlikely|suggest\w*|(?:appears?|seems?)\s+(?:to|that)|preliminary|tentative\w*|"
    r"assum\w*|uncertain\w*|limitations?|limited|caveats?|unverified|unchecked|untested|unconfirmed|unavailable|unknown|unless|"
    r"provided\s+that|only\s+(?:if|for|when|where|valid|under)|estimat\w*|neglect\w*|ignor\w*|idealis\w*|idealiz\w*|depends?|"
    r"should\s+be\s+(?:checked|confirmed|verified|validated|treated)|insufficient\w*|incomplete|inconclusive)\b", re.I)
_OPPOSITES = tuple(tuple(frozenset(side.split()) for side in pair.split("|")) for pair in (
    "increase increases increased increasing|decrease decreases decreased decreasing", "above exceeds exceed|below",
    "greater larger higher more|less smaller lower fewer", "maximum maximal|minimum minimal", "true correct|false wrong incorrect",
    "pass passes passed|fail fails failed", "converge converges converged convergent|diverge diverges diverged divergent",
    "tension tensile|compression compressive", "clockwise|counterclockwise anticlockwise", "attract attracts attractive|repel repels repulsive",
    "exact exactly|approximate", "always|sometimes never", "all every|some", "positive|negative", "upper|lower", "left|right",
    "even|odd", "rise rises rising|fall falls falling", "accept accepted|reject rejected", "possible|impossible",
    # What a result was worked out for: another load, member, regime or side is another problem.
    "steady static|cyclic unsteady transient dynamic", "laminar|turbulent", "elastic|plastic", "adiabatic|isothermal",
    "series|parallel", "inlet|outlet", "inner internal|outer external", "lead leads leading|lag lags lagging", "hot hotter|cold colder",
    "beam beams|column columns", "column columns|beam beams plate plates shaft shafts", "beam beams|plate plates shaft shafts",
))
_NEGATIVE_PREFIX_RE = re.compile(r"^(?:un|in|im|ir|non|dis)(?=\w{4})")
_CONFIDENCE_RE = re.compile(r"\bconfidence\W+(?:\w+\W+){0,2}?(high|moderate|medium|low)\b|\b(high|moderate|medium|low)\s+confidence\b", re.I)


def _content_words(text: str) -> list[str]:
    return [w for w in (m.group(0).lower() for m in _WORD_RE.finditer(text)) if w not in _STOPWORDS]


def _stem(word: str) -> str:
    return re.sub(r"(?:ing|ed|es|s|ly)$", "", word) if len(word) > 4 else word


@dataclass(frozen=True)
class Sentence:
    text: str
    words: frozenset[str]  # stems of its content words
    negated: frozenset[str]  # stem of the first content word after each negation: "was not checked" -> {"check"}
    hedged: bool

    def joined(self, other: Sentence) -> Sentence:
        return Sentence(f"{self.text} {other.text}", self.words | other.words, self.negated | other.negated,
                        self.hedged or other.hedged)


def _sentence(text: str) -> Sentence:
    negated = set()
    for m in _NEGATOR_RE.finditer(text):
        words = _content_words(text[m.end():m.end() + 80])
        negated.add(_stem(words[0]) if words else m.group(0).lower())
    return Sentence(text, frozenset(map(_stem, _content_words(text))), frozenset(negated), bool(_HEDGE_RE.search(text)))


def _sentences(text: str) -> list[Sentence]:
    parts = re.split(r"(?<=[.!?])[)\"'*_]*\s+|\n+", plain(text))
    return [_sentence(p) for p in dict.fromkeys(" ".join(p.split()) for p in parts) if _WORD_RE.search(p)]


def _opposite(draft: set[str], edited: set[str]) -> str | None:
    for left, right in _OPPOSITES:
        for one, other in ((left, right), (right, left)):
            new = edited & other
            if new and draft & one and not draft & other and not edited & one:
                return f"'{min(draft & one)}' with '{min(new)}'"
    for full, part in ((edited - draft, draft), (draft - edited, edited)):
        for word in full:
            base = _NEGATIVE_PREFIX_RE.sub("", word)
            if base != word and base in part and not (base in draft and base in edited):
                return f"'{base}' and '{word}'" if full <= edited else f"'{word}' with '{base}'"
    return None


def changed_meaning(draft: str, edited: str) -> str | None:
    """The first negation, opposite or caveat the edit changes, in words."""
    before, after = _sentences(draft), _sentences(edited)
    denied = {t for s in before for t in s.negated}
    denied_after = {t for s in after for t in s.negated}
    if lost := denied - denied_after:
        return f"the edit drops a negation ('not {min(lost)}…')"
    if new := denied_after - denied:
        return f"the edit adds a negation ('not {min(new)}…')"
    swapped = _opposite(*({w for s in group for w in _content_words(s.text)} for group in (before, after)))
    if swapped:
        return f"the edit replaces {swapped}"
    levels, levels_after = ({(a or b).lower() for a, b in _CONFIDENCE_RE.findall(t)} for t in (draft, edited))
    if levels and levels != levels_after:
        return "the edit changes the stated confidence"
    unchanged = {s.text for s in after}
    windows = [*after, *(a.joined(b) for a, b in zip(after, after[1:]))]  # a caveat may be split in two
    for sentence in before:
        if sentence.text in unchanged or not (sentence.negated or sentence.hedged):
            continue
        # "The beam is not safe. The column is safe." may not become "The beam is safe. The column is not safe.": the
        # sentence most like this one must be the one that denies it.
        for target in sentence.negated:
            overlap = [(len(sentence.words & s.words), target in s.negated) for s in after if target in s.words]
            closest = max((n for n, _ in overlap), default=0)
            if any(n == closest and not denies for n, denies in overlap):  # also when two are equally like it
                return f"the edit moves a negation ('not {target}…')"
        if not any(sentence.negated <= w.negated and (w.hedged or not sentence.hedged)
                   and len(sentence.words & w.words) >= 0.6 * len(sentence.words) for w in windows):
            return f"the edit drops or weakens a caveat: \"{sentence.text[:120]}\""
    return None


__all__ = ["IDENT_RE", "Quantity", "changed_meaning", "changed_quantities", "plain", "quantities", "rounds_to"]
