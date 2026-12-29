"""
How two sentences relate: "same", "conflict" or "new".

"same" and "conflict" are claims about the world, so both need proof that the sentences speak of the same thing: the
same identifiers (S355 is not S275), the same subject (a sentence that swaps one name for another says something else)
and the same conditions (100 degC at 1 atm and 120 degC at 2 atm do not disagree). What is left decides: quantities in
comparable units, the number of negations, and opposite words ("increases" / "decreases"). Everything that cannot be
settled this way is "new", which neither raises nor lowers any score.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from .kinds import exclude, excluded_predicates, predicate, role
from .near import near
from .quantities import _ORDINALS, Quantity, compare, read
from .text import STOP, stem

SAME_OVERLAP = 0.7
CONFLICT_OVERLAP = 0.8
MAX_CHARS = 1000  # a longer "sentence" is a table or an attack on the running time; it is related to nothing
MAX_EXTRA = 2  # content words one sentence may have on top of the other's before a disagreement is no longer certain
MAX_TURNS = 4  # pairs of opposite words in one comparison; with more the sentences speak of different things
LONG_ENOUGH = 6  # shared words from which one of them may stand elsewhere in the sentence

_NEGATION = re.compile(r"\b(?:not(?! only)|never|cannot|neither|nor|without|none|no(?= [a-z]))\b|n't\b|n 't\b|\bfail(?:s|ed)? to\b|"
                       r"\b(?:unable|failure) to\b|\black(?:s|ed|ing)?\b|\bnon-(?=[a-z])", re.I)
_UNSETTLED = re.compile(r"\?\s*$|\b(?:whether|unclear|unknown if|it is (?:not known|debated|disputed)|controversial)\b", re.I)
_OPPOSITES = """increase decrease|increase reduce|increase lower|increase decline|increase drop|increase fall|raise lower|raise reduce|raise decrease|
rais fall|grow shrink|gain loss|high low|higher lower|highest lowest|large small|larger smaller|largest smallest|great small|greater less|greater smaller|
greater lesser|more less|more fewer|most least|major minor|maximum minimum|maximize minimize|above below|over under|before after|early late|earlier later|
first last|fast slow|faster slower|accelerate decelerate|accelerate slow|strong weak|stronger weaker|strengthen weaken|hot cold|hotter colder|warm cool|
heat cool|expand contract|improve worsen|improve degrade|enhance reduce|enhance inhibit|enhance suppress|promote inhibit|activate inhibit|
activate deactivate|stimulate inhibit|induce inhibit|induce suppress|upregulate downregulate|positive negative|positively negatively|stable unstable|
soluble insoluble|saturated unsaturated|reversible irreversible|elastic plastic|ductile brittle|exothermic endothermic|absorb emit|absorb release|
attract repel|conductor insulator|conductive insulating|magnetic nonmagnetic|linear nonlinear|continuous discontinuous|symmetric asymmetric|
compressible incompressible|laminar turbulent|series parallel|possible impossible|likely unlikely|effective ineffective|efficient inefficient|
necessary unnecessary|sufficient insufficient|safe unsafe|safe dangerous|sensitive insensitive|dependent independent|regular irregular|known unknown|
equal unequal|accept reject|allow prevent|allow prohibit|permit forbid|support oppose|support contradict|confirm refute|confirm deny|win lose|won lost|
true false|correct incorrect|right wrong|left right|north south|east west|northern southern|eastern western|male female|good bad|better worse|best worst|
success failure|successful unsuccessful|present absent|presence absence|open closed|open close|start end|begin end|import export|rich poor|thick thin|
thicker thinner|heavy light|heavier lighter|long short|longer shorter|wide narrow|wider narrower|deep shallow|deeper shallower|dense sparse|
up down|upper lower|inner outer|internal external|include exclude|same different|similar different|active inactive|resistant susceptible|
upstream downstream|oxidize reduce|oxidation reduction|acidic basic|acidic alkaline|anode cathode|compression tension|compressive tensile|
lead lag|transparent opaque|sensitive resistant|improve impair|enhance impair|strengthen impair|hydrophilic hydrophobic|aerobic anaerobic|
concave convex|dissolve precipitate|charge discharge|converge diverge|convergent divergent|finite infinite|organic inorganic|polar nonpolar|
rigid flexible|hard soft|harder softer|hardest softest|hardness softness|rough smooth|wet dry|full empty|inside outside|clockwise counterclockwise|
deterministic stochastic|lossless lossy|attenuate amplify|beneficial harmful|cause prevent|promote prevent|delay accelerate|boost reduce|
boost lower|promote suppress|alleviate aggravate|benign malignant|dominant recessive|vertical horizontal|parallel perpendicular|even odd|
natural artificial|natural synthetic|static dynamic|constant variable|simple complex|cheap expensive|cheaper costlier|melt solidify|
evaporate condense|freeze melt|freeze thaw|oxidizing reducing|excite relax|tighten loosen|lengthen shorten|widen narrow|speed slow|front rear|
top bottom|gain attenuate|preserve destroy|retain lose|survive die|alive dead|new old|newer older|young old|younger older|near far|
nearer farther|closer farther|pass fail|passed failed|approve reject|stable radioactive|retreat advance|recede advance|inflate deflate|ascend descend|rise sink|push pull|arrive depart|enter leave|create destroy|
precede follow|tall short|big small|big little|crystalline amorphous|homogeneous heterogeneous|isotropic anisotropic|exogenous endogenous|
intracellular extracellular|prokaryotic eukaryotic|prokaryote eukaryote|afferent efferent|systolic diastolic|acute chronic|nocturnal diurnal|
vertebrate invertebrate|periodic aperiodic|assemble disassemble|couple decouple|compress decompress|encode decode|hypertension hypotension|
hyperglycemia hypoglycemia|hyperthermia hypothermia|hypertonic hypotonic|evergreen deciduous|herbivore carnivore|contract dilate|constrict dilate|
swell shrink|surplus deficit|profit loss|majority minority|heating cooling|inflow outflow|inlet outlet|
input output|clean dirty|bright dark|loud quiet|enable disable|enable prevent|connect disconnect|attach detach"""
_OPPOSITE: dict[str, frozenset[str]] = {}
for _pair in _OPPOSITES.replace("\n", "").split("|"):
    _a, _b = (stem(w) for w in _pair.split())
    _OPPOSITE[_a] = _OPPOSITE.get(_a, frozenset()) | {_b}
    _OPPOSITE[_b] = _OPPOSITE.get(_b, frozenset()) | {_a}
_DIRECTIONAL = frozenset(_OPPOSITE)
# "inflammable" is flammable, and to discover is not the opposite of to cover.
_NOT_REVERSED = frozenset(stem(w) for w in "flammable valuable different habitable famous solve cover play pose place patch tribute count course till ease "
                          "miss turb pute perse cuss gust pense cipline ability trict tinct plant corporate filtrate migrate fluent numerable cident "
                          "stitute tegrate dustrial ternal itial".split())
_ADJECTIVE = re.compile(r"(?:abl|ibl|at|ent|ant|al|ic|iv|ect|et|ur|ous|il|it|act|astic|ar)$")
# Common words that carry a direction or a comparison and must not be dropped with the other stop words.
_KEEP = frozenset({"over", "under", "above", "below", "before", "after", "up", "down", "more", "most"})
# Words that report a value or hedge it, and say nothing about what the statement is about.
_LIGHT = frozenset(stem(w) for w in (
    "reach reaches equal equals measure measured report reported value values about approximately approx around nearly almost roughly found "
    "typical typically generally usually commonly estimated observed determined given known called said stated according recorded total "
    "just only also even still already however moreover therefore thus indeed fact now recently officially overall exactly "
    "worldwide respectively further very quite both each some any many several various per least stay stays stayed lie lies amount amounts").split())
_COMPARATIVE = re.compile(r"\b(?<!more )(?<!less )(?<!fewer )(?!other|rather|either|neither|whether|great|few|bett)([a-z]{3,}?)er (?=than\b)", re.I)


# ------------------------------------------------------------------------------------------------- one word order
# A sentence is brought into one order before its words are compared, so that "same" can insist on the order: who acts on
# whom is said by nothing else ("A dissolves B" / "B dissolves A").
_PREPOSITION = r"at|in|on|under|above|below|for|with|without|during|after|before|when|while|within|near|across|through|between|from|to|into|as|since"
_FRONTED = re.compile(rf"^\W*((?:{_PREPOSITION})\s(?:[^,]{{2,80}}?(?=,\s)|(?:the\s|an?\s|this\s)?(?:(?!the\b|an?\b|this\b)[\w-]+\s){{1,4}}?(?=(?:the|an?|this)\s)))"
                      r",?\s*(.+?)[\s.]*$", re.I)
_PASSIVE = re.compile(r"^(.+?)\s(?:is|are|was|were|be|been|being)\s((?:not\s|never\s|also\s|\w+ly\s)*)(\w+(?:ed|en|wn|un|ung|ught|pt|lt|nt|de|ut|ld|ne))\s"
                      rf"((?:(?!by\b)[\w-]+\s){{0,6}}?)(?:by\s+)+((?:(?!(?:{_PREPOSITION}|and|or|but|that|which)\b)[\w-]+\s*)+)(.*)$", re.I)
_WITH = re.compile(rf"^(.+?)\s(\w+)\swith\s(?:an?\s|the\s)?(?:increasing\s|increased\s|higher\s)?((?:(?!(?:{_PREPOSITION}|and|or|but|that|which)\b)[\w-]+\s*)+)(.*)$", re.I)
_HAS = re.compile(r"^(.+?)\s(?:has|have|had|shows?|showed|exhibits?|exhibited)\s(?:an?|the)\s((?:[\w'-]+\s){0,5}?[\w-]+)\sof\b(.*)$", re.I)
_OF = re.compile(r"\b([\w-]+) of (?:the |an? )?([\w-]+)\b", re.I)


def _in_order(text: str) -> str:
    """The active form with its adverbials last: "In air the blade is attacked by oxygen" -> "oxygen attacked the blade in air"."""
    text = " ".join(text.split())
    if m := _FRONTED.match(text):
        text = f"{m.group(2)} {m.group(1)}"
    if m := _PASSIVE.match(text):
        text = f"{m.group(5)} {m.group(2)} {m.group(3)} {m.group(1)} {m.group(4)} {m.group(6)}"
    elif (m := _WITH.match(text)) and stem(m.group(2)) in _DIRECTIONAL:  # "Y increases with X" -> "X increases Y"
        text = f"{m.group(3)} {m.group(2)} {m.group(1)} {m.group(4)}"
    if m := _HAS.match(text):  # "diamond has a refractive index of" -> "the refractive index of diamond is"
        text = f"{m.group(2)} of {m.group(1)} is {m.group(3)}"
    return _OF.sub(r"\2 \1", text)  # "the rate of the reaction" -> "the reaction rate"


_LETTER = re.compile(r"\b([A-Za-z][a-z]{2,})\s([A-Z])(?=[\s.,;:)]|$)(?!\.\s?[A-Z])")
_JOINED = re.compile(r"\b(?:and|or|plus|as well as)\s(?:the\s|an?\s)?([\w-]+)", re.I)
_TOKEN = re.compile(r"[a-zA-Z][a-zA-Z]+")
_DETERMINER = frozenset("the a an this that these those its their each every some any both all".split())
_GOVERNOR = frozenset("is are was were be been being has have had show shows showed exhibit exhibits exhibited remain remains remained become "
                      "becomes became with of give gives gave".split())


def _attributes(text: str) -> frozenset[str]:
    """Words of direction that tell which thing is meant ("the upper bearing failed") and not what is said of it ("has a
    high strength"): with the opposite word the sentence is about another thing."""
    words = [w.lower() for w in re.findall(r"[a-zA-Z][\w-]*", text)]
    out = set()
    for i, w in enumerate(words[:-1]):
        if stem(w) not in _DIRECTIONAL or w.endswith(("ed", "ing")) or words[i + 1] in STOP:
            continue
        before = words[i - 1] if i else ""
        if not before or before in _DETERMINER and not (i > 1 and words[i - 2] in _GOVERNOR):
            out.add(stem(w))
    return frozenset(out)

# Opposites that name a thing or a place: what holds for the anode says nothing about the cathode.
_THINGS = frozenset(stem(w) for w in (
    "top bottom inside outside inner outer inlet outlet anode cathode male female front rear left right north south east west northern southern eastern "
    "western input output inflow outflow import export start end begin upstream downstream hypertension hypotension hyperglycemia hypoglycemia "
    "hyperthermia hypothermia prokaryote eukaryote vertebrate invertebrate herbivore carnivore conductor insulator surplus deficit profit loss majority "
    "minority success failure oxidation reduction compression tension import export even odd parallel series").split())
_VERBS = re.compile(r"\b(?:is|are|was|were|has|have|had|can|could|may|might|must|will|would|should|does|do|did|cannot|remains?|becomes?|became|contains?|"
                    r"occurs?|causes?|makes?|made|gives?|gave|takes?|took|shows?|consists?|depends?|leads?|led|results?|requires?|carr(?:y|ies)|bring|flows?)\b|"
                    r"(?<=\w\s)\w{2,}(?:[^s\W]s|ed)(?=\s(?:the|an?|its|their|at|in|on|to|by|with|from|into|when|as|more|less|faster|slower)\b)", re.I)


_FILLER = frozenset(stem(w) for w in STOP) | STOP


def _subject(text: str) -> frozenset[str]:
    """Stems of the words before the verb: what the sentence is about."""
    m = _VERBS.search(text)
    return frozenset(stem(w) for w in _TOKEN.findall(text[: m.start()])) if m else frozenset()


# A sentence with one of these words does not say what it says without it.
_QUALIFIERS = frozenset(stem(w) for w in "wrongly falsely incorrectly mistakenly erroneously rarely seldom hardly barely partly partially sometimes "
                        "allegedly supposedly purportedly reportedly formerly once almost if unless except only possibly perhaps maybe".split())


@dataclass(frozen=True)
class Statement:
    """What the relation needs to know of one sentence."""

    words: tuple[str, ...]  # stems of the content words, in order
    content: frozenset[str]
    ids: frozenset[str]
    quantities: tuple[Quantity, ...]
    negated: bool
    unsettled: bool
    than: tuple[frozenset[str], frozenset[str]] | None  # the two sides of "than", "before" or "after"
    attributes: frozenset[str]
    role: tuple[frozenset[str], str, bool] | None = None  # "the main component of X is Y"
    subject: frozenset[str] = frozenset()
    plain: str = ""  # the sentence without its quantities and names
    named: tuple[str, ...] = ()  # the names in the order in which they stand
    way: str = ""  # "from to" or "to from", when the sentence has both words


def _positive(comparative: str) -> str:
    """"bigg" -> "big", "dens" -> "dense"."""
    word = re.sub(r"([bdgmnpt])\1$", r"\1", comparative)
    return word + "e" if word.endswith(("s", "g", "c", "v")) and word not in ("big", "long", "young", "strong") else word


@lru_cache(maxsize=8192)
def analyse(sentence: str) -> Statement:
    if len(sentence) > MAX_CHARS:
        return Statement((), frozenset(), frozenset(), (), False, True, None, frozenset())
    quantities, ids, rest = read(sentence)
    negated = len(_NEGATION.findall(rest)) % 2 == 1
    rest = re.sub(r"\b(?:cannot|never|neither|nor|none|currently|unable|fail(?:s|ed)? to|lack(?:s|ed|ing)?|non-)", " ", rest, flags=re.I)
    plain = " ".join(rest.split())
    rest = _in_order(_COMPARATIVE.sub(lambda m: "more " + _positive(m.group(1)) + " ", rest))
    # "enzyme A", "vitamin C": a letter after a noun is a name.
    rest = _LETTER.sub(lambda m: f"{m.group(1)} name{m.group(2).lower()}{m.group(2).lower()}", rest)
    kept = [stem(w) for w in _TOKEN.findall(rest) if (w.lower() not in STOP or w.lower() in _KEEP) and w.lower() != "without"]
    than = None
    parts = re.split(r"\bthan\b" if re.search(r"\bthan\b", rest, re.I) else r"\b(?:before|after)\b", rest, maxsplit=1, flags=re.I)
    if len(parts) == 2:
        a, b = (frozenset(stem(w) for w in _TOKEN.findall(p) if w.lower() not in STOP) for p in parts)
        than = (a, b) if a and b else None
    return Statement(tuple(kept), frozenset(kept), ids, tuple(quantities), negated, bool(_UNSETTLED.search(sentence)), than, _attributes(rest),
                     role(plain), _subject(plain), plain, _standing(sentence, ids),
                     " ".join(way) if len(way := dict.fromkeys(w.lower() for w in _WAY.findall(plain))) == 2 else "")


def _standing(sentence: str, names: frozenset[str]) -> tuple[str, ...]:
    """The names of a sentence in the order in which they first stand in it; those written in another way are left out."""
    text = re.sub(r"[^a-z0-9]", "", sentence.lower())
    where = {}
    for n in names:
        if re.fullmatch(r"#\d+", n):  # "the second floor"
            m = next((m for m in _NTH.finditer(sentence) if (_ORDINALS[m.group(1).lower()] if m.group(1) else int(m.group(2))) == int(n[1:])), None)
            where[n] = len(re.sub(r"[^a-z0-9]", "", sentence[: m.start()].lower())) if m else -1
        else:
            where[n] = text.find(re.sub(r"[^a-z0-9]", "", n.lower()))
    return tuple(sorted((n for n in names if where[n] >= 0), key=lambda n: (where[n], n)))


def _exchanged(a: Statement, b: Statement, pairs: list[tuple[Quantity, Quantity, str]]) -> bool:
    """Two values, two names or the two ends of a way have traded places: "X costs 5 and Y 7" / "X costs 7 and Y 5" hold
    the same words, names and numbers and say different things."""
    both = set(a.named) & set(b.named)
    if len(both) > 1 and [n for n in a.named if n in both] != [n for n in b.named if n in both]:
        return True
    if a.way and b.way and a.way != b.way:
        return True
    for dim in {q.dim for q in a.quantities}:
        x, y = ([(q.lo, q.hi) for q in s.quantities if q.dim == dim] for s in (a, b))
        if x != y and sorted(x) == sorted(y):
            return True
    at = [(next(i for i, q in enumerate(a.quantities) if q is x), next(i for i, q in enumerate(b.quantities) if q is y), x) for x, y, _ in pairs
          if x.dim not in ("year", "day")]  # a date may stand anywhere
    return any((i - k) * (j - m) < 0 and compare(x, z) != "agree" for i, j, x in at for k, m, z in at)


_NTH = re.compile(rf"\b(?:({'|'.join(_ORDINALS)})|(\d+)(?:st|nd|rd|th))\b", re.I)
_WAY = re.compile(r"\b(from|to)\b", re.I)


def _pairs(a: tuple[Quantity, ...], b: tuple[Quantity, ...]) -> tuple[list[tuple[Quantity, Quantity, str]], list[Quantity], list[Quantity]]:
    """Quantities that measure the same thing, matched one to one (agreeing ones first), and the unmatched ones."""
    left, right = list(a), list(b)
    out: list[tuple[Quantity, Quantity, str]] = []
    for wanted in ("agree", "near", "differ"):
        for x in list(left):
            for y in right:
                if x.condition == y.condition and compare(x, y) == wanted:
                    out.append((x, y, wanted))
                    left.remove(x)
                    right.remove(y)
                    break
    return out, left, right


def _reversed(a: str, b: str) -> bool:
    """"stable" / "unstable", "polar" / "nonpolar"."""
    short, long = sorted((a, b), key=len)
    if len(short) < 4 or short in _NOT_REVERSED or not long.endswith(short):
        return False
    prefix = long[: -len(short)]
    return prefix in ("un", "non", "dis") or len(short) >= 5 and prefix == {"m": "im", "p": "im", "b": "im", "l": "il", "r": "ir"}.get(short[0], "in") \
        and bool(_ADJECTIVE.search(short))


def _ordered(a: tuple[str, ...], b: tuple[str, ...], shared: frozenset[str], turned: dict[str, str]) -> bool:
    """The shared words come in the same order. In a long sentence one of them may stand elsewhere, though not trade
    places with its neighbour ("from copper to iron" / "from iron to copper")."""
    x = [w for w in a if w in shared or w in turned]
    y = [w for w in (next((k for k, v in turned.items() if v == w), w) if w not in shared else w for w in b) if w in shared or w in turned]
    if x == y:
        return True
    if min(len(x), len(y)) < LONG_ENOUGH:
        return False
    row = [0] * (len(y) + 1)
    for w in x:
        prev = 0
        for j, v in enumerate(y, 1):
            prev, row[j] = row[j], prev + 1 if w == v else max(row[j], row[j - 1])
    if row[-1] < min(len(x), len(y)) - 1:
        return False
    k = next(k for k, (v, w) in enumerate(zip(x, y, strict=False)) if v != w) if x[: len(y)] != y[: len(x)] else 0
    return not (x[k + 1:k + 2] == y[k:k + 1] and y[k + 1:k + 2] == x[k:k + 1])


# Words of change and degree. When cause and effect both turn around, "raising X lowers Y" stays one fact.
_CHANGE = frozenset(stem(w) for w in (
    "increase decrease reduce raise lower rise fall grow shrink gain loss high low higher lower greater less more accelerate decelerate slow expand contract "
    "heat cool heating cooling enhance inhibit suppress promote activate deactivate stimulate induce upregulate downregulate strengthen weaken improve worsen "
    "compress decompress oxidize dilate constrict swell melt solidify freeze evaporate condense faster slower fast lengthen shorten widen narrow decline drop").split())


def _aligned(a: Statement, b: Statement) -> str | None:
    """Two sentences that are word for word alike except for opposites in the same places, where counting words cannot
    tell: "raising X lowers Y" / "lowering X raises Y" is one fact, "from hot to cold" / "from cold to hot" is not."""
    if len(a.words) != len(b.words):
        return None
    places = [(v, w) for v, w in zip(a.words, b.words, strict=True) if v != w]
    if not 1 <= len(places) <= 2 or len(places) == 1 and a.content != b.content and not a.content ^ b.content <= _DIRECTIONAL:
        return None
    if any(w not in _OPPOSITE.get(v, frozenset()) or v in _THINGS and v in a.subject for v, w in places):
        return None
    cause = [v in a.subject and w in b.subject for v, w in places]
    if len(places) == 1:
        return None if cause[0] or places[0][0] in a.attributes else "conflict"
    if cause[0] != cause[1] and not all(w in _CHANGE for pair in places for w in pair):
        return None  # "July is the hottest month, January the coldest"
    return "same" if cause[0] != cause[1] else "conflict" if not cause[0] and places[0] == places[1][::-1] else None


def _one_fact(a: Statement, b: Statement, shared: frozenset[str], turned: dict[str, str], pairs: list[tuple[Quantity, Quantity, str]]) -> bool:
    """The last test before "same". A claim of "same" lends one source the weight of another, so it needs more than equal
    words: every word as often, in the same order, and no two values, names or opposites that have traded places."""
    if _exchanged(a, b, pairs):
        return False
    more_a, more_b = (Counter(w for w in s.words if w not in _LIGHT and w not in gone) for s, gone in ((a, turned.keys()), (b, turned.values())))
    if more_a - more_b and more_b - more_a:
        return False  # "the teacher entropy", "the teacher temperature", when entropy is also named elsewhere
    if len(turned) > 1 and not (a.than and b.than) and (len(turned) > 2 or sum(w in a.subject and v in b.subject for w, v in turned.items()) != 1):
        return False  # two opposites cancel only as cause and effect
    back = {v: k for k, v in turned.items()}
    return [w for w in a.words if w in shared or w in turned] == [back.get(w, w) for w in b.words if w in shared or w in back]


def relate_statements(a: Statement, b: Statement, same_overlap: float = SAME_OVERLAP, conflict_overlap: float = CONFLICT_OVERLAP,
                      max_extra: int = MAX_EXTRA) -> str:
    if a.unsettled or b.unsettled:
        return "new"
    if a.ids != b.ids and not (a.ids and b.ids and (a.ids <= b.ids or b.ids <= a.ids)):
        return "new"  # another material, model or grade
    if a.role and b.role and a.role[0] == b.role[0] and a.negated == b.negated and a.ids == b.ids and not (a.quantities or b.quantities) \
            and a.role[1].lower() == b.role[1].lower() and [w for w in a.words if w in a.role[0]] == [w for w in b.words if w in b.role[0]]:
        return "same"  # "X is the most common Y", "the most common Y is X"
    if a.role and b.role and a.role[0] == b.role[0] and not (a.negated or b.negated) and a.ids == b.ids and exclude(a.role[1], b.role[1], a.role[2]):
        pairs, left_a, left_b = _pairs(a.quantities, b.quantities)
        return "new" if left_a or left_b or any(p[2] != "agree" for p in pairs) else "conflict"  # the one main thing is this or that
    only_a, only_b = a.content - b.content - _LIGHT, b.content - a.content - _LIGHT
    # "increasing X increases Y" / "increasing X decreases Y": a word of direction counts as often as it stands there.
    only_a |= {w for w in a.content & _DIRECTIONAL if a.words.count(w) > b.words.count(w)}
    only_b |= {w for w in b.content & _DIRECTIONAL if b.words.count(w) > a.words.count(w)}
    # Opposite words can cancel at most the shorter list, and one of the two has to end up empty: most pairs of sentences
    # are settled here, before anything is looked up.
    if len(only_a) == len(only_b) == 1 and not (a.negated or b.negated) and a.ids == b.ids:
        (x,), (y,) = only_a, only_b
        if excluded_predicates(x, y) and predicate(a.plain, x) and predicate(b.plain, y):
            pairs, left_a, left_b = _pairs(a.quantities, b.quantities)
            if not (left_a or left_b or any(p[2] != "agree" for p in pairs)) and _ordered(a.words, b.words, (a.content & b.content) - _LIGHT, {x: y}):
                return "conflict"  # a liquid at room temperature, a solid at room temperature
    if a.words != b.words and not (a.negated or b.negated or a.than or b.than) and (turn := _aligned(a, b)):
        pairs, left_a, left_b = _pairs(a.quantities, b.quantities)
        return turn if not (left_a or left_b or any(p[2] != "agree" for p in pairs)) else "new"
    pairable = min(len(only_a), len(only_b))
    most = len((a.content & b.content) - _LIGHT) + pairable
    if most < min(same_overlap, conflict_overlap) * (most + abs(len(only_a) - len(only_b))):
        return "new"
    if pairable > MAX_TURNS:
        return "new"
    # Opposite words cancel against each other; each pair turns the meaning around once.
    turned: dict[str, str] = {}
    for w in sorted(only_a) if only_b else ():
        match = min(only_b & _OPPOSITE.get(w, frozenset()), default=None) or next((v for v in sorted(only_b) if _reversed(w, v)), None)
        if match:
            if w in a.attributes and match in b.attributes:
                return "new"  # the upper bearing, the lower bearing
            turned[w] = match
            only_a, only_b = only_a - {w}, only_b - {match}
    turns = len(turned)
    about = [w for w, v in turned.items() if w in a.subject and v in b.subject]
    if about and (turns == 1 and not (a.than and b.than) or any(w in _THINGS for w in about)):
        return "new"  # "heating changes the volume", "cooling changes the volume": both can hold
    shared = (a.content & b.content) - _LIGHT
    base = len(shared) + turns
    if base < 2 and not (base and (a.ids & b.ids)):
        return "new"
    if only_a and only_b:
        return "new"  # each names something the other does not: another subject, another property
    if (only_a & a.subject or only_b & b.subject) and a.subject and b.subject and not (a.subject & b.subject) - _FILLER:
        return "new"  # "Newbury is a town in Wabaunsee County", "Wabaunsee is a town in Wabaunsee County"
    extra = len(only_a) + len(only_b)
    overlap = base / (base + extra)
    pairs, left_a, left_b = _pairs(a.quantities, b.quantities)
    differ = [p for p in pairs if p[2] == "differ"]
    near = any(p[2] == "near" for p in pairs)
    opposite = (a.negated != b.negated) != (turns % 2 == 1)
    if a.than and b.than and overlap >= conflict_overlap:
        swapped = (a.than[0] - a.than[1]) & (b.than[1] - b.than[0])
        back = (a.than[1] - a.than[0]) & (b.than[0] - b.than[1])
        if swapped and back:  # "A is harder than B" / "B is harder than A" / "B is softer than A"
            return "new" if differ or left_a or left_b or near else "same" if opposite else "conflict"
    if not _ordered(a.words, b.words, shared, turned):
        return "new"  # who does what to whom may be exchanged
    if any(p[0].condition and p[2] != "agree" for p in pairs) or any(q.condition for q in left_a + left_b):
        return "new"  # stated for other conditions, or for conditions only one of the two gives
    if not differ:
        if left_a or left_b or near:
            return "new"
        if opposite:
            return "conflict" if overlap >= conflict_overlap and extra <= max_extra else "new"
        extras = only_a | only_b
        if extras & {stem(w) for w in _JOINED.findall(a.plain if only_a else b.plain)}:
            return "new"  # "made of oak", "made of oak and steel"
        if overlap < same_overlap or extra > max_extra or extras & (_DIRECTIONAL | _QUALIFIERS):
            return "new"
        return "same" if _one_fact(a, b, shared, turned, pairs) else "new"
    # Other values. When every one of several differs, the two may describe different cases: then nothing else may.
    stated = [p for p in pairs if not p[0].condition]
    if opposite or left_a or left_b or overlap < conflict_overlap or extra > max_extra or (len(stated) > 1 and len(differ) == len(stated) and extra):
        return "new"
    return "conflict"


VARIANT_OVERLAP = 0.6
VARIANT_WORDS = 3
MIN_SHARED = 2


def _places(words: tuple[str, ...], only: frozenset[str]) -> int:
    """In how many places these words stand: "John Smith" is one."""
    return sum(1 for i, w in enumerate(words) if w in only and (i == 0 or words[i - 1] not in only))


def variant_statements(a: Statement, b: Statement, overlap: float = VARIANT_OVERLAP, words: int = VARIANT_WORDS) -> tuple[str, str] | None:
    """What two sentences that say almost the same say differently: ("Smith", "Jones") for "The bridge was designed by Smith"
    and "... by Jones". Both may be true, so this is a reason to look and not a contradiction. None when they differ in
    their subject or in the name of a material or model, or have too little in common."""
    if a.unsettled or b.unsettled or a.ids != b.ids or not (a.subject and b.subject):
        return None  # without a verb it is a fragment
    only_a, only_b = a.content - b.content - _LIGHT, b.content - a.content - _LIGHT
    shared = (a.content & b.content) - _LIGHT
    most = max(_places(a.words, only_a), _places(b.words, only_b))
    if max(len(only_a), len(only_b)) > 2 * words or len(shared) < MIN_SHARED or most > words or len(shared) < overlap * (len(shared) + most):
        return None
    if only_a and only_b and (only_a & a.subject or only_b & b.subject):
        return None  # something else is spoken of
    pairs, left_a, left_b = _pairs(a.quantities, b.quantities)
    if any(p[0].condition and p[2] == "differ" for p in pairs):
        return None  # another time or another condition
    values = [p for p in pairs if p[2] != "agree"]
    if not values and not (only_a and only_b) and a.negated == b.negated:
        return None  # one only says more than the other
    if not _ordered(a.words, b.words, shared, {}):
        return None

    def said(s: Statement, only: frozenset[str], side: int) -> str:
        parts = [w for w in re.findall(r"[^\W\d_][\w'-]+", s.plain) if any(stem(x) in only for x in _TOKEN.findall(w))]
        return " ".join(dict.fromkeys(parts + [(p[1] if side else p[0]).text for p in values])) or ("not" if s.negated else "")

    return said(a, only_a, 0), said(b, only_b, 1)


def variant(a: str, b: str) -> tuple[str, str] | None:
    """What two almost equal sentences say differently, or None (see variant_statements and near)."""
    return variant_statements(analyse(a), analyse(b)) or near(a, b)


def relate(a: str, b: str, same_overlap: float = SAME_OVERLAP, conflict_overlap: float = CONFLICT_OVERLAP) -> str:
    """The relation of two sentences: "same" fact, "conflict" (they cannot both hold) or "new" (neither is certain)."""
    return relate_statements(analyse(a), analyse(b), same_overlap, conflict_overlap)


__all__ = ["CONFLICT_OVERLAP", "SAME_OVERLAP", "Statement", "analyse", "relate", "relate_statements", "variant", "variant_statements"]
