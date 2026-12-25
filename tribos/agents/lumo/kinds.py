"""
Words that exclude each other although they are not opposites: a thing at one temperature is a solid or a liquid, and the
most abundant gas in air is nitrogen or oxygen.

Two kinds of sentence prove such a contradiction. In "X is a liquid" the word is said of the subject, and groups like the
phases of matter leave room for one of them only. In "the main component of X is methane" the sentence speaks of the one
thing that fits its description, so another substance in that place contradicts it. A plain "X contains methane" proves
nothing: it may contain ethane too.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from .text import STOP, stem

# Said of one subject, only one word of a group can hold. No word may be a special case of another in its group.
_PREDICATES = """solid liquid gas plasma|solid liquid gaseous plasma|mammal bird reptile amphibian fish insect arachnid|igneous sedimentary metamorphic|
virus bacterium fungus parasite|viral bacterial fungal parasitic|scalar vector tensor|fermion boson|paramagnetic diamagnetic ferromagnetic antiferromagnetic|
carbohydrate protein lipid|alkane alkene alkyne|star planet moon comet asteroid|conductor semiconductor insulator|exothermic endothermic athermal|
monoclinic triclinic orthorhombic tetragonal hexagonal cubic|artery vein capillary|proton neutron electron|acid base salt|acidic neutral basic|
acidic neutral alkaline|convex concave flat|zero positive negative|monomer dimer trimer tetramer|haploid diploid triploid tetraploid"""
_ELEMENTS = """hydrogen helium lithium beryllium boron carbon nitrogen oxygen fluorine neon sodium magnesium aluminium silicon phosphorus sulfur chlorine
argon potassium calcium scandium titanium vanadium chromium manganese iron cobalt nickel copper zinc gallium germanium arsenic selenium bromine krypton
rubidium strontium yttrium zirconium niobium molybdenum technetium ruthenium rhodium palladium silver cadmium indium tin antimony tellurium iodine xenon
caesium barium lanthanum cerium neodymium samarium europium gadolinium terbium dysprosium erbium ytterbium hafnium tantalum tungsten rhenium osmium
iridium platinum gold mercury thallium lead bismuth polonium radon radium thorium uranium neptunium plutonium"""
# In the place of "the main ...", only one member of a group can stand.
_MEMBERS = (_ELEMENTS + " methane ethane propane butane water ammonia ethanol methanol benzene glucose sucrose fructose lactose cellulose starch haemoglobin "
            "insulin glucagon collagen keratin", "mercury venus earth mars jupiter saturn uranus neptune pluto",
            "asia africa europe antarctica australia", "heart liver kidney lung brain skin spleen pancreas stomach",
            "conduction convection radiation", "oxidation reduction hydrolysis combustion", "monday tuesday wednesday thursday friday saturday sunday")
_COMPOUND = frozenset(stem(w) for w in "oxide dioxide trioxide chloride fluoride bromide iodide sulfide sulfate nitrate nitride nitrite carbide carbonate "
                      "phosphate hydroxide peroxide hydride silicate acid alloy steel ion vapor vapour isotope monoxide cyanide acetate".split())


def _groups(texts: tuple[str, ...] | list[str]) -> dict[str, frozenset[int]]:
    out: dict[str, frozenset[int]] = {}
    for n, group in enumerate(texts):
        for w in group.split():
            out[stem(w)] = out.get(stem(w), frozenset()) | {n}
    return out


_PREDICATE = _groups(_PREDICATES.replace("\n", "").split("|"))
_MEMBER = _groups(_MEMBERS)

_NOT_SUPERLATIVE = "latest|interest|forest|test|west|rest|guest|harvest|contest|request|protest|chest|nest|quest|arrest|invest|digest|suggest|modest|honest|northwest|southwest|midwest"
_UNIQUE = re.compile(rf"\bthe\s(?:[\w-]+\s){{0,2}}?(?:most\s\w+|(?!(?:{_NOT_SUPERLATIVE})\b)\w{{2,}}est|main|primary|principal|predominant|dominant|only|sole|capital)\s", re.I)
_SEVERAL = re.compile(r"\b(?:one|some|two|three|four|five|many|several|\d+) of the\b|\bamong\b|\b(?:the|two|three|four|five|\d+) (?:two|three|four|five|\d+)?\s?(?:most|main)\s\w+\s\w+s are\b", re.I)
_COPULA = re.compile(r"\s(?:is|was)\s", re.I)
_NAMED = re.compile(r"\b(?:capital|city|town|country|river|mountain|peak|lake|island|ocean|sea|desert|author|inventor|discoverer|founder|president|director|"
                    r"composer|ceo|chairman|leader|language|company|university|planet|star|bridge|building)\b", re.I)
_ARTICLE = re.compile(r"^(?:the|an?)\s", re.I)


def role(text: str) -> tuple[frozenset[str], str, bool] | None:
    """(stems of the description, the value, whether the description asks for a name) of a sentence that says which one
    thing fits a description: "the capital of France is Paris", "nitrogen is the most abundant gas in air"."""
    text = text.strip(" .;")
    if _SEVERAL.search(text) or not (u := _UNIQUE.search(text)):
        return None
    parts = _COPULA.split(text)
    if len(parts) != 2:
        return None
    left, right = (p.strip(" ,") for p in parts)
    description, value = (left, right) if u.start() < text.lower().index(left.lower()) + len(left) else (right, left)
    value = _ARTICLE.sub("", value) if not re.match(r"an?\s", value, re.I) else ""
    if not value or len(value.split()) > 3 or not re.fullmatch(r"[^\W\d][\w'.-]*(?:\s[^\W\d][\w'.-]*)*", value):
        return None
    return frozenset(stem(w) for w in re.findall(r"[a-zA-Z][a-zA-Z]+", description) if w.lower() not in STOP), value, bool(_NAMED.search(description))


def _name(value: str) -> bool:
    return all(w[0].isupper() or w in ("de", "la", "of", "van", "der", "do") for w in value.split()) and not value.isupper()


def exclude(a: str, b: str, named: bool) -> bool:
    """Whether two values of one description cannot both be right: members of one group, or two clearly different names."""
    x, y = a.lower().split(), b.lower().split()
    if len(x) == len(y) == 1:
        s, t = stem(x[0]), stem(y[0])
        if s != t and _MEMBER.get(s, frozenset()) & _MEMBER.get(t, frozenset()):
            return True
    if not (named and _name(a) and _name(b)) or set(x) & set(y):
        return False
    # "Bombay" / "Mumbai" stay a risk; "Peking" / "Beijing", "Kiev" / "Kyiv" and initials do not.
    initials = {"".join(w[0] for w in v) for v in (x, y)}
    return SequenceMatcher(None, " ".join(x), " ".join(y)).ratio() < 0.5 and not initials & {"".join(x), "".join(y)}


def predicate(text: str, word: str) -> bool:
    """Whether the sentence says this word (a stem) of its subject: "X is a (soft) solid at ..."."""
    m = re.search(r"\b(?:is|are|was|were|remains?|becomes?)\s(?:an?\s|the\s)?(?:(?!not\b)[\w-]+\s){0,2}?([\w-]+)(?=(?:\s(?:rock|crystal|material|metal|quantity|reaction|process|infection|"
                  r"disease|cell|structure|lattice|system))?(?:\s(?:at|in|under|above|below|when|with|on|by|and|or|of|for)\b|\W*$|,))", text, re.I)
    return m is not None and stem(m.group(1)) == word and not re.match(r"\W*(?:and|or)\b", text[m.end():], re.I)


def excluded_predicates(a: str, b: str) -> bool:
    """Whether two words (stems) belong to one group of which a subject has one at most."""
    return a != b and bool(_PREDICATE.get(a, frozenset()) & _PREDICATE.get(b, frozenset()))


__all__ = ["exclude", "excluded_predicates", "predicate", "role"]
