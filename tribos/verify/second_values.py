r"""A second value for a name that contradicts nothing: a size chosen after the calculation, or the value of another case.

"$d = 37.0$ mm. Round up to $d = 40$ mm." and "(a) $\delta = 28.1$ mm ... (b) $\delta = 45.0$ mm" give one name two values, and
both are right. "$d = 37.0$ mm, so $d = 40$ mm" does not. What tells them apart is in the words around the formula, which are read
here for math_claims and units_audit:

- `choice`: how the sentence says that a value was chosen, and `is_choice`, whether it can have been chosen for this one;
- `case_marks`: where the text goes on to another case (a part label, a heading, a bullet with a name, "For P = 8 kN");
- `mark`: the text with a sign at each of these places, for a reader that keeps no positions.

A choice is not compared with the calculated value, and nothing here says that it is a good one. A word such as "use" or "choose"
counts only where it is said of the value: "Using Newton's second law, $F = 35$ N" chooses nothing."""

from __future__ import annotations

import bisect
import math
import re

# How a sentence chooses a value: "choose", "use", "the standard size", "the next larger size", "round up". ROUNDED may be
# followed by the number of digits, and every one of them by RATED: "choose a fuse of".
FIRM, LOOSE, NAMED, LARGER, SMALLER = "chosen", "used", "standard", "next larger", "next smaller"
UP, DOWN, ROUNDED, NEAREST = "rounded up", "rounded down", "rounded", "rounded to a step"
RATED = " for a device"
_CUES = [f"{cue}{more}" for cue in (FIRM, LOOSE, NAMED, LARGER, SMALLER, UP, DOWN, ROUNDED, NEAREST, *(f"{ROUNDED} {n}" for n in range(1, 7)))
         for more in ("", RATED)]
YES, OPEN = "yes", "open"  # the answers of `is_choice`, besides ""
CASE, FOR_CASE, MAYBE_CASE = "\ue000", "\ue001", "\ue005"  # signs of `mark` and `case_marks`; no text holds these characters
_CHOICE_SIGNS = {cue: chr(0xE010 + n) for n, cue in enumerate(_CUES)}
ONE_PHASE = "\ue004"
IN_LABEL = "\ue006"  # before a value that a label states: "**Steel ($E = 200$ GPa):**"
SIGNS = re.compile("[\ue000-\ue04f]")
_ONE_PHASE_RE = re.compile(r"(?i)\b(?:per|each|one|single)[\s-]phase\b")

_ROUND_RE = re.compile(r"\bround(?:ed|ing|s)?\s+(?:[\w\s]{0,24}?\s)?(?P<way>up|down)\b|\bround(?:ed|ing)\b|\bround\s+(?:it\s+)?(?:to|off)\b", re.I)
_DIGITS_RE = re.compile(r"\b(\d|one|two|three|four|five|six)\s+(?:significant\s+)?(?:digits?|figures?)\b", re.I)
_NUMBER_WORDS = ("", "one", "two", "three", "four", "five", "six")
_STEP_RE = re.compile(r"\bnearest\s+(?:\d|even|half|quarter|multiple)", re.I)
# What a method or a result is called: "the selected method", "the standard formula gives d = 40 mm" choose no size.
_NO_SIZE = (r"(?!\s+(?:[\w-]+\s+){0,2}(?:formulas?|equations?|results?|methods?|theory|definitions?|notation|gravity|deviations?|errors?|"
            r"conditions?|temperature|pressure|atmosphere|states?|models?|relations?|expressions?|approach|form|enthalp\w+|entrop\w+|"
            r"potentials?|gravitational|acceleration|assumptions?|procedures?|calculation|laws?|units?|conventions?|principles?|theorem|"
            r"way|practice|textbook)\b)")
_VERB_RE = re.compile(r"\b(?:choos(?:e|es|ing)|chosen?|choice|select(?:s|ed|ing|ion)?|adopt(?:s|ed|ing)?|specify|provide|pick(?:ed|ing)?)\b"
                      + _NO_SIZE, re.I)
_NEXT_RE = re.compile(r"\bnext\s+(?:\w+\s+)?(?P<way>larger|higher|bigger|smaller|lower|size|whole|standard|integer)\b" + _NO_SIZE, re.I)
_NAMED_RE = re.compile(r"\bE(?:6|12|24|48|96)\b|\b(?:standard|nominal|preferred|commercial(?:ly)?|stock|catalogue|catalog|off-the-shelf)\b"
                       + _NO_SIZE, re.I)
_SIZE_WORDS_RE = re.compile(r"\b(?:sizes?|values?|diameters?|dimensions?|sections?|thickness|widths?|lengths?|radius|shafts?|pipes?|plates?|"
                            r"bolts?|parts?|resistors?|capacitors?|inductors?)\b", re.I)
_DEVICE_RE = re.compile(r"\b(?:rated|ratings?|fuses?|(?:circuit[\s-])?breakers?|motors?|transformers?|pumps?|generators?|supply|batter(?:y|ies)|"
                        r"cables?|fans?|compressors?|heaters?|inverters?|converters?|relays?|diodes?|transistors?)\b", re.I)
# "use a shaft of", "so take", "using" right before the formula, with nothing in between that is done or calculated.
_USE_RE = re.compile(r"\b(?:use|using|take|taking|set|install|fit|make|go\s+with)(?P<object>(?:\s+[\w-]+){0,5})[\s$(*]*$", re.I)
_NO_OBJECT_RE = re.compile(r"\b(?:and|to|that|from|by|in|on|for|if|root|we|it|this|find|get|laws?|formulas?|equations?|units?|methods?|theorem|"
                           r"principle|conservation|results?|above|derivatives?|integrals?|logarithms?|ratio|sum|product)\b", re.I)
_UNIT_AFTER = r"^[^\w(]*(?:[A-Za-zµμΩ°][A-Za-zµμΩ°/^·²³\d]{0,7}(?=\W))?[^\w]*"
_SAID_AFTER_RE = re.compile(_UNIT_AFTER + r"(?:(?:which\s+)?(?:is|are|was|will\s+be|would\s+be|has\s+been|should\s+be)\s+)?(?:therefore\s+|then\s+)?"
                            r"(?:(?P<firm>chosen|selected|adopted|specified|picked)|(?P<loose>used|taken|installed|adequate|sufficient|suitable))\b", re.I)
_NAMED_AFTER_RE = re.compile(_UNIT_AFTER + r"(?:(?:which\s+)?(?:is|as)\s+)?(?:(?:a|an|the)\s+)?$", re.I)
# "For the selected beam, sigma = ..." and "we choose steel, so sigma = ..." choose something else than sigma.
_FOR_A_CHOSEN_RE = re.compile(r"\b(?:for|in|of|on)\s+(?:the|this|a|our)\s+(?:\w+\s+)?(?:selected|chosen|adopted|standard|nominal|preferred|commercial)\b", re.I)
_SO_RE = re.compile(r"\b(?:so|therefore|thus|hence|then)\b", re.I)
_LEADS_ON_RE = re.compile(r",|\b(?:gives?|giving|yields?|which)\b", re.I)
# A choice between solutions, not of a size.
_OF_A_SOLUTION_RE = re.compile(r"\b(?:roots?|solutions?|signs?|branch(?:es)?|origin|coordinates?|axis|axes|datum|system|control\s+volume)\b", re.I)
_SENTENCE_START_RE = re.compile(r"(?<=[.!?;])\s+|\n\s*\n|\n(?=\s*(?:[-*+•#]|\d{1,2}[.)])\s)")
_SENTENCE_END_RE = re.compile(r"[.!?;](?=\s|$)|\n")
_LISTED_RE = re.compile(r"^[^A-Za-z]*(?:\\[A-Za-z]+\s*\{[^{}]*\})?[^A-Za-z]*[A-Za-z/%°]{0,5}[\s$,]*\band\b[\s$]*(?:a\s+\w+\s+of\s*)?$")
_NAME = r"(?:\\[A-Za-z]+|[A-Za-z])(?:_(?:\{[^{}]*\}|[A-Za-z0-9]+))?"
_BINDS_RE = re.compile(rf"(?<![A-Za-z\\_])({_NAME})\s*(?:=|\\approx(?![A-Za-z])|≈)")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_E24 = frozenset("10 11 12 13 15 16 18 20 22 24 27 30 33 36 39 43 47 51 56 62 68 75 82 91".split())


def sentence(text: str, start: int, end: int) -> tuple[str, str]:
    """The words of a formula's own sentence before and after it, up to the formulas next to it. A formula on a line of its own
    belongs to the text that leads up to it."""
    before = re.sub(r"[\s$]+$|(?:\\\[|\\\()\s*$", "", text[max(0, start - 240):start])
    before = _SENTENCE_START_RE.split(before)[-1]
    if re.search(r"[.!?]\**$", before):
        before = ""  # the sentence before has ended
    between = before.rpartition("=")[2]
    if not _LISTED_RE.search(between):  # "Choose b = 20 mm and h = 40 mm" chooses both
        before = between
    after = re.sub(r"^(?:[\s$]|\\\]|\\\))+", "", text[end:end + 120])
    after = _SENTENCE_END_RE.split(after)[0]
    return before, "" if "=" in after else after  # what leads up to the next formula is said of that one


def _said_of_the_value(found: re.Match[str] | None, words: str) -> bool:
    """Whether a word of choice in front of a formula is said of its value, and not of something that only leads up to it:
    "Choosing the next size gives d = 40 mm" is, "Since we chose steel, d = 40 mm" is not."""
    if found is None:
        return False
    between = words[found.end():]
    return not _LEADS_ON_RE.search(between) or bool(_SIZE_WORDS_RE.search(words[found.start():]))


def choice(before: str, after: str) -> str:
    """How a sentence says that the value of its formula was chosen (FIRM, LOOSE, UP, ...), or ""."""
    before, after = _FOR_A_CHOSEN_RE.sub(" ", before), _FOR_A_CHOSEN_RE.sub(" ", after)
    words = f"{before} | {after}"
    if _OF_A_SOLUTION_RE.search(words):
        return ""
    more = RATED if _DEVICE_RE.search(words) else ""
    before = re.sub(rf"\$?\s*{_NAME}\s*=[^=]*?\band\b", "", _SO_RE.split(before)[-1])  # "use $b = 20$ mm and $h = 40$ mm"
    step, named = _NEXT_RE.search(before), _NAMED_RE.search(before)
    if not _said_of_the_value(step, before):
        step = next((m for m in (_NEXT_RE.search(after),) if m and _NAMED_AFTER_RE.match(after[:m.start()])), None)
    if not _said_of_the_value(named, before):
        named = next((m for m in (_NAMED_RE.search(after),) if m and _NAMED_AFTER_RE.match(after[:m.start()])), None)
    rounding = _ROUND_RE.search(words)
    if step is not None:
        return (SMALLER if step["way"].lower() in ("smaller", "lower") else LARGER) + more
    if rounding is not None:
        way = (rounding["way"] or "").lower()
        if way and named is not None:
            return (LARGER if way == "up" else SMALLER) + more
        digits = _DIGITS_RE.search(words)
        if way:
            return UP if way == "up" else DOWN
        if named is None:
            number = digits[1].lower() if digits else ""
            count = int(number) if number.isdigit() else _NUMBER_WORDS.index(number)
            return f"{ROUNDED} {count}" if 1 <= count <= 6 else NEAREST if _STEP_RE.search(words) else ROUNDED
    said = _SAID_AFTER_RE.match(after)
    if _said_of_the_value(_VERB_RE.search(before), before) or (said and said["firm"]):
        return FIRM + more
    if named is not None:
        return NAMED + more
    used = _USE_RE.search(before)
    return LOOSE + more if (used and not _NO_OBJECT_RE.search(used["object"])) or (said and said["loose"]) else ""


def is_of_one_phase(words: str, total: float, value: float) -> bool:
    """"Per phase, P = 4.62 kW" after P = 13.9 kW: a third of the total, or the phase voltage of a line voltage."""
    return bool(_ONE_PHASE_RE.search(words)) and any(math.isclose(total / n, value, rel_tol=5e-3) for n in (3.0, math.sqrt(3)))


def _digits(number: str) -> str:
    whole = number.replace(".", "").lstrip("0")
    return whole if "." in number else whole.rstrip("0")


_OHM = {"meter": 2, "kilogram": 1, "second": -3, "ampere": -2}
_FARAD = {"meter": -2, "kilogram": -1, "second": 4, "ampere": 2}
_HENRY = {"meter": 2, "kilogram": 1, "second": -2, "ampere": -2}
# Without a unit the name tells a number that is calculated: a force, a speed, a stress, a current, a power, a time.
_CALCULATED_RE = re.compile(r"\\?(?:sigma|tau|omega|eta|epsilon|alpha|rho|mu|[FPpvVTQqEWMuUIiaftSJ])(?![a-z])")


def _is_a_size(name: str, dims: dict[str, float] | None) -> bool:
    """Whether a quantity is one that is chosen: a length or a section, a number of things, a resistor, capacitor or inductor."""
    if dims is None:
        return not _CALCULATED_RE.match(name)
    dims = {k: v for k, v in dims.items() if k not in ("radian", "count") and v}
    return not dims and not _CALCULATED_RE.match(name) or set(dims) == {"meter"} or dims in (_OHM, _FARAD, _HENRY)


def _rounds_to(old: float, new: float, way: str, digits: int = 0) -> bool:
    """Whether `new` is `old` rounded up, down or to the nearest: to `digits` significant digits, or to a step of 1, 10, 0.1 ...,
    where one goes up or down or to a named step also of 2, 2.5 or 5 of them."""
    old, new = abs(old), abs(new)
    top = math.floor(math.log10(old))
    steps = [10.0 ** (top - digits + 1)] if digits else [
        base * 10.0**k for k in range(top + 1, top - 9, -1) for base in ((1.0,) if way == ROUNDED else (1.0, 2.0, 2.5, 5.0))]
    for step in steps:
        off = (new - old) / step
        if abs(new / step - round(new / step)) > 1e-6 * max(1.0, new / step):
            continue
        if (way == UP and -1e-9 <= off < 1) or (way == DOWN and -1 < off <= 1e-9) or (way not in (UP, DOWN) and abs(off) <= 0.5 + 1e-9):
            return True
    return False


def is_choice(cue: str, old: float, new: float, old_text: str = "", new_text: str = "", name: str = "",
              dims: dict[str, float] | None = None) -> str:
    """Whether `new` can be a size chosen where `old` was calculated: YES, OPEN when that cannot be told, or "". `dims`: the powers
    of the base units of the value ({"meter": 1}), None without a unit. A rounding must be the right one, "the next larger" not
    smaller, and only what one chooses can be chosen: a calculated force or speed is not. After "use" the value has to be a
    rounder number as well ("use d = 40 mm" for 37.0 mm) or a preferred value of a part."""
    if not cue or not old or not new or (old > 0) != (new > 0):
        return ""
    rated = cue.endswith(RATED)
    cue, ratio = cue.removesuffix(RATED), new / old
    printed = _NUMBER_RE.search(old_text)
    before, after = printed, _NUMBER_RE.search(new_text)
    if cue.startswith("rounded"):
        way, _, digits = cue.partition(" ") if cue[-1].isdigit() else (cue, "", "")
        if _rounds_to(old, new, way, int(digits or 0)):
            return YES if ratio <= 2 else ""
        return OPEN if (way == UP and 1 < ratio <= 2) or (way == DOWN and 0.5 <= ratio < 1) else ""
    if not 0.8 <= ratio <= 2.0 or (cue == LARGER and ratio < 0.999) or (cue == SMALLER and ratio > 1.001):
        return ""
    size = rated or _is_a_size(name, dims)
    part = after is not None and _digits(after[0]).ljust(2, "0") in _E24 and (
        dims in (_OHM, _FARAD, _HENRY) or (dims is None and name[:1] in ("R", "C", "L")))
    if cue == LOOSE:
        rounder = before is not None and after is not None and (
            len(_digits(after[0])) < len(_digits(before[0])) or ("." in before[0] and "." not in after[0]))
        if not size or ratio > 1.25 or not (rounder or part):
            return ""
    if not size:
        return OPEN if cue in (FIRM, LARGER, SMALLER) else ""
    # Below the calculated size: right for the largest allowed one, wrong for the smallest, which is not known here.
    return YES if ratio >= 1 or cue == SMALLER or part or _rounds_to(old, new, ROUNDED) else OPEN


# Headings and labels that go on with the same case: another way to the same value has to give the same value.
_SAME_CASE_RE = re.compile(
    r"\b(?:steps?|results?|answers?|summary|checks?|verif\w*|conclusions?|final\w*|methods?|approach\w*|alternative\w*|solutions?|"
    r"calculat\w*|given|data|notes?|remarks?|therefore|thus|hence|so|where|units?|formulas?|equations?|substitut\w*|known|find|"
    r"analysis|recap|overview|discussion|derivation|proof|values?|comparison|tables?|sanity|cross-check|numerical\w*|"
    r"comput\w*|working|simplif\w*|evaluat\w*|conver\w*|rounding|correct\w*|errors?|is|are|gives?|becomes?|yields?|we|this|that|"
    r"then|again|also|insert\w*|using|required|sizing|design|recommendation|interpretation|"
    # A law, a principle or a method is another way to the same value, and a remark goes on with it.
    r"laws?|principles?|theorems?|rules?|conservation|kinematics?|dynamics|statics|equilibrium|balance|virtual|superposition|"
    r"integration|differentiation|integrals?|graphical\w*|algebra\w*|numerics|theory|concepts?|energetics|"
    r"key|main|ideas?|insights?|hints?|important|why|how|reason\w*|explanation|intuition|assumptions?|procedure|"
    r"in\s+short|in\s+words|bottom\s+line)\b", re.I)
# The topic of a section ("### Deflection") is no case either, unless it is numbered or names its value ("Load 2", "Force of 8 kN").
_TOPIC_RE = re.compile(
    r"\b(?:stress\w*|strains?|deflections?|deformation|forces?|loads?|moments?|torques?|power|energy|work|speeds?|velocit\w+|accelerations?|"
    r"pressures?|temperatures?|currents?|voltages?|resistances?|reactances?|impedances?|flow|flux|heat|efficienc\w+|areas?|volumes?|"
    r"inertia|modulus|diameters?|radius|thickness|lengths?|widths?|heights?|safety|factors?|frequenc\w+|periods?|capacitances?|"
    r"inductances?|mass|density|momentum|properties|geometry|dimensions?|losses|costs?|gain|time|constants?|stiffness|buckling)\b", re.I)
# What a label says of its case in parentheses: "**Steel ($E = 200$ GPa):**".
_SAID_IN_LABEL = r"\((?:[^()*\n]|\([^()\n]*\)){1,80}\)"
_LABEL_RE = re.compile(
    r"(?m)^[ \t>]*(?:[-*+•][ \t]+|\d{1,2}[.)][ \t]+)?(?:"
    r"#{1,6}[ \t]+(?P<heading>[^\n]+)$|"
    r"(?:\*\*)?(?P<part>\([a-h]\)|[a-h]\)|\((?:i{1,3}|iv|v)\))|"
    rf"\*\*(?P<bold>[^*\n$=]{{1,60}}(?:{_SAID_IN_LABEL}[ \t]*:?)?)\*\*|"
    rf"(?P<plain>[A-Za-z][^$=\n:.,]{{0,40}}(?:{_SAID_IN_LABEL})?):(?=\s))")
# Two cases in one sentence or paragraph: "the initial pressure is ... and the final pressure is ...".
_NO_CASE = r"\s+(?!laws?\b|principle|derivative|order\b|moments?\b|method|way\b|approach|steps?\b|check|equation|term|root|solution)[a-z]"
_PAIRS = [tuple(re.compile(rf"\b(?:{word})\b", re.I) for word in pair) for pair in (
    ("initial(?:ly)?", "final(?:ly)?"), ("minimum", "maximum"), ("inner", "outer"), ("inside", "outside"), ("upper", "lower"),
    ("winter", "summer"), ("inlet", "outlet"), ("phase a", "phase b"), (f"first(?={_NO_CASE})", f"second(?={_NO_CASE})"))]
# "**Summary:** (a) $F = 6$ N, (b) $F = 10$ N": behind a comma only right before a formula, "from (a), (b)" names no part here.
_INLINE_PART_RE = re.compile(r"(?:(?<=[.;:$*])|(?<=[,)])(?=[^\n]{0,8}\$)|(?<=\band))[ \t]+(?:\*\*)?(?P<part>\((?:[a-h]|i{1,3}|iv|v)\))(?:\*\*)?[ \t]*(?=[ \t]|\$)")
# "For steel, ..." and "For P = 8 kN: ..." at the start of a sentence. "For example", "for all x" name no case.
_FOR_RE = re.compile(
    r"(?:^|(?<=[.;:!?\n])|(?<=\band)|(?<=\bwhereas))[ \t*]*(?:[Ff]or|[Ww]hen)\s+(?!all\b|any\b|every\b|each\b|example\b|instance\b|this\b|these\b|that\b|"
    r"reference\b|comparison\b|completeness\b|convenience\b|clarity\b|safety\b|the\s+(?:same|given|sake)\b)"
    rf"(?:\$?\s*{_NAME}\s*=|[^,.:;=$\n]{{1,40}}[,:])")


_LABEL_WORD_RE = re.compile(r"[A-Za-zµΩ]+|\d+(?:\.\d+)?")
_SMALL_WORDS = frozenset("the a an of for at in on to and or by from per is its our this that part".split())


def _label_words(label: str) -> frozenset[str]:
    """The words that tell one label from another. A single capital behind other words is a name: "Reaction at A"."""
    words = _LABEL_WORD_RE.findall(label)
    return frozenset(w.lower() for n, w in enumerate(words) if w.lower() not in _SMALL_WORDS or (n and len(w) == 1 and w.isupper()))


def _names_a_case(label: str) -> bool:
    return bool(label) and not _SAME_CASE_RE.search(label) and (not _TOPIC_RE.search(label) or bool(re.search(r"\d", label)))


def in_a_label(before: str, after: str) -> bool:
    """Whether a value stands in the label of a case, "**Steel ($E = 200$ GPa):**" or "Steel ($E = 200$ GPa):", by the text around it."""
    return bool(re.search(r"(?:^|\n)[ \t>]*(?:(?:[-*+•]|#{1,6}|\d{1,2}[.)])[ \t]+)?(?:\*\*)?[A-Za-z][^$=\n:.,()]{0,40}\([ \t]*\$?[ \t]*$", before)
                and re.match(r"[^()\n:=]{0,16}(?:\([^()\n]*\)[^()\n:=]{0,8})?\)[ \t]*(?:\*\*)?[ \t]*(?::|\n|$)", after))


def _are_a_series(one: frozenset[str], other: frozenset[str]) -> bool:
    """"Case 1" and "Case 2", "Reaction at A" and "Reaction at B", "With insulation" and "Without insulation"."""
    return bool(one & other) and bool(one - other) and bool(other - one)


def case_marks(text: str, question: str = "") -> list[tuple[int, str]]:
    """(position, CASE, MAYBE_CASE or FOR_CASE) wherever the text goes on to a case of its own, in order. A label is known to name
    a case when it is a part, "(a)", when the question names it and another one ("steel", "aluminium"), or when it belongs to a
    series of labels. Any other one that is no step, topic or method may name a case."""
    marks: list[tuple[int, str]] = [(m.start(), CASE) for m in _INLINE_PART_RE.finditer(text)]
    asked = {w.lower() for w in _LABEL_WORD_RE.findall(question)}
    labels: list[tuple[int, str, frozenset[str]]] = []
    for m in _LABEL_RE.finditer(text):
        label = re.sub(r"^\W*\d{1,2}[.):]\s+", "", m["heading"] or m["bold"] or m["plain"] or "")
        label = re.sub(r"\((?=[^()]*[$=]).*$", "", label)
        if m["part"] or re.match(r"\W*(?:part\s+)?\([a-h]\)", label, re.I):
            marks.append((m.start(), CASE))
        elif not _SAME_CASE_RE.search(label):
            labels.append((m.start(), label, _label_words(label)))
    known = {words for _at, _label, words in labels if words and words <= asked}
    for at, label, words in labels:
        series = any(_are_a_series(words, other) for _at, _label, other in labels)
        if series or (words in known and len(known) > 1):
            marks.append((at, CASE))
        elif _names_a_case(label):
            marks.append((at, MAYBE_CASE))
    marks += [(m.start(), FOR_CASE) for m in _FOR_RE.finditer(text)]
    for paragraph in re.finditer(r"[^\n]+", text):
        for pair in _PAIRS:
            both = [word.search(paragraph[0]) for word in pair]
            at = paragraph.start() + max(m.start() for m in both if m) if all(both) else 0
            if at and "=" in text[max((m for m, _sign in marks if m <= at), default=0):at]:  # no case has just begun here
                marks.append((at, MAYBE_CASE))
    return sorted(marks)


_LABEL_AS_NAME_RE = re.compile(r"(?m)^([ \t]*(?:[-*•]\s+)?\**\$?)(\((?:[a-z]|[ivx]{1,4}|\d{1,2})\)\**\s*=)(?=\s*\$?\s*[-−+]?\d)")


def without_label_equations(text: str) -> str:
    """A list of results writes "(b) = 0.0144 mV/N" for the result of part (b); no quantity b is meant. The label becomes blanks,
    so that every position stays."""
    return _LABEL_AS_NAME_RE.sub(lambda m: m[1] + " " * len(m[2]), text or "")


def part_labels(text: str) -> list[tuple[int, str]]:
    """(position, label) of the parts of a text, "(a)", "(b)", to which a summary at its end comes back."""
    found = [(m.start(), m["part"]) for m in _INLINE_PART_RE.finditer(text)]
    for m in _LABEL_RE.finditer(text):
        label = m["heading"] or m["bold"] or ""
        named = re.match(r"\W*(?:part\s+)?(\([a-h]\))", label, re.I)
        if m["part"] or named:
            found.append((m.start(), m["part"] or named[1]))  # type: ignore[index]
        elif m["heading"]:
            found.append((m.start(), ""))  # a section of its own, "### Final answer", belongs to no part
    return sorted((at, label.strip("()").lower()) for at, label in found)


def case_at(marks: list[tuple[int, str]], position: int, *kinds: str) -> int:
    """The number of the case that a position belongs to; 0 before the first one. `kinds`: only the marks of these kinds."""
    places = [at for at, sign in marks if sign in kinds]
    return bisect.bisect_right(places, position)


def mark(text: str) -> str:
    """`text` with a sign at the start of every case, and before every name that a sentence gives a chosen value."""
    signs = [(at, f"\n{FOR_CASE if sign == FOR_CASE else CASE}\n") for at, sign in case_marks(text)]
    for m in _BINDS_RE.finditer(text):
        closed = re.search(r"\$|\\\)|\\\]", text[m.end():])
        inside = text.count("$", 0, m.start()) % 2 or (closed and closed[0] != "$" and "\\(" not in text[m.end():][:closed.start()])
        end = m.end() + closed.start() if closed and inside else m.end()
        words = sentence(text, m.start(), end)
        cue = choice(*words)
        if cue:
            signs.append((m.start(), _CHOICE_SIGNS[cue]))
        if in_a_label(text[max(0, m.start() - 160):m.start()], re.sub(r"^[^$\n]*\$", "", text[m.end():m.end() + 120])):
            signs.append((m.start(), IN_LABEL))
        if _ONE_PHASE_RE.search(" ".join(words)):
            signs.append((m.start(), ONE_PHASE))
    out, last = [], 0
    for at, sign in sorted(signs):
        out += [text[last:at], sign]
        last = at
    return "".join([*out, text[last:]])


def cue_of(segment: str) -> str:
    """The choice that `mark` signed in a piece of the text."""
    return next((cue for cue, sign in _CHOICE_SIGNS.items() if sign in segment), "")


__all__ = ["CASE", "FIRM", "FOR_CASE", "IN_LABEL", "LOOSE", "MAYBE_CASE", "ONE_PHASE", "OPEN", "SIGNS", "UP", "YES", "case_at", "case_marks", "choice", "cue_of",
           "in_a_label", "is_choice", "is_of_one_phase", "mark", "part_labels", "sentence"]
