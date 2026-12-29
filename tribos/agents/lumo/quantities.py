"""
The quantities of a sentence, in comparable form.

"355 MPa" and "0.355 GPa" are one value, "5 mm" and "5 cm" are two, "more than 185" does not contradict "190", and the
355 in "S355" is no quantity at all. Every quantity becomes an interval in base units with its dimension; names that
contain digits (S355, 6061 alloy, Ti-6Al-4V) are returned separately as identifiers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import normalize, stem

Dim = tuple[int, int, int, int, int, int]  # metre, kilogram, second, ampere, kelvin, mole
_0: Dim = (0, 0, 0, 0, 0, 0)

REL_TOL = 0.01  # two statements of one value may round differently
APPROX_TOL = 0.05  # "about 300"
BOUND_TOL = 0.05  # "more than 185" and "190"


def _d(m: int = 0, kg: int = 0, s: int = 0, a: int = 0, k: int = 0, mol: int = 0) -> Dim:
    return (m, kg, s, a, k, mol)


# symbol -> (factor to base units, dimension, takes SI prefixes)
_SYMBOLS: dict[str, tuple[float, Dim, bool]] = {
    "m": (1, _d(1), True), "g": (1e-3, _d(0, 1), True), "s": (1, _d(0, 0, 1), True), "A": (1, _d(0, 0, 0, 1), True),
    "K": (1, _d(0, 0, 0, 0, 1), True), "mol": (1, _d(0, 0, 0, 0, 0, 1), True), "Hz": (1, _d(0, 0, -1), True),
    "N": (1, _d(1, 1, -2), True), "Pa": (1, _d(-1, 1, -2), True), "J": (1, _d(2, 1, -2), True), "W": (1, _d(2, 1, -3), True),
    "C": (1, _d(0, 0, 1, 1), True), "V": (1, _d(2, 1, -3, -1), True), "F": (1, _d(-2, -1, 4, 2), True),
    "Ω": (1, _d(2, 1, -3, -2), True), "ohm": (1, _d(2, 1, -3, -2), True), "S": (1, _d(-2, -1, 3, 2), True),
    "T": (1, _d(0, 1, -2, -1), True), "Wb": (1, _d(2, 1, -2, -1), True), "H": (1, _d(2, 1, -2, -2), True),
    "L": (1e-3, _d(3), True), "l": (1e-3, _d(3), True), "eV": (1.602176634e-19, _d(2, 1, -2), True), "bar": (1e5, _d(-1, 1, -2), True),
    "t": (1e3, _d(0, 1), False), "atm": (101325, _d(-1, 1, -2), False), "psi": (6894.757, _d(-1, 1, -2), False),
    "ksi": (6894757, _d(-1, 1, -2), False), "Torr": (133.3224, _d(-1, 1, -2), False), "mmHg": (133.3224, _d(-1, 1, -2), False),
    "Å": (1e-10, _d(1), False), "min": (60, _d(0, 0, 1), False), "h": (3600, _d(0, 0, 1), False), "hr": (3600, _d(0, 0, 1), False),
    "d": (86400, _d(0, 0, 1), False), "yr": (31557600, _d(0, 0, 1), False), "cal": (4.184, _d(2, 1, -2), True),
    "Wh": (3600, _d(2, 1, -2), True), "ft": (0.3048, _d(1), False), "mi": (1609.344, _d(1), False), "lb": (0.45359237, _d(0, 1), False),
    "lbs": (0.45359237, _d(0, 1), False), "oz": (0.028349523, _d(0, 1), False), "hp": (745.6999, _d(2, 1, -3), False),
    "mph": (0.44704, _d(1, 0, -1), False), "kph": (1 / 3.6, _d(1, 0, -1), False), "rpm": (1 / 60, _d(0, 0, -1), False),
    "M": (1e3, _d(-3, 0, 0, 0, 0, 1), True), "Da": (1.66053907e-27, _d(0, 1), True), "Gy": (1, _d(2, 0, -2), True),
    "ppm": (1e-6, _d(), False), "ppb": (1e-9, _d(), False),
}
_PREFIX = {"Y": 1e24, "Z": 1e21, "E": 1e18, "P": 1e15, "T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "h": 1e2, "d": 1e-1, "c": 1e-2, "m": 1e-3,
           "µ": 1e-6, "μ": 1e-6, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15, "a": 1e-18}
# Prefixed symbols that are English words, times of day or something else far more often.
_NOT_UNITS = {"as", "am", "pm", "us", "at", "Pm", "PM", "AM", "had", "dam", "ms.", "fA", "cm.", "hg", "Mm", "pH", "dB", "Ms", "aA", "das", "hA",
              "PC", "TV", "GS", "MS", "PS", "ES", "EC", "PA", "MA", "DA", "TA", "mA.", "cd", "EV", "EA", "TS", "PT", "MT", "GT", "ET"}
_NAMES: dict[str, tuple[float, Dim]] = {}
for _names, _factor, _dim in (
    ("metre meter", 1, _d(1)), ("kilometre kilometer", 1e3, _d(1)), ("centimetre centimeter", 1e-2, _d(1)),
    ("millimetre millimeter", 1e-3, _d(1)), ("micrometre micrometer micron", 1e-6, _d(1)), ("nanometre nanometer", 1e-9, _d(1)),
    ("inch inches", 0.0254, _d(1)), ("foot feet", 0.3048, _d(1)), ("yard", 0.9144, _d(1)), ("mile", 1609.344, _d(1)),
    ("gram gramme", 1e-3, _d(0, 1)), ("kilogram kilogramme", 1, _d(0, 1)), ("milligram", 1e-6, _d(0, 1)), ("microgram", 1e-9, _d(0, 1)),
    ("tonne", 1e3, _d(0, 1)), ("pound", 0.45359237, _d(0, 1)), ("ounce", 0.028349523, _d(0, 1)),
    ("second", 1, _d(0, 0, 1)), ("millisecond", 1e-3, _d(0, 0, 1)), ("microsecond", 1e-6, _d(0, 0, 1)), ("nanosecond", 1e-9, _d(0, 0, 1)),
    ("minute", 60, _d(0, 0, 1)), ("hour", 3600, _d(0, 0, 1)), ("day", 86400, _d(0, 0, 1)), ("week", 604800, _d(0, 0, 1)),
    ("month", 2629800, _d(0, 0, 1)), ("year", 31557600, _d(0, 0, 1)),
    ("ampere amp", 1, _d(0, 0, 0, 1)), ("milliampere milliamp", 1e-3, _d(0, 0, 0, 1)), ("kelvin", 1, _d(0, 0, 0, 0, 1)),
    ("mole", 1, _d(0, 0, 0, 0, 0, 1)), ("hertz", 1, _d(0, 0, -1)), ("kilohertz", 1e3, _d(0, 0, -1)), ("megahertz", 1e6, _d(0, 0, -1)),
    ("gigahertz", 1e9, _d(0, 0, -1)), ("newton", 1, _d(1, 1, -2)), ("kilonewton", 1e3, _d(1, 1, -2)), ("pascal", 1, _d(-1, 1, -2)),
    ("kilopascal", 1e3, _d(-1, 1, -2)), ("megapascal", 1e6, _d(-1, 1, -2)), ("gigapascal", 1e9, _d(-1, 1, -2)),
    ("atmosphere", 101325, _d(-1, 1, -2)), ("joule", 1, _d(2, 1, -2)), ("kilojoule", 1e3, _d(2, 1, -2)), ("megajoule", 1e6, _d(2, 1, -2)),
    ("calorie", 4.184, _d(2, 1, -2)), ("electronvolt", 1.602176634e-19, _d(2, 1, -2)), ("watt", 1, _d(2, 1, -3)),
    ("milliwatt", 1e-3, _d(2, 1, -3)), ("kilowatt", 1e3, _d(2, 1, -3)), ("megawatt", 1e6, _d(2, 1, -3)), ("gigawatt", 1e9, _d(2, 1, -3)),
    ("coulomb", 1, _d(0, 0, 1, 1)), ("volt", 1, _d(2, 1, -3, -1)), ("millivolt", 1e-3, _d(2, 1, -3, -1)),
    ("kilovolt", 1e3, _d(2, 1, -3, -1)), ("farad", 1, _d(-2, -1, 4, 2)), ("tesla", 1, _d(0, 1, -2, -1)), ("henry", 1, _d(2, 1, -2, -2)),
    ("litre liter", 1e-3, _d(3)), ("millilitre milliliter", 1e-6, _d(3)), ("gallon", 3.785412e-3, _d(3)), ("acre", 4046.856, _d(2)),
    ("hectare", 1e4, _d(2)),
):
    for _n in _names.split():
        _NAMES[_n] = _NAMES[_n + "s"] = (_factor, _dim)

_SCALE = {"hundred": 1e2, "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
          "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_WORDS |= _TENS | {f"{t}-{u}": v + n for t, v in _TENS.items() for u, n in list(_WORDS.items())[:9]}
_ORDINALS = {w: i for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
                                          "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(), 1)}
NUMBER_WORDS = _WORDS
_ORDINALS |= {f"{t}-{w}": v + n for t, v in _TENS.items() for w, n in list(_ORDINALS.items())[:9]}
_SPOKEN = re.compile(rf"\b({'|'.join(sorted(_WORDS, key=len, reverse=True))})\b(?!-)(?= [a-z])(?! (?:of|or|and|another|by|time)\b)", re.I)
_ORDINAL = re.compile(rf"\b(?:({'|'.join(sorted(_ORDINALS, key=len, reverse=True))})|(\d{{1,3}})(?:st|nd|rd|th))\b(?=\s[a-z])", re.I)
_MONTH_NAMES = "january|february|march|april|may|june|july|august|september|october|november|december"
_MONTHS = _MONTH_NAMES + "|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec"
_MONTH_NO = {m[:3]: i for i, m in enumerate(_MONTH_NAMES.split("|"), 1)}
_D, _M, _Y = r"(\d{1,2})(?:st|nd|rd|th)?", rf"({_MONTHS})\.?", r"([12]\d{3})"
_DATE = re.compile(rf"\b(?:{_D}\s(?:of\s)?{_M}(?:\s?,?\s{_Y})?|{_M}\s{_D}(?!\d)(?:\s?,?\s{_Y})?|{_M}\s?,?\s{_Y})\b", re.I)
_AS_OF = re.compile(r"\b(?:as of|as at|until|till|by|before|after|since|during|throughout|prior to)\s(?:the\s)?(?:early\s|late\s|mid-?\s?)?$", re.I)

_IDENT = re.compile(r"(?<![\w.])(?=[\w-]*[A-Za-z])(?=[\w-]*\d)[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![\w])")
_GRADE_WORDS = (r"alloys?|steels?|grades?|types?|class|series|model|iso|iec|en|astm|din|ansi|rfc|section|fig(?:ure)?s?\.?|tables?|eqs?\.?|"
                r"equations?|refs?\.?|chapter|pages?|version|no\.|number|windows|route|flight|part|phase|stage|season|episode|volume|batch|specimen|experiment|apollo|boeing|airbus|channel|area")
_GRADE = re.compile(rf"\b(?:{_GRADE_WORDS})\s+(\d+(?:\.\d+)*)(?!\s*(?:%|°|degrees?\b|(?:[mckµμn]?m|[GMk]?Pa|[kM]?N|k?g|K|[mk]?V|m?A|[kM]?W|[kMG]?Hz|m?s|h|min)\b))|"
                    r"(?<![\w.])(\d{3,5})(?=[\s-]+(?:alloys?|steels?|series|alumini?um|stainless)\b)", re.I)
# A year that tells which one is meant: "the 2015 Brownlow Medal was", "the 2014 survey", "the election of 1976 was".
_EDITION = re.compile(r"(?<=\bthe\s)((?:1[5-9]|20)\d\d)(?=\s(?:[A-Z]|[a-z]{3,}))|(?<=\bof\s)([12]\d{3})\b(?=[^.;]{0,80}?\s(?:is|was|were|will|had|has)\b)", re.I)
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s?[eE][-+]?\d+(?!\w|\.\d)|\s?[x*·]\s?10\s?\^?\s?[{(]?[-+]?\d+[})]?)?|\.\d+"
_NUMBER = re.compile(rf"(?<![\w.,])([-+](?=[\d.]))?({_NUM})")
_POWER_ONLY = re.compile(r"(?<![\w.])10\s?\^\s?[{(]?([-+]?\d+)[})]?")
_EXPONENT = re.compile(r"\s?[x*·]\s?10\s?\^?\s?[{(]?([-+]?\d+)[})]?$")

_LOWER = re.compile(r"(?:more than|over|at least|above|exceed(?:s|ed|ing)?|greater than|higher than|larger than|longer than|not less than|"
                    r"no less than|minimum of|upwards? of|in excess of|surpass(?:es|ed|ing)?|>=?|≥|⩾)\s*(?:the |a |an |us)?\s*\$?\s*$", re.I)
_UPPER = re.compile(r"(?:less than|under|below|up to|at most|fewer than|lower than|smaller than|shorter than|not more than|no more than|"
                    r"maximum of|not exceed(?:ing)?|<=?|≤|⩽)\s*(?:the |a |an |us)?\s*\$?\s*$", re.I)
_ABOUT = re.compile(r"(?:about|approximately|approx\.?|around|nearly|almost|roughly|some|circa|ca\.?|close to|near|of order|~|≈|≃)\s*"
                    r"(?:the |a |an |us)?\s*\$?\s*$", re.I)
_DENIED = re.compile(r"\b(?:not|never|cannot|can't|mustn't|shouldn't)\s(?:be\s|have\s|become\s|reach\s|go\s)?$", re.I)
_STRICT = re.compile(r"(?:more than|over|above|exceed|greater|higher|larger|longer|in excess|surpass|less than|under|below|fewer|lower|smaller|"
                     r"shorter|<(?!=)|>(?!=))", re.I)
# What happens once has one date: "released in the United States on July 21, 2005".
_ONCE = re.compile(r"\b(?:released|born|died|founded|established|premiered|launched|inaugurated|completed|discovered|invented|patented|introduced|"
                   r"demolished|assassinated|commissioned|decommissioned|dissolved|married|elected|crowned|ratified|debuted|opened|published|signed|"
                   r"detonated|erupted|sank|crashed|landed)\b[^,;.\d]{0,60}\b(?:on|in)\s(?:early\s|late\s|mid-?\s?)?$", re.I)
# After these verbs "at 700" is the statement, not a condition.
_STANDS = re.compile(r"\b(?:stands?|stood|remain(?:s|ed)?|valued|estimated|measured|peak(?:s|ed)?|melts?|melted|boils?|boiled|freezes|froze|solidif(?:y|ies)|"
                     r"operates?|operated|runs?|ran|rated|clocked|set|fixed|kept|held)\s(?:just\s|only\s|currently\s|still\s)?at\s"
                     r"(?:(?:about|around|approximately|roughly|nearly|almost|just|only|some|over|under|above|below|a|an)\s)*\$?$", re.I)
_SIDE = re.compile(r"\b(before|until|by|prior to|after|since)\s*$", re.I)
# A condition under which the statement holds: "at 1 atm", "for thicknesses up to 16 mm", "after 5 h", "when heated to 300 K".
_CONDITION = re.compile(r"\b(at|under|when|for|during|after|before|within|if|since|until|as of)\b[^,;.]{0,40}$", re.I)
_VERB = re.compile(r"\b(?:is|are|was|were|has|have|had|be|been|equals?|reach(?:es|ed)?|gives?|gave|measures?|measured|show(?:s|ed)?|"
                   r"contains?|weighs?|costs?|sold|grossed|scored|received|made|won|lost)\b", re.I)


@dataclass(frozen=True)
class Quantity:
    lo: float
    hi: float
    dim: Dim | str  # a unit's dimension, or "%", "year", "day", "money", "count:<noun>"
    approx: bool = False
    step: float = 0.0  # the size of the last digit written, in base units
    condition: bool = False  # it states when the sentence holds, not what it says
    celsius: bool = False  # tolerances count from 0 degC, as written
    strict: bool = False  # "more than": the bound itself is excluded
    text: str = ""

    @property
    def point(self) -> bool:
        return self.lo == self.hi


def _symbol(word: str) -> tuple[float, Dim] | None:
    if word in _NOT_UNITS:
        return None
    if word in _SYMBOLS:
        factor, dim, _ = _SYMBOLS[word]
        return factor, dim
    if len(word) > 1 and word[0] in _PREFIX and word[1:] in _SYMBOLS and _SYMBOLS[word[1:]][2]:
        factor, dim, _ = _SYMBOLS[word[1:]]
        return factor * _PREFIX[word[0]], dim
    return None


_FACTOR = re.compile(r"\s?(per\s|/|·|\*|\.(?=[A-Za-zµμΩ])|-(?=[A-Za-zµμΩ]))?\s?(?:(cubic|square)\s)?\(?([A-Za-zµμΩÅ]+)\)?(?:\s?\^\s?[{(]?([-+]?\d)[})]?|(-?[1-4])(?!\w|\.\d)|\s(squared|cubed))?")


def _unit(text: str) -> tuple[float, Dim, int] | None:
    """The unit at the start of text: (factor, dimension, characters read)."""
    factor, dim, pos, found, sign, group = 1.0, list(_0), 0, False, 1, False
    while True:
        m = _FACTOR.match(text, pos)
        if not m:
            break
        op, power_word, word, exp, digit, spoken = m.groups()
        if found and not op and not re.match(r"[A-Za-zµμΩÅ]{1,3}$", word):
            break  # a word after the unit
        known = _split_symbols(word) if op else None
        known = known or _symbol(word)
        if known is None and word.lower() in _NAMES:
            known = _NAMES[word.lower()]
        if known is None:
            break
        if found and not op and word in ("a", "A", "h", "d", "t", "S", "T", "C", "F", "H", "L", "l", "M", "N", "V", "W", "J", "K", "g", "m", "s") \
                and not text[m.start():m.start() + 1].isspace():
            break
        if op in ("/",) or (op or "").strip() == "per":
            sign = -1
            group = "(" in m.group(0) and ")" not in m.group(0)
        elif not group and op is None and sign == -1:
            sign = 1 if exp else -1
        n = int(exp or digit or {"squared": 2, "cubed": 3}.get(spoken or "", 1)) * {"cubic": 3, "square": 2}.get(power_word or "", 1)
        n = n * sign if n > 0 else n
        factor *= known[0] ** n
        for i in range(6):
            dim[i] += known[1][i] * n
        pos, found = m.end(), True
        if group and ")" in m.group(0):
            group = False
    return (factor, tuple(dim), pos) if found else None  # type: ignore[return-value]


def _split_symbols(word: str) -> tuple[float, Dim] | None:
    """ "mK" written for "m K" in a denominator, as in W/mK."""
    if word == "mK":
        return 1.0, _d(1, 0, 0, 0, 1)
    if word == "kgK":
        return 1.0, _d(0, 1, 0, 0, 1)
    return None


def _power(digits: str) -> int:
    """An exponent, limited to what a float holds with any unit: a page may contain 10^99999."""
    return max(-90, min(90, int(digits[:6])))


def _value(raw: str) -> tuple[float, float]:
    """(value, size of the last digit written)."""
    exp = _EXPONENT.search(raw)
    body, power = (raw[: exp.start()], _power(exp.group(1))) if exp else (raw, 0)
    body = body.replace(",", "").replace(" ", "")
    mantissa, _, e = body.lower().partition("e")
    power += _power(e) if e else 0
    decimals = min(len(mantissa.partition(".")[2]), 60)
    return min(float(mantissa), 1e60) * 10.0 ** power, 10.0 ** (power - decimals)


_IN_UNIT = re.compile(r"\d\s?(?:[A-Za-zµμΩ]+(?:\^?-?\d)?[\s/·*(.]{1,2}){0,4}$")


def _mask(text: str, found: list[str]) -> str:
    """The text with its identifiers blanked out; they are added to found."""
    def ident(m: re.Match[str]) -> str:
        word = m.group(0)
        power = re.fullmatch(r"([A-Za-zµμΩ]+)-?[1-4]", word)
        if power and _symbol(power.group(1)) and _IN_UNIT.search(text[max(0, m.start() - 40):m.start()]):
            return word  # the "cm3" of "g/cm3", the "K-1" of "J kg-1 K-1"
        glued = re.fullmatch(r"(\d+)([A-Za-zµμΩ]+)", word)
        if glued and (_symbol(glued.group(2)) or glued.group(2).lower() in _NAMES):
            return glued.group(1) + " " + glued.group(2)  # "355MPa"
        if re.fullmatch(r"\d+(?:-[A-Za-z]+)+", word):  # "12-month", "5-mm"
            head, _, tail = word.partition("-")
            if _symbol(tail) or tail.lower() in _NAMES:
                return head + " " + tail
        if re.fullmatch(r"\d+[eE]\d+", word):
            return word
        found.append(re.sub(r"[\W_]", "", word).lower())
        return " " * len(word)

    def grade(m: re.Match[str]) -> str:
        number = m.group(1) or m.group(2)
        found.append(number)
        return m.group(0).replace(number, " " * len(number))

    return _GRADE.sub(grade, _IDENT.sub(ident, text))


def read(sentence: str) -> tuple[list[Quantity], frozenset[str], str]:
    """(quantities, identifiers, the sentence without either)."""
    names: list[str] = []
    text = re.sub(r"\[\d+(?:[,-]\s?\d+)*\]|\b\d{1,2}:\d{2}\b", " ", normalize(sentence))
    text = re.sub(r"\brevolutions (?:per|a) minute\b|\brev/min\b|\br\.p\.m\.", "rpm", text)
    text = re.sub(r"(?<=\d)\s1/(?=[A-Za-zµμΩ(])", "/", text)  # "1.2e-6 1/K"
    text = _POWER_ONLY.sub(lambda m: m.group(0) if re.search(r"\d\s?[x*·]\s?$", text[:m.start()]) else f"1e{_power(m.group(1))}", text)
    out: list[Quantity] = []
    events: set[int] = set()  # dates (their place in out) that are the statement itself
    rest: list[str] = []
    end = 0

    def date(m: re.Match[str]) -> str:
        g = m.groups()
        day, month, year = (g[0], g[1], g[2]) if g[1] else (g[4], g[3], g[5]) if g[3] else (None, g[6], g[7])
        if g[1] is None and g[3] and month.lower() in ("may", "mar") and month[0].islower():
            return m.group(0)
        n = _MONTH_NO[month.lower()[:3]]
        before = text[max(0, m.start() - 30):m.start()]
        side = _SIDE.search(before)
        when = bool(_AS_OF.search(before)) or not before.strip(" ,.;") or bool(re.fullmatch(r"\W*(?:on|in|at)\s", before, re.I))
        values = [("year", float(year))] if year else []
        values.append(("day", n * 100.0 + float(day or 0)))
        once = bool(_ONCE.search(text[max(0, m.start() - 90):m.start()]))
        for dim, v in values:
            a, b = v, v + (99.0 if dim == "day" and not day else 0.0)  # a month alone is any of its days
            if side and dim == values[0][0]:
                a, b = (float("-inf"), v) if side.group(1).lower() in ("before", "until", "by", "prior to") else (v, float("inf"))
            if once:
                events.add(len(out))
            out.append(Quantity(a, b, dim, condition=when and not once, strict=bool(side), text=m.group(0)))
        return " "

    text = _DATE.sub(date, text)

    def edition(m: re.Match[str]) -> str:
        year = m.group(1) or m.group(2)
        noun = re.match(r"\s(\w+)", m.string[m.end():])
        if m.group(1) and noun and not noun.group(1)[0].isupper() and noun.group(1).endswith("s") and not noun.group(1).endswith(("ss", "us", "is")):
            return year  # "the 1500 samples" are counted
        names.append(year)
        return " "

    text = _EDITION.sub(edition, text)

    def ordinal(m: re.Match[str]) -> str:
        if (m.group(1) or "").lower() == "second" and re.search(r"(?:\bper|\d|/)\s?$", m.string[max(0, m.start() - 8):m.start()]):
            return m.group(0)  # the unit: "metres per second squared"
        v = float(_ORDINALS[m.group(1).lower()] if m.group(1) else m.group(2))
        named = m.string[m.end() + 1:m.end() + 2].isupper() and not re.search(r"\b(?:is|are|was|were|be|been|as|became|becomes?)\s[^,;]{0,40}$", m.string[: m.start()], re.I)
        if named or re.search(r"(?:^|\b(?:the|its|their|this)\s)$", m.string[: m.start()], re.I) and not re.search(
                r"\b(?:is|are|was|were|be|been|becomes?|became|remains?|as|ranked|finished|placed)\s(?:\w+\s)?(?:the|its|their|this)\s$", m.string[: m.start()], re.I):
            names.append(f"#{int(v)}")  # "the second resistor" is another resistor than the first
            return " "
        out.append(Quantity(v, v, "ordinal", text=m.group(0)))
        return " "

    text = _mask(_ORDINAL.sub(ordinal, text), names)
    text = _SPOKEN.sub(lambda m: str(_WORDS[m.group(1).lower()]), text)
    matches = list(_NUMBER.finditer(text))
    skip = -1
    for n, m in enumerate(matches):
        if n <= skip or m.start() < end:
            continue  # the end of a range, or an exponent of the unit just read
        value, step = _value(m.group(2))
        if m.group(1) == "-":
            value = -value
        before, after = text[max(0, m.start() - 60):m.start()], text[m.end():]
        lo = hi = value
        spread = 0.0
        stop = m.end()
        # A range: "10-20 MPa", "10 to 20 MPa", "between 10 and 20 MPa"; a tolerance: "10 ± 2 MPa".
        if n + 1 < len(matches):
            nxt = matches[n + 1]
            gap = text[m.end():nxt.start()]
            joins = re.fullmatch(r"\s?(?:-|–|—|to)\s?", gap) or (nxt.group(1) == "-" and not gap.strip()) \
                or (re.fullmatch(r"\s?and\s?", gap) and re.search(r"\bbetween\s*$", before, re.I)) \
                or (re.fullmatch(r"\s?%\s?(?:-|–|to)\s?", gap)) or (re.fullmatch(r"\s?%\s?and\s?", gap) and re.search(r"\bbetween\s*$", before, re.I))
            other, other_step = _value(nxt.group(2))
            if joins and other > abs(value) and not re.search(r"\bfrom\s*$", before, re.I):
                hi, step, after, stop, skip = other, max(step, other_step), text[nxt.end():], nxt.end(), n + 1
            elif re.fullmatch(r"\s?(?:±|\+/-)\s?", gap):
                spread, after, stop, skip = other, text[nxt.end():], nxt.end(), n + 1
        factor = 1.0
        while scale := re.match(r"\s?(hundred|thousand|million|billion|trillion)\b", after, re.I):  # "two hundred thousand"
            factor *= _SCALE[scale.group(1).lower()]
            after = after[scale.end():]
            stop += scale.end()
        scaled = factor > 1
        dim: Dim | str
        celsius = False
        offset = 0.0
        temp = re.match(r"\s?(?:°\s?|º\s?|deg(?:rees?)?\.?\s?)(C(?:elsius)?|F(?:ahrenheit)?)\b|\s?(celsius|fahrenheit)\b|\s(C)(?![\w/·])", after, re.I)
        plain = re.match(r"\s?(?:°(?!\s?[CFK])|deg(?:rees?)?\b)", after, re.I)
        pct = re.match(r"\s?(?:%|percent\b|per cent\b|pct\b)", after, re.I)
        if temp and not (temp.group(3) and (abs(value) < 1e-2 or temp.group(3) == "c")):
            fahrenheit = (temp.group(1) or temp.group(2) or "C")[0].upper() == "F"
            factor, offset = (5 / 9, 273.15 - 32 * 5 / 9) if fahrenheit else (1.0, 273.15)
            dim, celsius = _d(0, 0, 0, 0, 1), True
            stop += temp.end()
        elif pct:
            dim = "%"
            stop += pct.end()
        elif level := re.match(r"\s?(?:dB([A-Za-z]{0,2})|decibels?)\b", after):
            dim = "dB" + (level.group(1) or "")
            stop += level.end()
        elif plain:
            dim = "angle"
            stop += plain.end()
        elif re.search(r"(?:\$|€|£|us\$)\s?$", before) or re.match(r"\s?(?:dollars?|euros?|usd|eur)\b", after, re.I):
            dim = "money"
        elif (unit := None if scaled else _unit(after)) is not None:
            factor, dim, used = unit
            stop += used
        elif re.fullmatch(r"1[5-9]\d\d|20\d\d", m.group(2)) and not scaled and (
                re.search(rf"\b(?:in|since|by|until|from|during|of|between|and|to|before|after|(?:{_MONTHS})(?:\s\d*\s*,?)?|early|late|mid|year)\s*,?\s*$",
                          before, re.I) or re.match(r"\s*(?:$|[).,;])", after)):
            dim = "year"
        else:
            noun = re.match(r"\s([A-Za-z][a-z]+)(?:\s([a-z]+))?", after)
            dim = "count:" + (stem(noun.group(1)) if noun and noun.group(1).lower() not in _FUNCTION else "")
        a, b = lo * factor + offset, hi * factor + offset
        if spread:
            a, b = (lo - spread) * factor + offset, (hi + spread) * factor + offset
        approx = bool(_ABOUT.search(before))
        cut = m.start()
        strict = False
        if bound := _UPPER.search(before):
            a = float("-inf")
        elif bound := _LOWER.search(before):
            b = float("inf")
        elif re.match(r"\s?(?:\+|or more|and above|or higher)", text[stop:]):
            b = float("inf")
        if bound:
            cut -= len(bound.group(0))  # "more than" belongs to the number, not to the sentence
            strict = bool(_STRICT.match(bound.group(0)))
            if denied := _DENIED.search(before[: len(before) - len(bound.group(0))]):  # "must not be more than 90"
                a, b = (float("-inf"), a) if b == float("inf") else (b, float("inf"))
                cut -= len(denied.group(0))
                strict = not strict
        elif dim == "year" and (side := _SIDE.search(before)):
            cut -= len(side.group(0))
            strict = True
            a, b = (float("-inf"), b) if side.group(1).lower() in ("before", "until", "by", "prior to") else (a, float("inf"))
        cond = _CONDITION.search(before)
        condition = bool(cond) and not _VERB.search(before[cond.end(1):]) if cond else False
        if condition and _STANDS.search(before):
            condition = False
        if dim == "year":
            condition = bool(_AS_OF.search(before)) or bool(re.fullmatch(r"\W*(?:in|during)\s", before, re.I))
            if _ONCE.search(text[max(0, m.start() - 90):m.start()]):
                condition = False
                events.add(len(out))
        out.append(Quantity(a, b, dim, approx, step * factor, condition, celsius, strict, text[m.start():stop].strip()))
        rest.append(text[end:max(end, cut)])
        end = stop
    rest.append(text[end:])
    if any(isinstance(q.dim, tuple) or q.dim not in ("year", "day", "ordinal") for q in out):
        # Next to a value, a date says when the value held: "revenue was 5 million in 2009".
        out = [Quantity(**{**q.__dict__, "condition": True}) if q.dim in ("year", "day") and i not in events else q for i, q in enumerate(out)]
    if out and all(q.condition and q.dim not in ("year", "day") for q in out):
        out[0] = Quantity(**{**out[0].__dict__, "condition": False})  # "water boils at 100 degC at 1 atm": the first is the statement
    remaining = " ".join(rest)
    return out, frozenset(names), remaining


_FUNCTION = frozenset("the a an and or of to in on for with by from at as is are was were be been that this which who than then also into over "
                      "under between about can may might will would should could does do did has have had not no but if so we you they he she "
                      "it its their there when where while per".split())


def _rounded(v: float) -> float:
    """The place of the last digit that is not zero: 1,000 for 622,000."""
    n, place = abs(int(v)) if abs(v) < 1e15 and v == int(v) else 0, 1.0
    while n and n % 10 == 0:
        n, place = n // 10, place * 10
    return place if n else 0.0


def compare(a: Quantity, b: Quantity) -> str | None:
    """"agree", "differ", "near" (too close to call), or None when the two measure different things."""
    if a.dim != b.dim:
        both = isinstance(a.dim, str) and isinstance(b.dim, str) and a.dim.startswith("count:") and b.dim.startswith("count:")
        if not both or (a.dim != "count:" and b.dim != "count:"):
            return None
    shift = 273.15 if a.celsius or b.celsius else 0.0
    exact = a.dim in ("year", "day", "ordinal")
    if a.dim == "day" and (a.hi - a.lo == 99.0) != (b.hi - b.lo == 99.0) and max(a.lo, b.lo) <= min(a.hi, b.hi):
        return "near"  # "in July" and "on July 21"
    ends = [abs(x - shift) for x in (a.lo, a.hi, b.lo, b.hi) if abs(x) != float("inf")]
    size = max(ends, default=0.0)
    rel = APPROX_TOL if a.approx or b.approx else REL_TOL
    tol = 0.0 if exact else max(rel * size, 0.51 * max(a.step, b.step) if a.step != b.step else 0.0)
    if isinstance(a.dim, str) and a.dim.startswith("count:") and size < 100 and not (a.approx or b.approx) and min(a.step, b.step) >= 1:
        tol = 0.0
    gap = max(a.lo - b.hi, b.lo - a.hi)  # > 0: the intervals are apart
    wide = 2 * tol
    if isinstance(a.dim, str) and (a.dim == "money" or a.dim.startswith("count:")) and not (a.approx or b.approx) and a.point and b.point:
        # People, cases and sums are counted: 60,386 and 60,391 are two counts, though 60,000 may be either of them rounded.
        tol = min(tol, 0.51 * max(a.step, b.step, _rounded(a.lo), _rounded(b.lo)) if a.lo != b.lo else 0.0)
    if gap > tol * (1 + 1e-9):
        return "differ" if gap > wide else "near"
    inf = float("inf")
    open_a, open_b = (abs(q.lo) == inf or abs(q.hi) == inf for q in (a, b))
    if not open_a and not open_b:
        return "agree"
    # One of them is a bound. Being consistent with it is not yet the same statement: "more than 45,000" and "more than
    # 46,000" can both be true. The same bound, or a value close to a bound that it meets, is.
    if gap == 0 and (a.strict or b.strict) and not (open_a and open_b and (a.lo == b.lo or a.hi == b.hi)):
        return "differ" if exact or tol == 0.0 else "near"  # "more than seven" and "seven"
    ends_a, ends_b = ([x for x in (q.lo, q.hi) if abs(x) != inf] for q in (a, b))
    if not ends_a or not ends_b:
        return "near"  # "before 2010+" says nothing
    if open_a and open_b and (a.lo == -inf) != (b.lo == -inf):
        return "near"  # one from above, one from below
    close = BOUND_TOL if open_a != open_b else rel
    return "agree" if min(abs(x - y) for x in ends_a for y in ends_b) <= max(close * size, 0.0) and not exact or ends_a == ends_b else "near"


__all__ = ["Quantity", "compare", "read"]
