"""
Values that only the question states, for the check of an answer's equations (math_claims).

"A = pi D^2/4 = pi (0.090)^2/4" does not say that D is 0.090: the question does, in words ("an inside diameter of 90 mm").
The answer shows which number it put in for a symbol. That number is accepted when the question gives it (as printed or in
SI units) and it fits the symbol: its unit is one the symbol is used for, and no other quantity of the question fits the
symbol better by its words ("T_H" is the hot temperature). A number the answer worked out before counts for a symbol with
the same letter, and a constant for its own symbol (g = 9.81). The formula is then evaluated with it.

This can confirm an equation, never contradict one: a number that fits no symbol leaves the equation undecided.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache

import sympy as sp

from .latex_math import GREEK, Tok, split_deriv
from .stated_units import factor, read_unit, unit_expr

MAX_SYMBOLS = 5
MAX_ASSIGNMENTS = 3000
MAX_POWER = 300  # of ten; beyond it a float overflows
CLOSE = 5e-3  # a rounded number stands for a stated one only this close to it, however few digits it has
_CONSTANTS: dict[str, tuple[float, ...]] = {
    "g": (9.8, 9.81, 9.80665, 32.174, 32.2),
    "R": (8.314462618, 0.082057, 287.05),
    "Ru": (8.314462618,),
    "sigma": (5.670374e-8,),
    "c": (299792458.0, 3e8),
    "h": (6.62607015e-34,),
    "kB": (1.380649e-23,),
    "NA": (6.02214076e23,),
    "F": (96485.332,),
}
# What a symbol is used for, as units ("" is a plain number). A symbol that is not listed is never given a value.
_USES: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(("D", "d", "l", "z", "s", "delta", "B"), ("m",)),
    **dict.fromkeys(("a", "b", "w", "x", "y", "r"), ("m", "", "m/s^2")),
    "L": ("m", "H", "J/kg"), "R": ("m", "ohm", "K/W", "J/(mol*K)", "J/(kg*K)"), "e": ("m", ""), "epsilon": ("m", ""),
    "h": ("m", "W/(m^2*K)", "J/kg"), "H": ("m", "J/kg", "J", "A/m"), "t": ("s", "m"), "T": ("K", "N", "N*m", "s"),
    "k": ("W/(m*K)", "N/m", "1/s", "m", ""), "K": ("", "N/m", "W/(m*K)", "Pa"), "A": ("m^2", "1/s", "m"), "S": ("m^2",),
    "V": ("m/s", "m^3", "V"), "v": ("m/s", "m^3/kg"), "u": ("m/s",), "U": ("W/(m^2*K)", "m/s", "J", "V"),
    "c": ("J/(kg*K)", "m/s", "mol/m^3", "N*s/m", "m"), "C": ("J/K", "W/K", "F", "mol/m^3", "", "J/(kg*K)"),
    "Q": ("m^3/s", "J", "W", "C"), "q": ("W", "W/m^2", "J", "C", "N/m", "m^3/s"), "m": ("kg", ""), "M": ("kg/mol", "kg", "N*m", ""),
    "n": ("mol", "", "1/s"), "N": ("", "1/s", "N"), "P": ("Pa", "W", "N"), "p": ("Pa",), "W": ("J", "N", "W", "m"),
    "F": ("N", ""), "f": ("", "1/s"), "g": ("m/s^2",), "G": ("Pa", "W/m^2", "kg/(m^2*s)"), "E": ("Pa", "J", "V", "V/m"),
    "I": ("A", "m^4", "W/m^2", "kg*m^2"), "J": ("m^4", "A/m^2"), "rho": ("kg/m^3", "ohm*m"), "mu": ("Pa*s", ""),
    "nu": ("m^2/s", ""), "eta": ("", "Pa*s"), "sigma": ("Pa", "N/m"), "tau": ("Pa", "s", "N*m"), "omega": ("1/s",),
    "theta": ("", "K"), "phi": ("", "V"), "alpha": ("", "m^2/s", "1/K"), "beta": ("", "1/K"), "gamma": ("", "N/m^3", "N/m"),
    "lambda": ("m", "W/(m*K)", "1/s"), "zeta": ("",), "xi": ("",), "kappa": ("", "W/(m*K)"),
}
# Words of a question that speak for a symbol, and for a subscript.
_SYMBOL_WORDS: dict[str, tuple[str, ...]] = {
    "D": ("diameter", "bore"), "d": ("diameter", "bore"), "r": ("radius",), "R": ("radius",), "L": ("length", "long"),
    "l": ("length", "long"), "epsilon": ("roughness",), "e": ("roughness",), "t": ("thick",), "delta": ("thick",),
    "z": ("above", "below", "height", "elevation", "higher"), "h": ("above", "height", "high", "depth"),
    "H": ("above", "height", "high", "head"), "w": ("wide", "width"), "b": ("wide", "width"), "eta": ("efficien",),
    "f": ("friction", "frequency"), "K": ("loss",),
}
_HOT = r"(?:h|hot|H)(?=$|in|out|i$|o$|1|2)"
_COLD = r"(?:c|cold|C|L)(?=$|in|out|i$|o$|1|2)"
_SUBSCRIPT_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (_HOT, ("hot",)),
    (_COLD, ("cold",)),
    (r".*(?:in|i)$", ("inside", "inner", "internal", "inlet", "enter", "initial")),
    (r".*(?:out|o|e)$", ("outside", "outer", "external", "outlet", "leave", "exit")),
    (r"(?:max)$", ("maximum", "largest")),
    (r"(?:min)$", ("minimum", "smallest")),
)
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_NUMBER_RE = re.compile(
    r"(?<![\w.])(?P<number>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:[eE](?P<e>[-+−]?\d+)(?![\w.]))?"
    r"(?:\s*[×x*·]\s*10(?:\s*\^\s*\{?\s*(?P<power>[-−]?\d+)\s*\}?|(?P<raised>⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))?"
)
_WORD = r"[A-Za-zµμΩ][A-Za-zµμΩ0-9²³^·⋅*/()]*"
_UNIT_PHRASE_RE = re.compile(
    rf"\s*-?\s*(?:(?:US|U\.S\.|imperial)\s+)?({_WORD}(?:\s+per\s+(?:square\s+|cubic\s+)?{_WORD})*)")
_DEGREES_RE = re.compile(r"\s*(?:°\s*([CF])\b|℃|degrees?\s+(Celsius|Fahrenheit|C|F)\b)")


@dataclass(frozen=True)
class Stated:
    """A number of the question: as printed, in SI units, its dimensions and the words around it."""

    bare: float
    value: float
    dims: sp.Expr
    words: str = ""


@dataclass(frozen=True)
class Printed:
    """A number in a numeric term: its value in the unit written after it, as printed, and one unit in its last place."""

    value: float
    bare: float
    step: float


def numbers_put_in(given: Iterable[float]) -> frozenset[float]:
    """The numbers that stand for a value of the question when a formula shows them without a unit: "M(x) = R_A x - 4 x^2" with a
    load of 8 kN/m, and its double in "R_A^2/16". A given 1 or 2 is not told apart from a factor of the formula."""
    return frozenset(v * f for v in given if abs(v) >= 3 for f in (0.5, 1.0, 2.0))


def _plain_text(text: str) -> str:
    """A question without its LaTeX wrapping: "1.2 \\times 10^{-3}\\,\\mathrm{Pa\\cdot s}" as "1.2 × 10^{-3} Pa·s"."""
    text = text.replace(r"\times", "×").replace(r"\cdot", "·").replace(r"^\circ", "°").replace(r"\%", "%")
    text = re.sub(r"\\(?:text|mathrm|textrm|mathit|operatorname|mbox)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[,;:! ]|[~$]", " ", text)
    # "10 W/m²K" and "0.8 W/m·K" are per kelvin too: W/(m²·K), W/(m·K).
    text = re.sub(r"(?<=[WJ])/(m(?:²|\^2|\^\{2\})?|kg|mol)[ \t]*[·*⋅]?[ \t]*K\b", r"/(\1*K)", text)
    return re.sub(r"(?<=[A-Za-z])\^\{(-?\d)\}", r"^\1", text)


def _unit_of(phrase: str) -> tuple[float, sp.Expr] | None:
    """(size in SI units, dimensions) of the longest unit a phrase starts with ("gallons per minute", "m³/s)")."""
    parts = re.split(r"\s+per\s+", phrase)
    for n in range(len(parts), 0, -1):
        words = [re.sub(r"^cubic\s+(.*)$", r"\1^3", re.sub(r"^square\s+(.*)$", r"\1^2", p)) for p in parts[:n]]
        text = "/".join(words)
        while text.count(")") > text.count("(") and text.endswith(")"):
            text = text[:-1]
        unit = unit_expr(text)
        if unit is not None:
            return _split(unit)
    return None


def _split(unit: sp.Expr) -> tuple[float, sp.Expr]:
    size = unit.xreplace({symbol: sp.Integer(1) for symbol in unit.free_symbols})
    return float(size), unit / size


@lru_cache(maxsize=256)
def _dims(unit: str) -> sp.Expr | None:
    parsed = unit_expr(unit) if unit else sp.Integer(1)
    return None if parsed is None else _split(parsed)[1]


def stated_values(question: str) -> tuple[Stated, ...]:
    """Every number of a question, a percentage as a fraction and a temperature in kelvin."""
    text = _plain_text(question or "")
    found: list[Stated] = []
    last = 0
    for m in _NUMBER_RE.finditer(text):
        if m.start() < last:
            continue  # the 4 of "m^4"
        raised = m.group("power") or m.group("raised") or "0"
        power = int(raised.replace("−", "-").translate(_SUPERSCRIPTS)) + int((m.group("e") or "0").replace("−", "-"))
        digits = m.group("number").replace(",", "")
        if abs(power) + len(digits) > MAX_POWER:
            continue
        bare = float(digits) * 10.0**power
        value, dims, end = bare, sp.Integer(1), m.end()
        after = text[end:]
        degrees = _DEGREES_RE.match(after)
        percent = re.match(r"\s*(?:%|percent\b|per cent\b)", after)
        phrase = _UNIT_PHRASE_RE.match(after)
        unit = _unit_of(phrase.group(1)) if phrase else None
        if degrees:
            # "-10 °C", but not "5-10 °C" or "20 °C-30 °C".
            below = -1.0 if re.search(r"(?:^|[\s(=,:])[-−]$", text[:m.start()]) else 1.0
            fahrenheit = (degrees.group(1) or degrees.group(2) or "C").startswith("F")
            value = (below * bare + 459.67) * 5 / 9 if fahrenheit else below * bare + 273.15
            dims, end = _dims("K"), end + degrees.end()
        elif percent:
            value, end = bare / 100, end + percent.end()
        elif unit is not None and phrase is not None:
            value, dims, end = bare * unit[0], unit[1], end + phrase.end()
        before = re.split(r"[.;](?:\s|$)", text[max(last, m.start() - 90):m.start()])[-1]
        behind = re.split(r"[,;.:()]|\b(?:and|with|at|from|to)\b|\d", text[end:end + 40], maxsplit=1)[0]
        found.append(Stated(bare, value, dims, f"{before} {behind}".lower()))
        last = end
    return tuple(found)


def printed_numbers(tokens: Sequence[Tok]) -> list[Printed]:
    """The numbers of a numeric term in order, "a × 10^n" as one; exponents are left out."""
    found: list[Printed] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        before = tokens[i - 1].value if i else ""
        if tok.kind != "num" or before == "^" or (before in ("-", "{") and i > 1 and tokens[i - 2].value == "^"):
            i += 1
            continue
        places = len(tok.value.split(".")[1]) if "." in tok.value else 0
        end, power = _power_of_ten(tokens, i + 1)
        if abs(power) + len(tok.value) > MAX_POWER:
            return []
        bare = float(tok.value) * 10.0**power
        unit = read_unit(list(tokens), end)
        size = (factor(unit) if unit else None) or 1.0
        step = 10.0 ** (power - places) if places or power else 0.0
        found.append(Printed(bare * size, bare, step * size))
        i = end
    return found


def _power_of_ten(tokens: Sequence[Tok], start: int) -> tuple[int, int]:
    """(where it ends, n) of "× 10^n" from tokens[start] on; (start, 0) when there is none."""
    head = [t.value for t in tokens[start:start + 3]]
    if len(head) < 3 or head[0] not in ("times", "cdot", "*", "×", "·") or head[1:] != ["10", "^"]:
        return start, 0
    text, i = "", start + 3
    braced = i < len(tokens) and tokens[i].value == "{"
    i += braced
    if i < len(tokens) and tokens[i].value in ("-", "+"):
        text, i = tokens[i].value, i + 1
    if i >= len(tokens) or not tokens[i].value.isdigit():
        return start, 0
    return i + 1 + braced, int(text + tokens[i].value)


def _stands_for(number: float, step: float, stated: float) -> bool:
    """Whether a printed number is a stated value, or that value rounded."""
    return abs(number - stated) <= max(1e-9 * abs(stated), min(1.001 * step, CLOSE * abs(stated)))


def _name_parts(symbol: str) -> tuple[str, str, bool]:
    """(letter, subscript, whether it is a rate) of a symbol: "T_hin" is ("T", "hin", False), "\\dot m" ("m", "", True)."""
    rate = split_deriv(symbol)
    name = (rate[0] if rate else symbol).removeprefix("Delta") or "Delta"
    letter, _, subscript = name.partition("_")
    if len(letter) > 1 and letter not in GREEK:
        greek = next((g for g in sorted(GREEK, key=len, reverse=True) if letter.startswith(g)), letter[0])
        letter, subscript = greek, letter[len(greek):] + subscript
    return {"varepsilon": "epsilon", "varphi": "phi", "vartheta": "theta"}.get(letter, letter), subscript, rate is not None


def _evidence(letter: str, subscript: str, words: str) -> int:
    """How strongly the words around a quantity speak for a symbol; a subscript ("motor") counts more than the letter."""
    def spoken(cues: tuple[str, ...]) -> bool:
        return any(re.search(rf"\b{cue}", words) for cue in cues)

    by_subscript = sum(spoken(cues) for pattern, cues in _SUBSCRIPT_WORDS if re.match(pattern, subscript))
    named = len(subscript) >= 3 and any(len(w) >= 3 and subscript.lower().endswith(w) for w in re.findall(r"[a-z]+", words))
    return 2 * (by_subscript + named) + spoken(_SYMBOL_WORDS.get(letter, ()))


def is_given(symbol: str, number: Printed, stated: Sequence[Stated], worked_out: Mapping[str, float] | None = None) -> bool:
    """Whether the answer may put `number` in for `symbol`. `worked_out` holds the values of its own symbols."""
    if not number.value:
        return False
    bare_step = number.step * abs(number.bare / number.value)
    letter, subscript, rate = _name_parts(symbol)
    if any(_stands_for(number.value, number.step, v) for v in _CONSTANTS.get(symbol, ())):
        return True
    if any(_name_parts(name)[0] == letter and v and _stands_for(number.value, number.step, v)
           for name, v in (worked_out or {}).items()):
        return True
    uses = {_dims(use) if not rate else _dims(f"{use}/s") for use in _USES.get(letter, ()) if use or not rate}
    fitting = [q for q in stated if q.value and q.dims in uses]
    chosen = [q for q in fitting
              if _stands_for(number.value, number.step, q.value) or _stands_for(number.bare, bare_step, q.bare)]
    if not chosen:
        return False
    # Another quantity of the same kind that the words fit as well ("D" with an inside and an outside diameter) leaves it
    # open which one is meant.
    best = max(_evidence(letter, subscript, q.words) for q in chosen)
    rivals = [q for q in fitting if q.dims in {c.dims for c in chosen} and q.value not in {c.value for c in chosen}]
    equal = [q.value for q in rivals if _evidence(letter, subscript, q.words) == best]
    if any(_evidence(letter, subscript, q.words) > best for q in rivals):
        return False
    if letter == "T" and re.match(_HOT, subscript):  # "enters at 105 °C ... enters at 12 °C": the hot one is hotter
        return all(chosen[0].value > other for other in equal)
    if letter == "T" and re.match(_COLD, subscript):
        return all(chosen[0].value < other for other in equal)
    return best == 0 or not equal


def assignments(symbols: Sequence[str], numbers: Sequence[Printed], stated: Sequence[Stated],
                worked_out: Mapping[str, float], fits: Callable[[Sequence[float]], bool]) -> Iterator[list[float]]:
    """The ways to put given numbers in for `symbols` that satisfy `fits`, those in the order of writing first."""
    if not symbols or len(symbols) > min(MAX_SYMBOLS, len(numbers)):
        return
    allowed = [{i for i, n in enumerate(numbers) if is_given(s, n, stated, worked_out)} for s in symbols]
    if not all(allowed):
        return
    positions = range(len(numbers))
    in_order = itertools.combinations(positions, len(symbols))
    others = (p for p in itertools.permutations(positions, len(symbols)) if list(p) != sorted(p))
    for picked in itertools.islice(itertools.chain(in_order, others), MAX_ASSIGNMENTS):
        if all(i in ok for i, ok in zip(picked, allowed, strict=True)):
            chosen = [numbers[i].value for i in picked]
            if fits(chosen):
                yield chosen


__all__ = ["Printed", "Stated", "assignments", "is_given", "printed_numbers", "stated_values"]
