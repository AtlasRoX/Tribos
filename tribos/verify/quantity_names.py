"""
Quantities whose name has several letters: NTU, Re, LMTD.

LaTeX does not mark them. "NTU" reads as N times T times U, "Re(1 + x)" as the real part, and "\\mathrm{NTU}" as a word that
ends the statement. An answer that writes "NTU = 1.3158" says that NTU is one quantity, and from then on "NTU(1 - C_r)" is
a product. A name that is never stated this way is not guessed: before a bracket it stays a function nobody defined.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from .latex_math import Tok, is_unit_word

# Names in use that are not all capitals, or whose letters are common symbols too.
KNOWN_NAMES = frozenset(
    {"Bi", "Da", "Ec", "Eu", "Fo", "Fr", "Gr", "Kn", "Le", "Ma", "Nu", "Pe", "Pr", "Ra", "Re", "Sc", "Sh", "St", "We", "Wo"}
    | {"COP", "LMTD", "NPSH", "NTU"}
)
# Units as well, but in front of "=" these are quantities: the junction and the wall temperature, the voltage at A.
_NAMES_LIKE_UNITS = frozenset({"TJ", "TW", "VA"})
_UPRIGHT = r"\\(?:mathrm|mathit|mathsf|mathbf|text|textrm|textit|textbf|operatorname|mbox)\s*\{"
_STATED_RE = re.compile(
    r"(?:^|[=,;&]|\\\\|\\(?:q?quad|Rightarrow|Longrightarrow|implies|therefore|approx)(?![A-Za-z]))\s*"
    rf"(?P<upright>{_UPRIGHT}\s*)?(?P<name>[A-Z][A-Za-z]{{1,5}})(?(upright)\s*\}})\s*(?:=|≈|\\(?:approx|simeq)(?![A-Za-z]))"
)
_UPRIGHT_GROUP_RE = re.compile(rf"{_UPRIGHT}[^{{}}]*\}}")
_LONE_LETTER_RE = re.compile(r"(?<![A-Za-z\\])[A-Za-z](?![A-Za-z])")


def quantity_names(bodies: Iterable[str]) -> frozenset[str]:
    """The names of several letters that the formulas of an answer give a value: a side of a relation of their own.

    "PV = 101.3" in an answer that also uses P and V is their product, which has to be checked, and is no name."""
    texts = list(bodies)
    found = [m for text in texts for m in _STATED_RE.finditer(text)]
    if not found:
        return frozenset()
    plain = (re.sub(r"\\[A-Za-z]+", " ", _UPRIGHT_GROUP_RE.sub(" ", text)) for text in texts)
    letters = {letter for text in plain for letter in _LONE_LETTER_RE.findall(text)}
    names = set()
    for m in found:
        name = m.group("name")
        product = not m.group("upright") and set(name) <= letters
        if name in KNOWN_NAMES or (name.isupper() and not product and (name in _NAMES_LIKE_UNITS or not is_unit_word(name))):
            names.add(name)
    return frozenset(names)


def mark_names(body: str, names: frozenset[str]) -> str:
    """`body` with every name written upright, so that it is read as one word."""
    if not names:
        return body
    words = "|".join(sorted(names, key=len, reverse=True))
    pattern = rf"(?P<group>{_UPRIGHT}[^{{}}]*\}})|(?<![A-Za-z\\])(?P<name>{words})(?![A-Za-z])"
    return re.sub(pattern, lambda m: m.group("group") or rf"\mathrm{{{m.group('name')}}}", body)


def name_tokens(tokens: list[Tok], names: frozenset[str]) -> list[Tok]:
    """Names that are also written like a function ("Re") as words."""
    return [Tok("word", t.value) if t.kind == "cmd" and t.value in names else t for t in tokens]


__all__ = ["KNOWN_NAMES", "mark_names", "name_tokens", "quantity_names"]
