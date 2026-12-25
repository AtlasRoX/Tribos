"""Sentences, words and stems. Standard library only."""

from __future__ import annotations

import re
import unicodedata

# Sentence boundary: ., ! or ? followed by space and an upper-case letter, digit or opening bracket. Abbreviations
# ("et al.", "Fig.", "e.g.") and decimals are not boundaries.
_ABBREV = "".join(rf"(?<!\b{a}\.)" for a in (
    r"et al", "Fig", "Figs", "Eq", "Eqs", r"e\.g", r"i\.e", "vs", "approx", "Ref", "Refs", "No", "Dr", "Prof", "Mr", "Mrs", "Ms",
    "St", "Vol", "Sec", "Tab", "ca", "cf", "Inc", "Ltd", "Jr", "Sr"))
_SENT_SPLIT = re.compile(_ABBREV + r"(?<=[.!?])\s+(?=[A-Z0-9(\[$\\])")
_WORD = re.compile(r"[a-z][a-z0-9]+|\d+(?:\.\d+)?")

STOP = frozenset(
    "the a an and or of to in on for with by from at as is are was were be been being this that these those it its "
    "their there which who whom what when where why how than then also into over under between about such can may "
    "might will would should could does do did has have had not no but if so we our you your they them he she his "
    "her one two using used use based study paper results show shows shown".split()
)
_SUPERSCRIPT = str.maketrans({"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
                              "⁻": "-", "⁺": "+"})
_SUP_RUN = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+")


def normalize(text: str) -> str:
    """One spelling for what looks the same: superscripts as ^n, one minus sign, no invisible characters."""
    text = _SUP_RUN.sub(lambda m: "^" + m.group(0).translate(_SUPERSCRIPT), text or "")
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = re.sub(r"[−‐‑]", "-", text)
    return re.sub(r"\s+", " ", text.replace("×", "x").replace("’", "'")).strip()


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()] if text else []


def tokens(text: str) -> list[str]:
    """Lower-case words and numbers without the common ones."""
    return [w for w in _WORD.findall((text or "").lower()) if w not in STOP]


_IRREGULAR = {"melts": "melt", "molten": "melt", "froze": "freez", "frozen": "freez", "froz": "freez", "rose": "rais", "risen": "rais",
              "rise": "rais", "rises": "rais", "rising": "rais", "grew": "grow", "grown": "grow", "fell": "fall", "fallen": "fall",
              "found": "find", "gave": "giv", "given": "giv", "led": "lead", "made": "mak", "began": "begin", "begun": "begin",
              "held": "hold", "met": "meet", "kept": "keep", "lost": "los", "written": "writ", "wrote": "writ", "won": "win", "died": "die", "dies": "die",
              "aluminum": "aluminium", "children": "child", "men": "man", "women": "woman", "data": "data", "analyses": "analysi",
              "driven": "driv", "drove": "driv", "broke": "break", "broken": "break", "built": "build", "sent": "send", "took": "tak", "taken": "tak",
              "went": "go", "gone": "go", "chose": "choos", "chosen": "choos", "spun": "spin", "wound": "wind", "bent": "bend", "burnt": "burn",
              "drew": "draw", "drawn": "draw", "flew": "fly", "flown": "fly", "sank": "sink", "sunk": "sink", "shrank": "shrink",
              "shrunk": "shrink", "threw": "throw", "thrown": "throw", "spent": "spend", "bound": "bind", "struck": "strik", "caught": "catch",
              "taught": "teach", "brought": "bring", "bought": "buy", "sold": "sell", "told": "tell", "ran": "run", "ate": "eat",
              "eaten": "eat", "known": "know", "knew": "know", "came": "com", "became": "becom", "fed": "feed", "shone": "shin", "stuck": "stick",
              "torn": "tear", "tore": "tear", "worn": "wear", "wore": "wear", "axes": "axi", "indices": "index", "vertices": "vertex"}


def stem(word: str) -> str:
    """A light stem: plural, -ed, -ing and -ly endings go, nothing else ("hydrogen" and "hydroxide" stay apart)."""
    w = word.lower()
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    if len(w) <= 3 or not w.isalpha():
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith(("sses", "xes", "zes", "ches", "shes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    for end in ("ing", "ed"):
        base = w[: -len(end)]
        if w.endswith(end) and len(base) >= 3 and re.search(r"[aeiouy]", base):
            w = base[:-1] if len(base) > 3 and base[-1] == base[-2] and base[-1] not in "lsz" else base
            break
    if w.endswith("ly") and len(w) > 5:
        w = w[:-2]
    if w.endswith("y") and len(w) > 3:
        w = w[:-1] + "i"
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


__all__ = ["STOP", "normalize", "split_sentences", "stem", "tokens"]
