r"""Numbers whose digits are written in groups of three: 20\,000, 20{,}000, 20,000, 20~000, 0.020\,833.

The SI brochure and NIST SP 811 group digits with a thin space that carries no meaning. Read as a gap between two factors,
"20\,000" was 20 x 000 = 0, and a correct answer was reported as wrong."""

from __future__ import annotations

import re

_THIN = r"(?:\\[,;: ]|~|[\u00a0\u2009\u202f])"
# One separator throughout, so "1,234\,567" and a last group of two or four digits are no grouped number.
_INTEGER = re.compile(rf"[1-9]\d{{0,2}}(?P<sep>{_THIN}|\{{,\}}|\{{\\,\}}|,\\!|,| )\d{{3}}(?:(?P=sep)\d{{3}})*(?!\d)(?!(?P=sep)\d)")
_FRACTION = re.compile(rf"\.\d{{3}}(?:{_THIN}\d{{3}})*{_THIN}\d{{1,3}}(?![\dA-Za-z^])")
_PLAIN = re.compile(r"\d*\.?\d+")
_DECIMALS = re.compile(r"\.\d+")


def _zeros(text: str) -> bool:
    return not re.sub(r"^\d+|\D|0", "", text)


def _is_list(text: str, start: int, end: int) -> bool:
    """"(100,200)", "\\{100,200\\}": a pair or a set, unless every group is 000. A TeX group {12,500} is one number."""
    before, after = text[:start].rstrip(), text[end:].lstrip()
    opened = before.endswith(("(", "[", "\\{"))
    return opened and after.startswith((")", "]", "\\}")) and not _zeros(text[start:end])


def read_number(text: str, start: int, prose: bool = False) -> tuple[str, int] | None:
    """(the number without its separators, where it ends) for the number that starts at `start`. In prose a plain space
    groups digits only before 000: "at step 5 200 N act" holds two numbers. In LaTeX a space is not printed at all."""
    whole = _INTEGER.match(text, start)
    if whole and ((whole["sep"] == "," and _is_list(text, start, whole.end()))
                  or (whole["sep"] == " " and prose and not _zeros(whole[0]))):
        whole = None
    if whole:
        digits, end = re.sub(r"\D", "", whole[0]), whole.end()
        decimals = _FRACTION.match(text, end) or _DECIMALS.match(text, end)
    else:
        lead = re.compile(r"\d*").match(text, start)
        assert lead is not None
        digits, end = lead[0], lead.end()
        decimals = _FRACTION.match(text, end)
        if decimals is None:
            plain = _PLAIN.match(text, start)
            return (plain[0], plain.end()) if plain else None
    if decimals:
        digits, end = digits + "." + re.sub(r"\D", "", decimals[0]), decimals.end()
    return digits, end


_DECIMAL_COMMA = re.compile(r"(?<![\d.,])\d+,\d+(?![\d,]|\.\d)")
_COMMA_SUM = re.compile(rf"(?<![\d.,]){_DECIMAL_COMMA.pattern}\s*(?:[-+*/×·]|\\(?:cdot|times))\s*{_DECIMAL_COMMA.pattern}")

_COMMA_RESULT = re.compile(rf"{_COMMA_SUM.pattern}\s*(?:=|\\approx|≈)\s*{_DECIMAL_COMMA.pattern}")


def decimal_commas_as_points(text: str) -> str:
    """The text with "1,5 + 2,5 = 4,0" as "1.5 + 2.5 = 4.0", character for character, where a calculation shows that the
    comma is the decimal sign: it stands in both numbers of a sum or product, and the text has no decimal point. A pair such as
    (1,5) stays two numbers. A text with a decimal point somewhere ("version 2.1") is read by paragraphs, and there the
    result has to have the comma as well."""
    if re.search(r"\d\.\d", text):
        parts = re.split(r"(\n\s*\n)", text)
        return "".join(decimal_commas_as_points(p) if _COMMA_RESULT.search(p) and not re.search(r"\d\.\d", p) else p
                       for p in parts) if len(parts) > 1 else text
    if not any(re.search(r",(?!\d{3}(?!\d))", m[0]) for m in _COMMA_SUM.finditer(text)):
        return text
    return _DECIMAL_COMMA.sub(
        lambda m: m[0] if _is_list(text, m.start(), m.end()) else m[0].replace(",", "."), text)


def join_digit_groups(text: str) -> str:
    """The text with every grouped number written without separators. Exponents and subscripts stay as they are."""
    out, i = [], 0
    for m in re.finditer(r"(?<![\d.^_])\d|(?<![\d.^_])\.(?=\d)", text):
        if m.start() < i:
            continue
        number = read_number(text, m.start(), prose=True)
        if number:
            out += [text[i:m.start()], number[0]]
            i = number[1]
    return "".join(out) + text[i:]
