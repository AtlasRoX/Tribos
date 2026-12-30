"""
Mathematics in exported answers: one form of delimiters, and formulas as readable text.

Models write formulas in several dialects (\\[ \\], \\( \\), a bare \\begin{aligned}, the commands of LaTeX packages).
`normalize_math` turns them into the $...$ and $$...$$ the exporters read, `split_math` finds those and leaves the dollar
sign of a price alone. `latex_to_text` writes a formula as text ("ω₀ = √(k/m)") for places that
cannot hold a picture: running text and table cells of the PDF.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Callable, Iterator

from .latex_commands import expand, formulas_in_text

_CODE = re.compile(r"(^[ \t]*(`{3,}|~{3,})[^\n]*\n.*?(?:^[ \t]*\2[`~]*[ \t]*$|\Z)|(?<!`)(`+)(?!`)[^\n]*?[^`\n]\3(?!`))",
                   re.S | re.M)
_ENV = r"(?:aligned|align\*?|equation\*?|gathered|gather\*?|split|cases|array|[pbBvV]?matrix|multline\*?|eqnarray\*?)"
# In one pass, so that the first delimiter wins: "\\\\[4pt]" inside a formula is a row spacing, not the start of \\[ \\],
# and "\\[1\\]" is an escaped citation mark.
_DISPLAY = re.compile(
    r"\$\$(?P<dollars>.+?)\$\$"
    r"|(?<!\\)\\\[(?!\s*\d+(?:\s*[,\u2013-]\s*\d+)*\s*\\\])\s*(?P<brackets>.+?)\s*(?<!\\)\\\]"
    r"|^[ \t]*(?P<bare>\\begin\{(?P<env>" + _ENV + r")\}.*?\\end\{(?P=env)\})[ \t]*$", re.S | re.M)
_INLINE = re.compile(r"(?<!\\)\\\([ \t]*([^\n]+?)[ \t]*(?<!\\)\\\)")


def _outside_code(text: str, change) -> str:
    out, end = [], 0
    for m in _CODE.finditer(text):
        out += [change(text[end:m.start()]), m.group(0)]
        end = m.end()
    return "".join([*out, change(text[end:])])


def _one_line(tex: str) -> str:
    # A line of a formula that starts with "-", "+", "=" or "#" would be read as a list, a heading or a table.
    return " ".join(line.strip() for line in tex.splitlines() if line.strip())


# ------------------------------------------------------------------------------------------- formulas and prices
# A dollar sign that Markdown has read as text ("\\$5", a price). It is written "$" when the document is made.
DOLLAR = "\ue024"
_FORMULA_HINT = re.compile(r"\\[A-Za-z]|[\^_{}=]")
_PRICE_WORDS = re.compile(r"\s*\d(?=.*\s)(?=.*[A-Za-z]{2})", re.S)


def formula_end(text: str, at: int) -> int:
    """Where the formula ends whose dollar sign stands at `at`, or 0 when it is the sign of a price: the rule of the
    screen (inlineMath in markdownNormalize.ts). "$5 and $10", "$100–$200" and "US$3" hold no formula."""
    if text.startswith("$$", at):
        end = text.find("$$", at + 2)
        return end + 2 if end > at + 2 else 0
    close = re.compile(r"(?:\\.|[^\\$\n])*").match(text, at + 1).end()
    if text[close:close + 1] != "$" or text[close + 1:close + 2] == "$":
        return 0
    body, digit_after = text[at + 1:close], text[close + 1:close + 2].isdigit()
    if not body.strip():
        return 0
    padded = body != body.strip()
    if _FORMULA_HINT.search(body):
        # "$5 per part, total = $10" and "$5 for \SI{2}{\meter} of $x_1$" have signs of a formula and begin with a price
        # all the same: the second dollar sign stands before a word, not after one.
        price = body[0].isdigit() and body[-1].isspace() and re.match(r"[\w\\{(|]", text[close + 1:])
        return 0 if price else close + 1
    return 0 if padded or digit_after or _PRICE_WORDS.match(body) else close + 1


def _math_spans(text: str) -> Iterator[tuple[int, int]]:
    at = 0
    while (m := re.compile(r"\\.|\$", re.S).search(text, at)) is not None:
        end = formula_end(text, m.start()) if m.group(0) == "$" else 0
        if end:
            yield m.start(), end
        at = end or (m.start() + 2 if text.startswith("$$", m.start()) else m.end())


def map_math(text: str, formula: Callable[[str], str], prose: Callable[[str], str] = lambda part: part) -> str:
    """The text with each formula (dollar signs included) and each part between them changed."""
    out, end = [], 0
    for a, b in _math_spans(text):
        out += [prose(text[end:a]), formula(text[a:b])]
        end = b
    return "".join([*out, prose(text[end:])])


def dollars(text: str) -> str:
    """Prose as it is read: "\\$5" and the mark of a dollar sign are "$"."""
    return text.replace("\\$", "$").replace(DOLLAR, "$")


def escape_prices(markdown: str) -> str:
    """Markdown whose dollar signs outside formulas are escaped, for a reader that pairs any two of them (Jupyter)."""
    return _outside_code(markdown, lambda text: map_math(text, lambda tex: tex, lambda prose: re.sub(r"(\\.)|\$", lambda m: m.group(1) or r"\$", prose)))


def split_math(text: str) -> list[tuple[bool, str]]:
    """(is a formula, text) for each part of the text; the prose is ready to print."""
    parts: list[tuple[bool, str]] = []
    map_math(text, lambda tex: parts.append((True, tex)) or "", lambda part: parts.append((False, dollars(part))) or "")
    return [part for part in parts if part[1]]


def _normalize(text: str) -> str:
    kept: list[str] = []

    def keep(m: re.Match[str]) -> str:
        kept.append(expand(_one_line(m["dollars"] or m["brackets"] or m["bare"])))
        mark = f"\x02{len(kept) - 1}\x03"
        return f"\n{mark}\n" if m["bare"] else mark

    text = _DISPLAY.sub(keep, text)
    text = _INLINE.sub(lambda m: f"${m.group(1)}$", text)
    text = map_math(text, expand, formulas_in_text)
    return re.sub(r"\x02(\d+)\x03", lambda m: f"$${kept[int(m.group(1))]}$$", text)


_DELIMITER_ROW = re.compile(r"[\s>]*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*")
_BAR = re.compile(r"\\\\|(\\?\|)(?=([A-Za-z])?)")  # a row break is read first: its second backslash belongs to no bar


def _bars_as_commands(tex: str, single: bool = True) -> str:
    """|x| and \\|x\\| with commands for the bars, which a table does not take for the edge of a cell."""
    def command(m: re.Match[str]) -> str:
        if not m.group(1) or (m.group(1) == "|" and not single):
            return m.group(0)
        return (r"\vert" if m.group(1) == "|" else r"\Vert") + (" " if m.group(2) else "")

    return _BAR.sub(command, tex)


def _formula_spans(line: str) -> list[tuple[int, int]]:
    """Where the formulas of a line are. "$5 | $10" is two prices: a formula has no space just inside its dollars and
    no digit after them."""
    spans, at = [], 0
    while (at := line.find("$", at)) >= 0:
        if at and line[at - 1] == "\\":
            at += 1
            continue
        m = re.compile(r"\$\$(?:\\.|[^$\\])+\$\$|\$(?![\s$])(?:\\.|[^$\\])*?(?<!\s)\$(?![\d$])").match(line, at)
        if m:
            spans.append(m.span())
        at = m.end() if m else at + 1
    return spans


def bars_in_formulas(line: str, single: bool = True) -> str:
    """The line with the bars of its formulas as commands; without `single` only those of a norm."""
    out, end = [], 0
    for a, b in _formula_spans(line):
        out += [line[end:a], _bars_as_commands(line[a:b], single)]
        end = b
    return "".join([*out, line[end:]])


def _cells(row: str) -> int:
    row = row.strip().lstrip("> ").removeprefix("|")
    return len(re.findall(r"(?<!\\)\|", re.sub(r"(?<!\\)\|$", "", row))) + 1


def _protect_tables(text: str) -> str:
    """The bars of a formula in a table row (|E|, a norm) end no cell."""
    if "|" not in text or "$" not in text:
        return text
    code: list[str] = []

    def keep(m: re.Match[str]) -> str:
        code.append(m.group(0))
        return f"\x02{len(code) - 1}\x03"

    lines = _CODE.sub(keep, text).split("\n")
    columns = 0
    for i, line in enumerate(lines):
        if not columns and i + 1 < len(lines) and "|" in line and "|" in lines[i + 1] and _DELIMITER_ROW.fullmatch(lines[i + 1]):
            columns = _cells(lines[i + 1])
        elif columns and not line.strip(" >\t\r"):
            columns = 0
        # A row that has its cells already keeps them: "|5$|10$|" is not a formula between two prices.
        if columns and "$" in line:
            lines[i] = bars_in_formulas(line, single=_cells(line) != columns)
    return re.sub(r"\x02(\d+)\x03", lambda m: code[int(m.group(1))], "\n".join(lines))


def normalize_math(markdown: str) -> str:
    """Every formula between $...$ or $$...$$, each display formula on one line and without a bar that would end the
    cell of a table; code is left as it is."""
    return _protect_tables(_outside_code(markdown or "", _normalize))


# ------------------------------------------------------------------------------------------------- formulas as text
_SYMBOLS = dict(pair.split(":", 1) for pair in """
alpha:α beta:β gamma:γ delta:δ epsilon:ε varepsilon:ε zeta:ζ eta:η theta:θ vartheta:ϑ iota:ι kappa:κ lambda:λ mu:μ nu:ν
xi:ξ pi:π rho:ρ varrho:ϱ sigma:σ varsigma:ς tau:τ upsilon:υ phi:φ varphi:φ chi:χ psi:ψ omega:ω Gamma:Γ Delta:Δ Theta:Θ
Lambda:Λ Xi:Ξ Pi:Π Sigma:Σ Upsilon:Υ Phi:Φ Psi:Ψ Omega:Ω partial:∂ nabla:∇ infty:∞ hbar:ℏ ell:ℓ Re:Re Im:Im
int:∫ iint:∬ iiint:∭ oint:∮ sum:∑ prod:∏ angle:∠ degree:° circ:∘ prime:′ dagger:† star:⋆ ast:∗ emptyset:∅
varnothing:∅ forall:∀ exists:∃ neg:¬ lnot:¬ ldots:… dots:… cdots:⋯ vdots:⋮ langle:⟨ rangle:⟩ lvert:| rvert:| vert:| mid:|
lVert:‖ rVert:‖ Vert:‖ lfloor:⌊ rfloor:⌋ lceil:⌈ rceil:⌉ therefore:∴ because:∵ backslash:\\ lbrace:{ rbrace:} square:□
triangle:△ checkmark:✓ AA:Å bot:⊥ top:⊤ aleph:ℵ uparrow:↑ downarrow:↓ oiint:∯ oiiint:∰ blacksquare:■ ddots:⋱
""".split())
_OPERATORS = dict(pair.split(":", 1) for pair in """
cdot:· times:× div:÷ pm:± mp:∓ le:≤ leq:≤ leqslant:≤ ge:≥ geq:≥ geqslant:≥ ne:≠ neq:≠ approx:≈ equiv:≡ sim:∼ simeq:≃
cong:≅ propto:∝ ll:≪ gg:≫ lesssim:≲ gtrsim:≳ to:→ rightarrow:→ longrightarrow:→ Rightarrow:⇒ Longrightarrow:⇒ implies:⇒
leftarrow:← longleftarrow:← Leftarrow:⇐ leftrightarrow:↔ Leftrightarrow:⇔ iff:⇔ mapsto:↦ rightleftharpoons:⇌ in:∈ notin:∉ subset:⊂
subseteq:⊆ supset:⊃ cup:∪ cap:∩ setminus:∖ wedge:∧ land:∧ vee:∨ lor:∨ otimes:⊗ oplus:⊕ perp:⊥ parallel:∥ coloneqq::=
triangleq:≜ asymp:≍ gtrless:≷ doteq:≐
""".split())
_ACCENTS = {"dot": "\u0307", "ddot": "\u0308", "dddot": "\u20db", "hat": "\u0302", "widehat": "\u0302", "bar": "\u0304", "overline": "\u0304",
            "vec": "\u20d7", "tilde": "\u0303", "widetilde": "\u0303", "mathring": "\u030a", "underline": "\u0332",
            "overrightarrow": "\u20d7"}
_UPRIGHT = {"text", "textrm", "textnormal", "mbox", "mathrm", "rm", "operatorname", "mathsf", "mathtt", "texttt", "textsf"}
_BOLD = {"mathbf", "boldsymbol", "bm", "textbf", "pmb"}
_PLAIN_GROUP = {"mathit", "textit", "mathcal", "mathscr", "mathfrak", "mathop", "boxed", "displaystyle", "textstyle",
                "ensuremath", "mathbin", "mathrel", "cancel", "bcancel", "xcancel", "sout", "substack"}
_IGNORED = {"left", "right", "middle", "displaystyle", "textstyle", "scriptstyle", "limits", "nolimits", "nonumber", "notag",
            "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr", "Biggl", "Biggr", "hline"}
_FRACTIONS = {"frac", "dfrac", "tfrac", "cfrac", "nicefrac", "sfrac"}
_ARROWS = {"xrightarrow": "→", "xleftarrow": "←", "xleftrightarrow": "↔", "xrightleftharpoons": "⇌", "xRightarrow": "⇒"}
_WITH_ARGUMENT = _UPRIGHT | _BOLD | _FRACTIONS | _ACCENTS.keys() | (_PLAIN_GROUP - {"displaystyle", "textstyle"}) | {"mathbb", "sqrt"}
_BLACKBOARD = {"R": "ℝ", "C": "ℂ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "E": "𝔼", "P": "ℙ"}
_SPACES = {",", ";", ":", " ", "quad", "qquad", "enspace", "thinspace", "medspace", "thickspace"}
_SUPER = str.maketrans("0123456789+-−=()nix", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿⁱˣ")
_SUB = str.maketrans("0123456789+-−=()aeoxhklmnpstijruv", "₀₁₂₃₄₅₆₇₈₉₊₋₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜᵢⱼᵣᵤᵥ")
_TOKEN = re.compile(r"\\([A-Za-z]+)\*?|\\(.)|([{}^_&])|(\s+)|(\d+(?:\.\d+)?)|(.)", re.S)
_BINARY = set("+=<>·×÷±∓≤≥≠≈≡∼≃≅∝≪≫≲≳→⇒←⇐↔⇔↦⇌∈∉⊂⊆⊃∪∩∖∧∨⊗⊕⊥∥≜≍≐−") | {":="}


class _Unreadable(ValueError):
    pass


class _Text:
    """A small reader of LaTeX that writes text. With `markup` it writes <i>, <b>, <sub> and <sup> (all text escaped)."""

    def __init__(self, tex: str, markup: bool) -> None:
        self.tokens = [m for m in _TOKEN.finditer(tex)]
        self.at = 0
        self.markup = markup
        self.applied = False  # the text so far ends with a function name that still waits for its argument

    def esc(self, text: str) -> str:
        return html.escape(text, quote=False) if self.markup else text

    def tag(self, name: str, text: str) -> str:
        return f"<{name}>{text}</{name}>" if self.markup and text.strip() else text

    def peek(self) -> re.Match[str] | None:
        return self.tokens[self.at] if self.at < len(self.tokens) else None

    def skip_space(self) -> None:
        while (m := self.peek()) and m.group(4):
            self.at += 1

    def raw_group(self) -> str:
        """The source text of the next group, or the next token (a command with its argument: "x_\\text{max}")."""
        self.skip_space()
        m = self.peek()
        if m is None:
            return ""
        if (digits := m.group(5)) and len(digits) > 1:  # "\\frac12" takes one digit at a time
            self.tokens[self.at] = _TOKEN.match(digits[1:])
            return digits[0]
        if m.group(3) != "{":
            self.at += 1
            name = m.group(1) or ""
            if name in _WITH_ARGUMENT:
                return m.group(0) + "".join(f"{{{self.raw_group()}}}" for _ in range(2 if name in _FRACTIONS else 1))
            return m.group(0)
        depth, start = 0, self.at + 1
        while (m := self.peek()) is not None:
            depth += {"{": 1, "}": -1}.get(m.group(3) or "", 0)
            self.at += 1
            if depth == 0:
                return "".join(t.group(0) for t in self.tokens[start:self.at - 1])
        raise _Unreadable("a group is not closed")

    def group(self) -> str:
        return _Text(self.raw_group(), self.markup).sequence()

    def optional(self) -> str | None:
        """The text of a following [...], if there is one."""
        self.skip_space()
        m = self.peek()
        if m is None or m.group(0) != "[":
            return None
        out = []
        self.at += 1
        while (m := self.peek()) is not None:
            self.at += 1
            if m.group(0) == "]":
                return "".join(out)
            out.append(m.group(0))
        raise _Unreadable("an option is not closed")

    @staticmethod
    def bare(text: str) -> str:
        return html.unescape(re.sub(r"</?(?:i|b|sub|sup)>", "", text)).strip()

    def wrapped(self, text: str, product: bool = False) -> str:
        """The text in parentheses unless it reads as one thing. `product`: a product needs none (a numerator)."""
        bare = self.bare(text)
        one = (product and not re.search(r"[\s/]", bare)) or re.fullmatch(r"[d∂]²?[^\W\d_]", bare) or (len(unicodedata.normalize("NFC", bare)) <= 1 or re.fullmatch(r"[\d.]+|[^\W\d_][₀-₉ₐ-ₜᵢⱼ]*", bare)
               or re.fullmatch(r"(?:<i>)?[^<>\s](?:</i>)?(?:<sub>[^<>]*</sub>)?", text.strip()))
        return text.strip() if one else f"({text.strip()})"

    def script(self, kind: str) -> str:
        raw = self.raw_group()
        # "ψ^*" is a conjugate, no product.
        text = raw.strip() if raw.strip() in ("*", "**") else _Text(raw, self.markup).sequence().strip()
        if self.markup and re.search(r"<su[bp]>", text):  # a script of a script has to stay one
            text = self.esc(_Text(raw, False).sequence().strip())
        bare = self.bare(text)
        if kind == "^" and bare in ("∘", "°"):
            return "°"
        if bare and set(bare) <= {"′", "'"}:
            return "′" * len(bare)
        if kind == "^" and bare in ("∗", "*", "†", "⊤", "T") and not self.markup:
            return {"∗": "*", "⊤": "ᵀ", "T": "ᵀ"}.get(bare, bare)
        if self.markup:
            return self.tag("sup" if kind == "^" else "sub", text)
        compact = bare.replace(" ", "")
        table = _SUPER if kind == "^" else _SUB
        if compact and all(ord(ch) in table for ch in compact):
            return compact.translate(table)
        return kind + (bare if len(bare) == 1 or (kind == "_" and bare.isalnum()) else f"({bare})")

    def ends_here(self, before: str) -> bool:
        """Nothing that follows would read as part of the denominator: "1/2(a + b)" would."""
        self.skip_space()
        at, gap = self.at, False
        while at < len(self.tokens):
            m = self.tokens[at]
            name, mark = m.group(1), m.group(0)
            if name == "right" or name in _OPERATORS or name in ("quad", "qquad", "enspace") or m.group(2) == "\\":
                return True
            if name in _UPRIGHT and gap:  # a unit or a word set apart from the fraction
                return True
            if m.group(4) or name in _IGNORED or (name or m.group(2)) in _SPACES or m.group(2) == "!":
                gap = gap or not (m.group(4) or name in _IGNORED or m.group(2) == "!")
                at += 1
                continue
            if name in ("rvert", "rVert"):
                return True
            if mark in ("|", r"\|") or name in ("vert", "Vert"):  # it closes the bar that is open, or opens one
                return self.bare(before).count("‖" if name == "Vert" or mark == r"\|" else "|") % 2 == 1
            return mark in tuple(")],.;:=+-<>&}")
        return True

    def fraction(self, before: str, applied: bool = False) -> str:
        raw = self.raw_group(), self.raw_group()
        top, bottom = (_Text(part, self.markup).sequence() for part in raw)
        text = f"{self.wrapped(top, product=True)}/{self.wrapped(bottom)}"
        ends = self.ends_here(before)
        lead = self.bare(before)
        after = self.peek()
        powered = after is not None and after.group(0) == "^"
        if re.search(r"(?<![\w.,^/√∛∜])\d+$", lead) and not before.rstrip().endswith(">") and not powered:
            # "2 1/2" is two and a half; without the space it would be 21/2.
            if all(re.fullmatch(r"\s*\d+\s*", part) for part in raw) and int(raw[0]) < int(raw[1]):
                return f" {text}" + ("" if ends else " ")
            return f"({text})"
        operand = re.search(r"[^\s(\[{|,;:=<>+·×−]$", lead) and not lead.endswith(tuple(_OPERATORS.values())) or (
            lead.endswith("|") and lead.count("|") % 2 == 0)
        # After a name the fraction may stand bare ("πr/2"), but not one that starts with a digit or a sign ("r1/2").
        joins = applied or re.search(r"\d$|[/÷]$", lead) or operand and re.match(r"[\d−±∓.]", self.bare(text))
        return text if ends and not joins else f"({text})"

    def command(self, name: str, before: str, applied: bool = False) -> str:
        if name in ("begin", "end"):
            raise _Unreadable(name)
        if name in _FRACTIONS:
            return self.fraction(before, applied)
        if name == "sqrt":
            index = self.optional()
            inner = self.wrapped(self.group())
            self.skip_space()
            after = self.peek()
            if after is not None and not inner.endswith(")") and (
                    after.group(5) or after.group(0) == "(" or after.group(0).isalpha() or (
                        after.group(1) in _SYMBOLS or after.group(1) in _FRACTIONS or after.group(1) == "left")):
                inner = f"({inner})"  # "√2x" could be the root of 2x
            mark = {"3": "∛", "4": "∜"}.get((index or "").strip(), "√")
            root = _Text(f"^{{{index}}}", self.markup).sequence() if index and mark == "√" else ""
            return f"{root}{mark}{inner}"
        if name in _SYMBOLS:
            text = self.esc(_SYMBOLS[name])
            return self.tag("i", text) if "α" <= _SYMBOLS[name] <= "ω" else text
        if name in _OPERATORS:
            return f" {self.esc(_OPERATORS[name])} "
        if name in _ACCENTS:
            inner = self.group().strip()
            letter = self.bare(inner)
            if len(letter) != 1:
                return inner if len(letter) != 2 else inner + _ACCENTS[name]
            return inner.replace(self.esc(letter), self.esc(unicodedata.normalize("NFC", letter + _ACCENTS[name])))
        if name in _UPRIGHT or name in _BOLD:
            raw = self.raw_group()
            if name == "operatorname" or "\\" in raw or "^" in raw or "_" in raw or "$" in raw:
                text = re.sub(r"</?i>", "", _Text(raw.replace("$", ""), self.markup).sequence())
            else:
                text = self.esc(raw.replace("~", " "))
            self.applied = name in _UPRIGHT and text[-1:].isalpha()  # "erf(x/2)", "kg(m/s)": not "erfx/2"
            if name == "operatorname" and re.search(r"[\w)₀-₉⁰-⁹]$", self.bare(before)):
                return f" {text}"
            return self.tag("b", text) if name in _BOLD else text
        if name == "mathbb":
            raw = self.raw_group()
            return self.esc(_BLACKBOARD.get(raw, raw))
        if name in _IGNORED:
            m = self.peek()
            if name in ("left", "right", "middle") and m is not None and m.group(0) == ".":
                self.at += 1
            return ""
        if name in _PLAIN_GROUP:
            return self.group()
        if name in ("tag", "label"):
            raw = self.raw_group()
            return f"   ({self.esc(raw)})" if name == "tag" else ""
        if name in ("underbrace", "overbrace"):  # its note stands behind it: as a script it would belong to the last letter
            inner = self.group()
            self.skip_space()
            m = self.peek()
            if m is None or m.group(3) != ("_" if name == "underbrace" else "^"):
                return inner
            self.at += 1
            return f"{self.wrapped(inner)} [{self.group().strip()}]"
        if name in _ARROWS:
            under = self.optional()
            notes = [note for note in (self.group().strip(), _Text(under or "", self.markup).sequence().strip()) if note]
            return f" {_ARROWS[name]}({', '.join(notes)}) " if notes else f" {_ARROWS[name]} "
        if name in ("overset", "underset", "stackrel"):
            note, inner = self.raw_group(), self.group()
            word = self.bare(inner)
            if name == "underset" and word.isalpha() and len(word) > 1:  # "\\underset{x}{\\min}"
                self.applied = True
                return _Text(rf"\mathrm{{{word}}}_{{{note}}}", self.markup).sequence() + " "
            return f"{inner.rstrip()}({_Text(note, self.markup).sequence().strip()}){' ' if inner.endswith(' ') else ''}"
        if name == "not":
            m = self.peek()
            self.at += m is not None
            sign = self.bare(_Text(m.group(0), False).sequence()) if m is not None else ""
            return f" {self.esc(unicodedata.normalize('NFC', sign + chr(0x338)))} "
        if name in ("phantom", "hphantom", "vphantom"):
            self.group()
            return ""
        if name in ("color", "hspace", "vspace"):
            self.raw_group()
            return " " if name == "hspace" else ""
        if name == "textcolor":
            self.raw_group()
            return self.group()
        if name == "binom":
            return f"C({self.group()}, {self.group()})"
        if name in _SPACES:
            return "  " if name.endswith("quad") else " "
        if name in ("pmod", "bmod"):
            return f" (mod {self.group()})" if name == "pmod" else " mod "
        # A function name (sin, log, max), or a command this reader does not know: its name is shown as a word.
        m = self.peek()
        bracket = re.match(r"\s*(?:\\left)?[(\[]", "".join(t.group(0) for t in self.tokens[self.at + 1:self.at + 4]))
        gap = "" if m is None or m.group(0) in ("(", "^", "_", "[") or m.group(1) in _FRACTIONS or (
            m.group(0) == "{" and bracket) else " "
        self.applied = True
        lead = " " if re.search(r"[\w)₀-₉⁰-⁹]$", self.bare(before)) else ""
        return f"{lead}{name}{gap}"

    def sequence(self) -> str:
        out, function = "", False
        while (m := self.peek()) is not None:
            name, escaped, special, space, number, char = m.groups()
            if special == "{":
                start = self.at
                raw = self.raw_group()
                self.skip_space()
                following = self.peek()
                if following is not None and following.group(3) == "^":
                    out += self.wrapped(_Text(raw, self.markup).sequence())
                elif raw.strip() in (",", "."):
                    out += raw.strip()  # "1{,}000": a mark inside a number
                else:  # read on inside the braces, so that what stands beside them is seen
                    self.tokens[start:self.at] = _TOKEN.finditer(raw)
                    self.at = start
                continue
            self.at += 1
            if special in ("^", "_"):
                out = out.rstrip() + self.script(special)
                self.skip_space()
                following = self.peek()
                if function and following is not None and following.group(0) not in ("(", "^", "_", "[", "{"):
                    out += " "
                elif not self.markup and re.search(r"[_^]\w$", out) and following is not None and (
                        following.group(1) or following.group(0).isalnum()):
                    out += " "  # "ω_d t": without the space the next letter would join the script
                continue
            elif special == "&":
                out += " "
            elif special == "}":
                raise _Unreadable("a group is closed twice")
            function = bool(name) and not (name in _SYMBOLS or name in _OPERATORS or name in _ACCENTS)
            if special:
                continue
            if space:
                continue
            applied, self.applied = self.applied, False
            if name:
                out += self.command(name, out, applied)
            elif escaped is not None:
                out += "; " if escaped == "\\" else " " if escaped in _SPACES else "" if escaped == "!" else (
                    "‖" if escaped == "|" else self.esc(escaped))
            elif char == "~":
                out += " "
            elif number:
                out += number
            elif char == "-":
                out += " − " if out.strip() and not re.search(r"[(\[{=<>≤≥≈,/×·+−→⇒]\s*$", self.bare(out)) else "−"
            elif char in _BINARY:
                out += f" {self.esc(char)} "
            elif char == ",":
                out += ", "
            elif char == "'":
                out += "′"
            elif char == "*":
                out += "·"
            else:
                out += self.tag("i", self.esc(char)) if char.isalpha() else self.esc(char)
        return re.sub(r" {2,}", " ", out)


_THOUSANDS = re.compile(r"(?<![\d.,_^])\d{1,3}(?:,\d{3})+(?!,?\d)")


def join_thousands(tex: str) -> str:
    """"12,500" as one number, without the space LaTeX sets after a comma; "1,2,300" and the interval "[1,100]" are several."""
    def joined(m: re.Match[str]) -> str:
        interval = tex[:m.start()].endswith(("(", "[", r"\{")) and re.match(r"[)\]]|\\}", tex[m.end():])
        return m.group(0) if interval else m.group(0).replace(",", "{,}")

    return _THOUSANDS.sub(joined, tex)


def latex_to_text(tex: str, *, markup: bool = False) -> str | None:
    """The formula as text, or None when text cannot hold it (a matrix, aligned rows, unbalanced braces)."""
    body = join_thousands(expand((tex or "").strip()))
    body = body[2:-2] if body.startswith("$$") and body.endswith("$$") and len(body) >= 4 else body.strip("$")
    try:
        text = _Text(body, markup).sequence().strip()
    except _Unreadable:
        return None
    text = re.sub(r"</i>(\s*)<i>", r"\1", text)
    return re.sub(r"\( +| +(?=[),.;])", lambda m: "(" if m.group(0).startswith("(") else "", text)


_INNER_ENV = re.compile(r"\\begin\{(" + _ENV + r")\}((?:(?!\\begin\{).)*?)\\end\{\1\}", re.S)
_ENV_MARKS = {"pmatrix": "()", "bmatrix": "[]", "Bmatrix": "{}", "vmatrix": "||", "Vmatrix": "‖‖", "cases": "{ ", "matrix": "[]", "array": "  "}


def formula_as_text(tex: str) -> str:
    """The formula as text in any case: a matrix is (1, 2; 3, 4), and a command that is not known is a word."""
    kept: list[str] = []

    def rows(m: re.Match[str]) -> str:
        env, body = m.group(1), re.sub(r"^\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}", "", m.group(2)) if m.group(1) == "array" else m.group(2)
        marks = _ENV_MARKS.get(env, "  ")
        lines = [[formula_as_text(cell).rstrip(" ,") for cell in line.split("&")] for line in re.split(r"\\\\(?:\[[^\]]*\])?", body) if line.strip()]
        kept.append((marks[0] + "; ".join((" " if env not in _ENV_MARKS else ", ").join(c for c in line if c or env in _ENV_MARKS)
                                          for line in lines) + marks[1]).strip())
        return chr(0xE100 + len(kept) - 1)

    body = tex
    while len(kept) < 200 and (once := _INNER_ENV.sub(rows, body, count=1)) != body:
        body = once
    text = latex_to_text(body)
    if text is None:  # unbalanced braces: the source without its signs
        text = " ".join(re.sub(r"\\([A-Za-z]+)|[{}$\\]", r"\1 ", body).split())
    for i in reversed(range(len(kept))):
        text = text.replace(chr(0xE100 + i), kept[i])
    return text


def math_as_plain_text(text: str) -> str:
    """Text for a title: every formula in it as plain text."""
    return map_math(normalize_math(text), formula_as_text, dollars)


__all__ = ["bars_in_formulas", "escape_prices", "formula_as_text", "formula_end", "latex_to_text", "map_math", "math_as_plain_text", "normalize_math",
           "split_math"]
