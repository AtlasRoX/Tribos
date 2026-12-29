"""
Mathematics in exported answers: one form of delimiters, and formulas as readable text.

Models write formulas in several dialects (\\[ \\], \\( \\), a bare \\begin{aligned}). `normalize_math` turns them into
the $...$ and $$...$$ the exporters read. `latex_to_text` writes a formula as text ("ω₀ = √(k/m)") for places that
cannot hold a picture: running text and table cells of the PDF.
"""

from __future__ import annotations

import html
import re
import unicodedata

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


def _normalize(text: str) -> str:
    kept: list[str] = []

    def keep(m: re.Match[str]) -> str:
        kept.append(_one_line(m["dollars"] or m["brackets"] or m["bare"]))
        mark = f"\x02{len(kept) - 1}\x03"
        return f"\n{mark}\n" if m["bare"] else mark

    text = _DISPLAY.sub(keep, text)
    text = _INLINE.sub(lambda m: f"${m.group(1)}$", text)
    return re.sub(r"\x02(\d+)\x03", lambda m: f"$${kept[int(m.group(1))]}$$", text)


def normalize_math(markdown: str) -> str:
    """Every formula between $...$ or $$...$$, each display formula on one line; code is left as it is."""
    return _outside_code(markdown or "", _normalize)


# ------------------------------------------------------------------------------------------------- formulas as text
_SYMBOLS = dict(pair.split(":", 1) for pair in """
alpha:α beta:β gamma:γ delta:δ epsilon:ε varepsilon:ε zeta:ζ eta:η theta:θ vartheta:ϑ iota:ι kappa:κ lambda:λ mu:μ nu:ν
xi:ξ pi:π rho:ρ varrho:ϱ sigma:σ varsigma:ς tau:τ upsilon:υ phi:φ varphi:φ chi:χ psi:ψ omega:ω Gamma:Γ Delta:Δ Theta:Θ
Lambda:Λ Xi:Ξ Pi:Π Sigma:Σ Upsilon:Υ Phi:Φ Psi:Ψ Omega:Ω partial:∂ nabla:∇ infty:∞ hbar:ℏ ell:ℓ Re:Re Im:Im
int:∫ iint:∬ iiint:∭ oint:∮ sum:∑ prod:∏ angle:∠ degree:° circ:∘ prime:′ dagger:† star:⋆ ast:∗ emptyset:∅
varnothing:∅ forall:∀ exists:∃ neg:¬ lnot:¬ ldots:… dots:… cdots:⋯ vdots:⋮ langle:⟨ rangle:⟩ lvert:| rvert:| vert:| mid:|
lVert:‖ rVert:‖ Vert:‖ lfloor:⌊ rfloor:⌋ lceil:⌈ rceil:⌉ therefore:∴ because:∵ backslash:\\ lbrace:{ rbrace:} square:□
triangle:△ checkmark:✓ AA:Å bot:⊥ top:⊤ aleph:ℵ
""".split())
_OPERATORS = dict(pair.split(":", 1) for pair in """
cdot:· times:× div:÷ pm:± mp:∓ le:≤ leq:≤ leqslant:≤ ge:≥ geq:≥ geqslant:≥ ne:≠ neq:≠ approx:≈ equiv:≡ sim:∼ simeq:≃
cong:≅ propto:∝ ll:≪ gg:≫ lesssim:≲ gtrsim:≳ to:→ rightarrow:→ longrightarrow:→ Rightarrow:⇒ Longrightarrow:⇒ implies:⇒
leftarrow:← Leftarrow:⇐ leftrightarrow:↔ Leftrightarrow:⇔ iff:⇔ mapsto:↦ rightleftharpoons:⇌ in:∈ notin:∉ subset:⊂
subseteq:⊆ supset:⊃ cup:∪ cap:∩ setminus:∖ wedge:∧ land:∧ vee:∨ lor:∨ otimes:⊗ oplus:⊕ perp:⊥ parallel:∥ coloneqq::=
triangleq:≜ asymp:≍ doteq:≐
""".split())
_ACCENTS = {"dot": "\u0307", "ddot": "\u0308", "hat": "\u0302", "widehat": "\u0302", "bar": "\u0304", "overline": "\u0304",
            "vec": "\u20d7", "tilde": "\u0303", "widetilde": "\u0303", "mathring": "\u030a", "underline": "\u0332",
            "overrightarrow": "\u20d7"}
_UPRIGHT = {"text", "textrm", "textnormal", "mbox", "mathrm", "rm", "operatorname", "mathsf", "mathtt", "texttt", "textsf"}
_BOLD = {"mathbf", "boldsymbol", "bm", "textbf", "pmb"}
_PLAIN_GROUP = {"mathit", "textit", "mathcal", "mathscr", "mathfrak", "mathop", "boxed", "displaystyle", "textstyle",
                "ensuremath", "mathbin", "mathrel", "cancel"}
_IGNORED = {"left", "right", "middle", "displaystyle", "textstyle", "scriptstyle", "limits", "nolimits", "nonumber", "notag",
            "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr", "Biggl", "Biggr", "hline"}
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
        """The source text of the next group, or the next token."""
        self.skip_space()
        m = self.peek()
        if m is None:
            return ""
        if (digits := m.group(5)) and len(digits) > 1:  # "\\frac12" takes one digit at a time
            self.tokens[self.at] = _TOKEN.match(digits[1:])
            return digits[0]
        if m.group(3) != "{":
            self.at += 1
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
        text = _Text(raw, self.markup).sequence().strip()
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

    def fraction(self, before: str) -> str:
        top, bottom = self.wrapped(self.group(), product=True), self.wrapped(self.group())
        text = f"{top}/{bottom}"
        self.skip_space()
        after = self.peek()
        ends = after is None or after.group(0) in tuple(")],.;:=+-<>|&}") or (
            after.group(1) in _OPERATORS or after.group(1) in _IGNORED or (after.group(1) or after.group(2)) in _SPACES)
        return text if ends and not self.bare(before).endswith("/") else f"({text})"

    def command(self, name: str, before: str) -> str:
        if name in ("begin", "end"):
            raise _Unreadable(name)
        if name in ("frac", "dfrac", "tfrac", "cfrac"):
            return self.fraction(before)
        if name == "sqrt":
            index = self.optional()
            inner = self.wrapped(self.group())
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
        if name in ("underbrace", "overbrace"):
            return self.group()
        if name in ("overset", "underset", "stackrel", "xrightarrow"):
            over = self.group()
            return f" →({over}) " if name == "xrightarrow" else self.group()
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
        gap = "" if m is None or m.group(0) in ("(", "{", "^", "_", "[") else " "
        lead = " " if re.search(r"[\w)₀-₉⁰-⁹]$", self.bare(before)) else ""
        return f"{lead}{name}{gap}"

    def sequence(self) -> str:
        out, function = "", False
        while (m := self.peek()) is not None:
            name, escaped, special, space, number, char = m.groups()
            if special == "{":
                inner = self.group()
                following = self.peek()
                out += self.wrapped(inner) if following is not None and following.group(3) == "^" else inner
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
            if name:
                out += self.command(name, out)
            elif escaped is not None:
                out += "; " if escaped == "\\" else " " if escaped in _SPACES else "" if escaped == "!" else (
                    "‖" if escaped == "|" else self.esc(escaped))
            elif space or char == "~":
                out += " " if char == "~" else ""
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


def latex_to_text(tex: str, *, markup: bool = False) -> str | None:
    """The formula as text, or None when text cannot hold it (a matrix, aligned rows, unbalanced braces)."""
    body = (tex or "").strip()
    body = body[2:-2] if body.startswith("$$") and body.endswith("$$") and len(body) >= 4 else body.strip("$")
    try:
        text = _Text(body, markup).sequence().strip()
    except _Unreadable:
        return None
    text = re.sub(r"</i>(\s*)<i>", r"\1", text)
    return re.sub(r"\( +| +(?=[),.;])", lambda m: "(" if m.group(0).startswith("(") else "", text)


_ANY_MATH = re.compile(r"\$\$.+?\$\$|\$(?!\s)(?:\\\$|[^$\n])+?(?<!\s)\$", re.S)


def math_as_plain_text(text: str) -> str:
    """Text for a title: every formula in it as plain text."""
    return _ANY_MATH.sub(lambda m: latex_to_text(m.group(0)) or m.group(0), normalize_math(text))


__all__ = ["latex_to_text", "math_as_plain_text", "normalize_math"]
