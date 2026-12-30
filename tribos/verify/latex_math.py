"""A small LaTeX math parser that builds SymPy expressions directly (no eval, no string parsing by SymPy).

It reads the notation answers are written in: fractions, roots, powers, sub- and superscripts, Greek letters,
elementary functions, implicit multiplication, dotted and primed derivatives, function application (x(t), x_p(t)),
definite integrals and sums. Anything else (matrices, limits, +-, ellipses) raises Unsupported, so a caller can mark
the statement as not checkable instead of guessing.

Function names are decided by the caller (`functions`): a known name followed by "(" is an application, a bare known
name is applied to the independent variable (so "k x" with x a function of t reads k*x(t)). Derivatives of a known
function are placeholders named "<name>__d<order>" that the caller resolves against its bindings.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

from .digit_groups import read_number


class Unsupported(ValueError):
    """The LaTeX uses notation this parser does not read; the statement is not checkable, not wrong."""


GREEK = {
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu",
    "xi", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda",
    "Xi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
}
GREEK_ALIASES = {"varphi": "phi", "vartheta": "theta", "varepsilon": "epsilon", "varrho": "rho", "varsigma": "sigma",
                 "lambda": "lamda", "Lambda": "Lamda"}
_UNICODE = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta", "η": "eta", "θ": "theta",
    "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "ρ": "rho", "σ": "sigma", "τ": "tau",
    "φ": "phi", "ϕ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega", "Δ": "Delta", "Φ": "Phi", "Ω": "Omega",
    "π": "pi", "∞": "infty", "√": "sqrt", "≈": "approx", "≃": "simeq", "×": "times", "·": "cdot", "⋅": "cdot",
    "≤": "le", "≥": "ge", "≠": "neq", "±": "pm", "∫": "int", "∑": "sum", "⇒": "Rightarrow", "→": "to",
}
_UNICODE_SYMS = {"−": "-", "–": "-", "’": "'", "′": "'", "″": "''"}
_SUPERSCRIPTS = {"²": "2", "³": "3", "⁴": "4", "¹": "1", "⁰": "0", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}

FUNCTIONS = {
    "sqrt": sp.sqrt, "abs": sp.Abs, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sec": sp.sec, "csc": sp.csc, "cot": sp.cot,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "sech": sp.sech, "csch": sp.csch, "coth": sp.coth,
    "arcsinh": sp.asinh, "arccosh": sp.acosh, "arctanh": sp.atanh, "arsinh": sp.asinh, "arcosh": sp.acosh, "artanh": sp.atanh,
    "asinh": sp.asinh, "acosh": sp.acosh, "atanh": sp.atanh, "erf": sp.erf, "erfc": sp.erfc, "erfi": sp.erfi, "ln": sp.log, "log": sp.log, "exp": sp.exp,
    "sgn": sp.sign, "sign": sp.sign, "Re": sp.re, "Im": sp.im,
}
# f^{-1} on a trigonometric or hyperbolic function is its inverse function.
_INVERSE = {sp.sin: sp.asin, sp.cos: sp.acos, sp.tan: sp.atan, sp.sec: sp.asec, sp.csc: sp.acsc, sp.cot: sp.acot,
            sp.sinh: sp.asinh, sp.cosh: sp.acosh, sp.tanh: sp.atanh, sp.sech: sp.asech, sp.csch: sp.acsch, sp.coth: sp.acoth,
            sp.erf: sp.erfinv, sp.erfc: sp.erfcinv}
TWO_ARG_FUNCTIONS = {"atan2": lambda y, x: sp.atan2(y, x), "arctan2": lambda y, x: sp.atan2(y, x)}
# Longest first, so "arctan2" is read before "arctan" and "atan2" before "atan".
_PLAIN_FUNCS = sorted({*FUNCTIONS, *TWO_ARG_FUNCTIONS, "sqrt", "abs", "pi"} - {"Re", "Im", "sec", "csc", "cot", "sign"},
                      key=len, reverse=True)

# Units that may trail a value; never read as variables when they follow a number in \mathrm{} or \text{}.
UNIT_RE = re.compile(
    r"^(?:[kMmμunGcd]?(?:m|s|g|N|J|W|Hz|Pa|V|A|K|rad|mol|L|Ω|ohm|eV)(?:\s*(?:\^|\*\*)?\s*\{?-?\d\}?)?"
    r"(?:\s*(?:/|\\cdot|·|\s)\s*[kMmμunGcd]?(?:m|s|g|N|J|W|Hz|Pa|V|A|K|rad|mol)(?:\s*\^?\s*\{?-?\d\}?)?)*"
    r"|deg|degrees?|°|\\circ|rad/s|s\^\{-1\}|%)$"
)
# The units of electrical work, light and data. They are read in \mathrm{} and \text{} only: in italics "2 nF" is 2 n F, a
# number of moles times the Faraday constant.
_POWER_OF_UNIT = r"(?:\^?\{?-?\d\}?)?"
_MORE_UNITS = (r"(?:[kMG]?(?:VA[rR]?|var)|[mµμunpf]F|[mµμunp][HTC]|[mµμn]?Wb|[mµμunk]S|kC|T(?:Hz|W|J|Pa|eV)|[pfµ](?:m|s|g|N|J|W|A|V|K|L|mol)"
               r"|µ(?:Pa|rad|eV)|kΩ|MΩ|mΩ|µΩ|[kMGT]?(?:bit/s|bps))")
_IN_A_QUOTIENT = r"[kMmµμunGcdpT]?(?:m|s|g|N|J|W|Hz|Pa|V|A|K|rad|mol|L|Ω|ohm|eV|VA|F|H|T|C|Wb|S)" + _POWER_OF_UNIT
_MORE_UNITS_RE = re.compile(rf"{_MORE_UNITS}{_POWER_OF_UNIT}|{_IN_A_QUOTIENT}(?:(?:/|\\cdot|·|⋅){_IN_A_QUOTIENT})+")
# Units of one capital letter, which is a name everywhere but right behind a number: "0.5 \text{T}".
UNIT_LETTERS = frozenset("FHTSCG")
_WORD_FUNCS = {"atan2", "arctan2", "sgn", "sign", "Re", "Im", "exp", "ln", "log", "sin", "cos", "tan"}
_SPACING = {",", ";", "!", ":", " ", "quad", "qquad", "enspace", "thinspace", "medspace", "thickspace", "hspace",
            "displaystyle", "textstyle", "scriptstyle", "limits", "nolimits", "big", "Big", "bigg", "Bigg",
            "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr", "Biggl", "Biggr", "middle"}
RELATIONS = {"=": "eq", "approx": "approx", "simeq": "approx", "approxeq": "approx", "cong": "approx",
             "equiv": "eq", "coloneqq": "eq"}
INEQUALITIES = {"<", ">", "le", "leq", "ge", "geq", "neq", "ne", "lt", "gt", "ll", "gg", "propto", "sim", "in"}
SEPARATORS = {"quad", "qquad", "Longrightarrow", "implies", "Rightarrow", "iff", "Leftrightarrow", "therefore",
              "text_sep", "\\\\"}


@dataclass
class Tok:
    kind: str  # cmd | num | letter | sym | word | unit
    value: str
    bare: bool = False  # a word written without \text or \mathrm: a run of letters before a bracket


_ROW_SPACING = re.compile(r"\*?\s*\[\s*-?(?:\d+\.?\d*|\.\d+)\s*(?:pt|em|ex|mm|cm|in|pc|mu|bp|sp)\s*\]|\*")


# "di/dt" and "d\\omega/dt" on one line are the derivative that \\frac{di}{dt} is, not the product d i over d t.
_WRITTEN_RATE_RE = re.compile(r"(?<![A-Za-z\\])d\s*((?:\\[a-zA-Z]+|[A-Za-z])(?:_(?:\{\w+\}|\w))?)\s*/\s*d\s*([a-z])(?![A-Za-z_])")


def tokenize(src: str) -> list[Tok]:
    """LaTeX source to tokens. Spacing commands become ("cmd", "quad"-like) only where they separate statements."""
    s = src
    for a, b in _UNICODE_SYMS.items():
        s = s.replace(a, b)
    s = _WRITTEN_RATE_RE.sub(r"\\frac{d\1}{d\2}", s)
    out: list[Tok] = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)", s[i:])
            if m:
                name = m.group(1)
                i += len(m.group(0))
                if name in ("text", "mathrm", "textrm", "operatorname", "mathit", "mathbf", "rm", "textbf",
                            "textit", "mbox", "mathsf", "mathcal", "boldsymbol", "bm", "vec", "hat", "bar", "tilde",
                            "boxed", "fbox", "framebox"):
                    j = i
                    while j < n and s[j].isspace():
                        j += 1
                    if j < n and s[j] == "{":
                        depth, k = 0, j
                        while k < n:
                            if s[k] == "{":
                                depth += 1
                            elif s[k] == "}":
                                depth -= 1
                                if depth == 0:
                                    break
                            k += 1
                        content = s[j + 1:k].strip()
                        i = k + 1
                        if name in ("vec", "hat", "bar", "tilde", "boldsymbol", "bm", "mathbf", "mathit", "mathcal",
                                    "mathsf", "boxed", "fbox", "framebox"):
                            out.extend(tokenize(content))  # decoration/box: the content itself
                        elif name in ("operatorname", "mathrm") and (content in FUNCTIONS or content in TWO_ARG_FUNCTIONS):
                            # A function written as an operator name (\operatorname{atan}, SymPy's own LaTeX) is the
                            # function, not a word: as a word it would split the statement and lose its left side.
                            out.append(Tok("cmd", content))
                        else:
                            pieces = content.split()
                            if len(pieces) > 1 and re.match(r"\s*\^", s[i:]) and all(is_unit_word(p) for p in pieces):
                                content = "·".join(pieces)  # "\\text{N m}^2" is N·m², the power belongs to the last unit
                            # An operator this parser does not know ("\\operatorname{Ei}(x)") stays in the term as a function
                            # nobody defined: left out, its argument alone would be compared with its value.
                            out.append(Tok("word", content, bare=name == "operatorname" and re.fullmatch(r"[A-Za-z]{2,}", content) is not None))
                        continue
                    if name == "rm":
                        # Old-style "{\rm m/s}": the letters after \rm are an upright unit word, like \mathrm{m/s}.
                        m_unit = re.match(r"\s*([A-Za-zΩμ°]+(?:\s*[/·^]\s*[A-Za-zΩμ°0-9\-]+)*)", s[i:])
                        if m_unit:
                            i += len(m_unit.group(0))
                            closing = re.match(r"\s*\}", s[i:])
                            if closing and len(out) >= 2 and out[-1].value == "{" and out[-2].kind == "num":
                                out.pop()  # "54.2 {\rm min}" is "54.2 \mathrm{min}": the braces only end the font
                                i += len(closing.group(0))
                            out.append(Tok("word", re.sub(r"\s+", "", m_unit.group(1))))
                        continue
                    if name in ("mathrm", "textrm", "mathsf") and j < n and s[j].isalpha():
                        out.append(Tok("word", s[j]))  # TeX also allows a single unbraced unit: \mathrm m
                        i = j + 1
                        continue
                    out.append(Tok("word", ""))
                    continue
                if name in ("left", "right"):
                    # The delimiter that follows is kept as an ordinary bracket; "\left." means none.
                    if i < n and s[i] == ".":
                        i += 1
                    continue
                if name in _SPACING and name not in ("quad", "qquad"):
                    continue
                out.append(Tok("cmd", name))
                continue
            nxt = s[i + 1:i + 2]
            if nxt == "\\":
                out.append(Tok("sym", "\\\\"))
                # The optional row spacing of a line break ("\\\\[4pt]", "\\\\*[1ex]") is layout, not a factor p t.
                spacing = _ROW_SPACING.match(s, i + 2)
                if spacing:
                    i = spacing.end()
                    continue
            elif nxt in "{}":
                out.append(Tok("sym", nxt))
            elif nxt == "|":
                out.append(Tok("sym", "|"))
            elif nxt == "%":
                out.append(Tok("sym", "%"))
            # "\," "\;" "\!" "\ " ...: spacing
            i += 2
            continue
        if c == "⁻" and i + 1 < n and s[i + 1] in _SUPERSCRIPTS:
            # "s⁻¹", "10⁻⁶": a superscript exponent with its sign.
            j = i + 1
            digits = ""
            while j < n and s[j] in _SUPERSCRIPTS:
                digits += _SUPERSCRIPTS[s[j]]
                j += 1
            out.extend([Tok("sym", "^"), Tok("sym", "{"), Tok("sym", "-"), Tok("num", digits), Tok("sym", "}")])
            i = j
            continue
        # ASCII digits only: other Unicode digits (superscripts, other scripts) are handled above or are symbols.
        if (c.isascii() and c.isdigit()) or (c == "." and i + 1 < n and s[i + 1].isascii() and s[i + 1].isdigit()):
            number = read_number(s, i)
            assert number is not None
            out.append(Tok("num", number[0]))
            i = number[1]
            continue
        if c in _SUPERSCRIPTS:
            out.extend([Tok("sym", "^"), Tok("num", _SUPERSCRIPTS[c])])
            i += 1
            continue
        if c in _UNICODE:
            out.append(Tok("cmd", _UNICODE[c]))
            i += 1
            continue
        if c.isascii() and c.isalpha():
            # Function names written without a backslash ("cos(4t)", "sqrt(2)", "atan2(y, x)") are functions, not
            # products of letters; any other run of letters is a product of single-letter symbols.
            m = re.match(r"[A-Za-z]+\d?", s[i:])
            run = m.group(0) if m else c
            if run in ("Re", "Im") and re.match(r"^(?:Re|Im)\s*[\(\{]", s[i:]):
                out.append(Tok("word", run))
                i += len(run)
                continue
            word = next((w for w in _PLAIN_FUNCS if run.startswith(w) and (w[-1].isdigit() or not run[len(w):len(w) + 1].isdigit())), None)
            if word is not None and (i == 0 or not s[i - 1].isalpha()):
                out.append(Tok("word", word))
                i += len(word)
                continue
            # A coefficient written against a function the same formula applies on its own ("\frac12 kx(t)^2" beside
            # "8x(t)^2") is a product, k x(t), not an identifier "kx".
            product = (len(run) in (2, 3) and run.islower()
                       and re.search(rf"(?<![A-Za-z]){re.escape(run[-1])}'*\s*\(", s) is not None)
            # Multi-letter identifier followed by an opening parenthesis or primes (e.g. Vc(0), v0(t))
            if not product and len(run) > 1 and re.match(rf"^{re.escape(run)}'*_*\s*[\(]", s[i:]):
                out.append(Tok("word", run, bare=True))
                i += len(run)
                continue
            out.append(Tok("letter", c))
            i += 1
            continue
        out.append(Tok("sym", c))
        i += 1
    return _standard_states(out)


def _standard_states(toks: list[Tok]) -> list[Tok]:
    r"""The sign of "P^\circ" or "G_m^\circ" is part of the name (a pure substance, a standard state) and no angle: it becomes
    a subscript, so that P^\circ and P stay two quantities. Degrees follow a number or a small or Greek letter."""
    def braced(at: int) -> tuple[list[Tok], int]:
        """The tokens of the script at this place, and the place after it."""
        if at >= len(toks) or toks[at].kind != "sym" or toks[at].value != "{":
            return toks[at:at + 1], at + 1
        end = next((k for k in range(at + 1, len(toks)) if toks[k].kind == "sym" and toks[k].value in ("{", "}")), len(toks))
        return toks[at + 1:end], end + 1

    out: list[Tok] = []
    i = 0
    while i < len(toks):
        tok, end, script = toks[i], i + 1, []  # type: Tok, int, list[Tok]
        out.append(tok)
        i += 1
        if not (tok.kind == "letter" and tok.value.isupper() or tok.kind == "cmd" and tok.value == "mu"):
            continue
        signed = False
        while end < len(toks) and toks[end].kind == "sym" and toks[end].value in ("^", "_"):
            part, after = braced(end + 1)
            if toks[end].value == "^":
                if signed or len(part) != 1 or part[0].kind != "cmd" or part[0].value not in ("circ", "ominus"):
                    break
                signed = True
            else:
                script += part
            end = after
        if signed:
            out += [Tok("sym", "_"), Tok("sym", "{"), *script, Tok("cmd", "circ"), Tok("sym", "}")]
            i = end
    return out


@dataclass
class ParseContext:
    """What the parser needs to know about names: which are functions, the independent variable, symbol renames."""

    functions: set[str] = field(default_factory=set)
    variable: str = "t"
    symbols: set[str] = field(default_factory=set)  # declared local symbols that shadow conventional aliases
    imaginary_i: bool = True
    decimals: list[str] = field(default_factory=list)  # decimal literals seen (for tolerances)
    has_function_refs: bool = False  # an explicit application f(...) or derivative of a known function
    bare_function_refs: bool = False  # a known function used without an argument (an unknown in an equation)
    # \log with no base: natural (log_base None) or the base given here; bare_log records that one was read, so a
    # caller can check the claim under both conventions (\ln is always natural, \log_{b} always base b).
    log_base: int | None = None
    bare_log: bool = False
    names: frozenset[str] = frozenset()  # quantities with a name of several letters (NTU, Re): a factor before "("
    riemann_zeta: bool = False  # "\\zeta(3)" is the zeta function's value, not a damping ratio times 3
    deltas: bool = False  # "\\Delta P" is one symbol, the difference of P, as in physics; else a product
    # Reads a word as a unit (its size times its dimensions), or None. Without it a unit inside a term is not read.
    unit: Callable[[str], sp.Expr | None] | None = None


def deriv_name(base: str, order: int) -> str:
    return f"{base}__d{order}"


def split_deriv(name: str) -> tuple[str, int] | None:
    m = re.fullmatch(r"(.+)__d(\d+)", name)
    return (m.group(1), int(m.group(2))) if m else None


class _Parser:
    def __init__(self, toks: list[Tok], ctx: ParseContext) -> None:
        self.t = toks
        self.i = 0
        self.ctx = ctx

    # -- token helpers -------------------------------------------------------------------------------------------------
    def peek(self, k: int = 0) -> Tok | None:
        j = self.i + k
        return self.t[j] if j < len(self.t) else None

    def next(self) -> Tok:
        tok = self.peek()
        if tok is None:
            raise Unsupported("unexpected end of expression")
        self.i += 1
        return tok

    def at(self, kind: str, value: str | None = None, k: int = 0) -> bool:
        tok = self.peek(k)
        return tok is not None and tok.kind == kind and (value is None or tok.value == value)

    def expect(self, kind: str, value: str) -> None:
        tok = self.next()
        if tok.kind != kind or tok.value != value:
            raise Unsupported(f"expected {value!r}, got {tok.value!r}")

    # -- grammar -------------------------------------------------------------------------------------------------------
    def parse(self) -> sp.Expr:
        e = self.expr()
        if self.peek() is not None:
            raise Unsupported(f"unread input from {self.peek().value!r}")  # type: ignore[union-attr]
        return e

    def expr(self) -> sp.Expr:
        e = self.term()
        while self.at("sym", "+") or self.at("sym", "-"):
            op = self.next().value
            rhs = self.term()
            e = e + rhs if op == "+" else e - rhs
        return e

    def starts_atom(self) -> bool:
        tok = self.peek()
        if tok is None:
            return False
        if tok.kind in ("num", "letter"):
            return True
        if tok.kind == "sym":
            return tok.value in ("(", "[", "{", "|")
        if tok.kind == "word":
            w = tok.value.strip()
            if w in self.ctx.names or (self.ctx.unit is not None and self.ctx.unit(w) is not None):
                return True
            return (w in _WORD_FUNCS or w in FUNCTIONS or w in TWO_ARG_FUNCTIONS or w in ("e", "d", "i", "pi")
                    or bool(re.fullmatch(r"[A-Za-z]", w)))
        if tok.kind == "cmd":
            v = tok.value
            return (v in FUNCTIONS or v in GREEK or v in GREEK_ALIASES or v in TWO_ARG_FUNCTIONS
                    or v in ("frac", "dfrac", "tfrac", "cfrac", "sqrt", "pi", "infty", "dot", "ddot", "int", "sum",
                             "exp", "lvert", "lfloor", "lceil", "binom", "boxed", "fbox", "framebox"))
        return False

    def term(self) -> sp.Expr:
        f = self.unary()
        while True:
            if self.at("sym", "*") or self.at("cmd", "cdot") or self.at("cmd", "times"):
                self.next()
                f = f * self.unary()
            elif self.at("sym", "/") or self.at("cmd", "div"):
                self.next()
                f = f / self.unary()
            elif self.at("cmd", "bmod") or self.at("cmd", "mod"):
                self.next()
                f = sp.Mod(f, self.unary())
            elif self.at("cmd", "pmod") or self.at("cmd", "pod"):
                self.next()
                mod_arg = self.script_arg()
                f = sp.Mod(f, mod_arg)
            elif self.starts_atom():
                f = f * self.power()
            else:
                return f

    def unary(self) -> sp.Expr:
        if self.at("sym", "-"):
            self.next()
            return -self.unary()
        if self.at("sym", "+"):
            self.next()
            return self.unary()
        return self.power()

    def power(self) -> sp.Expr:
        base = self.atom()
        while True:
            if self.at("sym", "*") and self.at("sym", "*", 1):
                self.next()
                self.next()
                base = sp.Pow(base, self.unary())
            elif self.at("sym", "^"):
                self.next()
                exp = self.script_arg()
                if isinstance(base, sp.Symbol) and self.at("sym", "("):
                    fname = base.name
                    if fname not in ("sin", "cos", "tan", "sec", "csc", "cot", "sinh", "cosh", "tanh", "ln", "log"):
                        args = self.args()
                        self.ctx.has_function_refs = True
                        if isinstance(exp, (int, sp.Integer)) and int(exp) >= 1:
                            k = int(exp)
                            base = sp.Function(f"{fname}__pow_{k}")(*args)
                        else:
                            base = sp.Function(f"{fname}__iter")(exp, *args)
                        continue
                base = sp.Pow(base, exp)
            elif self.at("sym", "!"):
                self.next()
                base = sp.factorial(base)
            elif self.at("sym", "%"):
                self.next()
                base = base / 100
            else:
                return base

    def script_arg(self) -> sp.Expr:
        """The argument of ^ or _: a braced group, or one token (one digit of a number)."""
        if self.at("sym", "{"):
            return self.group("{", "}")
        if self.at("sym", "-"):
            self.next()
            return -self.script_arg()
        tok = self.peek()
        if tok is not None and tok.kind == "num" and len(tok.value) > 1 and "." not in tok.value:
            self.t[self.i] = Tok("num", tok.value[1:])
            return sp.Integer(int(tok.value[0]))
        return self.atom()

    def group(self, open_: str, close: str) -> sp.Expr:
        self.expect("sym", open_)
        start = self.i
        depth = 0
        while self.i < len(self.t):
            tok = self.t[self.i]
            if tok.kind == "sym" and tok.value in ("(", "[", "{"):
                depth += 1
            elif tok.kind == "sym" and tok.value in (")", "]", "}"):
                if depth == 0:
                    break
                depth -= 1
            self.i += 1
        inner = self.t[start:self.i]
        self.expect("sym", close)
        return _Parser(inner, self.ctx).parse_inner()

    def parse_inner(self) -> sp.Expr:
        if not self.t:
            raise Unsupported("empty group")
        return self.parse()

    def raw_group(self) -> list[Tok]:
        """The tokens of a braced group (or one token) without parsing them."""
        if self.at("sym", "{"):
            self.next()
            start, depth = self.i, 0
            while self.i < len(self.t):
                tok = self.t[self.i]
                if tok.kind == "sym" and tok.value == "{":
                    depth += 1
                elif tok.kind == "sym" and tok.value == "}":
                    if depth == 0:
                        break
                    depth -= 1
                self.i += 1
            inner = self.t[start:self.i]
            self.expect("sym", "}")
            return inner
        tok = self.peek()
        if tok is not None and tok.kind == "num" and len(tok.value) > 1 and "." not in tok.value:
            # "\frac34" is 3/4: an unbraced argument is one digit.
            self.t[self.i] = Tok("num", tok.value[1:])
            return [Tok("num", tok.value[0])]
        return [self.next()]

    def args(self) -> list[sp.Expr]:
        """Comma-separated arguments of an application f( ... )."""
        self.expect("sym", "(")
        parts: list[list[Tok]] = [[]]
        depth = 0
        while True:
            tok = self.next()
            if tok.kind == "sym" and tok.value in ("(", "[", "{"):
                depth += 1
            elif tok.kind == "sym" and tok.value in (")", "]", "}"):
                if depth == 0:
                    if tok.value != ")":
                        raise Unsupported("unbalanced brackets")
                    break
                depth -= 1
            if tok.kind == "sym" and tok.value == "," and depth == 0:
                parts.append([])
                continue
            parts[-1].append(tok)
        return [_Parser(p, self.ctx).parse_inner() for p in parts]

    def has_iterate_arg(self) -> bool:
        """True if tokens ahead match ^ <exp> ( ..."""
        if not self.at("sym", "^"):
            return False
        tok = self.peek(1)
        if tok is None:
            return False
        if tok.kind == "sym" and tok.value == "{":
            k = 2
            depth = 1
            while self.peek(k) is not None:
                t = self.peek(k)
                if t.kind == "sym" and t.value == "{":
                    depth += 1
                elif t.kind == "sym" and t.value == "}":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            nxt = self.peek(k + 1)
            return nxt is not None and nxt.kind == "sym" and nxt.value == "("
        nxt = self.peek(2)
        return nxt is not None and nxt.kind == "sym" and nxt.value == "("

    def identifier_suffix(self, name: str) -> str:
        if self.at("sym", "_"):
            self.next()
            sub = self.raw_group()
            text = "".join(GREEK_ALIASES.get(t.value, t.value) if t.kind == "cmd" else t.value for t in sub
                           if t.kind in ("letter", "num", "cmd", "word"))
            text = re.sub(r"[^A-Za-z0-9]", "", text)
            if not text:
                raise Unsupported("empty subscript")
            name = f"{name}_{text}"
        return name

    def _value_application(self) -> bool:
        """The next tokens are "(" + one number or the variable (t) + ")"."""
        if not (self.at("sym", "(") and self.at("sym", ")", 2)):
            return False
        inner = self.peek(1)
        return inner is not None and (inner.kind == "num" or (inner.kind == "letter" and inner.value == self.ctx.variable))

    def name_atom(self, name: str, order: int = 0) -> sp.Expr:
        """A symbol or function name, with subscript, primes and an optional application."""
        name = self.identifier_suffix(name)
        while self.at("sym", "'"):
            self.next()
            order += 1
        order = order or self.order_in_brackets(name)
        is_fn = name in self.ctx.functions or order > 0
        if not is_fn and len(name) == 1 and name.isalpha() and self._value_application():
            # "x(0)", "v(t)": a function value (initial conditions, evaluations), never the product x*0.
            is_fn = True
        if is_fn:
            fname = deriv_name(name, order) if order else name
            if self.at("sym", "("):
                args = self.args()
                self.ctx.has_function_refs = True
                return sp.Function(fname)(*args)
            if self.has_iterate_arg():
                return sp.Symbol(name)
            self.ctx.bare_function_refs = True
            return sp.Function(fname)(sp.Symbol(self.ctx.variable))
        if name in TWO_ARG_FUNCTIONS and self.at("sym", "("):
            a = self.args()
            if len(a) != 2:
                raise Unsupported(f"{name} takes two arguments")
            return TWO_ARG_FUNCTIONS[name](*a)
        if name in FUNCTIONS and self.at("sym", "("):
            return FUNCTIONS[name](*self.args())
        if name in self.ctx.symbols or name == self.ctx.variable:
            return sp.Symbol(name)
        if name == "i" and self.ctx.imaginary_i:
            return sp.I
        return sp.Symbol(name)

    def order_in_brackets(self, name: str) -> int:
        r"""The order of "f^{(4)}(0)", which is read here; 0 when no such mark follows. A number in brackets above a name is
        never a power. "x^{(1)}(t)" may as well be the first of several x: it is not judged."""
        ahead = [self.peek(k) for k in range(6)]
        if [t.value if t is not None and t.kind == "sym" else "" for t in ahead] != ["^", "{", "(", "", ")", "}"]:
            return 0
        number, behind = ahead[3], self.peek(6)
        applied = behind is not None and behind.kind == "sym" and behind.value == "("
        if number is None or number.kind != "num" or not number.value.isdigit() or not (applied or name in self.ctx.functions):
            return 0
        if int(number.value) < 2:
            raise Unsupported("a number in brackets above a name")
        self.i += 6
        return int(number.value)

    def function_call(self, fn: Any, name: str = "") -> sp.Expr:
        power = base = None
        for _ in range(2):  # "\log_{10}", "\sin^2", "\log_2^2": a base and a power in either order
            if self.at("sym", "^") and power is None:
                self.next()
                power = self.script_arg()
            elif self.at("sym", "_") and base is None and name == "log":
                self.next()
                base = self.script_arg()
        if power is not None and power == -1 and fn in _INVERSE:
            # "\tan^{-1}(1)" is arctan(1), not 1/tan(1); "\sin^2 x" stays a power.
            fn, power = _INVERSE[fn], None
        if self.at("sym", "(") or self.at("sym", "["):
            close = ")" if self.at("sym", "(") else "]"
            arg = self.group(self.peek().value, close)  # type: ignore[union-attr]
        elif self.at("sym", "{"):
            arg = self.group("{", "}")
        else:
            # "\cos 4t": the argument runs over the following factors, up to + - or another function.
            f = self.power()
            while self.starts_atom() and not (self.at("cmd") and self.peek().value in FUNCTIONS):  # type: ignore[union-attr]
                f = f * self.power()
            arg = f
        if base is not None:
            out = sp.log(arg, base)
        elif name == "log":
            self.ctx.bare_log = True
            out = sp.log(arg) if self.ctx.log_base is None else sp.log(arg, self.ctx.log_base)
        else:
            out = fn(arg)
        return out ** power if power is not None else out

    def atom(self) -> sp.Expr:
        tok = self.next()
        if tok.kind == "num":
            if "." in tok.value:
                self.ctx.decimals.append(tok.value)
            return sp.Rational(tok.value)
        if tok.kind == "sym":
            if tok.value == "(":
                self.i -= 1
                return self.group("(", ")")
            if tok.value == "[":
                self.i -= 1
                return self.group("[", "]")
            if tok.value == "{":
                self.i -= 1
                return self.group("{", "}")
            if tok.value == "|":
                start, depth = self.i, 0
                while self.i < len(self.t) and not (self.t[self.i].kind == "sym" and self.t[self.i].value == "|"
                                                    and depth == 0):
                    if self.t[self.i].kind == "sym" and self.t[self.i].value in "([{":
                        depth += 1
                    elif self.t[self.i].kind == "sym" and self.t[self.i].value in ")]}":
                        depth -= 1
                    self.i += 1
                inner = self.t[start:self.i]
                self.expect("sym", "|")
                return sp.Abs(_Parser(inner, self.ctx).parse_inner())
            raise Unsupported(f"unexpected {tok.value!r}")
        if tok.kind == "letter":
            if tok.value == "e" and self.at("sym", "^"):
                return sp.E
            return self.name_atom(tok.value)
        if tok.kind == "word":
            w = tok.value.strip()
            if w in self.ctx.names:
                return sp.Symbol(self.identifier_suffix(w))
            size = self.ctx.unit(w) if self.ctx.unit is not None else None
            if size is not None:
                return size
            if w == "e":
                return sp.E
            if w == "pi":
                return sp.pi
            if w in TWO_ARG_FUNCTIONS and self.at("sym", "("):
                a = self.args()
                if len(a) != 2:
                    raise Unsupported(f"{w} takes two arguments")
                return TWO_ARG_FUNCTIONS[w](*a)
            if w in FUNCTIONS:
                return self.function_call(FUNCTIONS[w], w)
            if len(w) > 1 and w not in self.ctx.functions and self.at("sym", "(") and re.fullmatch(r"[A-Za-z]\w*", w):
                # "Var(X)", "gcd(a, b)": a function nobody defined. It is neither a product nor something to leave out.
                self.ctx.has_function_refs = True
                return sp.Function(w)(*self.args())
            if re.fullmatch(r"[A-Za-z]\w*", w):
                return self.name_atom(w)
            raise Unsupported(f"text {w!r}")
        if tok.kind == "cmd":
            v = tok.value
            if v in ("boxed", "fbox", "framebox"):
                return self.script_arg()
            if v in ("frac", "dfrac", "tfrac", "cfrac"):
                return self.fraction()
            if v == "binom":
                a, b = self.script_arg(), self.script_arg()
                return sp.binomial(a, b)
            if v == "sqrt":
                index = None
                if self.at("sym", "["):
                    index = self.group("[", "]")
                arg = self.script_arg()
                return sp.sqrt(arg) if index is None else sp.root(arg, index)
            if v in TWO_ARG_FUNCTIONS and self.at("sym", "("):
                a = self.args()
                return TWO_ARG_FUNCTIONS[v](*a)
            if v in FUNCTIONS:
                return self.function_call(FUNCTIONS[v], v)
            if v == "pi":
                return sp.pi
            if v == "infty":
                return sp.oo
            if v in ("dot", "ddot"):
                base = self.raw_group()
                if len(base) != 1 or base[0].kind not in ("letter", "cmd"):
                    raise Unsupported("dot over a non-symbol")
                b = base[0].value if base[0].kind == "letter" else GREEK_ALIASES.get(base[0].value, base[0].value)
                return self.name_atom(b, order=1 if v == "dot" else 2)
            of = self.peek()
            if v == "Delta" and self.ctx.deltas and of is not None and (of.kind == "letter" or of.value in GREEK):
                self.next()
                return self.name_atom(v + of.value)
            if v == "zeta" and self.ctx.riemann_zeta and self._value_application():
                at = self.args()[0]
                if at.is_number and at > 1:
                    return sp.zeta(at)
                raise Unsupported("the zeta function outside its series")
            if v in GREEK or v in GREEK_ALIASES:
                return self.name_atom(GREEK_ALIASES.get(v, v))
            if v == "int":
                return self.integral()
            if v == "sum":
                return self.summation()
            if v in ("lvert",):
                self.i -= 1
                raise Unsupported("\\lvert")
        raise Unsupported(f"unsupported token {tok.value!r}")

    def fraction(self) -> sp.Expr:
        num_toks = self.raw_group()
        den_toks = self.raw_group()
        # d/dt, dx/dt, d^2x/dt^2
        if num_toks and _is_d(num_toks[0]) and den_toks and _is_d(den_toks[0]):
            order = 1
            rest = num_toks[1:]
            if rest and rest[0].kind == "sym" and rest[0].value == "^":
                order = int(rest[1].value) if len(rest) > 1 and rest[1].kind == "num" else 0
                rest = rest[2:]
            var_toks = [t for t in den_toks[1:] if t.kind in ("letter", "cmd")]
            if not order or len(var_toks) != 1:
                raise Unsupported("derivative notation")
            var = var_toks[0].value
            if not rest:
                # \frac{d}{dt} applies to what follows.
                target = self.power()
                return sp.Derivative(target, sp.Symbol(var), order)
            sub = _Parser(rest, self.ctx)
            f = sub.parse_inner()
            if isinstance(f, sp.core.function.AppliedUndef):
                name = type(f).__name__
                self.ctx.has_function_refs = True
                return sp.Function(deriv_name(name, order))(*f.args)
            return sp.Derivative(f, sp.Symbol(var), order)
        num = _Parser(num_toks, self.ctx).parse_inner()
        den = _Parser(den_toks, self.ctx).parse_inner()
        return num / den

    def integral(self) -> sp.Expr:
        lo = hi = None
        for _ in range(2):
            if self.at("sym", "_"):
                self.next()
                lo = self.script_arg()
            elif self.at("sym", "^"):
                self.next()
                hi = self.script_arg()
        # The integrand runs to the differential "d<var>" at depth 0.
        start, depth = self.i, 0
        while self.i < len(self.t):
            tok = self.t[self.i]
            if tok.kind == "sym" and tok.value in "([{":
                depth += 1
            elif tok.kind == "sym" and tok.value in ")]}":
                depth -= 1
            elif depth == 0 and _is_d(tok) and self.i + 1 < len(self.t) and self.t[self.i + 1].kind in ("letter", "cmd"):
                break
            self.i += 1
        if self.i >= len(self.t):
            raise Unsupported("integral without a differential")
        integrand = _Parser(self.t[start:self.i], self.ctx).parse_inner()
        self.next()
        var_tok = self.next()
        var = sp.Symbol(GREEK_ALIASES.get(var_tok.value, var_tok.value))
        if lo is None or hi is None:
            raise Unsupported("indefinite integral")
        return sp.Integral(integrand, (var, lo, hi))

    def summation(self) -> sp.Expr:
        if not self.at("sym", "_"):
            raise Unsupported("sum without bounds")
        self.next()
        sub = self.raw_group()
        eq = next((k for k, t in enumerate(sub) if t.kind == "sym" and t.value == "="), None)
        if eq is None or eq != 1 or sub[0].kind != "letter":
            raise Unsupported("sum index")
        var = sp.Symbol(sub[0].value)
        lo = _Parser(sub[2:], self.ctx).parse_inner()
        if not self.at("sym", "^"):
            raise Unsupported("sum without upper bound")
        self.next()
        hi = self.script_arg()
        body = self.term()
        return sp.Sum(body, (var, lo, hi))  # type: ignore[return-value]


def _is_d(tok: Tok) -> bool:
    return (tok.kind == "letter" and tok.value == "d") or (tok.kind == "word" and tok.value.strip() == "d")


def parse_tokens(toks: list[Tok], ctx: ParseContext) -> sp.Expr:
    if not toks:
        raise Unsupported("empty expression")
    return _Parser(list(toks), ctx).parse()


def parse_latex(src: str, ctx: ParseContext | None = None) -> sp.Expr:
    return parse_tokens(tokenize(src), ctx or ParseContext())


def is_unit_word(text: str) -> bool:
    word = text.strip().replace(" ", "")
    return bool(UNIT_RE.match(word) or _MORE_UNITS_RE.fullmatch(word))


def is_unit_in_italics(text: str) -> bool:
    """A unit written with plain letters behind its number, where most letters are names."""
    return bool(UNIT_RE.match(text.strip().replace(" ", "")))


__all__ = [
    "FUNCTIONS",
    "INEQUALITIES",
    "RELATIONS",
    "SEPARATORS",
    "UNIT_LETTERS",
    "ParseContext",
    "Tok",
    "Unsupported",
    "deriv_name",
    "is_unit_in_italics",
    "is_unit_word",
    "parse_latex",
    "parse_tokens",
    "split_deriv",
    "tokenize",
]
