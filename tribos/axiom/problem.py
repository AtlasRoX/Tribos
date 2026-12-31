"""
Problem parser and normalizer for the verified mathematics agent.

Turns a question written in prose, LaTeX or Unicode math ("Find all real x with x² − 5x + 6 = 0",
"\\int_0^\\pi \\sin x\\,dx", "y'' + y = 0, y(0) = 1") into a typed ProblemSpec: the task kind, the exact
expression(s) as SymPy-parseable source text, the variable, bounds/points/orders, domain and symbol assumptions.

The verbatim question is always kept next to the parsed form, and anything the parser had to guess is listed in
`ambiguities`, so a parser mistake stays visible instead of silently changing the problem. A question the parser
cannot read gets kind "unknown"; the agent then relies on the model policy, and the verifier can no longer check
semantic alignment against the original (which it reports).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import sympy as sp
from sympy.core.function import AppliedUndef

from ..utils import output_contract
from .definitions import misread_functions, substitute_definitions
from .safe_expr import _GREEK as _GREEK_LETTERS
from .safe_expr import SAFE_NAMES, separate_greek, separate_indexed, separate_unknown
from .stated_start import stated_start, unknowns
from . import engine as _engine

TaskKind = Literal[
    "solve", "simplify", "differentiate", "integrate", "limit", "series", "sum", "ode", "linalg", "identity",
    "evaluate", "optimize", "inequality", "tangent", "number_theory", "recurrence", "transform", "vector_calculus",
    "probability", "statistics", "structured", "unknown",
]
# Kinds whose inputs live in ProblemSpec.params rather than in a single expression.
PARAM_KINDS = frozenset({"number_theory", "probability", "statistics", "vector_calculus", "recurrence", "transform", "optimize", "tangent", "structured"})

# A question is read before anything is computed: with these names evaluated, "integrate(...)" in it was worked out by the
# parser, on the event loop and without a time limit.
_UNEVALUATED = {"integrate": sp.Integral, "limit": sp.Limit, "summation": sp.Sum}


def safe_parse_expr(text: Any) -> sp.Basic:
    return _engine.safe_parse_expr(text, local_dict=_UNEVALUATED)


def safe_parse_equation(text: str) -> tuple[sp.Expr, sp.Expr, sp.Basic]:
    return _engine.safe_parse_equation(text, local_dict=_UNEVALUATED)


LINALG_OPS = ("eigen", "det", "inv", "rref", "svd", "nullspace", "charpoly", "solve")


@dataclass
class ProblemSpec:
    text: str  # the question exactly as asked
    kind: TaskKind = "unknown"
    expression: str | None = None  # main expression, or "lhs = rhs" for solve / ode / identity
    equations: list[str] = field(default_factory=list)  # systems of equations
    variable: str | None = None
    variables: list[str] = field(default_factory=list)
    lower: str | None = None
    upper: str | None = None
    point: str | None = None
    order: int = 1
    matrix: list[list[str]] | None = None
    rhs_vector: list[str] | None = None
    linalg_op: str | None = None
    func: str | None = None  # ODE unknown, e.g. "y(x)"
    ics: dict[str, str] = field(default_factory=dict)
    domain: Literal["real", "complex"] = "complex"
    assumptions: dict[str, str] = field(default_factory=dict)
    form: Literal["simplify", "factor", "expand"] = "simplify"  # requested output form of a simplify task
    params: dict[str, Any] = field(default_factory=dict)  # kind-specific inputs (operation, numbers, distribution, ...)
    ambiguities: list[str] = field(default_factory=list)
    # Parse fidelity: numbers, differentials and meaning-changing words of the question that the parsed problem does
    # not use. Non-empty means the parse may describe a different problem, so no answer can be "verified".
    unaccounted: list[str] = field(default_factory=list)
    handled: set[str] = field(default_factory=set, repr=False)  # modifier words a parser consumed ("twice", "area")

    @property
    def parsed(self) -> bool:
        """True when the verifier can re-derive checks from the original problem."""
        if self.kind == "linalg":
            return self.matrix is not None
        if self.kind in PARAM_KINDS:
            return bool(self.params)
        return self.kind != "unknown" and bool(self.expression or self.equations)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("handled", None)
        return d


# Normalization ----------------------------------------------------------------------------------------------------

_UNICODE = {
    "−": "-", "–": "-", "—": "-", "×": "*", "·": "*", "⋅": "*", "÷": "/", "π": "pi", "∞": "oo", "≠": "!=", "√": "sqrt",
    "²": "^2", "³": "^3", "⁴": "^4", "⁵": "^5", "⁻¹": "^(-1)", "≤": "<=", "≥": ">=", "→": "->", "⟶": "->",
    "∫": r" \int", "∑": r" \sum", "θ": "theta", "α": "alpha", "β": "beta", "γ": "gamma", "λ": "lambda_",
    "μ": "mu", "ω": "omega", "φ": "phi", "σ": "sigma", "τ": "tau", "ε": "epsilon", "δ": "delta",
    "\u2009": " ", "\u00a0": " ", "’": "'", "′": "'", "″": "''",
}
_LATEX_FUNCS = (
    "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "sin", "cos", "tan", "cot", "sec", "csc", "exp", "log",
    "ln", "det",
)
_LATEX_SYMBOLS = {
    r"\pi": "pi", r"\infty": "oo", r"\cdot": "*", r"\times": "*", r"\div": "/", r"\to": "->", r"\rightarrow": "->",
    r"\hbar": "hbar", r"\neq": "!=", r"\leq": "<=", r"\geq": ">=", r"\ne": "!=", r"\le": "<=", r"\ge": ">=", r"\,": " ", r"\;": " ", r"\!": "", r"\quad": " ",
}
_LATEX_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ",
    "vartheta": "θ", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
    "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
_LATEX_GREEK_RE = re.compile(rf"\\({'|'.join(sorted(_LATEX_GREEK, key=len, reverse=True))})(?![A-Za-z])")
_FRAC_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_SQRT_N_RE = re.compile(r"\\sqrt\s*\[([^\]]*)\]\s*\{([^{}]*)\}")
_SQRT_RE = re.compile(r"\\sqrt\s*\{([^{}]*)\}")
_LATEX_GROUP = r"\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}"  # "{\frac{\pi}{2}}", "{2 \pi}"
_INT_BOUNDS_RE = re.compile(rf"\\int\s*_\s*(?:{_LATEX_GROUP}|([^{{}}\s^]+))\s*\^\s*(?:{_LATEX_GROUP}|([^{{}}\s]+))")
# "∫₀¹", "∫₀^{π/2}", "∫₋∞^∞", as integrals are copied from a page
_INT_INDEX_RE = re.compile(r"∫\s*([₋₊]?(?:[₀-₉]+|∞|[ₐ-ₜᵢ-ᵥ]))\s*(?=\^)|∫\s*([₋₊]?(?:[₀-₉]+|∞|[ₐ-ₜᵢ-ᵥ]))\s*([⁻⁺]?(?:[⁰¹²³⁴-⁹]+|∞|[ᴬ-ᵛⁿⁱ]))")
_LIM_RE = re.compile(r"\\?\blim\s*_\s*\{\s*([A-Za-z])\s*(?:\\to|->|\\rightarrow)\s*((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})+?)\s*\}")
_SUM_RE = re.compile(r"\\sum\s*_\s*\{\s*([A-Za-z])\s*=\s*([^{}]+?)\s*\}\s*\^\s*(?:\{([^{}]*)\}|([^{}\s]+))")
_DERIV_RE = re.compile(r"\\[dt]?frac\s*\{\s*d(?:\^\{?(\d)\}?)?\s*\}\s*\{\s*d\s*([A-Za-z])(?:\^\{?\d\}?)?\s*\}")
_ABS_RE = re.compile(r"\|([^|]+)\|")
_FACTORIAL_RE = re.compile(r"\b(\d+|[A-Za-z])!(?!=)")
# "2xy", "3ab^2", "xy^2": juxtaposed single-letter symbols that implicit multiplication would read as one name.
# Only runs of 2-3 letters glued to a digit or followed by "^" are split, so prose ("is", "2nd") is untouched.
_JUXTA_RE = re.compile(r"(?<=\d)([a-z]{2,3})\b(?!\s*\()|\b([a-z]{2,3})(?=\^)")
_NOT_PRODUCTS = frozenset({
    "st", "nd", "rd", "th", "pi", "oo", "ln", "dx", "dy", "dt", "dz", "mod", "deg", "inf", "max", "min", "exp", "log",
    "sin", "cos", "tan", "cot", "sec", "csc", "abs", "erf", "vi", "vf", "vo", "vx", "vy", "vz",
})


# UTF-8 bytes decoded as cp1252: "×" arrives as "Ã—", "−" as "âˆ’".
_MOJIBAKE_RE = re.compile(r"[ÃÂâ][\x80-\xbfŒ-™]")


def repair_mojibake(text: str) -> str:
    """Undo one round of UTF-8-read-as-cp1252; text that does not round-trip cleanly is returned unchanged."""
    if not _MOJIBAKE_RE.search(text):
        return text
    try:
        return text.encode("cp1252").decode("utf-8")
    except UnicodeError:
        return text


def _plain_index(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("−", "-")


def _absolute_value(m: re.Match[str]) -> str:
    before, after = m.string[: m.start()][-1:], m.string[m.end():][:1]
    return ("*" if re.match(r"[\w)\]]", before) else "") + f"Abs({m[1]})" + ("*" if re.match(r"[\w(|]", after) else "")


_SYSTEM_RE = re.compile(r"\\begin\s*\{(cases|aligned|align\*?|gathered|array)\}(?:\s*\{[lcr| ]*\})?(.*?)\\end\s*\{\1\}", re.S)


def _written_system(m: re.Match[str]) -> str:
    """The lines of a LaTeX system as "x + y = 3 ; x - y = 1". ValueError when a line is no equation, as in a function
    with branches: read on one line, two equations became the false one x + y = 3 x - y."""
    lines = [line.replace("&", " ").strip(" ,;.\n") for line in re.split(r"\\\\(?:\[[^\]]*\])?", m[2]) if line.strip()]
    if not lines or any(line.count("=") != 1 or re.search(r"[<>≤≥≠]|\\(?:[lg]eq?|neq?|text|quad)\b", line) for line in lines):
        raise ValueError(f"The lines of {{{m[1]}}} cannot be read as equations; write them one after the other, separated by commas.")
    return " " + " ; ".join(lines) + " "


_POWER_SIGN = r"(?:\s*(?:\^\s*(?:\d+|\{\s*\d+\s*\}|\(\s*\d+\s*\))|[²³⁴⁵]))"
_FUNCTION_NAMES = r"(?:arc)?(?:sin|cos|tan|cot|sec|csc)h?|ln|log10|log2|log|exp"
# "sin k x" and "sin θ r" can be one argument or a product, so they are not read; "sin x e^x" is clear.
_NEXT_FACTOR = rf"[ \t]+(?!e\s*\^)[A-Za-z{_GREEK_LETTERS}](?:[²³⁴⁵₀-₉]|\b(?!'))"
_FUNCTION_OF_GREEK_RE = re.compile(
    rf"(?<![A-Za-z])({_FUNCTION_NAMES})(?:({_POWER_SIGN})\s*|\s+)(\d*[{_GREEK_LETTERS}]\w*)({_POWER_SIGN}?)(?!\w|\s*[\^(]|{_NEXT_FACTOR})")


def _function_of_greek(m: re.Match[str]) -> str:
    """sin² θ as sin²(θ) and "sin ωt" as sin(ω*t). Two functions run together stay as they are, and unread."""
    if re.search(_FUNCTION_NAMES, m[3]):
        return m[0]
    return f"{m[1]}{m[2] or ''}({separate_greek(m[3])}{m[4]})"


def normalize_math_text(text: str) -> str:
    """LaTeX and Unicode math to the plain syntax safe_parse_expr reads; prose is left in place. ValueError when it is not
    clear how far a denominator or an exponent goes ("ω/2π")."""
    out = repair_mojibake(str(text or ""))
    out = _SYSTEM_RE.sub(_written_system, out)
    out = re.sub(r"\\(?:limits|nolimits|displaystyle|textstyle)(?![A-Za-z])", " ", out).replace(r"\qquad", r"\quad")
    out = re.sub(r"Σ(?=\s*_\s*\{\s*[A-Za-z]\s*=)", "∑", out)
    out = _INT_INDEX_RE.sub(lambda n: "∫_{" + _plain_index(n[1] or n[2]) + "}" + (f"^{{{_plain_index(n[3])}}} " if n[3] else ""), out)
    out = re.sub(r"(∫_\{[^{}]*\})\s*\^\s*(\d+π)(?=\s)", r"\1^{\2}", out)  # "∫₀^2π"
    if re.search(r"(?i)∫|\\int|integra", out):  # the differential of "2πrdr", which is no factor
        out = re.sub(r"([a-zα-ω])([\w²³]*)d\1(?=\s*(?:$|[,.?$]|from\b|between\b|over\b))", r"\1\2 d\1", out)
    out = re.sub(r"(\\(?!(?:arc)?(?:sin|cos|tan|cot|sec|csc)h?\b|ln\b|exp\b)[A-Za-z]+)(?=\\[A-Za-z])", r"\1 ", out)  # \cdot\pi
    out = _LATEX_GREEK_RE.sub(lambda m: _LATEX_GREEK[m[1]], re.sub(r"\\Delta\s+(?=[A-Za-z\\])", "Δ", out))
    out = re.sub(r"(\\[dt]?frac)\s*(\w)\s*(\w)(?![{])", r"\1{\2}{\3}", re.sub(r"\\sqrt\s*(\w)", r"\\sqrt{\1}", out))  # \frac12, \sqrt2
    # An index of a Greek letter as plain digits, or "μ₀I" became one name mu0I once μ was spelled out.
    out = re.sub(r"(?<=[α-ωΑ-Ω])[₀-₉]+", lambda m: unicodedata.normalize("NFKC", m[0]), separate_indexed(out))
    out = re.sub(rf"(?<![A-Za-z])((?:{_FUNCTION_NAMES}){_POWER_SIGN}?\s*\d*)ω\s+t\b", r"\1ωt", out)  # \sin \omega t
    out = _FUNCTION_OF_GREEK_RE.sub(_function_of_greek, out)
    # "ωt" is omega times t, not a symbol "omegat"
    out = separate_greek(re.sub(r"√\s*([A-Za-z0-9α-ωΑ-Ω.]+)", r"sqrt(\1)", re.sub(r"(?<=[\w)²³])√", "*√", out)))
    for a, b in _UNICODE.items():
        out = out.replace(a, b)
    out = re.sub(r"\$+|\\\(|\\\)|\\\[|\\\]", " ", out)
    # Typeset prose and spacing (a transcribed image or a pasted LaTeX question): "\text{ kg}" -> "kg", "\," -> " ".
    out = re.sub(r"\\(?:text|textrm|mathrm|mathsf|mathit|mbox)\s*\{([^{}]*)\}", r" \1 ", out)
    out = re.sub(r"\\[,;:! ]|~", " ", out)
    # Newton's dot notation for time derivatives: \ddot{x} -> x'', \dot{x} -> x'; also the Unicode forms (precomposed
    # x/y with dots, or a letter followed by a combining dot above U+0307 / diaeresis U+0308).
    for ch, rep in (("ẍ", "x''"), ("ẋ", "x'"), ("ẏ", "y'")):
        out = out.replace(ch, f" {rep}")
    out = re.sub("([A-Za-z])̈", r" \1''", out)
    out = re.sub("([A-Za-z])̇", r" \1'", out)
    out = re.sub(r"\\dddot\s*\{?\s*([A-Za-z])\s*\}?", r" \1'''", out)
    out = re.sub(r"\\ddot\s*\{?\s*([A-Za-z])\s*\}?", r" \1''", out)
    out = re.sub(r"\\dot\s*\{?\s*([A-Za-z])\s*\}?", r" \1'", out)
    out = _DERIV_RE.sub(lambda m: f" d^{m.group(1)}/d{m.group(2)}^{m.group(1)} " if m.group(1) else f" d/d{m.group(2)} ", out)
    out = re.sub(r"\\[lr]?vert\b|\\[lr]Vert\b|\\mid\b", "|", out)
    out = _INT_BOUNDS_RE.sub(lambda m: f" integrate from {m[1] or m[2]} to {m[3] or m[4]} of ", out)
    if re.search(r"\\int\s*[_^₀-₉ₐ-ₜ⁰¹²³⁴-⁹]", out):  # multiplied into the integrand, the limits of ∫₀¹ made it 0
        raise ValueError("The limits of the integral cannot be read; write it as \"integrate ... from a to b\".")
    out = _LIM_RE.sub(lambda m: f" limit as {m.group(1)} -> {m.group(2)} of ", out)
    out = _SUM_RE.sub(lambda m: f" sum for {m.group(1)} from {m.group(2)} to {m.group(3) or m.group(4)} of ", out)
    out = out.replace(r"\int", " integrate ").replace(r"\lim", " limit ").replace(r"\sum", " sum ")
    for _ in range(6):  # nested fractions resolve innermost first
        # "x^{2}" inside a fraction's braces ("\frac{4x^{2}}{...}") would keep _FRAC_RE from matching.
        new = re.sub(r"\^\s*\{([^{}]*)\}", r"^(\1)", out)
        new = _FRAC_RE.sub(r"((\1)/(\2))", new)
        new = _SQRT_N_RE.sub(r"root(\2, \1)", new)
        new = _SQRT_RE.sub(r"sqrt(\1)", new)
        if new == out:
            break
        out = new
    out = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\b", "", out)
    for a, b in sorted(_LATEX_SYMBOLS.items(), key=lambda kv: -len(kv[0])):
        out = out.replace(a, b)
    for fn in _LATEX_FUNCS:
        # "F_0\cos(" -> "F_0 cos(": the name must not fuse with the symbol before it.
        out = re.sub(rf"(?<=[\w)])\\{fn}\b", f" {fn}", out)
        out = re.sub(rf"\\{fn}\b", fn, out)
    out = re.sub(r"\\operatorname\{([^{}]*)\}", r"\1", out)
    out = re.sub(r"_\{(\w+)\}", r"_\1", out)  # x_{max} is one name
    out = re.sub(r"\\?\blog_(2|10)(?=[\s(])", r"log\1", out)
    out = out.replace("{", "(").replace("}", ")")
    for _ in range(3):  # |x - 3| -> Abs(x - 3), and x|x| -> x*Abs(x)
        new = _ABS_RE.sub(_absolute_value, out)
        if new == out:
            break
        out = new
    out = _FACTORIAL_RE.sub(r"factorial(\1)", out)
    out = _JUXTA_RE.sub(lambda m: m.group(0) if m.group(0) in _NOT_PRODUCTS or m.group(0) in _GREEK or re.fullmatch("d[a-z]", m.group(0)) else "*".join(m.group(0)), out)
    out = re.sub(r"(?<=\be\^\()(-?)([a-z]{2,3})(?=\))", lambda m: m[0] if m[2] in _NOT_PRODUCTS or m[2] in _GREEK else m[1] + "*".join(m[2]), out)  # e^(-ax)
    if re.search(r"\be\^\(\s*-?\s*i\b", out) and not re.search(r"\bi\s*(?:=|from\b|in\b)|\b(?:for|over|index)\s+i\b", out):
        out = re.sub(r"(?<![\w'])i(?![\w'])", "I", out)  # e^(iπ): the imaginary unit
    # sin x, cos 2x and sin^2 x -> sin(x), cos(2x) and sin^2(x) when no parenthesis follows the function name
    out = re.sub(
        rf"\b(sinh|cosh|tanh|coth|sech|csch|{_FUNCTION_NAMES})(?:(\^(?:\d+|\(\d+\)))\s*(?=[A-Za-z\s])|\s)\s*([0-9]*[A-Za-z](?:\^(?:[0-9]+|\([0-9]+\)))?)(?![\w^]|\s*\^|{_NEXT_FACTOR})",
        lambda m: f"{m[1]}{m[2] or ''}({m[3]})",
        out,
    )
    return re.sub(r"\s+", " ", out).strip()


# Question framing ---------------------------------------------------------------------------------------------------

# The header the pipeline writes before an attached image's transcription (tribos.vision.reader.image_context_block).
_ATTACHMENT_RE = re.compile(r"Attached image \d+ \([^)\n]*\), transcribed:[ \t]*", re.I)
# A source label, not part of the problem: "IMO 1960 Problem 2", "# Problem 5", "Exercise 3.4:", "Putnam 2019 A1.".
_LABEL = (
    r"(?:[A-Z][\w'&.\-]*\s+){0,4}(?:(?:1[89]|20)\d{2}\s*,?\s+)?"
    r"(?:(?:Problem|Question|Exercise|Example|Task|Q)\s*\.?\s*\d+[a-z]?(?:\.\d+)*|[AB][1-6])"
)
_LABEL_END = r"[ \t]*(?:[.:)](?:\*\*)?|\*\*[ \t]*[.:)]?)"  # "2.", "2:", "2.**", "2**", "2**:"
_LABEL_LINE_RE = re.compile(rf"^[ \t]*#{{0,6}}[ \t]*(?:\*\*)?{_LABEL}(?:{_LABEL_END})?[ \t]*$", re.M)
_LABEL_PREFIX_RE = re.compile(rf"^[ \t]*#{{0,6}}[ \t]*(?:\*\*)?{_LABEL}{_LABEL_END}[ \t]+(?=\S)", re.M)


def strip_question_framing(text: str) -> str:
    """The question without framing that is not part of the problem: attachment headers and source labels. Their
    numbers ("1960", "2", the image index) and words ("transcribed") would otherwise be read as part of the task."""
    out = _ATTACHMENT_RE.sub("", str(text or ""))
    out = _LABEL_LINE_RE.sub("", out)
    return _LABEL_PREFIX_RE.sub("", out)


# Expression extraction ----------------------------------------------------------------------------------------------

_GREEK = frozenset({
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa", "lambda_", "mu", "nu",
    "xi", "omicron", "rho", "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
})
_NUMBER_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6}
_WORD_INT = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def plausible_symbol(name: str) -> bool:
    """A free symbol a person would write (x, t, x1, x_0, theta) rather than an English word that implicit
    multiplication turned into a product of symbols ("roots of x" -> roots*of*x)."""
    if len(name) == 1 or re.sub(r"(?:\d{1,3}|_[A-Za-z0-9]{1,4})$", "", name).lower() in (*_GREEK, "lamda") or re.fullmatch("Delta[A-Za-z]", name):
        return True  # omega0, sigma_y and DeltaT too
    return bool(re.fullmatch(r"[A-Za-z](?:_?[A-Za-z0-9]{1,3})", name)) and bool(re.search(r"[0-9_]", name))


def _plausible(expr: sp.Basic) -> bool:
    syms = getattr(expr, "free_symbols", set())
    if isinstance(expr, sp.Basic) and expr.atoms(AppliedUndef):
        return False  # "Solve (x^2 - 1)" read as a function named Solve: a word glued to the math, not notation
    return all(plausible_symbol(getattr(s, "name", "")) for s in syms)


_MATH_WORDS = frozenset({
    "sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "log", "ln",
    "sqrt", "cbrt", "abs", "pi", "oo", "inf", "gamma", "erf", "floor", "ceiling", "factorial", "binomial", "root",
    "arcsin", "arccos", "arctan", "derivative", "integral", "sum", "eq", "max", "min", "sign",
})


def _wordy(token: str) -> bool:
    """A plain English word: never the first or last token of a mathematical span."""
    core = token.strip(".,;:?!()[]{}\"'")
    return len(core) >= 3 and core.isalpha() and core.lower() not in _MATH_WORDS and core not in _GREEK


def _try_parse(text: str, *, equation: bool) -> str | None:
    text = text.strip().strip(".,;:?!").strip()
    if not text or len(text) > 2000 or (equation and "=" not in text):
        return None
    if "\\" in text or re.search(r"(?:^|[\s(*+/-])[₀-₉⁰¹²³⁴-⁹]", text):
        return None  # LaTeX that was not read, or an index without its letter
    # Also where the word vanishes from the result: "of*ln(1+x)*at*0" is 0.
    if not all(name in SAFE_NAMES or name in _UNEVALUATED or plausible_symbol(name) for name in re.findall(r"[A-Za-z_]\w*", unicodedata.normalize("NFKC", text))):
        return None
    try:
        if equation:
            lhs, rhs, _ = safe_parse_equation(text)
            lhs_is_container = isinstance(lhs, (sp.Tuple, tuple, list))
            rhs_is_container = isinstance(rhs, (sp.Tuple, tuple, list))
            if lhs_is_container != rhs_is_container:
                return None
            if lhs_is_container and len(lhs) != len(rhs):
                return None
            ok = _plausible(lhs) and _plausible(rhs)
        else:
            if "=" in text.replace("==", "=").replace("<=", "").replace(">=", ""):
                return None
            if re.search(r"(?<![A-Za-z_])[fgh]\s*\(\s*[a-z]\s*\)", text):
                return None  # f(x) with no formula for it: not the product of f and x
            parsed = safe_parse_expr(text)
            if isinstance(parsed, type):
                return None  # "sin" without its argument
            if isinstance(parsed, (sp.core.relational.Relational, sp.logic.boolalg.BooleanAtom)):
                return None  # "a < b" is an inequality (its own task kind), never an expression to solve or simplify
            ok = _plausible(parsed)
    except (ValueError, TypeError, SyntaxError, sp.SympifyError):
        return None
    except Exception:  # noqa: BLE001 - sympy raises assorted errors on prose
        return None
    return text if ok else None


# A sentence ends at ., ?, ! or ; followed by space and a capital ("... - 2^3. Show every step"); a decimal point is
# never followed by a space, so "2.5 x" is not split.
_SENTENCE_END_RE = re.compile(r"(?<=[^\s.])[.?!;]\s+(?=[A-Z])")


def extract_math(text: str, *, equation: bool = False, max_trim: int = 10) -> str | None:
    """The longest span of text that parses as an expression (or an 'lhs = rhs' equation) with plausible
    symbols, found by trimming leading and trailing words. Each sentence is tried on its own first, so
    instructions written after the expression ("Show every step, simplify the fraction, ...") never push it
    beyond the trimming limit."""
    sentences = [s for s in _SENTENCE_END_RE.split(text) if s.strip()]
    if len(sentences) > 1:
        for sentence in sentences:
            got = _extract_span(sentence, equation=equation, max_trim=max_trim)
            if got is not None:
                return got
    return _extract_span(text, equation=equation, max_trim=max_trim)


_RELATION_AT_END = re.compile(r"(?:<=|>=|<|(?<!-)>|!=)$")
_RELATION_AT_START = re.compile(r"<=|>=|<(?!->)|>|!=")


_JOIN_AT_END = re.compile(r"[-+*/^]$|\\+$")
_JOIN_AT_START = re.compile(r"[+*/^]|-(?!>)|\\+$")
# "sin^2" of "sin^2 x", which is not x
_OPEN_FUNCTION = re.compile(rf"(?:^|[^A-Za-z])(?:{_FUNCTION_NAMES}|sqrt)(?:\^\S+|_\w+)?$")
_NAMED_SIDE = re.compile(r"(?:^|[A-Za-z]{2}[,:;]?\s+|[,:;.]\s+)[A-Za-z]\w*(?:\s*\([^()]*\))?\s*=$")  # "y =", "function f(x) ="


_SHORT_WORDS = frozenset({"a", "an", "as", "at", "be", "by", "do", "if", "in", "is", "it", "me", "my", "no", "of", "on", "or", "so", "to", "up", "us", "we"})


def _factor(word: str) -> bool:
    """A word of a formula that stands next to another without a sign: "xy" of "x^2 xy", "1/2" of "1/2 a t^2"."""
    core = word.strip(".,;:?!")
    return not _wordy(word) and (bool(re.search(r"[\w)][\^(/*]|\)$", core)) or (len(core) == 2 and core.isalpha() and core.lower() not in _SHORT_WORDS and not re.fullmatch("d[a-z]", core)))


def _cut_open(words: list[str], i: int, j: int) -> bool:
    """words[i:j] begins or ends in the middle of a longer expression: "+ y < 2" of "3x + y < 2" is another problem."""
    n = len(words)
    if i and (_OPEN_FUNCTION.search(words[i - 1]) or (_factor(words[i - 1]) and not re.search(r"[,;:.?!]$", words[i - 1]))):
        return True
    if j < n and (_factor(words[j]) or re.match(r"\([^()]*?(?:\s[-+]\s|[*/^\d])", " ".join(words[j:]))) and not re.search(r"[,;:.?!]$", words[j - 1]):
        return True
    return bool(
        (i and not _wordy(words[i - 1]) and (_JOIN_AT_END.search(words[i - 1]) or _JOIN_AT_START.match(words[i])))
        or (0 < j < n and not _wordy(words[j]) and (_JOIN_AT_END.search(words[j - 1]) or _JOIN_AT_START.match(words[j]))))


def _extract_span(text: str, *, equation: bool, max_trim: int) -> str | None:
    words = text.split()
    if not words:
        return None
    n = len(words)
    # Spans start and end on math-looking tokens only: "derive the main result" never reaches the parser.
    starts = [i for i in range(min(n, max_trim + 1)) if not _wordy(words[i])]
    ends = [j for j in range(n, max(0, n - max_trim - 1), -1) if not _wordy(words[j - 1])]
    for i in starts:
        for j in ends:
            if j <= i:
                break
            if (i and _RELATION_AT_END.search(words[i - 1])) or (j < n and _RELATION_AT_START.match(words[j])):
                continue  # "x^2 + 1" of "x^2 + 1 > 0" is one side of an inequality, not the problem
            if _cut_open(words, i, j):
                continue
            got = _try_parse(" ".join(words[i:j]), equation=equation)
            if got is not None:
                if not equation and ((j < n and words[j].startswith("=")) or (i and words[i - 1].endswith("=") and not _NAMED_SIDE.search(" ".join(words[:i])))):
                    return None  # one side of an equation: "y" of "y = sin(x)"
                return got
    return None


_STOP_RE = re.compile(
    r"\s(?:with respect to|w\.?r\.?t\.?|from|between|over|as|around|about|near|for|up to|to order|where|given|"
    r"subject to|on the interval|in the interval|if|when|and verify|and check|and show)\s",
    re.I,
)


def _head(text: str) -> str:
    """text up to the first clause keyword (bounds, variables, conditions follow it)."""
    m = _STOP_RE.search(" " + text + " ")
    return text[: max(0, m.start() - 1)] if m else text


def _strip_differential(text: str) -> tuple[str, str | None]:
    m = re.search(r"\s*(?:\*\s*)?\bd\s*([A-Za-z])\s*$", text)
    if m:
        return text[: m.start()], m.group(1)
    return text, None


def _explicit_variable(text: str) -> str | None:
    for pat in (
        r"with respect to\s+([A-Za-z])\b", r"\bw\.?r\.?t\.?\s+([A-Za-z])\b", r"\bd/d([A-Za-z])\b",
        r"\bfor\s+([A-Za-z])\b(?!\s*(?:=|from))", r"\bin\s+([A-Za-z])\b\s*$",
    ):
        m = re.search(pat, text, re.I)
        if m:
            return m.group(1)
    return None


def _pick_variable(source: str, explicit: str | None, spec: ProblemSpec) -> str | None:
    if explicit:
        return explicit
    try:
        if "=" in source:
            lhs, rhs, _ = safe_parse_equation(source)
            syms = sorted({s.name for s in lhs.free_symbols | rhs.free_symbols})
        else:
            syms = sorted(s.name for s in safe_parse_expr(source).free_symbols)
    except Exception:  # noqa: BLE001
        return None
    if len(syms) == 1:
        return syms[0]
    for pref in ("x", "t", "z", "n", "k"):
        if pref in syms:
            spec.ambiguities.append(f"several symbols ({', '.join(syms)}); took {pref} as the variable")
            return pref
    if syms:
        spec.ambiguities.append(f"several symbols ({', '.join(syms)}); took {syms[0]} as the variable")
        return syms[0]
    return None


# Where a value written in a sentence ends at the latest.
_POINT_END_RE = re.compile(
    r"\s+(?:of|from|for|up|to|with|where|when|and|if|is|are|in|on|by|using|order|through|then|as|such|having)\b|[,;:?=<>|{}\[\]]|\.(?!\d)", re.I)
_SIDE_RE = re.compile(r"(?P<value>.*?[\w)])(?P<gap>\s*)(?:\^\s*)?(?:(?P<side>[+-])|\(\s*(?P<bracket>[+-])\s*\))", re.S)
_TWO_NUMBERS_RE = re.compile(r"[\w.)]\s+[\d.]")  # "1 5" in "at 1 5 terms" would be read as the product


def _is_number(text: str) -> bool:
    """Whether the text is one number: pi/2, 2 pi, sqrt(2), 1e-3, -oo."""
    if _TWO_NUMBERS_RE.search(text) or "=" in text:
        return False
    if any(name not in SAFE_NAMES for name in re.findall(r"[A-Za-z_]\w*", text)):
        return False  # also where it vanishes: "0 sin(x)" is 0
    try:
        value = safe_parse_expr(text)
    except Exception:  # noqa: BLE001 - prose
        return False
    return isinstance(value, sp.Expr) and not value.free_symbols and bool(value.is_number) and not value.has(sp.nan, sp.zoo)


def _read_point(text: str, variable: str | None = None, *, sided: bool = False) -> tuple[str, int] | None:
    """The value written at the start of a text and where it ends: "pi/2", "2 pi", "-1/2", "sqrt(2)", "1e-3" or a letter for
    a parameter, and with `sided` "0+" or "0^-". None when it cannot be read to its end: "x -> pi/4" was read as pi, with the
    "/4" left over for the expression."""
    lead = len(text) - len(text.lstrip())
    words = re.match(r"(?i)(?:(plus|positive)|(minus|negative))\s+(?=inf)", text[lead:])
    lead += words.end() if words else 0
    end = _POINT_END_RE.search(text, lead)
    chunk = text[lead: end.start() if end else len(text)]
    stops = [m.start() for m in re.finditer(r"\s+", chunk)][:12] + [len(chunk)]

    def found(value: str, side: str, stop: int) -> tuple[str, int] | None:
        following = chunk[stop:].lstrip()
        if re.match(r"[-+*/^!%°]|deg", following):
            return None
        value = re.sub(r"(?i)\binf(?:inity)?\b", "oo", value.strip())
        value = f"-{value}" if words and words.group(2) else value.removeprefix("+").strip()
        return value + side, lead + stop

    for stop in reversed(stops):
        piece = re.sub(r"(?i)\binf(?:inity)?\b", "oo", chunk[:stop].strip())
        if _is_number(piece):
            return found(piece, "", stop)
        m = _SIDE_RE.fullmatch(piece) if sided else None
        if m and _is_number(m["value"]) and not (m["gap"] and chunk[stop:].strip()):
            return found(m["value"], m["side"] or m["bracket"], stop)
    piece = chunk[: stops[0]]
    m = _SIDE_RE.fullmatch(piece) if sided else None
    value, side = (m["value"], m["side"] or m["bracket"]) if m else (piece, "")
    try:
        parsed = safe_parse_expr(value)
    except Exception:  # noqa: BLE001
        return None
    names = {s.name for s in getattr(parsed, "free_symbols", ())}
    if not isinstance(parsed, sp.Expr) or not names or variable in names or not _plausible(parsed):
        return None
    return found(value, side, stops[0])


def _value_before(text: str) -> str | None:
    """The number at the end of a text, "-pi/2" in "on -pi/2 <= x": its longest reading, or None."""
    chunk = re.split(r"(?i)[,;:?=<>|\[\]]|\b(?:on|for|over|in|with|where|and|when|if|interval|domain|range|given|that)\b", text)[-1]
    words = chunk.split()
    for i in range(len(words)):
        if _is_number(" ".join(words[i:])):
            return None if i and re.search(r"[-+*/^(]$", words[i - 1]) else " ".join(words[i:])
    return None


_BRACKET_VALUE = r"((?:[^,\[\]()]|\([^()]*\))+?)"
# "for x in [0, 2*pi)", "on [0, 2pi]", "x ∈ (0, pi)", "over the interval [a, b]"
_BRACKET_INTERVAL_RE = re.compile(
    rf"\b(?:for\s+[a-z]\s+in|[a-z]\s*(?:in|∈)|on|over|in)\s+(?:the\s+)?(?:interval\s+)?([\[(])\s*{_BRACKET_VALUE}\s*,\s*{_BRACKET_VALUE}\s*([\])])")
# "0 <= x < 2*pi", "0 ≤ x ≤ π"
_CHAIN_RE = re.compile(r"(<=|≤|<)\s*([a-z])\s*(<=|≤|<)(?!->)")


def _chained_range(text: str) -> tuple[str, bool, bool, str, str, int] | None:
    """(low, low is open, high is open, high, variable, where it ends) of "0 <= x < 2*pi"; None when there is none, or a value
    of it cannot be read."""
    m = _CHAIN_RE.search(text)
    if not m:
        return None
    low, high = _value_before(text[: m.start()]), _read_point(text[m.end():])
    if low is None or high is None or not _is_number(high[0]):
        return None
    return low, m.group(1) == "<", m.group(3) == "<", high[0], m.group(2), m.end() + high[1]


def _interval_domain(low: str) -> str | None:
    """A stated finite interval for the unknown, as "[a, b)" text the solver reads; None when there is none."""
    m = _BRACKET_INTERVAL_RE.search(low)
    if m and _is_number(m.group(2)) and _is_number(m.group(3)) and "oo" not in m.group(2) + m.group(3):
        return f"{m.group(1)}{m.group(2).replace(' ', '*')}, {m.group(3).replace(' ', '*')}{m.group(4)}"
    chain = _chained_range(low)
    if chain is not None and "oo" not in chain[0] + chain[3]:
        return f"{'(' if chain[1] else '['}{chain[0]}, {chain[3]}{')' if chain[2] else ']'}"
    return None


def _domain_and_assumptions(low: str, spec: ProblemSpec) -> None:
    if re.search(r"\breals?\b|\bin r\b|\bover r\b|ℝ", low):
        spec.domain = "real"
    interval = _interval_domain(low)
    if interval is not None:
        spec.domain = interval  # type: ignore[assignment]  # a finite real interval, read by axiom_solve
        spec.handled.add("interval")
        return
    for m in re.finditer(r"\b([a-z])\s*>\s*0\b", low):
        spec.assumptions[m.group(1)] = "positive"
        spec.domain = "real"
    for m in re.finditer(r"\b([a-z])\s*>=\s*0\b", low):
        spec.assumptions.setdefault(m.group(1), "nonnegative")
    for m in re.finditer(r"\bnon[\s-]?negative\s+integers?\s+([a-z])\b", low):
        spec.assumptions[m.group(1)] = "nonnegative"
        spec.domain = "nonnegative_integer"
    for m in re.finditer(
        r"\b(?:declare|let|assume|given|for|with)\s+([a-z])\s+(?:to\s+be\s+|be\s+|is\s+|are\s+|as\s+|a\s+|an\s+)*"
        r"(?:a\s+|an\s+)?(non[\s-]?negative\s+integer|positive\s+integer|integer|natural(?:\s+number)?|real(?:\s+number)?)\b",
        low,
    ):
        var, dom_name = m.group(1), m.group(2)
        if "non" in dom_name:
            spec.assumptions[var] = "nonnegative_integer"
            spec.domain = "nonnegative_integer"
        elif "positive" in dom_name:
            spec.assumptions[var] = "positive_integer"
            spec.domain = "positive_integer"
        elif "integer" in dom_name or "natural" in dom_name:
            spec.assumptions[var] = "integer"
            if spec.domain == "complex":
                spec.domain = "integer"
        elif "real" in dom_name:
            spec.assumptions[var] = "real"
            if spec.domain == "complex":
                spec.domain = "real"
        if not spec.variable:
            spec.variable = var
    for m in re.finditer(r"\b([a-z])\s+(?:is|are|be)\s+(?:an?\s+)?non[\s-]?negative\s+integer", low):
        spec.assumptions[m.group(1)] = "nonnegative_integer"
        spec.domain = "nonnegative_integer"
        if not spec.variable:
            spec.variable = m.group(1)
    for m in re.finditer(r"\bpositive\s+integers?\s+([a-z])\b", low):
        spec.assumptions[m.group(1)] = "positive"
        spec.domain = "positive_integer"
    # "for positive x and y", "positive real numbers a, b"
    for m in re.finditer(r"\bpositive\s+(?:real\s+)?(?:numbers?\s+|values?\s+)?([a-z]\b(?:\s*(?:,|and)\s*[a-z]\b)*)", low):
        for name in re.findall(r"\b[a-z]\b", m.group(1)):
            spec.assumptions[name] = "positive"
    for m in re.finditer(r"\b([a-z])\s+(?:is|are)\s+(?:a\s+)?positive\b", low):
        spec.assumptions[m.group(1)] = "positive"
    for m in re.finditer(r"\b([a-z])\s+(?:is|are)\s+(?:an?\s+)?(?:integer|natural)", low):
        spec.assumptions[m.group(1)] = "integer"


# Task parsers ---------------------------------------------------------------------------------------------------

def _parse_matrix(text: str) -> list[list[str]] | None:
    m = re.search(r"\[\s*\[.*?\]\s*\]", text, re.S)
    if m:
        rows = re.findall(r"\[([^\[\]]*)\]", m.group(0))
        out = [[c.strip() for c in row.split(",") if c.strip()] for row in rows]
        if out and all(len(r) == len(out[0]) and r for r in out):
            return out
    m = re.search(r"\[([^\[\]]+;[^\[\]]+)\]", text)  # MATLAB style [1 2; 3 4]
    if m:
        out = [[c for c in re.split(r"[\s,]+", row.strip()) if c] for row in m.group(1).split(";")]
        if out and all(len(r) == len(out[0]) and r for r in out):
            return out
    return None


def _parse_linalg(text: str, low: str, spec: ProblemSpec) -> bool:
    matrix = _parse_matrix(text)
    if matrix is None:
        return False
    spec.kind, spec.matrix = "linalg", matrix
    table = (
        ("charpoly", r"characteristic polynomial"), ("eigen", r"eigen"), ("det", r"determinant|\bdet\b"),
        ("inv", r"inverse|invert"), ("svd", r"singular value|\bsvd\b"), ("nullspace", r"null ?space|kernel"),
        ("rref", r"row.?reduc|echelon|\brref\b|\brank\b"), ("solve", r"\bsolve\b|\bax\s*=\s*b\b"),
    )
    spec.linalg_op = next((op for op, pat in table if re.search(pat, low)), None)
    if spec.linalg_op == "solve" or re.search(r"\bb\s*=\s*\[", low):
        vec = re.search(r"\bb\s*=\s*\[([^\[\]]+)\]", text) or re.search(r"\]\s*\]\s*[^\[]*\[([^\[\]]+)\]", text)
        if vec:
            spec.linalg_op = "solve"
            spec.rhs_vector = [c.strip() for c in re.split(r"[,\s]+", vec.group(1)) if c.strip()]
    others = re.findall(r"\btrace\b|\btranspos\w+|\bmultipl\w+|\bproduct\b|\btimes\b|\badd\b|\bsubtract\b|\bnorm\b|\bpower\b|\badj\w+|\bcofactors?\b|"
                        r"\bexponential\b|\bsum\b|\bdifference\b|\bcommutator\b|\bcondition number\b|\bdiagonali[sz]\w+|\bdecompos\w+|\bfactori[sz]\w+", low)
    written = re.search(r"\[\s*\[.*?\]\s*\]", text, re.S)
    rest = text[: written.start()] + " @ " + text[written.end():] if written else ""
    if "[[" in re.sub(r"\[\s+(?=\[)", "[", rest) or re.search(r"@\s*(?:\^|\*\*)|\d\s*\*?\s*@", rest):
        others.append("the other matrix, the factor or the power")
    if spec.linalg_op is None:
        if others:
            return False  # the trace of a matrix was answered with its eigenvalues
        spec.linalg_op = "eigen"
        spec.ambiguities.append("no matrix operation named; computed eigenvalues and eigenvectors")
        others = ["matrix operation"]
    spec.unaccounted.extend(others)
    return True


def _parse_ode(text: str, low: str, spec: ProblemSpec) -> bool:
    # Leibniz notation names the unknown and the independent variable: dT/dt -> T' with t as the variable
    named: list[tuple[str, str]] = []
    t = _engine.leibniz_to_primes(text, named)
    if len({v for _, v in named}) > 1:
        return False
    # "2x''(t)": a coefficient written against the unknown leaves no word boundary before it.
    # The unknown is one letter or a Greek name ("theta'' + 0.5 theta' + 9.8 sin(theta) = 0", the pendulum); read as
    # one letter, "theta''" was the unknown "a".
    unknown = "|".join([re.escape(named[0][0])] if named else [_GREEK_UNKNOWN, "[a-z]"])
    fm = re.search(rf"(?<![A-Za-z_])({unknown})('+)\s*(?:\(\s*([a-z])\s*\))?", t)
    if not fm or ("=" not in t and "differential" not in low):
        return False
    fname = fm.group(1)
    # x(t) is the usual physics notation: an unknown named x with no stated variable depends on t, never on itself.
    var = fm.group(3) or (named[0][1] if named else None) or (
        "t" if re.search(r"\bt\b|\([^()=]*[A-Za-z]t\)", t) or fname == "x" or len(fname) > 1 else "x"
    )
    # "from (1, 0)", "starting at x = 1, x' = 0": where it starts, and no part of the equation.
    orders = unknowns(t)
    start, said = stated_start(t, orders)
    for phrase in said:
        t = t.replace(phrase, ", ", 1)
    # "from x(0) = 2", "starting at x(0) = 2", "for x(0) = 2": the word before a condition ends the equation. ("at" may
    # already be read as a product.)
    t = re.sub(rf"\s(?:(?:start|begin|releas)\w*\s+)?(?:from|at|a\*t|for|when|if|using|under)\s+(?=(?:{'|'.join(map(re.escape, orders))})'*\s*\(\s*[-+0-9.]+\s*\)\s*=)", ", ", t)
    if len(orders) > 1:
        start = {}  # a system: this is one equation of it
    pieces = re.split(r"[,;\n]|\band\b|\bwith\b|\bgiven\b|\bwhere\b|\bsubject to\b|"
                      r"(?i:\b(?:initial|boundary)\s+(?:conditions?|values?)\s*:)", t)
    main = None
    params: dict[str, str] = {}
    for piece in pieces:
        p = piece.strip()
        # "Initial conditions: x(0)=0.1 m" -> "x(0)=0.1 m": a label before a condition is not part of it.
        p = re.sub(r"^(?:initial|boundary)\s+(?:conditions?|values?)\s*:?\s*", "", p, flags=re.I)
        ic = re.fullmatch(rf"{fname}('*)\s*\(\s*([-+0-9.]+|pi)\s*\)\s*=\s*(.+)", p)
        if ic:
            # "x'(0) = 0 up to t = 100": the run's length is not part of the condition.
            given_value = re.sub(r"\s+(?:up\s+to|until|till|to|for|over|from|on|in)\b.*$", "", ic.group(3))
            # "x(0) = 0.1 m": the value, without its unit (a unit read as a symbol would change the condition).
            number = (re.match(rf"\s*({_NUM_VALUE})\b(?:\s*[A-Za-z][A-Za-z/*^\d\s.]*)?\s*\.?\s*$", given_value)
                      # "0 m/s. Tasks: ...": a leading number followed by its unit and the next sentence.
                      or re.match(rf"\s*({_NUM_VALUE})(?=\s*(?:[A-Za-z]+(?:/[A-Za-z]+)*)?\s*(?:[.;]\s|$))", given_value))
            val = number.group(1) if number else (extract_math(given_value) or given_value.strip(" ."))
            spec.ics[f"{fname}{ic.group(1)}({ic.group(2)})"] = val
            continue
        # "m = 2 kg", "omega = 4 rad/s": a given parameter value, substituted into the equation below.
        given = re.fullmatch(rf"([A-Za-z][A-Za-z0-9_]{{0,7}})\s*=\s*({_NUM_VALUE})(?:\s*[A-Za-z][A-Za-z/*^\d\s.]*)?\.?", p)
        if given and given.group(1) not in (fname, var):
            params[given.group(1)] = given.group(2)
            continue
        # "an uncertain damping c ~ Normal(0.4, 0.05)": the nominal value of an uncertain parameter is its mean.
        # (the "~" may already be gone: normalisation drops it, leaving "damping c Normal(0.4, 0.05)")
        uncertain = re.search(rf"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]{{0,7}})\s*~?\s*(?i:normal|gaussian)\s*\(\s*({_NUM_VALUE})", p)
        if uncertain and uncertain.group(1) not in (fname, var):
            params.setdefault(uncertain.group(1), uncertain.group(2))
            spec.assumptions[f"{uncertain.group(1)} nominal"] = (
                f"the mean {uncertain.group(2)} of the stated distribution")
            continue
        if main is None and re.search(rf"(?<![A-Za-z_]){fname}'", p):
            words = re.sub(r"^.*?\b(?:solve|equation|ode)\b:?", "", p, flags=re.I).strip()
            main = words or p
    if main is None:
        return False
    for condition, value in start.items():
        spec.ics.setdefault(condition, value)
    main = re.sub(r"^(?:the\s+)?(?:differential\s+)?(?:equation\s+)?", "", main.strip(), flags=re.I)
    # Prose before the equation ("Investigate a forced damped system governed by m x'' + ...") is not part of it.
    main = re.sub(r"^.*?\b(?:governed|given|described|modell?ed|defined)\s+by\b:?", "", main, flags=re.I).strip()
    # A sentence before the equation ("... in the attached image. Attached image 1 (q.png), transcribed: m x'' + ...")
    # ends at its last ". " / ": " before the "=" (a decimal point is never followed by a space).
    breaks = [m.end() for m in re.finditer(r"[.:?!]\s+", main[: main.find("=")] if "=" in main else main)]
    if breaks:
        main = main[breaks[-1]:]
    while re.match(r"^(?:(?i:an?)|[A-Za-z][A-Za-z\-]+)\s+(?=\S)", main) and not re.match(rf"^{fname}'", main):
        lead = re.match(r"^(\S+)\s+", main)
        # "a damped harmonic oscillator x'' + ...": "a" before a word is the article, not the coefficient of "a x''".
        article = lead is not None and lead.group(1).lower() in ("a", "an") and re.match(
            r"^an?\s+[A-Za-z][A-Za-z\-]{2,}\b(?!\s*['(])", main, flags=re.I)
        if lead is None or (not article and (lead.group(1) in params or _plausible_coefficient(lead.group(1)))):
            break
        main = main[lead.end():]
    for name in params:
        # "kx" is k times x: split a parameter name from the unknown it multiplies, then substitute the value.
        main = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?={fname}(?:\b|'|\())", f"{name} ", main)
    with_names = main  # the equation in the question's own symbols, for a simulation whose parameters can be changed
    for name, value in params.items():
        main = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", f"({value})", main)
    if params:
        spec.handled.update(params)
        spec.params = {"given_values": dict(params)}  # recorded for the reader and the fidelity check
        spec.params["with_names"] = (with_names if "=" in with_names else with_names + " = 0").strip(" .")
    if "=" not in main:
        main = main + " = 0"
    spec.kind, spec.func, spec.variable = "ode", f"{fname}({var})", var
    spec.expression = main.strip(" .")
    return True


_NUM_VALUE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_GREEK_UNKNOWN = r"(?:theta|phi|varphi|psi|chi|rho|omega|eta|xi|zeta|alpha|beta|gamma|sigma|tau|mu|nu|lambda)"


def _plausible_coefficient(token: str) -> bool:
    """A leading token that starts the equation rather than the prose before it ("m", "2", "F0", "omega")."""
    return len(token) <= 2 or bool(re.match(r"^[A-Za-z]\d|^\d|^(?:omega|alpha|beta|gamma|zeta|lambda_|mu|tau|theta)$", token))


def _parse_identity(text: str, low: str, spec: ProblemSpec) -> bool:
    # "For which x is x^3 = 8?" and "find x such that ..." ask for solutions, not about an identity.
    if re.search(r"\bfor (?:which|what)\b|\bwhat values?\b|\bfind\b|\bsolve\b|\broots?\b|\bsolutions?\b", low):
        return False
    m = re.search(r"\b(?:prove|show|verify|check|confirm|is it true|determine whether|is)\b(?:\s+(?:that|whether|if))?\s+(.+)", text, re.I)
    if not m or "=" not in m.group(1):
        return False
    body = re.sub(r"\s*\b(?:for|where|when|whenever|if|holds|is an identity|an identity|is true|identically)\b.*$", "", m.group(1), flags=re.I)
    claim = re.fullmatch(r"\s*d\s*(?:\^?\s*([2-9]))?\s*/\s*d([a-z])\s*(?:\^?\s*([2-9]))?\s+([^=]+)=([^=]+?)[\s.?]*", body)
    if claim and claim[1] == claim[3]:  # "d/dx sin(x) = cos(x)": the derivative itself is one side
        body = f"diff({claim[4].strip()}, {claim[2]}, {claim[1] or 1}) = {claim[5]}"
    eq = extract_math(body, equation=True)
    if eq is None:
        return False
    spec.kind, spec.expression = "identity", eq
    if "Abs(" in eq and spec.domain == "complex" and not re.search(r"\bcomplex\b", low):
        for name in sorted({s.name for side in safe_parse_equation(eq)[:2] for s in side.free_symbols}):
            spec.assumptions.setdefault(name, "real")
        spec.domain = "real"
        spec.ambiguities.append("absolute values: checked for real numbers")
    return True


def _parse_limit(text: str, low: str, spec: ProblemSpec) -> bool:
    if not re.search(r"\blim(?:it)?\b", low):
        return False
    for m in re.finditer(rf"(?i)(?<![A-Za-z])({_GREEK_UNKNOWN}|[a-z])\s*(?:->|tends to|approaches|goes to|to\b)\s*", text):
        read = _read_point(text[m.end():], m.group(1), sided=True)
        if read is not None:
            break
    else:
        return False
    spec.variable = m.group(1)
    pt, end = read[0], m.end() + read[1]
    side = re.match(r"(?i)\s*,?\s*from\s+(?:the\s+)?(?:(right|above|positive side)|(left|below|negative side))\b(?:\s+side\b)?", text[end:])
    if side:
        end += side.end()
        pt = pt.rstrip("+-") + ("+" if side.group(1) else "-")
    elif pt[-1] not in "+-":
        named = {w for w in ("right", "left") if re.search(rf"\b{w}[- ]hand(?:ed)?\s+limit", low)}
        pt += "" if len(named) != 1 else "+" if "right" in named else "-"
    spec.point = pt
    rest = (text[: m.start()] + " " + text[end:]).strip()
    rest = re.sub(r"(?i)\b(?:find|compute|evaluate|calculate|what is|determine)\b|\b(?:(?:left|right)[- ]hand(?:ed)?\s+)?lim(?:it)?\b|\bas\b|\bof\b|\bthe\b", " ", rest)
    expr = extract_math(rest)
    if expr is None:
        return False
    spec.kind, spec.expression = "limit", expr
    return True


def _parse_series(text: str, low: str, spec: ProblemSpec) -> bool:
    if not re.search(r"taylor|maclaurin|power series|series expansion|\bseries\b|expand .* (?:around|about|near|at)", low):
        return False
    if re.search(r"\bsum\b", low) and not re.search(r"taylor|maclaurin|power series|expan", low):
        return False  # "the sum of the series 1/n^2" is a number
    center = None
    for m in re.finditer(r"(?i)\b(?:around|about|near|at|centered\s+(?:at|on)|centred\s+(?:at|on))\s+(?:the\s+point\s+)?(?:([a-z])\s*=\s*)?", text):
        read = _read_point(text[m.end():])
        if read is not None:
            center = (read[0], m.group(1))
            break
        if m.group(1) or re.match(r"[-+(\d]|(?:pi|sqrt|exp|ln|log)\b", text[m.end():]):
            return False  # a point that cannot be read is not the point 0
    spec.point = center[0] if center else "0"
    if not center and "maclaurin" not in low:
        spec.ambiguities.append("no expansion point given; expanded about 0")
    low = re.sub(r"\b(\d+)(?:st|nd|rd|th)[\s-]+(order|degree)\b", r"\2 \1", low)
    om = re.search(r"(?:order|degree)\s*(\d+)|(\d+)\s*terms|up to\s+[a-z]\s*\^\s*(\d+)", low)
    if om:
        if om.group(3):
            spec.order = int(om.group(3)) + 1
        elif om.group(2):
            spec.order = int(om.group(2))
        else:
            spec.order = int(om.group(1)) + 1
            spec.ambiguities.append(f"read 'order {om.group(1)}' as terms through power {om.group(1)}")
    elif worded := re.search(rf"\b({'|'.join(_NUMBER_WORDS)})[ -](?:order|degree)\b", low):
        spec.order = _NUMBER_WORDS[worded.group(1)] + 1
    else:
        spec.order = 6
    body = re.sub(r"(?i)^.*?\b(?:series|expansion|expand|(?:taylor|maclaurin) polynomial)\b(?:\s+(?:of|for)\b(?!\s+(?:order|degree)\b))?", "", text)
    body = re.sub(r"(?i)^\s*(?:up\s+to\s+|to\s+|of\s+)?(?:order|degree)\s+\d+\s*(?:of|for)\b", " ", body)
    body = re.sub(r"(?i)\b(?:around|about|near|at|centered|centred|up to|to order|of order|order|degree)\b.*$", "", body)
    expr = extract_math(body)
    if expr is None:
        return False
    spec.kind, spec.expression = "series", expr
    spec.variable = _pick_variable(expr, (center[1] if center else None) or _explicit_variable(text), spec)
    return True


def _bounds(text: str) -> tuple[str | None, str | None]:
    for pat in (
        r"\bfrom\s+([a-z]\s*=\s*)?(.+?)\s+to\s+(.+?)(?=\s+(?:of|with|dx|dt|for|and)\b|[,.?]?\s*$)",
        r"\bbetween\s+(.+?)\s+and\s+(.+?)(?=\s+(?:of|with|for)\b|[,.?]?\s*$)",
        r"\bover\s+\[\s*([^,\]]+)\s*,\s*([^\]]+)\]",
    ):
        m = re.search(pat, text, re.I)
        if m:
            g = [x for x in m.groups() if x is not None and not re.fullmatch(r"[a-z]\s*=\s*", x)]
            lo, hi = g[-2].strip(" ,."), g[-1].strip(" ,.")
            lo = {"infinity": "oo", "inf": "oo", "-infinity": "-oo", "-inf": "-oo"}.get(lo.lower(), lo)
            hi = {"infinity": "oo", "inf": "oo", "-infinity": "-oo", "-inf": "-oo"}.get(hi.lower(), hi)
            return lo, hi
    return None, None


def _average_value(text: str, low: str, spec: ProblemSpec) -> bool:
    """The average value of a function on [a, b]: its integral divided by b - a."""
    m = _AVERAGE_VALUE_RE.search(low)
    if not m:
        return False
    body = text[m.end():]
    if interval := _BRACKET_INTERVAL_RE.search(body):
        lower, upper, body = interval.group(2), interval.group(3), body[: interval.start()]
    elif chain := _chained_range(body):
        lower, upper, body = chain[0], chain[3], _head(body)
    else:
        (lower, upper), body = _bounds(body), _head(body)
    expr = extract_math(_strip_function_prefix(body).strip(" ,.?"))
    if expr is None or lower is None or upper is None or not _is_number(lower) or not _is_number(upper) or "oo" in lower + upper:
        return False
    spec.kind, spec.expression, spec.lower, spec.upper = "integrate", f"({expr})/(({upper}) - ({lower}))", lower, upper
    spec.variable = _pick_variable(expr, None, spec)
    spec.ambiguities.append("average value computed as the integral divided by the length of the interval")
    spec.handled.update({"average", "mean value"})
    return True


_AVERAGE_VALUE_RE = re.compile(r"\b(?:average|mean)(?:\s+value)?\s+of\b")


def _parse_integral(text: str, low: str, spec: ProblemSpec) -> bool:
    if _average_value(text, low, spec):
        return True
    area = re.search(r"\barea (?:under|beneath|below)\b(?:\s+the\s+(?:curve|graph))?(?:\s+of)?", low)
    if not (area or re.search(r"\bintegra(?:te|l)\b|antiderivative|\bprimitive\b", low)):
        return False
    spec.lower, spec.upper = _bounds(text)
    if area:
        if spec.lower is None:
            return False
        spec.handled.add("area")
        spec.ambiguities.append("area computed as the definite integral (equal to the geometric area where the curve is above the axis)")
        body = text[area.end():]
        body = re.sub(r"^\s*(?:y|f\s*\(\s*[a-z]\s*\))\s*=", "", body)  # "y = x^3", "f(x) = ..."
    else:
        body = re.sub(r"(?i)^.*?\b(?:integrate|integral|antiderivative|primitive)\b(?:\s+of)?", "", text)
    body = re.sub(r"(?i)\bfrom\b.*?\bof\b", " ", body)  # "from 0 to 1 of f" (LaTeX-normalized form)
    body, dvar = _strip_differential(_head(body).strip(" ,.?"))
    expr = extract_math(_NAMED_FUNCTION_RE.sub("", body))
    if expr is None:
        return False
    spec.kind, spec.expression = "integrate", expr
    spec.variable = _pick_variable(expr, dvar or _explicit_variable(text), spec)
    return True


# "f(x) = ..." and "the function y = ..."
_NAMED_FUNCTION_RE = re.compile(r"(?i)^\s*(?:the\s+)?(?:function\s+|curve\s+)?[a-z]\s*(?:\(\s*[a-z]\s*\)\s*)?=(?!=)")


def _parse_derivative(text: str, low: str, spec: ProblemSpec) -> bool:
    m = re.search(r"\bd\^?(\d)?\s*/\s*d([a-z])\^?(\d)?", text)
    if not (m or re.search(r"\bderivative\b|\bdifferentiate\b|\bderive\b", low)):
        return False
    order = 1
    for word, n in _NUMBER_WORDS.items():
        if re.search(rf"\b{word}\s+(?:order\s+)?derivative", low):
            order = n
    times = re.search(r"\b(twice|thrice|(\d+|two|three|four|five|six)\s+times)\b", low)
    if times:
        order = {"twice": 2, "thrice": 3}.get(times.group(1)) or _WORD_INT.get(times.group(2), 0) or int(times.group(2))
        spec.handled.update({times.group(1), "times"})
    if m and (m.group(1) or m.group(3)):
        order = int(m.group(1) or m.group(3))
    on = re.search(r"\b(\d+)(?:st|nd|rd|th)\s+(?:order\s+)?derivative", low)
    if on:
        order = int(on.group(1))
    spec.order = order
    body = text[m.end():] if m else re.sub(r"(?i)^.*?\b(?:derivative|differentiate|derive)\b(?:\s+of)?", "", text)
    body = re.sub(r"(?i)\s*\b(?:twice|thrice|(?:\d+|two|three|four|five|six)\s+times)\b", "", body)
    body = re.sub(r"(?i)(?<=\S)\s+at\s.*$", "", _head(body))  # with it, "x" of "at x = 0" was differentiated in place of an unread formula
    body = _NAMED_FUNCTION_RE.sub("", body.strip(" ,.?"))
    expr = extract_math(body)
    if expr is None:
        return False
    spec.kind, spec.expression = "differentiate", expr
    spec.variable = _pick_variable(expr, (m.group(2) if m else None) or _explicit_variable(text), spec)
    return True


# "Does the sum of 1/n converge?" asks for no value.
_CONVERGENCE_RE = re.compile(r"\bconverge\w*|\bdiverge(?:s|nt)?\b")
_ASKS_VALUE_RE = re.compile(r"\b(?:find|compute|evaluate|calculate|what is|determine)\s+(?:its|the)\s+(?:sum|value|limit|integral)\b|\bwhat\b[^?]*\bconverges?\s+to\b")


def _parse_sum(text: str, low: str, spec: ProblemSpec) -> bool:
    if not re.search(r"\bsum\b|\bsummation\b|\bseries\b", low):
        return False
    # A bound that goes on ("2*n", "n^2", "n/2") is not read in part.
    m = re.search(r"\b(?:for\s+)?([a-z])\s*(?:=|from)\s*([-+]?\w+)\s*(?:to|\.\.)\s*([-+]?\w+)(?![\w(]|\s*[-+*/^!]|\.\d)", text, re.I)
    if not m:
        return False
    var, lo, hi = m.group(1), m.group(2), m.group(3)
    hi = {"infinity": "oo", "inf": "oo"}.get(hi.lower(), hi)
    rest = (text[: m.start()] + " " + text[m.end():])
    rest = re.sub(r"(?i)\b(?:find|compute|evaluate|calculate|what is|the|sum|summation|of|from|for)\b", " ", rest)
    expr = extract_math(rest)
    if expr is None:
        return False
    spec.kind, spec.expression, spec.variable, spec.lower, spec.upper = "sum", expr, var, lo, hi
    return True


def _split_clauses(text: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "([{":
            depth += 1
            current.append(ch)
            i += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
            current.append(ch)
            i += 1
        elif depth == 0 and ch in ";,":
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current = []
            i += 1
        elif depth == 0 and text[i : i + 5].lower() == " and ":
            part = "".join(current).strip()
            if part:
                parts.append(part)
            current = []
            i += 5
        else:
            current.append(ch)
            i += 1
    if current:
        part = "".join(current).strip()
        if part:
            parts.append(part)
    return parts


def _whole_equation(text: str) -> bool:
    """Whether the text is one equation in names of any length, without prose around it."""
    if text.count("=") != 1 or re.search(r"[<>:?]|[A-Za-z0-9_)]\s+[A-Za-z(]", text.strip()):
        return False
    try:
        safe_parse_equation(text)
    except Exception:  # noqa: BLE001
        return False
    return True


def _rearranged_formula(text: str) -> tuple[str, str] | None:
    """(formula, quantity) of "solve sigma = E*eps for eps". The rules for one-letter names cut such a formula at a word
    and solved sigma = 0."""
    m = re.fullmatch(r"(?is)\s*(?:please\s+)?(?:solve|rearrange)\s*:?\s*(?:the\s+(?:equation|formula)\s+)?([^=<>,;:?]+=[^=<>,;:?]+?)\s+for\s+([a-z]\w*)\s*[.?]?\s*", text)
    if m is None or m[2] not in re.findall(r"[A-Za-z_]\w*", m[1]) or not _whole_equation(m[1]):
        return None
    return m[1].strip(), m[2]


def _absolute_values_are_real(spec: ProblemSpec) -> None:
    if "Abs(" in str(spec.expression) and spec.domain == "complex":
        spec.domain = "real"
        spec.ambiguities.append("absolute values: solved over the real numbers")


def _is_symbol_of(name: str, equation: str) -> bool:
    try:
        if "=" not in equation:
            return name in {s.name for s in safe_parse_expr(equation).free_symbols}
        lhs, rhs, _ = safe_parse_equation(equation)
    except Exception:  # noqa: BLE001 - the solver says what is wrong with it
        return True
    # E and I may be read as constants here although the solver takes them as the quantities they are
    return name in {s.name for s in lhs.free_symbols | rhs.free_symbols} or (name in ("E", "I") and bool(re.search(rf"\b{name}\b", equation)))


_CONSTRAINT_RE = re.compile(
    r"(?:,|\b(?:for|with|where|given|if|when|and|assuming|assume|let|suppose|all|real|positive|values?\s+of)\s)\s*[a-z]\s*(?:<=|>=|!=|<|>)\s*[-+]?[\w./]+")


def _unread_inequality(text: str, low: str) -> bool:
    """Whether the text asks for an inequality that was not read as one. Its sides are not an equation: "x^2 + 1 > 0" was
    answered with the roots of x^2 + 1."""
    left = text.replace("->", " ").replace("=>", " ")
    chain = _chained_range(left)
    if chain is not None:
        left = left[: _CHAIN_RE.search(left).start()] + left[chain[5]:]  # type: ignore[union-attr]
    if "=" in re.sub(r"<=|>=|!=", "", left):  # an equation, and what is known of its unknowns
        left = _one_sided_bounds(left)[1]
        left = re.sub(r"\b[a-z]\s*(?:<=|>=|!=|<|>)\s*[-+]?[\w./]+", " ", left)
    else:
        left = _CONSTRAINT_RE.sub(" ", left)
    return bool(re.search(r"<|>|!=", left)) or ("inequalit" in low and "=" not in re.sub(r"<=|>=|!=", "", text))


# "x is greater than 2" as "x > 2", the longer wordings first
_BOUND_WORDS = (
    (r"(?:greater|larger|bigger|more)\s+than\s+or\s+equal\s+to|at\s+least|not\s+(?:less|smaller)\s+than|no\s+(?:less|smaller)\s+than", ">="),
    (r"(?:less|smaller)\s+than\s+or\s+equal\s+to|at\s+most|not\s+(?:greater|larger|more)\s+than|no\s+(?:greater|larger|more)\s+than", "<="),
    (r"(?:strictly\s+)?(?:greater|larger|bigger|more)\s+than|above", ">"), (r"(?:strictly\s+)?(?:less|smaller)\s+than|below", "<"),
    (r"not\s+equal\s+to|different\s+from", "!="),
)
_SIGN_WORDS = ((r"(?:non-?\s?|not\s+)negative", ">="), (r"negative", "<"), (r"positive", ">"), (r"non-?\s?zero|not\s+zero", "!="))
_BEFORE_BOUND = re.compile(
    r"(?:^|[,;(]|\b(?:for|with|where|given|if|when|and|but|assuming|assume|let|suppose|that|all|real|values?|of|numbers?|integers?|over|in|on|to)\s)\s*$", re.I)


def _worded_bounds(text: str) -> str:
    text = re.sub(r"(?i)\b(for|with|where|and)\s+(?:a\s+)?negative\s+(?:real\s+)?([a-z])\b", r"\1 \2 < 0", text)
    for words, sign in _BOUND_WORDS:
        text = re.sub(rf"(?i)(?<![\w)])([a-z])\s+(?:(?:is|are|be|being)\s+)?(?:{words})\s+(?=\S)", rf"\1 {sign} ", text)
    for words, sign in _SIGN_WORDS:  # "x is negative", "x negative", but not "a negative number"
        text = re.sub(rf"(?i)(?<![\w)])((?!a\s+(?:an?\s+)?(?:{words}))[a-z])\s+(?:(?:is|are|be|must\s+be)\s+)?(?:an?\s+)?(?:{words})\b(?!\s*(?:integer|whole))(?:\s+(?:real\s+)?numbers?\b)?", rf"\1 {sign} 0", text)
    return text


def _one_sided_bounds(text: str) -> tuple[list[tuple[str, str, str]], str]:
    """The conditions such as "for x > 2" and "2 < x", as (letter, sign, value), and the text without them. The value is
    "" when it cannot be read."""
    if _chained_range(text) is not None:
        chain = _CHAIN_RE.search(text)
        text = text[: chain.start()] + " " * (chain.end() - chain.start()) + text[chain.end():]  # type: ignore[union-attr]
    found: list[tuple[str, str, str]] = []
    out, at = "", 0
    for m in re.finditer(r"(?<![\w)^*/+.-])([a-z])\s*(<=|>=|!=|<(?!->)|>)|(?<![-<>=!])(<=|>=|!=|<|>)\s*([a-z])(?![\w(]|\s*[-+*/^<>=])", text):
        if m.start() < at:
            continue
        if m.group(1):
            if not _BEFORE_BOUND.search(text[: m.start()]):
                continue
            read = _read_point(text[m.end():]) or ("", len(re.match(r"\s*[-+]?[\w./]*", text[m.end():])[0]))  # type: ignore[index]
            start, end, bound = m.start(), m.end() + read[1], (m.group(1), m.group(2), read[0])
        else:
            value = _value_before(text[at: m.start()])
            start = text.rfind(value, at, m.start()) if value else -1
            if start < 0 or not _BEFORE_BOUND.search(text[:start]):
                continue
            end, bound = m.end(), (m.group(4), m.group(3).translate(str.maketrans("<>", "><")), value or "")
        found.append(bound)
        out += re.sub(r"(?i)[\s,]*\b(?:for|with|where|given|if|when|and|but|all|real|values?|of|such|that|on|over|in|"
                      r"assuming|assume|suppose|let)\s*$", " ", text[at:start])
        at = end
    return found, out + text[at:]


def _apply_bounds(bounds: list[tuple[str, str, str]], spec: ProblemSpec) -> None:
    """The conditions on the unknown as the interval the solver searches. One that cannot be given to it is left as not
    accounted for, so that no answer is "verified" without it."""
    var = spec.variable
    mine = [b for b in bounds if spec.equations or b[0] == var]
    if any(sign == "<" for _, sign, _ in bounds):
        spec.handled.add("negative")  # read, or listed below as not accounted for
    if any(sign == ">" for _, sign, _ in bounds):
        spec.handled.add("positive")
    if not mine or (not spec.equations and var in spec.assumptions and mine in ([(var, ">", "0")], [(var, ">=", "0")])):
        return  # positive and nonnegative are assumptions, which the solver and the verifier know
    lhs, rhs, _ = safe_parse_equation(spec.expression) if spec.expression else (sp.S.Zero, sp.S.Zero, None)
    unread = [f"{v} {sign} {value}".strip() for v, sign, value in mine]
    sym = sp.Symbol(var or "")
    limits = [b for b in mine if b[1] != "!="]
    if not spec.equations and (lhs - rhs).free_symbols == {sym} and all(_is_number(b[2]) for b in mine):
        spec.params = {"conditions": unread}
        # A value that is excluded matters only when it would solve the equation.
        unread = [f"{v} {sign} {value}" for v, sign, value in mine if sign == "!=" and sp.simplify((lhs - rhs).subs(sym, safe_parse_expr(value))) == 0]
        flag = spec.assumptions.get(var or "", "")
        if limits and spec.domain not in ("complex", "real") and not str(spec.domain).startswith(("[", "(")) or "integer" in flag:
            unread += [f"{v} {sign} {value}" for v, sign, value in limits if value != "0"]
        elif limits:
            inside = _engine._parse_interval_domain(str(spec.domain)) or sp.Interval(-sp.oo, sp.oo)
            if "positive" in flag or "nonnegative" in flag:
                inside = inside.intersect(sp.Interval(0, sp.oo, left_open="positive" in flag))
            for _, sign, value in limits:
                at = safe_parse_expr(value)
                inside = inside.intersect(sp.Interval(at, sp.oo, left_open=sign == ">") if ">" in sign else sp.Interval(-sp.oo, at, right_open=sign == "<"))
            if isinstance(inside, sp.Interval):
                low, high = (re.sub(r"\.?0+$", "", str(b)) if b.is_Float else str(b) for b in (inside.start, inside.end))
                spec.domain = f"{'(' if inside.left_open else '['}{low}, {high}{')' if inside.right_open else ']'}"  # type: ignore[assignment]
                spec.assumptions.pop(var or "", None)
            else:
                unread += [f"{v} {sign} {value}" for v, sign, value in limits]
    spec.unaccounted.extend(unread)


_OTHER_TASK_RE = re.compile(r"\b(?:differentiate|derivative|integrate|integral|antiderivative|limit|taylor|maclaurin|laplace|fourier)\b")


def _parse_solve(text: str, low: str, spec: ProblemSpec) -> bool:
    text = _worded_bounds(text)
    low = text.lower()
    if "∂" in text or re.search(r"\\partial|\brecurrence\b", low):
        return False  # a partial derivative or a recurrence that was not read is no equation to solve
    if _OTHER_TASK_RE.search(low) and not re.search(r"\bsolve\b|\broots?\b|\bzeros?\b|\bsolutions?\b", low):
        return False
    if (formula := _rearranged_formula(text)) is not None and re.search(r"[A-Za-z]{2}", formula[0]):
        spec.kind, (spec.expression, spec.variable) = "solve", formula
        _absolute_values_are_real(spec)
        return True
    if _unread_inequality(text, low):
        return False
    asks = re.search(r"\bsolve\b|\broots?\b|\bzeros?\b|\bsolutions?\b|\bfind (?:all )?(?:real |complex )?(?:values of )?[a-z]\b", low)
    has_eq = "=" in text.replace("<=", "").replace(">=", "").replace("->", "")
    if not asks and not has_eq:
        return False
    bounds, body = _one_sided_bounds(text)
    body = re.sub(r"(?i)^.*?\b(?:solve|roots? of|zeros? of|solutions? (?:of|to)|find (?:all )?(?:real |complex )?(?:values of )?[a-z](?: such that| with| for which| if)?)\b:?", "", body)
    body = re.sub(r"(?i)\s+(?:for|in)\s+([a-z](?:\s*(?:,|and)\s*[a-z])*)\s*[.?]?\s*$", "", body)
    body = re.sub(r"(?i)\b(?:where|with|given|subject to|if)\b\s+[a-z]\s*[<>]=?.*$", "", body)
    # inline constraints ("with x > 0 such that ...") are already recorded as assumptions
    body = re.sub(r"(?i)(?:\b(?:with|where|for|and)\s+)?\b[a-z]\s*(?:<=|>=|<|>)\s*[-+]?[\w.]+\s*(?:such that|so that|,)?", " ", body)
    body = re.sub(r"(?i)\b(?:over the reals|in the reals|real|the equation|the system|equations?|system)\b", " ", body)
    if re.search(r"\b(?:roots?|zeros?)\s+of\b", low):  # "the zeros of f(x) = x^2 - 4" are those of the formula
        body = re.sub(r"(?i)^\s*(?:the\s+)?(?:function|polynomial)?\s*[a-z]\s*\(\s*[a-z]\s*\)\s*=(?=[^=]*(?:=\s*0\s*[.?]?\s*)?$)", "", body)
    parts = _split_clauses(body)
    eqs = [e for e in (extract_math(p, equation=True) for p in parts if "=" in p) if e]
    if len(eqs) >= 2:
        # F02: Never merge separate assignments into a conjunction when the problem is an independent evaluation
        if re.search(r"\b(?:independent|independently|local to each|in each|separately)\b", low):
            return False
        if not asks and re.search(r"\b(?:evaluate|compute|calculate)\b", low):
            return False
        if not asks and not re.search(r"\b(?:system|simultaneous)\b", low):
            eq_vars = [re.findall(r"\b[a-z]\b", e.lower()) for e in eqs]
            single_vars = [v[0] for v in eq_vars if len(v) == 1]
            if len(single_vars) >= 2 and len(set(single_vars)) < len(single_vars):
                return False
        spec.kind, spec.equations = "solve", eqs
        vs = re.search(r"(?i)\bfor\s+([a-z](?:\s*(?:,|and)\s*[a-z])+)\s*[.?]?\s*$", text)
        spec.variables = re.findall(r"\b[a-z]\b", vs.group(1)) if vs else []
        _apply_bounds([b for b in bounds if b[1:] not in ((">", "0"), (">=", "0"))], spec)
        return True
    eq = extract_math(body, equation=True) if has_eq else None
    if eq is None or "=" not in eq:  # never one side of it: "sigma = E*eps" was read as sigma = 0
        eq = next((p.strip(" .?") for p in parts if _whole_equation(p.strip(" .?"))), eq)
    if eq is None and asks:
        eq = extract_math(body)  # "roots of x^2 - 4" means = 0
    if eq is None or "=" not in eq and re.search(rf"(?<![<>!])=\s*{re.escape(eq)}|{re.escape(eq)}\s*=", " ".join(body.split())):
        return False  # one side of an equation whose other side cannot be read: "T(n) = 5" was solved as 5 = 0
    if not asks and re.search(rf"\bat\s+(?:the\s+point\s+)?{re.escape(eq)}" + (
            rf"|\b(?:when|for|if|where)\s+{re.escape(eq)}" if re.search(r"\b(?:evaluate|compute|calculate|value of)\b", low) else ""), text):
        return False  # "evaluate sin(x) at x = ...": the point, not an equation to solve
    variable = _pick_variable(eq, _explicit_variable(text), spec)
    asked = re.search(r"\bfor\s+([^\W\d][^\W\d]*_?\d+)\s*[.?]?\s*$", unicodedata.normalize("NFKC", text))
    if asked and variable and asked[1] != unicodedata.normalize("NFKC", variable):
        if not _is_symbol_of(asked[1], eq):
            return False  # "P1V1 = P2V2 for V2" was solved for the name P1V1
        variable = asked[1]
    if variable and _explicit_variable(text) and not _is_symbol_of(variable, eq):
        return False  # "PV = nRT for T": T is in there, but only as a letter of the name nRT
    spec.kind, spec.expression, spec.variable = "solve", eq, variable
    _absolute_values_are_real(spec)
    signed = re.search(r"\b(positive|negative|non-?negative)\s+(?:real\s+)?(?:roots?|solutions?|zeros?|values?)\b", low)
    if signed and variable:
        bounds.append((variable, {"positive": ">", "negative": "<"}.get(signed.group(1), ">="), "0"))
        if signed.group(1) != "negative":
            spec.assumptions.setdefault(variable, "positive" if signed.group(1) == "positive" else "nonnegative")
    _apply_bounds(list(dict.fromkeys(bounds)), spec)
    return True


def _parse_simplify(text: str, low: str, spec: ProblemSpec) -> bool:
    if not re.search(r"\bsimplify\b|\bfactor(?:ise|ize)?\b|\bexpand\b|\breduce\b|\bcancel\b", low):
        return False
    body = re.sub(r"(?i)^.*?\b(?:simplify|factor(?:ise|ize)?|expand|reduce|cancel)\b(?:\s+(?:the\s+)?(?:expression|fraction))?", "", text)
    expr = extract_math(_head(body).strip(" ,.?"))
    if expr is None:
        return False
    spec.kind, spec.expression = "simplify", expr
    if re.search(r"\bfactor", low):
        spec.form = "factor"
    elif re.search(r"\bexpand\b", low):
        spec.form = "expand"
    return True


def _parse_evaluate(text: str, low: str, spec: ProblemSpec) -> bool:
    body = re.sub(r"(?i)^.*?\b(?:evaluate|compute|calculate|what is|what's|find the value of|value of)\b", "", text)
    if "=" in body:  # "... in sample = 4" is an assignment, not something to evaluate
        return False
    if "%" in body:  # "15% of 80" -> (15/100)*80
        body = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*of\s+", r"(\1/100)*", body)
        body = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", body)
        spec.handled.update({"%", "percent"})
    expr = extract_math(body.strip(" ,.?"))
    if expr is None or not re.search(r"[-+*/^!(]", expr.lstrip("-+")):  # a bare number or symbol is not a computation
        return False
    try:
        value = safe_parse_expr(expr)
        if value.free_symbols or not isinstance(value, sp.Expr):  # "the magnitude of (3, 4)" is not (3, 4)
            return False
    except ValueError:
        return False
    spec.kind, spec.expression = "evaluate", expr
    return True


# Extended task kinds ------------------------------------------------------------------------------------------------

_NUM = r"[-+]?\d+(?:\.\d+)?(?:/\d+)?"


def _strip_function_prefix(body: str) -> str:
    """'y = x^3', 'f(x) = sin x', 'the curve y = ...', 'the function ...' -> the expression part."""
    body = re.sub(r"(?i)^\s*(?:the\s+)?(?:curve|graph|function|parabola)?\s*(?:of\s+)?", "", body)
    return re.sub(r"^\s*(?:y|[a-z]\s*\(\s*[a-z]\s*\))\s*=\s*", "", body)


def _parse_optimize(text: str, low: str, spec: ProblemSpec) -> bool:
    cue = re.search(r"\b(maximum|minimum|maximi[sz]e|minimi[sz]e|largest value|smallest value|greatest value|least value|extrem(?:a|um|e values?)|absolute (?:max|min)\w*|global (?:max|min)\w*)\b", low)
    if not cue:
        return False
    word = cue.group(1)
    goal = "max" if re.search(r"max|largest|greatest", word) else "min" if re.search(r"min|smallest|least", word) else "both"
    if re.search(r"\bmaximum and minimum\b|\bminimum and maximum\b|\bextrem", low):
        goal = "both"
    lower = upper = None
    lo_open = hi_open = False
    iv = re.search(r"\[\s*([^,\[\]]+?)\s*,\s*([^\[\]]+?)\s*\]", text)
    one = re.search(r"\b([a-z])\s*(>=|>|<=|<)(?!->)", text)
    if iv:
        lower, upper = iv.group(1), iv.group(2)
    elif _CHAIN_RE.search(text):
        chain = _chained_range(text)
        if chain is None:
            return False  # a range that cannot be read is not the whole line
        lower, lo_open, hi_open, upper = chain[:4]
    elif one:
        read = _read_point(text[one.end():])
        if read is None:
            return False
        if one.group(2).startswith(">"):
            lower, lo_open = read[0], one.group(2) == ">"
        else:
            upper, hi_open = read[0], one.group(2) == "<"
    body = text[cue.end():]
    body = re.sub(r"(?i)^\s*(?:value|values|point|points)?\s*(?:of)?\s*", "", body)
    body = re.split(r"(?i)\s+(?:on|over|in|for|where|when|subject to|with)\b|\s*\[|\s*,", body)[0]
    expr = extract_math(_strip_function_prefix(body).strip(" ,.?"))
    if expr is None:
        return False
    spec.kind, spec.expression = "optimize", expr
    spec.variable = _pick_variable(expr, None, spec) or "x"
    spec.lower, spec.upper = lower, upper
    spec.params = {"goal": goal, "lower_open": lo_open, "upper_open": hi_open}
    spec.assumptions = {}  # the interval carries the constraint
    spec.handled.update({"maximum", "minimum", "maximi", "minimi", "extrem"})
    return True


def _parse_inequality(text: str, low: str, spec: ProblemSpec) -> bool:
    if not re.search(r"(?<![-<>])(<=|>=|<|>)(?!->)", text) or re.search(r"(?<![<>!])=(?!=)", text.replace("<=", "").replace(">=", "")):
        return False
    if re.search(r"\bintegra|\blimit\b|\bsum\b|\bderivative\b|\bdifferentiate\b", low):
        return False  # "a > 0" is the condition of an integral that was not read
    body = re.sub(r"(?i)^.*?\b(?:for (?:which|what)(?: real)?(?: values? of)?\s+[a-z]\s+(?:is|are|does|do)\b|solve|find all|find|when is|where is|determine where|values? of [a-z] (?:for which|such that|with))\b", "", text)
    # A mark and not a space: the asked variable of "all x such that x^2 < 9" was multiplied into the inequality.
    body = re.sub(r"(?i)\b(?:the inequality|values? of [a-z]|real numbers?|is|are|such that|so that|satisfy|satisfies|satisfying|holds?|"
                  r"for which|where|when|with|if)\b", " ; ", body)
    words = body.split()
    from .analysis import parse_inequality

    n = len(words)
    rel_at = [k for k, w in enumerate(words) if re.search(r"<=|>=|<|>", w)]
    if not rel_at:
        return False
    first, last = rel_at[0], rel_at[-1]
    # Spans start near the body's start or shortly before the relation, and end near the body's end or shortly after
    # it: a heading or sentence before the inequality ("Attached image 1 ... Solve") never pushes it out of reach.
    starts = sorted({*range(min(n, 8)), *range(max(0, first - 16), first + 1)})
    ends = sorted({*range(n, max(0, n - 8), -1), *range(min(n, last + 17), last, -1)}, reverse=True)
    for i in starts:
        if i > first or (_wordy(words[i]) and not re.search(r"<|>", words[i])):
            continue
        for j in ends:
            if j <= last:
                break
            if _cut_open(words, i, j):
                continue
            cand = " ".join(words[i:j]).strip(" ,.?;")
            if ";" in cand or re.match(r"[a-z]\s*,", cand) or not re.search(r"<=|>=|<|>", cand):
                continue
            try:
                rel, x = parse_inequality(cand)
            except Exception:  # noqa: BLE001
                continue
            if _plausible(rel.lhs) and _plausible(rel.rhs):
                spec.kind, spec.expression, spec.variable = "inequality", cand, x.name
                spec.domain, spec.assumptions = "real", {}
                # The set is that of all real numbers: "all integers x such that x^2 < 9" are fewer.
                spec.unaccounted = re.findall(r"\b(?:integers?|whole|natural|primes?|(?:non-?)?(?:positive|negative))\b", low)
                return True
    return False


def _point_of_curve(text: str) -> str | None:
    """The x of a point on a curve: "pi/2", or the first coordinate of "(pi/2, 1)". A number, so that a slope can be checked."""
    if text.startswith("("):
        depth = 0
        for i, ch in enumerate(text):
            depth += {"(": 1, ")": -1}.get(ch, 0)
            if depth == 0:
                break
            if ch == "," and depth == 1:
                return text[1:i].strip() if _is_number(text[1:i]) else None
    read = _read_point(text)
    return read[0] if read is not None and _is_number(read[0]) else None


def _parse_tangent(text: str, low: str, spec: ProblemSpec) -> bool:
    cue = re.search(r"\b(tangent(?: line)?|normal line|slope|rate of change|derivative)\b", low)
    at = point = None
    for at in re.finditer(r"\bat\s+(?:the\s+point\s+)?(?:[a-z]\s*=\s*)?", text):
        point = _point_of_curve(text[at.end():])
        if point is not None:
            break
    if not cue or at is None or point is None:
        return False
    if cue.group(1) == "derivative" and re.search(r"\b(second|third|twice|\d+(?:st|nd|rd|th))\b", low):
        return False  # higher derivatives at a point: not a tangent question
    want = "normal" if "normal" in low else "slope" if re.search(r"\bslope|rate of change|derivative", low) else "line"
    body = text[: at.start()]
    body = re.sub(r"(?i)^.*?\b(?:tangent(?: line)?|normal line|slope|rate of change|derivative)\b(?:\s+(?:line|of the tangent))?\s*(?:to|of)?\s*(?:the\s+(?:curve|graph|function)\s+)?", "", body)
    expr = extract_math(_strip_function_prefix(body).strip(" ,.?"))
    if expr is None:
        return False
    spec.kind, spec.expression = "tangent", expr
    spec.variable = _pick_variable(expr, None, spec) or "x"
    spec.point = point
    spec.params = {"want": want, "point": spec.point}
    spec.handled.update({"tangent", "slope", "normal line", "rate of change"})
    return True


# "Prove that there exist T and L such that ... for every positive integer n": a statement about all n, not a
# computation. Digits in it are subscripts and bounds (a_{n+1}, "greater than 1"), not operands.
_GENERAL_PROOF_RE = re.compile(
    r"\b(?:prove|show)\b[^.]*?(?:\bfor (?:all|every|each|any)\b|\bthere (?:exist|is|are)\b|\binfinitely many\b|"
    r"\\forall|∀|\\exists|∃)|\b(?:for (?:all|every|each|any)|there exist)\b[^.]*?\b(?:prove|show)\b", re.I | re.S)
# gcd/lcm operands written out: "gcd(84, 126)", "gcd of 84, 126 and 210".
_NT_OPERANDS = r"\s*(?:\(\s*(\d+(?:\s*,\s*\d+)+)\s*\)|\s+of\s+(\d+(?:\s*,\s*\d+)*,?\s+and\s+\d+))"


def _nt_operands(name_re: str, low: str) -> list[str] | None:
    m = re.search(r"\b(?:" + name_re + r")" + _NT_OPERANDS, low)
    return re.findall(r"\d+", m.group(1) or m.group(2)) if m else None


def _parse_number_theory(text: str, low: str, spec: ProblemSpec) -> bool:
    if _GENERAL_PROOF_RE.search(text):
        return False
    ints = re.findall(r"(?<![\w.^])-?\d+(?![\w.])", text)
    op: str | None = None
    numbers: list[str] = []
    modulus: Any = None
    congr = re.findall(r"\b[a-z]\s*(?:≡|==?)\s*(\d+)\s*\(?\s*mod(?:ulo)?\s*(\d+)\s*\)?", text)
    m_pow = re.search(r"(\d+)\s*\^\s*(\d+)\s*(?:mod(?:ulo)?|%)\s*(\d+)", text) or re.search(r"remainder (?:when|of)\s+(\d+)\s*\^\s*(\d+)\s+(?:is\s+)?divided by\s+(\d+)", low)
    m_inv = re.search(r"inverse of\s+(\d+)\s+mod(?:ulo)?\s+(\d+)", low) or re.search(r"(\d+)\s*\^\s*\(?-1\)?\s*mod(?:ulo)?\s+(\d+)", text)
    dioph = re.search(r"(-?\d+)\s*\*?\s*x\s*([+-])\s*(\d+)\s*\*?\s*y\s*=\s*(-?\d+)", text)
    if len(congr) >= 2:
        op, numbers, modulus = "crt", [c[0] for c in congr], [c[1] for c in congr]
    elif m_pow:
        op, numbers, modulus = "mod_pow", [m_pow.group(1), m_pow.group(2)], m_pow.group(3)
    elif m_inv:
        op, numbers, modulus = "mod_inverse", [m_inv.group(1)], m_inv.group(2)
    elif dioph and re.search(r"\binteger", low):
        a, sign, b, c = dioph.groups()
        op, numbers = "diophantine", [a, ("-" if sign == "-" else "") + b, c]
    elif (gcd_args := _nt_operands("gcd|greatest common divisor|highest common factor|hcf", low)) is not None:
        op, numbers = "gcd", gcd_args
    elif (lcm_args := _nt_operands("lcm|least common multiple|lowest common multiple", low)) is not None:
        op, numbers = "lcm", lcm_args
    elif re.search(r"\b(?:totient|phi|φ)\b", low) and ints:
        op, numbers = "totient", ints[:1]
    elif re.search(r"\bnext prime\b|\bsmallest prime (?:greater|larger|bigger) than\b|\bfirst prime after\b", low) and ints:
        op, numbers = "next_prime", ints[:1]
    elif re.search(r"\bprime\b", low) and re.search(r"\bis\b|\bcheck\b|\bwhether\b", low) and len(ints) == 1 and not re.search(r"factori", low):
        op, numbers = "isprime", ints
    elif re.search(r"\bdivisors\b|\ball (?:the )?factors\b", low) and len(ints) == 1:
        op, numbers = "divisors", ints
    elif re.search(r"\bprime factori[sz]ation\b|\bfactori[sz]e\b|\bfactor\b", low) and len(ints) == 1 and re.search(r"(?:of|factor|factori[sz]e)\s+" + re.escape(ints[0]) + r"\b", low):
        op, numbers = "factorize", ints
    if op is None:
        return False
    spec.kind = "number_theory"
    spec.params = {"operation": op, "numbers": numbers, "modulus": modulus}
    spec.expression = f"{op}({', '.join(numbers)})"
    spec.handled.update({"mod", "modulo", "gcd", "lcm", "%"})
    return True


def _parse_recurrence(text: str, low: str, spec: ProblemSpec) -> bool:
    # a_{n-1} -> a(n-1); (?<![A-Za-z]) rather than \b so "3a_{n-1}" (coefficient glued to the name) converts too
    t = re.sub(r"(?<![A-Za-z])([A-Za-z])_\(?\s*([a-z](?:\s*[-+]\s*\d+)?|\d+)\s*\)?", r"\1(\2)", text)
    m = re.search(r"(?<![A-Za-z])([A-Za-z])\(\s*n\s*(?:[-+]\s*\d+)?\s*\)\s*=\s*[^,;=]*(?<![A-Za-z])\1\(\s*n\s*(?:[-+]\s*\d+)?\s*\)", t)
    if not m or re.search(r"[-+*/^=\d)(]\s*$", t[: m.start()]):
        return False  # the last also for "a(n+2) - 3a(n+1) = 2a(n)", of which only a part would be read
    fname = m.group(1)
    initial: dict[str, str] = {}
    main = None
    for piece in re.split(r"[,;]|\band\b|\bwith\b|\bgiven\b|\bwhere\b", t):
        p = piece.strip(" .")
        ic = re.fullmatch(rf".*?(?<![A-Za-z]){fname}\(\s*(\d+)\s*\)\s*=\s*({_NUM})", p)
        if ic and "n" not in p.split("=")[0]:
            initial[f"{fname}({ic.group(1)})"] = ic.group(2)
        elif main is None and re.search(rf"(?<![A-Za-z]){fname}\(\s*n", p) and "=" in p:
            start = re.search(rf"(?<![A-Za-z]){fname}\(\s*n\s*(?:[-+]\s*\d+)?\s*\)\s*=", p)
            main = _head(p[start.start():]).strip(" .") if start else None  # without the words before and after it
    if main is None or not initial:
        return False
    eq = main
    spec.kind, spec.expression, spec.variable = "recurrence", eq, "n"
    spec.params = {"recurrence": eq, "initial": initial, "function": fname, "variable": "n"}
    return True


def _parse_transform(text: str, low: str, spec: ProblemSpec) -> bool:
    m = re.search(r"\b(inverse laplace|laplace|fourier)(?: transform)?\b", low)
    if not m:
        return False
    kind = {"inverse laplace": "inverse_laplace", "laplace": "laplace", "fourier": "fourier"}[m.group(1)]
    body = re.sub(r"(?i)^\s*(?:transform)?\s*(?:of)?\s*", "", text[m.end():])
    body = re.sub(r"^\s*(?:[a-zA-Z]\s*\(\s*[a-z]\s*\)\s*=)", "", body)
    from .analysis import read_unit_step

    note = ""
    if kind != "inverse_laplace":
        body, note = read_unit_step(body, "t" if kind == "laplace" else "x")
    expr = extract_math(body.strip(" ,.?"))
    if expr is None:
        return False
    if note:
        spec.ambiguities.append(note.strip("; "))
    var = {"laplace": "t", "inverse_laplace": "s", "fourier": "x"}[kind]
    spec.kind, spec.expression, spec.variable = "transform", expr, var
    spec.params = {"transform": kind}
    return True


def _parse_vector_calculus(text: str, low: str, spec: ProblemSpec) -> bool:
    m = re.search(r"\b(gradient|divergence|curl|laplacian|hessian|jacobian)\b", low)
    if not m:
        return False
    op = m.group(1)
    rest = text[m.end():]
    vec = re.search(r"[\[(<]\s*([^\[\]()<>]+(?:\([^()]*\)[^\[\]()<>]*)*)\s*[\])>]", rest)
    params: dict[str, Any] = {"operation": op}
    if op in ("divergence", "curl", "jacobian"):
        if not vec or "," not in vec.group(1):
            return False
        comps = [c.strip() for c in re.split(r",(?![^()]*\))", vec.group(1))]
        if not all(_try_parse(c, equation=False) for c in comps):
            return False
        params["components"] = comps
        names = sorted({s.name for c in comps for s in safe_parse_expr(c).free_symbols})
    else:
        body = re.sub(r"(?i)^\s*(?:of)?\s*(?:the\s+)?(?:scalar\s+)?(?:field|function)?\s*", "", rest)
        body = re.sub(r"^\s*(?:[a-zA-Z]\s*(?:\([^)]*\))?\s*=)", "", body)
        expr = extract_math(_head(body).strip(" ,.?"))
        if expr is None:
            return False
        params["expression"] = expr
        names = sorted(s.name for s in safe_parse_expr(expr).free_symbols)
    order = [v for v in ("x", "y", "z") if v in names] or names
    radius = next((v for v in ("r", "rho") if v in names), None)
    angles = [v for v in ("theta", "phi", "varphi") if v in names]
    stated = re.search(r"\b(?:in|using)\s+(?:\w+\s+)?(spherical|cylindrical|polar|cartesian)\b", low)
    curved = stated.group(1) if stated else "spherical" if len(angles) == 2 else "cylindrical" if angles and "z" in names else "polar" if angles else ""
    if curved in ("spherical", "cylindrical", "polar"):
        order = [radius or "r", *{"spherical": ["theta", "phi"], "cylindrical": [*(angles or ["theta"]), "z"], "polar": angles or ["theta"]}[curved]]
        spec.handled.add(curved)
    elif radius and set(names) <= {radius, "z"}:
        order = names  # r alone: the tool asks which coordinates are meant
    elif op == "curl":
        order = ["x", "y", "z"]
    elif len(order) < 2:
        order = ["x", "y", "z"][: max(2, len(order))]
    params["variables"] = order
    spec.kind, spec.params = "vector_calculus", params
    spec.expression = params.get("expression") or ", ".join(params["components"])
    spec.handled.update({"gradient", "divergence", "curl"})
    return True


_DIST_PATTERNS = (
    ("normal", rf"\bN\s*\(\s*({_NUM})\s*,\s*({_NUM})\s*\^\s*2\s*\)"),
    ("normal", rf"\b(?:normal|gaussian|N)\s*\(\s*({_NUM})\s*,\s*({_NUM})\s*\)"),
    ("normal", rf"\bnormal(?:ly distributed| distribution)?\b.*?\bmean\s*(?:=|of|is)?\s*({_NUM}).*?\b(?:standard deviation|sd|sigma)\s*(?:=|of|is)?\s*({_NUM})"),
    ("binomial", rf"\b(?:binomial|B|Bin)\s*\(\s*(\d+)\s*,\s*({_NUM})\s*\)"),
    ("binomial", rf"\bbinomial\b.*?\bn\s*=\s*(\d+).*?\bp\s*=\s*({_NUM})"),
    ("binomial", rf"\b(\d+)\s+(?:independent\s+)?trials\b.*?\b(?:p\s*=|probability(?: of success)?\s*(?:=|of|is)?)\s*({_NUM})"),
    ("poisson", rf"\bpoisson\s*\(\s*({_NUM})\s*\)"),
    ("poisson", rf"\bpoisson\b.*?\b(?:mean|rate|lambda|λ)\s*(?:=|of|is)?\s*({_NUM})"),
    ("exponential", rf"\b(?:exponential|exp)\s*\(\s*({_NUM})\s*\)"),
    ("exponential", rf"\bexponential\b.*?\b(?:rate|lambda|λ)\s*(?:=|of|is)?\s*({_NUM})"),
    ("uniform", rf"\b(?:uniform|U)\s*\(\s*({_NUM})\s*,\s*({_NUM})\s*\)"),
    ("uniform", rf"\buniform(?:ly distributed)?\b.*?\[\s*({_NUM})\s*,\s*({_NUM})\s*\]"),
    ("geometric", rf"\bgeometric\s*\(\s*({_NUM})\s*\)"),
    ("bernoulli", rf"\bbernoulli\s*\(\s*({_NUM})\s*\)"),
    # Everyday binomial experiments: "3 heads in 5 fair coin flips", "flip a fair coin 10 times", "roll a fair die 6
    # times ... sixes". The success probability is fixed by the device (1/2, 1/6), so only n is read.
    ("binomial_coin", r"\b(\d+)\s+(?:fair\s+)?(?:coin\s+)?(?:flips|tosses)\b|\b(?:flip|toss)(?:ping|ing)?\s+a\s+fair\s+coin\s+(\d+)\s+times"),
    ("binomial_die", r"\broll(?:ing)?\s+a\s+fair\s+(?:six-sided\s+)?die\s+(\d+)\s+times|\b(\d+)\s+rolls\s+of\s+a\s+fair\s+(?:six-sided\s+)?die"),
)


def _parse_probability(text: str, low: str, spec: ProblemSpec) -> bool:
    dist, params = None, []
    for name, pat in _DIST_PATTERNS:
        m = re.search(pat, text, re.I)
        if m:
            dist, params = name, list(m.groups())
            break
    if dist is None:
        return False
    if dist in ("binomial_coin", "binomial_die"):
        n = next(g for g in params if g)
        dist, params = "binomial", [n, "0.5" if dist == "binomial_coin" else "1/6"]
        spec.handled.add("times")  # "10 times" is the number of trials, read as n
    q: dict[str, Any] = {"distribution": dist, "parameters": params}
    rel = re.search(rf"\bP\s*\(\s*X\s*(<=|>=|<|>|=)\s*({_NUM})\s*\)", text)
    between = re.search(rf"\bP\s*\(\s*({_NUM})\s*(<=|<)\s*X\s*(<=|<)\s*({_NUM})\s*\)", text)
    words = re.search(rf"\b(at most|at least|more than|greater than|fewer than|less than|exactly|no more than|no fewer than)\s+({_NUM})", low)
    btw = re.search(rf"\bbetween\s+({_NUM})\s+and\s+({_NUM})", low)
    if between:
        q.update(query="probability", lower=between.group(1), upper=between.group(4), lower_inclusive=between.group(2) == "<=", upper_inclusive=between.group(3) == "<=")
    elif rel:
        op, v = rel.group(1), rel.group(2)
        q.update(query="probability", **{
            "<=": {"upper": v}, "<": {"upper": v, "upper_inclusive": False}, ">=": {"lower": v},
            ">": {"lower": v, "lower_inclusive": False}, "=": {"lower": v, "upper": v},
        }[op])
    elif words:
        w, v = words.group(1), words.group(2)
        q.update(query="probability", **{
            "at most": {"upper": v}, "no more than": {"upper": v}, "at least": {"lower": v}, "no fewer than": {"lower": v},
            "more than": {"lower": v, "lower_inclusive": False}, "greater than": {"lower": v, "lower_inclusive": False},
            "fewer than": {"upper": v, "upper_inclusive": False}, "less than": {"upper": v, "upper_inclusive": False},
            "exactly": {"lower": v, "upper": v},
        }[w])
    elif btw:
        q.update(query="probability", lower=btw.group(1), upper=btw.group(2))
    elif re.search(r"\b(?:expected value|expectation|mean|average)\b", low):
        q["query"] = "mean"
    elif re.search(r"\bvariance\b", low):
        q["query"] = "variance"
    elif re.search(r"\bstandard deviation\b", low):
        q["query"] = "std"
    elif (qm := re.search(rf"\b({_NUM})(?:st|nd|rd|th)?\s*(?:percentile|%\s*quantile)", low)) or (qm := re.search(rf"\bquantile\s+(?:at\s+)?({_NUM})", low)):
        v = float(sp.Rational(qm.group(1)))
        q.update(query="quantile", value=str(v / 100 if v > 1 else v))
    else:
        return False
    spec.kind, spec.params = "probability", q
    spec.expression = f"{dist}({', '.join(params)}).{q['query']}"
    if q["query"] != "mean" and (bare := re.search(rf"\bN\s*\(\s*{_NUM}\s*,\s*({_NUM})\s*\)", text)) and float(sp.Rational(bare.group(1))) != 1:
        spec.ambiguities.append(f"read {bare.group(1)} in {bare.group(0)} as the standard deviation; many textbooks mean the variance")
        spec.unaccounted.append(f"whether {bare.group(1)} in {bare.group(0)} is the variance or the standard deviation")
    spec.handled.update({"probability", "expected value", "percent", "%"})
    return True


def _parse_statistics(text: str, low: str, spec: ProblemSpec) -> bool:
    if not re.search(r"\b(?:mean|average|median|standard deviation|variance|t-?test|regression|line of best fit|correlation|confidence interval|statistics|summary)\b", low):
        return False
    if re.search(r"\b(?:on|over|interval)\s*\[[^,\[\]]+,[^,\[\]]+\]", low):
        return False  # the average of a function on an interval, whose ends are no data
    lists = [[v for v in re.split(r"[,\s;]+", g.strip()) if v] for g in re.findall(r"\[([^\[\]]+)\]", text)]
    if not lists:
        m = re.search(rf"(?:of|for|data|values|sample|numbers)\s*:?\s*((?:{_NUM}\s*,\s*){{2,}}{_NUM})", text)
        lists = [[v.strip() for v in m.group(1).split(",")]] if m else []
    try:
        data = [[float(sp.Rational(v)) for v in lst] for lst in lists]
    except Exception:  # noqa: BLE001
        return False
    if not data or len(data[0]) < 2:
        return False
    params: dict[str, Any] = {"data": data[0]}
    if re.search(r"\bregression|line of best fit|fit a line\b", low) and len(data) >= 2:
        params.update(operation="linregress", data2=data[1])
    elif re.search(r"\bcorrelation\b", low) and len(data) >= 2:
        params.update(operation="pearson", data2=data[1])
    elif re.search(r"\bpaired\b", low) and len(data) >= 2:
        params.update(operation="ttest_rel", data2=data[1])
    elif re.search(r"\bt-?test\b", low) and len(data) >= 2:
        params.update(operation="ttest_ind", data2=data[1])
    elif re.search(r"\bt-?test\b", low):
        mu = re.search(rf"(?:mu|μ|mean(?: of)?|against|equal to|=)\s*({_NUM})\b(?![^\[]*\])", text)
        params.update(operation="ttest_1samp", mu0=float(sp.Rational(mu.group(1))) if mu else 0.0)
    elif re.search(r"\bconfidence interval\b", low):
        c = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
        params.update(operation="confidence_interval", confidence=float(c.group(1)) / 100 if c else 0.95)
    else:
        params["operation"] = "describe"
        params["want"] = next((w for w in ("median", "standard deviation", "variance", "mean", "average") if w in low), "summary")
    spec.kind, spec.params = "statistics", params
    spec.expression = f"{params['operation']}({len(data[0])} values)"
    spec.handled.update({"%", "percent", "average"})
    return True


def _parse_structured(text: str, low: str, spec: ProblemSpec) -> bool:
    """Questions that define their own functions, evaluate independent cases or state a universal claim
    (definitions.py). Tried first: the generic parsers would read "T(n) = n/2" as an equation in T and n."""
    from .definitions import parse_structured

    params, problems = parse_structured(text)
    spec.ambiguities.extend(problems)
    if params is None:
        return False
    spec.kind, spec.params = "structured", params
    spec.expression = "; ".join(t["id"] for t in params["tasks"])
    spec.handled.update({"prime", "factor"})
    return True


_PARSERS = (
    _parse_structured, _parse_linalg, _parse_recurrence, _parse_probability, _parse_statistics, _parse_number_theory, _parse_transform,
    _parse_vector_calculus, _parse_optimize, _parse_tangent, _parse_ode, _parse_limit, _parse_series, _parse_integral,
    _parse_derivative, _parse_sum, _parse_inequality, _parse_identity, _parse_simplify, _parse_solve, _parse_evaluate,
)


# Words that change what is being asked; a parse that ignores one answers a different question.
_MODIFIERS = (
    "twice", "thrice", "times", "area", "volume", "average", "mean value", "maximum", "minimum", "maximi", "minimi",
    "extrem", "critical point", "inflection", "tangent", "normal line", "percent", "%", "modulo", " mod ", "gcd", "lcm",
    "probability", "expected value", "arc length", "perimeter", "slope", "rate of change", "concav", "increasing",
    "decreasing", "inverse function", "partial derivative", "gradient", "divergence", "curl",
)


# A simulation time span ("over 0-20 s", "for 10 s"): it belongs to the simulation task, not to the problem parsed here.
_TIME_SPAN_RE = re.compile(
    rf"\b(?:over|for|from|during|between)\s+\[?\s*(?:{_NUM_VALUE}\s*(?:-|–|—|to|and|,)\s*)?{_NUM_VALUE}\s*\]?\s*"
    r"(?:ms|s|secs?|seconds?|min|minutes?|h|hours?)\b",
    re.I,
)


# "Report the maximum absolute error / mean residual": how results are compared, not what is solved, so these words do
# not count as meaning-changing modifiers ("find the maximum of x(t)" still does).
_ERROR_REPORT_RE = re.compile(
    r"\b(?:maximum|minimum|max|min|mean|average)\s+(?:absolute\s+|relative\s+|numerical\s+|global\s+|local\s+)?"
    r"(?:errors?|residuals?|deviations?|differences?|discrepanc(?:y|ies))\b",
    re.I,
)


def _fidelity(spec: ProblemSpec, norm: str, low: str) -> list[str]:
    """Tokens of the question that the parsed problem does not account for (see ProblemSpec.unaccounted)."""
    norm = _TIME_SPAN_RE.sub(" ", output_contract.mask_instructions(norm))
    if spec.kind == "probability":
        norm = re.sub(r"(\bN\s*\([^()]*)\^\s*2\s*\)", r"\1)", norm)  # N(100, 15^2) gives the standard deviation 15
    if spec.kind == "ode":
        norm = _engine.leibniz_to_primes(norm)  # the 2 of d^2x/dt^2 is the order
    low = _ERROR_REPORT_RE.sub(" ", output_contract.mask_instructions(low))
    parts = [spec.expression or "", *spec.equations, spec.lower or "", spec.upper or "", spec.point or "", spec.func or "",
             str(spec.order), str(spec.order - 1), str(spec.domain)]  # an interval domain carries its bounds
    parts += [f"{k} {v}" for k, v in spec.ics.items()]
    parts += [" ".join(r) for r in spec.matrix or []] + [" ".join(spec.rhs_vector or [])]
    parts += [json.dumps(spec.params, default=str)]
    def canon(n: str) -> str:  # compare numbers by value: "2" and "2.0" are the same number
        return repr(float(n))

    covered = {canon(n) for n in re.findall(r"\d+(?:\.\d+)?", " ".join(parts))}
    percents = set(re.findall(r"(\d+(?:\.\d+)?)\s*%", norm))  # "95%" is covered by 0.95
    ellipsis_pat = r"(?:\.{3}|…|\\ldots|\\dots|\\cdots)"
    norm_num = re.sub(rf"[{{(]\s*(?:[-+]?\d+(?:\.\d+)?\s*,\s*)+{ellipsis_pat}\s*[}})]", " ", norm)
    missing = [
        n for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", norm_num)
        if canon(n) not in covered and not (n in percents and repr(float(n) / 100) in covered)
    ]
    fname = (spec.func or "y(").split("(")[0]
    if spec.kind in ("differentiate", "integrate", "ode", "series", "limit") and spec.variable:
        missing += [f"d{v}" for v in re.findall(r"\bd([a-z])\b", norm) if v not in (spec.variable, fname)]
    missing += [w.strip() for w in _MODIFIERS if w in low and w.strip() not in spec.handled]
    if spec.kind not in ("structured", "number_theory", "probability", "statistics"):  # a function that is not in what is solved
        read = {_plain_function(f) for f in _FUNCTION_RE.findall(" ".join(parts))}
        missing += [f for f in _FUNCTION_RE.findall(norm) if _plain_function(f) not in read and not (f == "sec" and spec.kind == "ode")]
        if "∂" in norm or r"\partial" in norm:
            missing.append("∂")
    if spec.kind in ("integrate", "limit", "sum", "simplify", "identity"):  # a condition that the solver is not told
        missing += [f"{v} {sign} {value}" for v, sign, value in _CONDITION_RE.findall(norm)
                    if not (value == "0" and sign in (">", ">=") and v in spec.assumptions) and f"{v} {sign} {value}" not in (spec.expression or "")]
    if spec.kind in ("differentiate", "integrate", "limit", "sum") and re.search(r"\bzeros? of\b|(?<!square )(?<!cube )\broots of\b", low):
        missing.append("zeros")
    if spec.kind == "solve":
        missing += _OTHER_TASK_RE.findall(low)
    if spec.kind in ("differentiate", "integrate", "limit", "series") and re.search(rf"(?<![\w.]){re.escape(spec.expression or '')}\s*(?:\([^()]*\)\s*)?=(?!=)", norm) \
            and re.fullmatch(r"[A-Za-z]\w*", spec.expression or ""):
        missing.append(f"the formula of {spec.expression}")
    if spec.kind == "solve" and "negative" not in spec.handled and re.search(r"(?<!non)(?<!non[\s-])\bnegative\b", low):
        missing.append("negative")
    if spec.kind == "solve" and "positive" not in spec.handled and re.search(r"\bpositive\b", low) and not any("positive" in str(a) for a in spec.assumptions.values()):
        missing.append("positive")
    if spec.kind == "optimize" and spec.lower is None and spec.upper is None:
        missing += re.findall(r"\b(?:non-?)?(?:positive|negative)\b", low)
    if spec.kind == "integrate" and norm.count("integrate from") > 1:
        missing.append("the second integral")
    # "at x = 2" names a point the task is evaluated at: it must reach the parse as a point, a bound or a condition,
    # not merely appear as some number elsewhere in it (the 2 of x^2 does not account for it).
    if spec.kind in ("solve", "simplify", "identity", "inequality"):
        missing += [f"{v} = {n}" for v, n in _AT_POINT_RE.findall(norm)
                    if n not in (spec.point or "") and f"{v}={n}" not in re.sub(r"\s+", "", spec.expression or "")]
    if spec.kind == "differentiate":  # the derivative as a function is not its value at the point
        missing += [m.group(1) for m in re.finditer(r"(?i)\bat\s+(?:the\s+point\s+)?([a-z]\s*=\s*[^\s,;?]+)", norm)]
    if spec.kind in ("solve", "optimize") and _CHAIN_RE.search(low) and _chained_range(low) is None:
        missing.append("the stated range")
    return list(dict.fromkeys(missing))


_FUNCTION_RE = re.compile(rf"(?<![A-Za-z])(?:{_FUNCTION_NAMES}|a(?:sin|cos|tan)h?|sqrt|Abs|erf|floor|ceiling)(?![A-Za-z])")
_CONDITION_RE = re.compile(r"(?<![\w|)^*/+-])\s([a-z])\s*(<=|>=|!=|<|>)\s*([-+]?[\w./]+)")


def _plain_function(name: str) -> str:
    return "log" if name in ("ln", "log", "log2", "log10") else name.replace("arc", "a")


_EVAL_DEFINITION_RE = re.compile(
    r"(?i)\b(?:evaluate|compute|calculate|find(?:\s+the\s+value\s+of)?)\s+(?P<f>[a-z])\(\s*(?P<v>[a-z])\s*\)\s*=\s*"
    r"(?P<body>[^.?;]+?)\s+(?:at|when|for)\s+(?P=v)\s*=\s*(?P<at>[-+]?[\w.()*/^+-]*[\w)])(?!\s*[*/^+(]|\s+-)"
)
_AT_POINT_RE = re.compile(r"(?i)\b(?:at|when|where)\s+([a-z])\s*=\s*([-+]?\d+(?:\.\d+)?)\b")


_DIMENSION_LABEL_RE = re.compile(r"\(?\s*\d\s*\*?\s*D\s*\)?")
_DIMENSION_WORD_RE = re.compile(r"\b\d\s*-?\s*D\b")


# "If $x = 2$ and $y = 5$, then what is the value of $\frac{x^4+2y^2}{6}$?": given values, then one expression to
# evaluate. Read as equations it was "solve x = 2, y = 5" with the expression's numbers left over, so the mathematics
# agent searched strategies with model calls (5-27 s) for what is one exact substitution.
_ASSIGN = r"\$?\s*([A-Za-z])\s*=\s*(-?\d+(?:\.\d+)?)\s*\$?"
_SUBSTITUTION_RE = re.compile(
    r"^\s*(?:if|given(?:\s+that)?|suppose(?:\s+that)?|when|let)\s+"
    rf"(?P<assigns>{_ASSIGN}(?:\s*(?:,\s*(?:and\s+)?|and\s+){_ASSIGN})*)\s*[,.;]?\s*(?:then\s+)?"
    r"(?:what\s+is|what's|find|evaluate|compute|calculate|determine)\s+(?:the\s+value\s+of\s+)?"
    r"(?P<expr>.+?)\s*[?.]?\s*$",
    re.I | re.S,
)


def _substituted_question(text: str) -> str | None:
    """"What is <expression with the given values substituted>?", or None when the question is not that shape or a
    letter of the expression has no given value."""
    m = _SUBSTITUTION_RE.match(text or "")
    if not m:
        return None
    values = dict(re.findall(_ASSIGN, m["assigns"]))
    expr = m["expr"]
    for var, val in values.items():
        expr = re.sub(rf"(?<![\\A-Za-z]){var}(?![A-Za-z])", f"({val})", expr)
    if re.search(r"(?<![\\A-Za-z])[A-Za-z](?![A-Za-z])", re.sub(r"\\[A-Za-z]+", " ", expr)):
        return None  # a free variable remains: not a plain evaluation
    return f"What is {expr}?"


_CALCULUS_RE = re.compile(r"\bderivative\b|\bdifferentiate\b|\bintegra\w+|\blim(?:it)?\b|\btaylor\b|\bmaclaurin\b|\b(?:maximum|minimum|maximi[sz]e|minimi[sz]e)\b")
_CALCULUS_VARIABLE_RE = re.compile(r"\bwith respect to\s+([a-z])\b|\bd([a-z])\b(?=\s*(?:$|[.,?]|from\b|for\b|where\b))|\bas\s+([a-z])\s*(?:->|→|approaches|tends|goes)|\babout\s+([a-z])\s*=")


def _separated_formula(norm: str, low: str) -> str:
    """"Integrate sin(ax)" with sin(a*x): the reader looks for symbols of one letter, and would find no formula in it."""
    if not _CALCULUS_RE.search(low) or "'" in norm or re.search(r"\bd\^?\d?\s*[A-Za-z]\s*/\s*d", norm):
        return norm
    named = _CALCULUS_VARIABLE_RE.search(norm)
    variable = next((v for v in named.groups() if v), "x") if named else "x"
    return separate_unknown(norm, {variable}, words=("at", "an", "by", "my", "us", "do", "go", "up", "he", "me", "am", "Ax"))


def _separate_unknowns(spec: ProblemSpec) -> None:
    """The unknown in a product of two letters (dy/dx = ky, ax^2 + bx + c = 0), with its sign (safe_expr.separate_unknown)."""
    if spec.kind not in ("ode", "solve", "differentiate", "integrate", "limit", "series", "sum", "inequality", "optimize", "tangent"):
        return
    texts = [spec.expression or "", *spec.equations]
    letters = {n for t in texts for n in re.findall(r"(?<![A-Za-z_])[A-Za-z](?!\w)", t)}
    unknowns = {spec.variable, *spec.variables, (spec.func or "").split("(")[0]} - {None, ""} or letters
    spec.expression = separate_unknown(spec.expression, unknowns, letters) if spec.expression else spec.expression
    spec.equations = [separate_unknown(e, unknowns, letters) for e in spec.equations]


def parse_problem(text: str) -> ProblemSpec:
    """Parse a question into a ProblemSpec (kind "unknown" when no parser recognises it)."""
    substituted = _substituted_question(str(text or ""))
    if substituted is not None:
        trial = parse_problem(substituted)
        if trial.parsed and trial.kind == "evaluate" and not trial.unaccounted:
            trial.text = str(text)
            return trial
    spec = ProblemSpec(text=str(text or ""))
    try:
        norm = normalize_math_text(strip_question_framing(spec.text))
    except ValueError as exc:
        spec.ambiguities.append(str(exc))
        return spec
    if not norm or len(norm) > 2000:  # a concrete math task is stated concisely; essays go to the model
        return spec
    # "Evaluate f(x) = x^2 + 3x at x = 2" defines f and asks for f(2); read as an equation it would multiply f by x and
    # "solve" for x. Restated as the definition plus the evaluation, which the structured parser reads exactly.
    norm = _EVAL_DEFINITION_RE.sub(lambda m: f"Let {m['f']}({m['v']}) = {m['body'].strip()}. Evaluate {m['f']}({m['at']}).", norm)
    low = norm.lower()
    _domain_and_assumptions(low, spec)
    original, notes = norm, []
    for parser in _PARSERS:
        trial = ProblemSpec(text=spec.text, domain=spec.domain, assumptions=dict(spec.assumptions))
        try:
            if parser is not _parse_structured and not notes and parser is _PARSERS[1]:
                # Not a structured task: single-formula definitions are substituted ("the derivative of f(x)" with
                # f(x) = x^2 + 1 becomes "the derivative of (x**2 + 1)") so the generic parsers see the actual task.
                sub = substitute_definitions(original)
                if sub is not None:
                    norm, notes = sub
                    low = norm.lower()
                norm = _separated_formula(norm, low)
                low = norm.lower()
            if parser(norm, low, trial):
                if trial.kind in ("sum", "series", "integrate", "limit") and _CONVERGENCE_RE.search(low) and not _ASKS_VALUE_RE.search(low):
                    spec.ambiguities.append("the question is whether it converges, which is not computed here")
                    return spec
                if _DIMENSION_LABEL_RE.fullmatch(trial.expression or "") and _DIMENSION_WORD_RE.search(original):
                    continue  # "the 3D Navier-Stokes problem": a dimension label, not the expression 3*D
                _separate_unknowns(trial)
                trial.unaccounted = list(dict.fromkeys([*trial.unaccounted, *_fidelity(trial, norm, low)]))
                trial.ambiguities.extend(notes)
                misread = [] if trial.kind == "structured" else misread_functions(original, [trial.expression or "", *trial.equations])
                if misread:
                    # The question defines these names as functions; a parse that multiplies by them answers a
                    # different problem. Reject it rather than solve the wrong thing.
                    spec.unaccounted = [f"function {name}" for name in misread]
                    spec.ambiguities.append(
                        f"the question defines {', '.join(misread)} as function(s); no supported parse keeps the function "
                        f"application, so the {trial.kind} reading was rejected")
                    return spec
                return trial
        except Exception:  # noqa: BLE001 - one parser's failure must not hide the others
            continue
    if defined := misread_functions(original, [original]):  # none of the parsers above keeps the functions of the question
        spec.unaccounted = [f"function {name}" for name in defined]
        spec.ambiguities.append(f"the question defines {', '.join(defined)} as function(s), and no supported parse keeps the function application")
    return spec


_MATH_INTENT_RE = re.compile(
    r"\b(?:solve|roots?|zeros?|simplify|factori[sz]e|derivative|differentiate|integra(?:te|l)|antiderivative|"
    r"limit|taylor|maclaurin|series|summation|eigen\w*|determinant|matrix|inverse|identity|prove|evaluate|"
    r"differential equation|ode|maxim\w*|minim\w*|extrem\w*|inequalit\w*|tangent|slope|gcd|lcm|prime|modulo|"
    r"divisors?|totient|recurrence|laplace|fourier|gradient|divergence|curl|laplacian|hessian|jacobian|"
    r"probability|distribution|binomial|poisson|variance|standard deviation|regression|correlation|t-?test|"
    r"confidence interval|percent)\b",
    re.I,
)


def has_math_intent(text: str) -> bool:
    return bool(_MATH_INTENT_RE.search(text or "")) or bool(re.search(r"[=^∫∑√]|\\frac|\\int", text or ""))


__all__ = [
    "LINALG_OPS",
    "ProblemSpec",
    "TaskKind",
    "extract_math",
    "has_math_intent",
    "normalize_math_text",
    "parse_problem",
    "plausible_symbol",
    "strip_question_framing",
]
