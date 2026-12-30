"""
The one safe parser for mathematical text written by users and models (SUP-1).

SymPy's parse_expr turns text into Python code and evaluates it, so a blacklist alone is not a boundary: Python
NFKC-normalises identifiers, and "Integer(1)._＿ｃｌａｓｓ＿＿" (full-width letters) reaches a real dunder. Here the text
is normalised first, non-ASCII is rejected, and the generated code is checked against an AST allowlist before it is
evaluated: names, numbers, arithmetic, comparisons, tuples and lists, and calls to whitelisted SymPy constructors and
functions. No attribute access, no names starting with "_", no lambda, comprehension, f-string or dict, and string
literals only as the name of a Symbol or Function or the digits of a number.
"""

from __future__ import annotations

import ast
import math
import re
import unicodedata
from typing import Any

import sympy as sp
from sympy.core.function import FunctionClass
from sympy.matrices import MatrixBase
from sympy.parsing.sympy_parser import (
    convert_xor,
    eval_expr,
    implicit_multiplication,
    implicit_multiplication_application,
    null,
    rationalize,
    standard_transformations,
    stringify_expr,
)

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication,
    convert_xor,
)
# Other ways to read the same text; what may be evaluated is the same for all three (validate_code).
# "2*x" but not "2 x": prose in front of a formula ("all roots of x^2") is an error, not a product of symbols.
EXPLICIT_PRODUCTS = standard_transformations + (convert_xor,)
# "2xy" is 2*x*y, not 2*xy: polynomials and right-hand sides in single-letter variables.
SPLIT_SYMBOLS = standard_transformations + (implicit_multiplication_application, convert_xor)
# "0.1" is the fraction 1/10: for a comparison, where 1 + 1e-20 may not become 1.
EXACT_DECIMALS = TRANSFORMATIONS + (rationalize,)

MAX_EXPRESSION_LENGTH = 8000

# Defence in depth on the normalised text; the AST check below is the boundary.
FORBIDDEN_RE = re.compile(r"__|import|eval|exec|getattr|setattr|delattr|globals|locals|open|os\.|sys\.|subprocess", re.I)


def _log10(x: Any) -> Any:
    return sp.log(x, 10)


def _log2(x: Any) -> Any:
    return sp.log(x, 2)


SAFE_NAMES: dict[str, Any] = {
    # Constants
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
    "I": sp.I,
    "oo": sp.oo,
    "inf": sp.oo,
    "infinity": sp.oo,
    "GoldenRatio": sp.GoldenRatio,
    "EulerGamma": sp.EulerGamma,
    "Catalan": sp.Catalan,
    # Elementary functions
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "atan2": sp.atan2,
    "acot": sp.acot,
    "asec": sp.asec,
    "acsc": sp.acsc,
    "arcsin": sp.asin,
    "arccos": sp.acos,
    "arctan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "coth": sp.coth,
    "asinh": sp.asinh,
    "acosh": sp.acosh,
    "atanh": sp.atanh,
    "sech": sp.sech,
    "csch": sp.csch,
    "asech": sp.asech,
    "acsch": sp.acsch,
    "acoth": sp.acoth,
    "arccot": sp.acot,
    "arcsec": sp.asec,
    "arccsc": sp.acsc,
    "arcsinh": sp.asinh,
    "arccosh": sp.acosh,
    "arctanh": sp.atanh,
    "sinc": sp.sinc,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "log10": _log10,
    "log2": _log2,
    "sqrt": sp.sqrt,
    "cbrt": sp.cbrt,
    "root": sp.root,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "sign": sp.sign,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
    "ceil": sp.ceiling,
    "re": sp.re,
    "im": sp.im,
    "conjugate": sp.conjugate,
    "arg": sp.arg,
    # Combinatorics & special functions
    "factorial": sp.factorial,
    "binomial": sp.binomial,
    "gamma": sp.gamma,
    "Gamma": sp.gamma,
    "loggamma": sp.loggamma,
    "digamma": sp.digamma,
    "polygamma": sp.polygamma,
    "beta": sp.beta,
    "erf": sp.erf,
    "erfc": sp.erfc,
    "erfi": sp.erfi,
    "Ei": sp.Ei,
    "Si": sp.Si,
    "Ci": sp.Ci,
    "zeta": sp.zeta,
    "besselj": sp.besselj,
    "bessely": sp.bessely,
    "besseli": sp.besseli,
    "besselk": sp.besselk,
    "legendre": sp.legendre,
    "hermite": sp.hermite,
    "chebyshevt": sp.chebyshevt,
    "chebyshevu": sp.chebyshevu,
    "laguerre": sp.laguerre,
    "Heaviside": sp.Heaviside,
    "heaviside": sp.Heaviside,
    "DiracDelta": sp.DiracDelta,
    "LambertW": sp.LambertW,
    # Calculus & algebra constructors
    "Derivative": sp.Derivative,
    "diff": sp.diff,
    "Integral": sp.Integral,
    "integrate": sp.integrate,
    "Sum": sp.Sum,
    "summation": sp.summation,
    "Product": sp.Product,
    "Limit": sp.Limit,
    "limit": sp.limit,
    "Function": sp.Function,
    "Symbol": sp.Symbol,
    "Number": sp.Number,
    "Rational": sp.Rational,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Matrix": sp.Matrix,
    "CRootOf": sp.CRootOf,
    "RootOf": sp.CRootOf,
    "Eq": sp.Eq,
    "Piecewise": sp.Piecewise,
    "Max": sp.Max,
    "Min": sp.Min,
    "Mod": sp.Mod,
}

# The constructors stringify_expr emits ("x" -> Symbol('x'), "2" -> Integer(2), "f(x)" -> Function('f')(x)); present
# in every environment so a caller's own name table does not have to list them.
_CONSTRUCTORS = {name: SAFE_NAMES[name] for name in ("Symbol", "Function", "Integer", "Float", "Rational")}
_SAFE_CALLABLE_IDS = frozenset(id(v) for v in SAFE_NAMES.values() if callable(v))

# Calls whose first argument may be a string literal, and what the string may look like. None of these evaluate it.
_NAME_STRING = re.compile(r"(?!.*__)[A-Za-z_][A-Za-z0-9_]*")  # no dunder, even as a name
_NUMBER_STRING = re.compile(r"[0-9.eE+\- /]+")
_STRING_ARG = {"Symbol": _NAME_STRING, "Function": _NAME_STRING, "Integer": _NUMBER_STRING,
               "Float": _NUMBER_STRING, "Rational": _NUMBER_STRING}

# Greek letters and a few operators written as Unicode: their ASCII names, so "ω t" still reads omega*t once
# non-ASCII text is refused. "λ" is "lamda" (SymPy's spelling) because lambda is a Python keyword.
_UNICODE_NAMES = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta", "η": "eta",
    "θ": "theta", "ι": "iota", "κ": "kappa", "λ": "lamda", "μ": "mu", "ν": "nu", "ξ": "xi", "ο": "omicron",
    "ρ": "rho", "σ": "sigma", "ς": "sigma", "τ": "tau", "υ": "upsilon", "φ": "phi", "χ": "chi", "ψ": "psi",
    "ω": "omega", "Γ": "Gamma", "Δ": "Delta", "Θ": "Theta", "Λ": "Lamda", "Ξ": "Xi", "Π": "Pi", "Σ": "Sigma",
    "Υ": "Upsilon", "Φ": "Phi", "Ψ": "Psi", "Ω": "Omega", "π": "pi", "∞": "oo",
}
_UNICODE_OPERATORS = {"−": "-", "–": "-", "×": "*", "·": "*", "⋅": "*", "÷": "/", "≤": "<=", "≥": ">=", "≠": "!="}

_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Load, ast.Constant, ast.Tuple,
    ast.List, ast.keyword, ast.Subscript, ast.Slice,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv, ast.USub, ast.UAdd, ast.Not,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq,
)


_SUPERSCRIPTS = re.compile("[⁰¹²³⁴-⁹⁺⁻⁽⁾ⁿⁱˣʸᵗᵃᵇᵏᵐ]+")


def _superscript_power(m: re.Match[str]) -> str:
    return "**(" + unicodedata.normalize("NFKC", m.group(0)) + ")"


_GREEK = "".join(ch for ch in _UNICODE_NAMES if ch.isalpha())
_GREEK_WORD = re.compile(rf"[A-Za-z0-9_]*[{_GREEK}](?:[A-Za-z0-9{_GREEK}]|_(?=[A-Za-z0-9{_GREEK}]))*")
_GREEK_INDEX = re.compile(rf"([{_GREEK}])([ₐ-ₜᵢ-ᵥ]+)([A-Za-z{_GREEK}])?")
# Letters after a Greek one that are its index. Any other two or three are factors, as in ρgh; more are one name.
_INDEX = re.compile(r"(?:[xyzr]{2}|tt|th|el|cr|crit|in|out|max|min|avg|ave|eff|tot|ref|rms|res|rel|sat|air|oil|gas|liq)(?![A-Za-z0-9])")
_WRITTEN_WITHOUT_BRACKET = re.compile(r"(?:a|arc)?(?:sin|cos|tan|cot|sec|csc)h?|exp|ln|log|sqrt")
_POWER = re.compile(r"\s*(?:\^|\*\*)\s*(?:\d+|\([^()]*\))|[⁰¹²³⁴-⁹⁻ⁿ]+")
_MICRO_UNIT = re.compile(r"μ(?:m|s|g|A|V|F|H|C|W|J|N|K|L|l|T|Pa|mol|rad)")


def _written_factors(word: str, known: Any) -> list[str]:
    """"2πft" as 2, π, f, t. A name in `known` stays whole, and an index with its letter."""
    out: list[str] = []
    while word:
        end = next((i for i in range(len(word), 1, -1) if "".join(_UNICODE_NAMES.get(c, c) for c in word[:i]) in known), 0)
        if end or word[0] in _GREEK:
            if not end and word[0] == "Δ":  # the change of a quantity is one quantity
                end = 1 + len((re.match(rf"[A-Za-z][A-Za-z0-9_]*|[{_GREEK}]?(?:_[A-Za-z0-9]+|\d+)?", word[1:]) or [""])[0])
            elif not end:
                index = re.match(r"_(?:\d+|[A-Za-z]+\d*)", word[1:]) or (word[0] != "π" and (re.match(r"\d+", word[1:]) or _INDEX.match(word, 1)))
                end = 1 + (len(index[0]) if index else 0)
        elif word[0].isdigit():
            end = len(re.match(r"\d+(?:[eE]\d+)?", word)[0])
        else:
            letters = re.match(r"[A-Za-z]*", word)[0]
            function = next((i for i in range(len(letters)) if _WRITTEN_WITHOUT_BRACKET.fullmatch(letters, i)), None)
            if letters[-1:] == "d" and len(letters) < 3 and word[len(letters):][:1] in tuple(_GREEK):  # dθ, or r dθ
                end = len(letters) + 1 if len(letters) == 1 else 1
            elif function == 0:
                end = len(letters)
            elif not out or 3 < (function or len(letters)):  # the name in front of a Greek letter, or a word after it
                name = re.match(r"\w[A-Za-z0-9_]*", word)[0]
                end = next((i for i in range(1, len(name)) if _WRITTEN_WITHOUT_BRACKET.fullmatch(name, i)), len(name))  # n1 of n1sinθ
            elif not letters:
                raise ValueError(f"The index in {word} cannot be read; write it with an underscore behind its letter, such as σ_max.")
            else:
                end = len(re.match(r"[A-Za-z](?:_[A-Za-z0-9]+|\d+)?", word)[0])
        out.append(word[:end])
        word = word[end:]
    return out


def separate_indexed(text: str) -> str:
    """A number written as an index ends its name: "x₁x₂" is x₁ times x₂, and "n₁sin(θ₁)" is no function n1sin. A fraction
    of one character is the number it stands for, "2½" with its whole part."""
    text = re.sub(r"(\d*)([¼-¾⅐-⅞])", lambda m: f"({m[1] and m[1] + '+'}{unicodedata.normalize('NFKC', m[2]).replace('⁄', '/')})", text)
    text = re.sub(r"\blog([₂]|₁₀)([a-z])(?![\w(])", r"log\1(\2)", text)
    return re.sub(r"(?<!lo)([A-Za-z][₀-₉]+)(?=[a-z]|[A-Z][₀-₉])", r"\1*", text)


# σ_{max}, σ_{θθ}, v_θ and τ_rθ: an index in braces next to a Greek letter, one that begins with a Greek letter, and two coordinates.
_GREEK_IN_INDEX = re.compile(rf"(?<=[{_GREEK}])_\{{([A-Za-z0-9{_GREEK}]+)\}}|(?<=\w)_\{{([A-Za-z0-9]*[{_GREEK}][A-Za-z0-9{_GREEK}]*)\}}|"
                             rf"(?<=[στεγ])_([xyzrθφ]{{2}})(?!\w)|(?<=\w)_([{_GREEK}]+\d*)")


def _spelled_index(m: re.Match[str]) -> str:
    index = "".join(_UNICODE_NAMES.get(c, c) for c in next(g for g in m.groups() if g))
    return f"_{index}" + ("*" if re.match(r"\w", m.string[m.end():]) else "")


def separate_greek(text: str, known: Any = ()) -> str:
    """The products and functions that are written without a sign next to a Greek letter, with it: "2πft" as "2π*f*t",
    "mω²" as "m*ω²", "sinωt" as "sin(ω*t)". Spelled out as they stood, π and r became one name pir, and the derivative of
    πr² was 0. ValueError where such a product follows a / or a power sign, since its end is then a guess."""
    text = _GREEK_IN_INDEX.sub(_spelled_index, text)
    out, at = "", 0
    for m in _GREEK_WORD.finditer(text):
        if m.start() < at:
            continue
        factors = _written_factors(m[0], known)
        out, at = out + text[at:m.start()], m.end()
        if len(factors) > 1 and re.search(r"(?:/|\^|\*\*)\s*[-+]?\s*(?:\d+\.)?$", out) and not _MICRO_UNIT.fullmatch(m[0]):
            raise ValueError(f"It is not clear how much of {m[0]} belongs to the sign before it; put the denominator or the exponent in "
                             f"brackets, as in 1/({'*'.join(factors)}).")
        parts: list[str] = []
        while factors:
            part = factors.pop(0)
            if factors and _WRITTEN_WITHOUT_BRACKET.fullmatch(part):
                stop = next((i for i, f in enumerate(factors) if _WRITTEN_WITHOUT_BRACKET.fullmatch(f)), len(factors))
                power = _POWER.match(text, at) if stop == len(factors) else None  # sin ω² is the sine of a square
                at = power.end() if power else at
                part = f"{part}({'*'.join(factors[:stop])}{power[0] if power else ''})"
                factors = factors[stop:]
            parts.append(part)
        joined = "".join(p if i == 0 or (i == 1 and parts[0].isdigit()) else " " + p if re.fullmatch(rf"d[{_GREEK}]\w*", p) else "*" + p
                         for i, p in enumerate(parts))
        out += joined
    return out + text[at:]


def normalize_math_text(text: str, known: Any = ()) -> str:
    """NFKC-normalise (what Python does to identifiers), spell Greek letters and Unicode operators in ASCII, and
    refuse any other non-ASCII character, so what is checked is exactly what would be evaluated. A superscript is a
    power: NFKC alone makes the name x2 of x². `known`: names that are defined, and are not taken apart."""
    s = _SUPERSCRIPTS.sub(_superscript_power, separate_indexed(text))
    s = _GREEK_INDEX.sub(lambda m: f"{m[1]}_{m[2]}" + (f"*{m[3]}" if m[3] else ""), s)
    s = separate_greek(unicodedata.normalize("NFKC", s), known)
    s = "".join(_UNICODE_NAMES.get(ch, _UNICODE_OPERATORS.get(ch, ch)) for ch in s)
    bad = next((ch for ch in s if ord(ch) > 127), None)
    if bad is not None:
        raise ValueError(f"Expression contains the non-ASCII character {bad!r} (U+{ord(bad):04X}).")
    return s


def check_math_text(text: str, known: Any = ()) -> str:
    """The normalised, stripped text, or ValueError when it is empty, too long or uses a forbidden token."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expression must be a non-empty string.")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression exceeds maximum length ({MAX_EXPRESSION_LENGTH} characters).")
    s = normalize_math_text(text, known)
    if FORBIDDEN_RE.search(s) or re.search(r"\blambda\s*:", s):
        raise ValueError("Expression contains forbidden tokens or dunder attributes.")
    return s.strip()


def is_safe_identifier(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name or ""))


def _safe_callable(value: Any) -> bool:
    if id(value) in _SAFE_CALLABLE_IDS or isinstance(value, FunctionClass):
        return True  # whitelisted SymPy functions, and defined or undefined SymPy function classes (Function('y'))
    return isinstance(value, type) and issubclass(value, (sp.Basic, MatrixBase))


def _reject(node: ast.AST, why: str) -> None:
    raise ValueError(f"Expression is not plain mathematics ({why}: {type(node).__name__}).")


# An exact integer power is computed eagerly by SymPy: 9**9**9**9 would never finish. A literal power whose result
# would have more than MAX_POWER_DIGITS decimal digits is refused before evaluation.
MAX_POWER_DIGITS = 100_000


def _int_literal(node: ast.AST) -> int | None:
    """The value of an integer literal, Integer(n), or a negated one; None for anything else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _int_literal(node.operand)
        return -inner if inner is not None else None
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Integer"
            and len(node.args) == 1 and not node.keywords):
        return _int_literal(node.args[0])
    return None


def _int_bound(node: ast.AST) -> float | None:
    """log10 of a bound on the size of an arithmetic of integer literals ((1+1), 10**5 + 1, 3*7), without computing
    it; None when something else than integer literals is in it. A decimal read as a fraction counts with its digits."""
    value = _int_literal(node)
    if value is not None:
        return math.log10(abs(value)) if abs(value) > 1 else 0.0
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Rational" and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
        digits, _, exponent = node.args[0].value.lower().partition("e")
        return len(digits) + abs(int(exponent)) if re.fullmatch(r"[-+]?\d{1,9}", exponent or "0") else math.inf
    if isinstance(node, ast.UnaryOp):
        return _int_bound(node.operand)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv)):
        left, right = _int_bound(node.left), _int_bound(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Mult):
            return left + right
        # The larger digit count of numerator and denominator: a quotient of integers is kept as a fraction.
        return max(left, right) + (math.log10(2) if isinstance(node.op, (ast.Add, ast.Sub)) else 0.0)
    return _literal_power_digits(node) if _power_parts(node) is not None else None


def _small_int(node: ast.AST) -> int | None:
    """The value of a short sum, difference or product of integer literals, or None."""
    value = _int_literal(node)
    if value is not None:
        return value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _small_int(node.operand)
        return None if inner is None else (-inner if isinstance(node.op, ast.USub) else inner)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        left, right = _small_int(node.left), _small_int(node.right)
        if left is None or right is None or max(abs(left), abs(right)) > 10**30:
            return None
        return left + right if isinstance(node.op, ast.Add) else left - right if isinstance(node.op, ast.Sub) else left * right
    return None


# Functions SymPy evaluates eagerly on integer literals, whose cost grows with the argument's value: factorial(10**7)
# runs for minutes. Arguments above 10**MAX_COMBINATORIAL_DIGITS are refused (the result would have ~10**5 digits).
_EAGER_COMBINATORIAL = frozenset({"factorial", "factorial2", "binomial", "gamma", "subfactorial", "fibonacci",
                                  "lucas", "catalan", "bell", "harmonic", "primorial", "RisingFactorial",
                                  "FallingFactorial", "rf", "ff", "bernoulli", "euler", "partition"})
MAX_COMBINATORIAL_DIGITS = 4


def _power_parts(node: ast.AST) -> tuple[ast.AST, ast.AST] | None:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return node.left, node.right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Pow" and len(node.args) == 2:
        return node.args[0], node.args[1]
    return None


def _literal_power_digits(node: ast.AST) -> float | None:
    """Approximate decimal digits of a literal integer (or literal power tower), without computing it; None when
    the node is not built from integer literals only. inf when the size itself is too large to represent."""
    value = _small_int(node)
    if value is not None:
        return math.log10(abs(value)) if abs(value) > 1 else 0.0
    parts = _power_parts(node)
    if parts is None:
        return _int_bound(node)
    base, exp = parts
    base_val = _small_int(base)
    if base_val is not None and abs(base_val) <= 1:
        return 0.0  # 0, 1 and -1 to any power stay small
    base_digits = _literal_power_digits(base)
    exp_digits = _literal_power_digits(exp)
    if base_digits is None or exp_digits is None:
        return None
    if exp_digits > 15:
        return math.inf
    exp_val = _small_int(exp)
    exponent = float(exp_val) if exp_val is not None else 10.0**exp_digits
    if exponent <= 0:
        return 0.0
    return base_digits * exponent


def validate_code(code: str, env: dict[str, Any]) -> None:
    """Check the Python code stringify_expr generated against the allowlist; ValueError when anything else is used."""
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid syntax: {exc.msg}") from exc
    allowed_strings: set[int] = set()
    for node in ast.walk(tree):  # breadth-first: a call is seen before its arguments
        if not isinstance(node, _ALLOWED_NODES):
            _reject(node, "construct not allowed")
        if _power_parts(node) is not None:
            digits = _literal_power_digits(node)
            if digits is not None and digits > MAX_POWER_DIGITS:
                raise ValueError(
                    f"Expression is too large to evaluate exactly (an integer power with more than {MAX_POWER_DIGITS} "
                    "digits); use floating point or a symbolic exponent."
                )
        if isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id not in env:
                _reject(node, f"unknown name {node.id!r}")
        elif isinstance(node, ast.keyword):
            if node.arg is None or node.arg.startswith("_"):
                _reject(node, "keyword argument not allowed")
            if not (isinstance(node.value, ast.Constant) and isinstance(node.value.value, (bool, int, float))):
                _reject(node, f"keyword {node.arg!r} must be a number or True/False")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if not _safe_callable(env.get(func.id)):
                    _reject(node, f"call to {func.id!r} not allowed")
                if func.id in _EAGER_COMBINATORIAL:
                    for arg in node.args:
                        digits = _literal_power_digits(arg)
                        if digits is not None and digits > MAX_COMBINATORIAL_DIGITS:
                            raise ValueError(
                                f"{func.id}() of an integer with more than {MAX_COMBINATORIAL_DIGITS} digits is too large "
                                "to evaluate exactly; use loggamma or Stirling's approximation (AUDIT-016)."
                            )
                pattern = _STRING_ARG.get(func.id) if env.get(func.id) is SAFE_NAMES.get(func.id) else None
                first = node.args[0] if node.args else None
                if pattern is not None and isinstance(first, ast.Constant) and isinstance(first.value, str):
                    if not pattern.fullmatch(first.value):
                        _reject(node, f"string argument {first.value!r} not allowed")
                    allowed_strings.add(id(first))
            elif not (isinstance(func, ast.Call) and isinstance(func.func, ast.Name)
                      and env.get(func.func.id) is sp.Function):
                _reject(node, "only named functions may be called")  # Function('f')(x) is the one nested form
        elif isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, str):
                if id(node) not in allowed_strings:
                    _reject(node, "string literal not allowed")
            elif not (v is None or isinstance(v, (bool, int, float, complex))):
                _reject(node, "constant not allowed")


_CONDITION_RE = re.compile(r"\bif\b.+\belse\b|\b(?:and|or|not)\b|[&|]|(?<![\w.])(?:max|min)\s*\(")
_CONDITION_NAMES: dict[str, Any] = {"And": sp.And, "Or": sp.Or, "Not": sp.Not, "Max": sp.Max, "Min": sp.Min, "Piecewise": sp.Piecewise}


class _Conditions(ast.NodeTransformer):
    """Python's spelling of a case or a limit as SymPy's: "a if c else b" is Piecewise((a, c), (b, True))."""

    def __init__(self, taken: set[str]) -> None:
        self.taken = taken

    @staticmethod
    def _call(name: str, args: list[ast.expr]) -> ast.Call:
        return ast.Call(func=ast.Name(name, ast.Load()), args=args, keywords=[])

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        compares = (ast.Compare,) if not isinstance(node.test, ast.Call) else (ast.Call,)
        if not isinstance(node.test, compares) or (isinstance(node.test, ast.Call) and getattr(node.test.func, "id", "") not in ("And", "Or", "Not")):
            return node  # no condition: refused by validate_code
        return self._call("Piecewise", [ast.Tuple([node.body, node.test], ast.Load()),
                                        ast.Tuple([node.orelse, ast.Constant(True)], ast.Load())])

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        return self._call("And" if isinstance(node.op, ast.And) else "Or", node.values)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, (ast.BitAnd, ast.BitOr)):
            return self._call("And" if isinstance(node.op, ast.BitAnd) else "Or", [node.left, node.right])
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        return self._call("Not", [node.operand]) if isinstance(node.op, ast.Not) else node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if len(node.ops) == 1:
            return node
        sides = [node.left, *node.comparators]  # 0 < x < 1
        return self._call("And", [ast.Compare(sides[i], [op], [sides[i + 1]]) for i, op in enumerate(node.ops)])

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in ("max", "min") and node.func.id not in self.taken and len(node.args) > 1:
            node.func = ast.Name(node.func.id.capitalize(), ast.Load())
        return node


_IF_CALL_RE = re.compile(r"\bif\s*\(", re.I)


def spreadsheet_ifs(text: str) -> str:
    """"if(x > 0, a, b)", as a spreadsheet writes it, as "((a) if (x > 0) else (b))"; other text unchanged."""
    for m in reversed(list(_IF_CALL_RE.finditer(text))):  # the inner ones first
        depth, commas, end = 1, [], None
        for i in range(m.end(), len(text)):
            depth += {"(": 1, "[": 1, ")": -1, "]": -1}.get(text[i], 0)
            if depth == 0:
                end = i
                break
            if text[i] == "," and depth == 1:
                commas.append(i)
        if end is None or len(commas) != 2:
            continue
        condition, yes, no = text[m.end():commas[0]], text[commas[0] + 1:commas[1]], text[commas[1] + 1:end]
        text = f"{text[:m.start()]}(({yes.strip()}) if ({condition.strip()}) else ({no.strip()})){text[end + 1:]}"
    return text


def written_conditions(text: str, taken: set[str] | None = None) -> str:
    """The text with Python's conditional expressions, "and"/"or"/"not", "&"/"|" and max()/min() written as the SymPy
    functions this parser knows. A text without them, or one that is not Python, is returned unchanged. This only
    rewrites text: what may be evaluated is decided by validate_code afterwards."""
    text = spreadsheet_ifs(text)
    if not _CONDITION_RE.search(text):
        return text
    try:
        tree = ast.parse(text.replace("^", "**"), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return text
    return ast.unparse(_Conditions(taken or set()).visit(tree))


_LOG_WITH_BASE = re.compile(r"(?<![A-Za-z_.])(?<![A-Za-z_]\d)(?:log_\(?\s*(10|2)\s*\)?|(lg))\s*(?=\()")
_POWER_OF_FUNCTION = re.compile(r"(?<![A-Za-z_.])(?<![A-Za-z_]\d)([a-z]\w*)\s*(?:\*\*|\^)\s*(?:\(\s*(-?\d+)\s*\)|(-?\d+))\s*(?=\()")


def _written_functions(text: str, env: dict[str, Any]) -> str:
    """lg(x) and log_10(x) as log10(x), and sin^2(x) as (sin(x))**2, as they are written on paper."""
    text = _LOG_WITH_BASE.sub(lambda m: m.group(0) if m.group(2) and "lg" in env else "log2" if m.group(1) == "2" else "log10", text)
    for m in reversed(list(_POWER_OF_FUNCTION.finditer(text))):
        name, power = m.group(1), m.group(2) or m.group(3)
        if not isinstance(env.get(name), FunctionClass) and name not in ("log10", "log2"):
            continue
        if power.startswith("-"):
            raise ValueError(f"{name}^{power}(...) can be the inverse function or a reciprocal; write one of them, such as 1/{name}(x).")
        depth = 0
        for i in range(m.end(), len(text)):
            depth += {"(": 1, ")": -1}.get(text[i], 0)
            if depth == 0:
                text = f"{text[:m.start()]}({name}{text[m.end():i + 1]})**{power}{text[i + 1:]}"
                break
    return text


_GREEK_NAMES = frozenset(_UNICODE_NAMES.values()) | {"lambda", "varphi", "vartheta", "varepsilon", "varrho", "varsigma"}
_NAME_OR_NUMBER = re.compile(r"([A-Za-z_]\w*)(\s*\()?|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")  # "2sin(x)" is 2 and sin
# f(x) and u(t - 2): a name in front of a variable alone, and for the usual names of a function also of a shifted one.
_FUNCTION_OR_FACTOR = re.compile(
    r"(?<![A-Za-z_.])(?<![A-Za-z_]\d)((?:[A-Za-z]_?)[A-Za-z0-9]?|[A-Za-z]{2,8})\s*\(\s*([A-Za-z]|[a-z]{2,8})\s*([-+]\s*\d[\d.]*\s*)?\)")
# Names nobody gives to a factor in front of a bracket.
_FUNCTION_LIKE = re.compile(
    r"(?:log|ln|lg|exp)_?\d*|(?:a|ar|arc)?(?:sin|cos|tan|cot|sec|csc|cosec|tg|ctg|sen)h?_?\d*|arc\w+|sqrt|abs|"
    r"bessel\w*|hankel\w*|airy\w*|erf\w*|sgn|signum|rect|step|unitstep|sinc", re.I)
_ALSO_LETTERS = ("gamma", "Gamma", "beta", "zeta", "Ei", "Si", "Ci")
_BESSEL_OR_FACTOR = re.compile(r"(?<![\w.])([JY])_?([0-9])\s*\([^()+-]*\)")


def _refuse_unknown_functions(text: str, env: dict[str, Any], *, split: bool) -> None:
    """A bracket after a name that is not known is a product: right for omega(t - 1), P(1 + i) and rho_0(1 + a), but
    log7(x) = 2 was solved as x = 2/log7. A name that looks like a function, or a plain word, is an error instead."""
    for m in _BESSEL_OR_FACTOR.finditer(text):
        if not {m.group(1) + m.group(2), f"{m.group(1)}_{m.group(2)}"} & set(env):
            name = m.group(1) + m.group(2)
            raise ValueError(f"{name}(...) can be a Bessel function or a product; write "
                             f"bessel{m.group(1).lower()}({m.group(2)}, ...) or {name}*(...).")
    for m in _NAME_OR_NUMBER.finditer(text):
        name, called = m.group(1), bool(m.group(2))
        if not name or name in env or name in _GREEK_NAMES:
            continue
        if not called and re.fullmatch(r"log_?\d+", name):
            raise ValueError(f"Write the argument of {name} in brackets: {name}(x).")
        word = not split and len(name) > 2 and name.isalpha() and name.islower()
        if called and (glued := re.fullmatch(r"(\w*\d)(sin|cos|tan|exp|ln|log|sqrt)", name)):
            raise ValueError(f"{name} is no function. For a product write {glued[1]}*{glued[2]}(...).")
        if called and (word or _FUNCTION_LIKE.fullmatch(name)):
            known = f" Did you mean {name.lower()}?" if name.lower() != name and name.lower() in SAFE_NAMES else ""
            raise ValueError(f"Unknown function {name}.{known} For a product write {name}*(...).")
    for m in _FUNCTION_OR_FACTOR.finditer(text):
        name, inside = m.group(1), m.group(2)
        constant = name in ("E", "I") and env.get(name) is SAFE_NAMES[name]  # E(x) is a field, not e times x
        if (name in env and not constant) or inside == name or (m.group(3) and name not in ("u", "U", "H", "W", "f")):
            continue
        if (len(name) < 3 or name in _GREEK_NAMES) and (len(inside) == 1 or inside in _GREEK_NAMES):
            step = " For the unit step write Heaviside(...)." if name in ("u", "U", "H") else " For Lambert's function write LambertW(...)." if name == "W" else ""
            raise ValueError(f"{m.group(0)} can be a function of {inside} or a product; write the formula of the function, or {name}*(...).{step}")


def refuse_hidden_variable(names: Any, variable: str) -> None:
    """ValueError when a variable that the expression does not have stands inside one of its names: the derivative of
    exp(-rt) by t came out as 0, since rt was read as one quantity."""
    for name in sorted({str(n) for n in names} - _GREEK_NAMES):
        greek = max((g for g in _GREEK_NAMES if len(g) > 1 and name.startswith(g)), key=len, default="")
        first = m[0] if (m := re.match(rf"(?:{greek or '[A-Za-z]'})\d+", name)) else greek  # omega0 of omega0t
        rest = name[len(first):]
        if len(variable) == 1 and variable in rest and rest.isalpha() and len(rest) < 4 and (first or len(rest) > 1):
            product = "*".join([first, *rest] if first else rest)
            raise ValueError(f"{name} was read as one name, not as a product with {variable}. Write {product} for the product; if {name} is one quantity "
                             f"that does not depend on {variable}, write it with an underscore, such as {name[:-1]}_{name[-1]}.")


# Names that are one quantity whatever stands around them, and units behind a number.
_QUANTITIES = frozenset("KE PE Re Pr Nu pH max min avg net tot ref sat tax".split())
_UNITS = frozenset("kN kW kV kA mA mV mW mN mH mF nF pF mm cm km nm kg mg ms ns Hz Pa MN MW MV GW".split())
# An index behind the unknown: T and Tc, V and Vin, v and vi.
_INDEXED = re.compile(r"[A-Z][abcdfghijlmopswxyz]|[a-z][cfio]|v[xyz]|[A-Za-z](?:in|th|eq|cr|dc|ac|oc|sc|av)")


def _is_a_quantity(name: str, variable: str, letters: Any, text: str) -> bool:
    """Whether a name that holds the letter of the unknown is a quantity of its own, as KE and Tc are next to E and T. An index
    that is also a symbol of the text is one only where products are written out, as in m*c*(T - Tc)."""
    if name in _QUANTITIES or name.startswith("Delta"):
        return True
    if name == "d" + variable:  # a difference, but not where a dt shows that it is a differential
        return not any(re.fullmatch("d[A-Za-z]", n) for n in {*letters} - {name})
    if name[0] not in letters and re.search(rf"(?<!\w){name}\s*\*\s*{variable}(?!\w)", text):  # nobody writes a*x*x as ax*x
        return True
    if name[:1] != variable or not _INDEXED.fullmatch(name):
        return False
    return name[1:] not in letters or (name[1:] not in "xyz" and bool(re.search(r"(?<!\*)\*(?!\*)", text)))


def refuse_glued_variable(names: Any, variable: str, text: str) -> list[str]:
    """refuse_hidden_variable for an expression that has the variable, and glued to another letter as well: "x^2 + kx = 0" was
    solved with a constant kx. Returns the names that are read as quantities of their own."""
    every = {str(n) for n in names} | {variable}
    own = sorted(n for n in every - {variable} if len(n) > 1 and variable in n and _is_a_quantity(n, variable, every, text))
    refuse_hidden_variable(every - {*own}, variable)
    return own


def quantities_note(own: Any) -> dict[str, str]:
    """What a result says about the names that refuse_glued_variable kept whole."""
    return {"note": f"read as one quantity each, which does not depend on the unknown: {', '.join(sorted({*own}))}"} if own else {}


_OPEN_FUNCTION = re.compile(rf"(?<![A-Za-z])(?:{_WRITTEN_WITHOUT_BRACKET.pattern})(?:(?:\^|\*\*)(?:\w+|\(\d+\)))?\s*$")  # in front of the x of "sin kx"
_SHORT_WORDS = frozenset("if of is it in on to or as so no we be".split())  # "f'(x) if f(x) = x^2"
_TWO_LETTERS = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)?([A-Za-z]\d*)([A-Za-z])(?!\w)")


def separate_unknown(text: str, unknowns: Any, letters: Any = (), words: Any = ()) -> str:
    """The products of two letters that hold an unknown of a question, with their sign: "ky" of dy/dx = ky, "bx" of
    ax^2 + bx + c = 0. The factor stands before the unknown, or is a symbol of the question too. All other names stay whole,
    and refuse_glued_variable decides about them. `letters`: symbols that stand elsewhere in the question; `words`: names that are prose."""
    unknowns = {u for u in unknowns if u and len(u) == 1}
    letters = unknowns | {*letters} | {*re.findall(r"(?<![A-Za-z_])[A-Za-z](?!\w)", text)}

    def product(m: re.Match[str]) -> str:
        number, first, last = m[1] or "", m[2], m[3]
        name, before, after = first + last, text[:m.start()], text[m.end():]
        if not unknowns & {first, last} or name in SAFE_NAMES or name in _GREEK_NAMES or name in _QUANTITIES or name in _SHORT_WORDS or name in words or first == "d":
            return m[0]
        if name in _UNITS and (number or re.search(r"\d\s*$", before)) or re.search(r"[*/^]\s*[-+]?\s*$", before) or _OPEN_FUNCTION.search(before) or re.match(rf"\s*\*|\s*{last}(?![\w'(])", after):
            return m[0]  # kx*x: products are written out, so kx is a name. 1/kx: it is not clear what the / divides
        if last not in unknowns and (last not in letters or _INDEXED.fullmatch(name)):
            return m[0]
        bracket = re.match(r"\s*\(\s*\w*\s*\)|\s*(\()", after)  # P(1 - P/K) is a product, x(t) is not
        return f"{number}{'*' if number else ''}{first}*{last}{'*' if bracket and bracket[1] else ''}"

    return _TWO_LETTERS.sub(product, text)


def parse_math(
    text: str,
    env: dict[str, Any] | None = None,
    transformations: tuple[Any, ...] = TRANSFORMATIONS,
) -> Any:
    """Parse mathematical text into a SymPy object with the names in `env` (SAFE_NAMES when None). The text is
    normalised and checked, the generated code is validated, and only then evaluated, with no builtins."""
    local_dict: dict[str, Any] = {**_CONSTRUCTORS, **(SAFE_NAMES if env is None else env)}
    cleaned = check_math_text(text, local_dict)
    global_dict: dict[str, Any] = {"__builtins__": {}}
    rewritten = written_conditions(cleaned, set(local_dict))
    if rewritten != cleaned:
        cleaned, local_dict = rewritten, {**local_dict, **_CONDITION_NAMES}
    # Separate adjacent digits and j/J so Python's tokenizer does not lex it as a complex imaginary literal (16j -> 16*I),
    # allowing j/J to be bound to a declared Symbol or local variable.
    cleaned = re.sub(r"(?<=\d)\s*([jJ])\b", r" * \1", cleaned)
    # A decay constant is often written "lambda", which Python keeps for itself. A name bound to it keeps its own spelling.
    if re.search(r"\blambda\b", cleaned):
        cleaned = re.sub(r"\blambda\b", "lamda", cleaned)
        if "lambda" in local_dict:
            local_dict["lamda"] = local_dict["lambda"]
    cleaned = _written_functions(cleaned, local_dict)
    for name in _ALSO_LETTERS:
        # γ = 1.4, a circulation Γ and an inlet concentration Ci are quantities where no bracket follows
        if local_dict.get(name) is SAFE_NAMES[name] and re.search(rf"(?<![A-Za-z_]){name}\b(?!\s*\()", cleaned) \
                and not re.search(rf"(?<![A-Za-z_]){name}\s*\(", cleaned):
            local_dict[name] = sp.Symbol(name)
    if implicit_multiplication in transformations or implicit_multiplication_application in transformations:
        _refuse_unknown_functions(cleaned, local_dict, split=implicit_multiplication_application in transformations)
    code = stringify_expr(cleaned, local_dict, global_dict, transformations)
    validate_code(code, local_dict)
    try:
        return eval_expr(code, local_dict, global_dict)
    finally:
        # parse_expr's bookkeeping for names it bound to Symbol/Function while transforming
        for name in local_dict.pop(null, ()):
            local_dict[name] = null


_NAME_OR_BRACKET = r"(?:[A-Za-z_]\w*|\()"
_E_IS_BASE = re.compile(r"(?<![\w.])E\s*(?:\*\*|\^)\s*(?!2(?![\w.]))")
_E_IS_FACTOR = re.compile(rf"(?<![\w.])E\s*(?:\*(?!\*)|/)\s*{_NAME_OR_BRACKET}|[\w)]\s*(?:(?<!\*)\*|/)\s*E(?!\w)")
_E_TIMES_I = re.compile(r"(?<![\w.])E\s*\*?\s*I(?!\w)")
_CURRENT = re.compile(r"(?<![\w.])I\s*(?:\*\s*R\w*\b|(?:\*\*|\^)\s*2(?![\w.]))|(?<!\w)R\w*\s*\*\s*I(?!\w)")


def quantity_letters(text: str, named: Any = ()) -> dict[str, sp.Symbol]:
    """E and I where an equation uses them as quantities: Young's modulus or an energy, a current or a second moment of area.

    Read as Euler's number and the imaginary unit, "V = I*R" gave R = -I*V, and "E*I*v'' = P*(L - x)" a deflection with
    i/e in it, both of which satisfy the equation as it was read. A letter counts as a quantity when the caller names it, in
    the product E*I, as I*R or I^2, E as a factor, and I in a side that is one product."""
    out = {str(n): sp.Symbol(str(n)) for n in named if str(n) in ("E", "I")}
    sides = [s.strip() for s in re.split(r"==?", text or "")]
    if _E_TIMES_I.search(text or ""):
        out.update(E=sp.Symbol("E"), I=sp.Symbol("I"))
    if _E_IS_FACTOR.search(text or "") and not _E_IS_BASE.search(text or ""):
        out["E"] = sp.Symbol("E")
    if _CURRENT.search(text or "") or (len(sides) == 2 and any(_one_term_with_i(s) for s in sides) and not _complex_numbers(sides)):
        out["I"] = sp.Symbol("I")
    return out


_NUMBER = r"\d+(?:\.\d+)?"
_COMPLEX_NUMBER = re.compile(rf"[+-]?\s*(?:{_NUMBER}\s*[+-]\s*(?:{_NUMBER}\s*\*?\s*)?I|{_NUMBER}\s*\*?\s*I\s*[+-]\s*{_NUMBER}|{_NUMBER}\s*\*?\s*I)(?!\w)")


def _complex_numbers(sides: list[str]) -> bool:
    """Whether the I of an equation is the imaginary unit: it holds a number like 3 + 4*I, or only one small letter besides
    I ("z*I = 5"). With a second name, or a capital one ("V*I = 100"), a product with I is one of quantities."""
    if any(_COMPLEX_NUMBER.search(s) for s in sides):
        return True
    names = {n for s in sides for n in re.findall(r"[A-Za-z_]\w*", s)} - {"I"}
    return len(names) == 1 and all(len(n) == 1 and n.islower() for n in names)


def _one_term_with_i(side: str) -> bool:
    """Whether a side is one product that holds I and another name: "I*(R + r)", "V*I", but not "1 + I*w" or "2*I"."""
    if re.search(r"\b(?:exp|e\s*(?:\*\*|\^))", side):
        return False
    depth, flat = 0, ""
    for ch in side.lstrip("+- "):
        depth -= ch == ")"
        flat += ch if depth == 0 else ""
        depth += ch == "("
    letters = set(re.findall(r"[A-Za-z_]\w*", flat))
    return "I" in letters and not re.search(r"[+-]", flat) and (len(letters) > 1 or "(" in flat)


__all__ = [
    "EXACT_DECIMALS",
    "EXPLICIT_PRODUCTS",
    "FORBIDDEN_RE",
    "MAX_EXPRESSION_LENGTH",
    "SAFE_NAMES",
    "spreadsheet_ifs",
    "SPLIT_SYMBOLS",
    "TRANSFORMATIONS",
    "check_math_text",
    "is_safe_identifier",
    "normalize_math_text",
    "parse_math",
    "quantities_note",
    "quantity_letters",
    "refuse_glued_variable",
    "refuse_hidden_variable",
    "separate_greek",
    "separate_indexed",
    "separate_unknown",
    "validate_code",
    "written_conditions",
]
