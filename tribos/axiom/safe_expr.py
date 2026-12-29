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

MAX_EXPRESSION_LENGTH = 8000

# Defence in depth on the normalised text; the AST check below is the boundary.
FORBIDDEN_RE = re.compile(r"__|import|eval|exec|getattr|setattr|delattr|globals|locals|open|os\.|sys\.|subprocess", re.I)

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
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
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
    "loggamma": sp.loggamma,
    "digamma": sp.digamma,
    "polygamma": sp.polygamma,
    "beta": sp.beta,
    "erf": sp.erf,
    "erfc": sp.erfc,
    "erfi": sp.erfi,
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


def normalize_math_text(text: str) -> str:
    """NFKC-normalise (what Python does to identifiers), spell Greek letters and Unicode operators in ASCII, and
    refuse any other non-ASCII character, so what is checked is exactly what would be evaluated."""
    s = unicodedata.normalize("NFKC", text)
    s = "".join(_UNICODE_NAMES.get(ch, _UNICODE_OPERATORS.get(ch, ch)) for ch in s)
    bad = next((ch for ch in s if ord(ch) > 127), None)
    if bad is not None:
        raise ValueError(f"Expression contains the non-ASCII character {bad!r} (U+{ord(bad):04X}).")
    return s


def check_math_text(text: str) -> str:
    """The normalised, stripped text, or ValueError when it is empty, too long or uses a forbidden token."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expression must be a non-empty string.")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression exceeds maximum length ({MAX_EXPRESSION_LENGTH} characters).")
    s = normalize_math_text(text)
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
    it; None when something else than integer literals is in it."""
    value = _int_literal(node)
    if value is not None:
        return math.log10(abs(value)) if abs(value) > 1 else 0.0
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


def parse_math(
    text: str,
    env: dict[str, Any] | None = None,
    transformations: tuple[Any, ...] = TRANSFORMATIONS,
) -> Any:
    """Parse mathematical text into a SymPy object with the names in `env` (SAFE_NAMES when None). The text is
    normalised and checked, the generated code is validated, and only then evaluated, with no builtins."""
    cleaned = check_math_text(text)
    local_dict: dict[str, Any] = {**_CONSTRUCTORS, **(SAFE_NAMES if env is None else env)}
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
    "quantity_letters",
    "validate_code",
    "written_conditions",
]
