"""
The equations a simulation solved, against the equations the answer writes.

A right value says nothing about the working beside it. In the live round of 2026-12-26 two simulations were right and the
answers described other systems: one left out the division by the mass, one gave a "conserved quantity" that is not
conserved. Reading the encoded equations and comparing them term by term needs no model call (arXiv 2605.09360), and a
quantity C is conserved along x' = f(x) when grad C . f = 0 (arXiv 2511.00102).

Three outcomes, as in the first paper: the same, another system, or not decided. An equation with a symbol nobody defines,
or one written for another case ("without drag"), is not decided. It is never reported and never counted as confirmed.

Scripts are read, not run: their syntax tree is turned into expressions, and anything unknown in it ends the reading.
"""

from __future__ import annotations

import ast
import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import sympy as sp

_T = sp.Symbol("t")
_LIMIT = 0.02  # the numbers of an answer are rounded, often to three digits
_POINTS = 40
_SOLVERS = {"solve_ivp": 1, "odeint": 0}  # the position of the state among the arguments of the right-hand side
_MODULES = {"np", "numpy", "math", "sp", "sympy", "mp", "mpmath"}
_FUNCTIONS: dict[str, Any] = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs, "fabs": sp.Abs,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "arctan": sp.atan, "atan": sp.atan, "sign": sp.sign,
    "hypot": lambda a, b: sp.sqrt(a**2 + b**2), "deg2rad": lambda a: a * sp.pi / 180, "radians": lambda a: a * sp.pi / 180,
    "float": lambda a: a, "log10": lambda a: sp.log(a, 10), "square": lambda a: a**2,
}
# The sentence is about another case than the one that was simulated.
_OTHER_CASE = re.compile(
    r"\b(?:without|if|were|would|neglect\w*|ignor\w*|small[- ]angle|linear\w*|approximat\w*|no (?:drag|damping|friction)|ideal\w*|undamped|"
    r"in general|instead|not)\b", re.I)
# A part of the process with other conditions: "with the feed stopped", "after the pump failure"; not "to prevent failure".
_OTHER_STAGE = re.compile(r"\b(?:after|once|when|with|since|now that)\b[^.$]{0,60}?\b(?:stop(?:s|ped)?|fail(?:s|ed|ure)|off)\b", re.I)
# The temperature is held: "At constant 320 K", "for isothermal operation". Another system than a run whose temperature changes.
_ISOTHERMAL = re.compile(r"\bisothermal(?:ly)?\b|\b(?:constant|fixed|held|kept)\b(?: (?:at|a|the)\b)*[\s$~]*(?:temperature\b|(?-i:T)\b|"
                         r"\d+(?:\.\d+)?[\s$~\\,;]*(?:\\(?:text|mathrm|rm)\s*\{?\s*)?(?:\^?\{?\\?circ\}?\s*C\b|°\s?C\b|K\b))", re.I)
# Something beside the vessel is held at a temperature, not what the run computes: "with the jacket held at 300 K".
_BESIDE = re.compile(r"\b(?:jacket|coolant|cooling|ambient|surround\w*|air|bath|wall|surface|inlet|feed|face|side|end)\b|T_\{?(?:j|c|a|w|s|in|\\infty)\b", re.I)
_SET_TO_ZERO = re.compile(r"((?:\\[A-Za-z]+|[A-Za-z])(?:_(?:\{[^$=]{0,30}?\}|[A-Za-z0-9]))?)\s*=\s*0(?![\d.])")
_CONSERVED = re.compile(r"\b(?:conserved|invariant|first integral|constant of (?:the )?motion|integral of (?:the )?motion)\b", re.I)
_SCALES = (*(10.0**n for n in range(-9, 10) if n), 60.0, 3600.0, 1 / 60.0, 1 / 3600.0)  # the same equation in another unit


@dataclass(frozen=True)
class System:
    """x' = f(x): the right-hand sides as text, and the numbers of the names in them."""

    rhs: dict[str, str]
    parameters: dict[str, float] = field(default_factory=dict)
    step: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"step": self.step, "rhs": dict(self.rhs), "parameters": dict(self.parameters)}

    def text(self) -> str:
        """d(vx)/dt = -k*vx; d(vy)/dt = -g; k = 0.00202044, g = 9.81"""
        numbers = ", ".join(f"{k} = {v:.6g}" for k, v in self.parameters.items())
        return "; ".join([*(f"d({k})/dt = {v}" for k, v in self.rhs.items()), *([numbers] if numbers else [])])


class _Unread(ValueError):
    """The script holds something this reader does not know."""


# Reading a script ------------------------------------------------------------------------------------------------------
def _expression(node: ast.AST, names: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return sp.Integer(node.value) if isinstance(node.value, int) else sp.Float(node.value)
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in _MODULES and node.attr in ("pi", "e"):
        return sp.pi if node.attr == "pi" else sp.E
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _expression(node.operand, names)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        a, b = _expression(node.left, names), _expression(node.right, names)
        if isinstance(a, list) or isinstance(b, list):
            raise _Unread("arithmetic with arrays")
        if isinstance(node.op, ast.Pow) and b.is_number and abs(float(b)) > 12:
            raise _Unread("a large power")
        for op, value in ((ast.Add, lambda: a + b), (ast.Sub, lambda: a - b), (ast.Mult, lambda: a * b), (ast.Div, lambda: a / b),
                          (ast.Pow, lambda: a**b)):
            if isinstance(node.op, op):
                return value()
    if isinstance(node, ast.Call) and not node.keywords:
        name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if (
            isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in _MODULES) else ""
        if name in ("array", "asarray", "list") and len(node.args) == 1:
            return _expression(node.args[0], names)
        if name in _FUNCTIONS and len(node.args) == (2 if name == "hypot" else 1):
            return _FUNCTIONS[name](*(_expression(a, names) for a in node.args))
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_expression(e, names) for e in node.elts]
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
        items = _expression(node.value, names)
        if isinstance(items, list) and 0 <= node.slice.value < len(items):
            return items[node.slice.value]
    raise _Unread(type(node).__name__)


def _assign(node: ast.Assign, names: dict[str, Any], value: Any) -> None:
    for target in node.targets:
        if isinstance(target, ast.Name):
            names[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, list) and len(value) == len(target.elts):
            for part, item in zip(target.elts, value, strict=True):
                if isinstance(part, ast.Name):
                    names[part.id] = item


def _state_names(body: Sequence[ast.stmt], state: str) -> list[str]:
    """The names a right-hand side gives to its states: "x, vx = s", or "x = s[0]" for each of them."""
    by_index: dict[int, str] = {}
    for node in body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target, value = node.targets[0], node.value
        if isinstance(value, ast.Name) and value.id == state and isinstance(target, (ast.Tuple, ast.List)):
            return [e.id for e in target.elts if isinstance(e, ast.Name)] if all(isinstance(e, ast.Name) for e in target.elts) else []
        if (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Name) and value.value.id == state
                and isinstance(value.slice, ast.Constant) and isinstance(value.slice.value, int) and isinstance(target, ast.Name)):
            by_index[value.slice.value] = target.id
    return [by_index[i] for i in sorted(by_index)] if by_index and sorted(by_index) == list(range(len(by_index))) else []


def _read_function(function: ast.FunctionDef, position: int, constants: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, float]]:
    arguments = [a.arg for a in function.args.args]
    if len(arguments) < 2:
        raise _Unread("arguments")
    state, states = arguments[position], _state_names(function.body, arguments[position])
    if not states:
        raise _Unread("states without names")
    numbers = {k: float(v) for k, v in constants.items() if isinstance(v, sp.Expr) and v.is_number and v.is_real}
    names: dict[str, Any] = {k: v for k, v in constants.items() if k not in numbers}
    names.update({k: sp.Float(v) if k in states or k == "t" else sp.Symbol(k) for k, v in numbers.items()})
    for extra in arguments[2:]:
        if extra not in numbers:
            raise _Unread(f"the argument {extra}")
    names[arguments[1 - position]], names[state] = _T, [sp.Symbol(s) for s in states]
    for node in function.body:
        if isinstance(node, ast.Assign):
            _assign(node, names, _expression(node.value, names))
        elif isinstance(node, ast.Return) and node.value is not None:
            out = _expression(node.value, names)
            if not isinstance(out, list) or len(out) != len(states) or any(isinstance(e, list) for e in out):
                raise _Unread("the returned value")
            used = {str(s) for e in out for s in e.free_symbols}
            return {s: sp.sstr(e) for s, e in zip(states, out, strict=True)}, {k: v for k, v in numbers.items() if k in used and k not in states}
        elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            raise _Unread(type(node).__name__)  # a branch or a loop: more than one system
    raise _Unread("nothing returned")


def system_of_script(code: str, step: str = "") -> System | None:
    """The system that a script hands to an integrator; None when it has none, or holds something that is not known here."""
    try:
        tree = ast.parse(code or "")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    constants: dict[str, Any] = {}
    functions: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            functions[node.name] = node
        elif isinstance(node, ast.Assign):
            try:
                _assign(node, constants, _expression(node.value, constants))
            except (_Unread, TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
                for target in node.targets:  # a name that now holds something else is no constant
                    for name in ast.walk(target):
                        if isinstance(name, ast.Name):
                            constants.pop(name.id, None)
    found: list[System] = []
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        solver = call.func.id if isinstance(call.func, ast.Name) else getattr(call.func, "attr", "")
        if solver in _SOLVERS and call.args and isinstance(call.args[0], ast.Name) and call.args[0].id in functions:
            try:
                rhs, numbers = _read_function(functions[call.args[0].id], _SOLVERS[solver], constants)
            except (_Unread, TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
                return None
            found.append(System(rhs, numbers, step))
    return found[0] if found and all(s.rhs == found[0].rhs for s in found) else None


def system_of_call(tool: str, args: Mapping[str, Any] | None, step: str = "") -> System | None:
    """The system a tool call solved: the equations handed to the simulator, or those of a script."""
    args = args if isinstance(args, Mapping) else {}
    if isinstance(args.get("rhs"), Mapping) and args["rhs"]:
        numbers = args.get("parameters") if isinstance(args.get("parameters"), Mapping) else {}
        try:
            from ..dynamis.engine import inline_definitions

            helpers = args.get("definitions") if isinstance(args.get("definitions"), Mapping) else {}
            rhs = inline_definitions({str(k): str(v) for k, v in args["rhs"].items()}, {str(k): str(v) for k, v in (helpers or {}).items()})
            return System(rhs, {str(k): float(v) for k, v in (numbers or {}).items()}, step)
        except (TypeError, ValueError):
            return None
    return system_of_script(args["code"], step) if isinstance(args.get("code"), str) and "calcula" in tool else None


def systems_that_ran(tool_results: Mapping[str, Any] | None) -> list[System]:
    """The systems of a run: those the engineering loop hands over, else those the simulator records with its results."""
    data = [d for r in (tool_results or {}).values() if getattr(r, "success", False) and isinstance(d := getattr(r, "data", None), Mapping)]
    handed = [row for d in data for row in d.get("equations") or [] if isinstance(row, Mapping)] if data else []
    rows = handed or [d["spec"] for d in data if isinstance(d.get("spec"), Mapping)]
    return [s for row in rows if (s := system_of_call("", row, str(row.get("step") or ""))) is not None]


# Comparing -------------------------------------------------------------------------------------------------------------
def _plain(name: str) -> str:
    return re.sub(r"[_{}\\\s]", "", name)


class _Flow:
    """A system as expressions: the derivative of anything along it, and the points at which two expressions are compared."""

    def __init__(self, system: System, ranges: Mapping[str, tuple[float, float]]) -> None:
        from ..axiom.engine import safe_parse_expr

        names = {n: sp.Symbol(n) for n in [*system.rhs, *system.parameters, "t"]}
        numbers = {names[k]: sp.Float(v) for k, v in system.parameters.items() if k not in system.rhs}
        self.system, self.states = system, {_plain(n): names[n] for n in system.rhs}
        self.rhs = {names[n]: safe_parse_expr(e, local_dict=dict(names)).subs(numbers) for n, e in system.rhs.items()}
        if any(e.free_symbols - {*self.rhs, _T} for e in self.rhs.values()):
            raise _Unread("a name without a value")
        self.numbers = {_plain(k): v for k, v in system.parameters.items() if k not in system.rhs}
        rnd = random.Random(7)
        self.points = []
        for i in range(_POINTS):
            point = {_T: rnd.uniform(0.1, 3.0)}
            for s in self.rhs:
                lo, hi = ranges.get(str(s), (0.2, 2.0))
                point[s] = rnd.uniform(lo, hi) if hi > lo else (lo or 1.0) * rnd.uniform(0.5, 1.5)
            self.points.append(point)

    def rate(self, expr: sp.Expr) -> sp.Expr:
        return sp.Add(sp.diff(expr, _T), *(sp.diff(expr, s) * f for s, f in self.rhs.items()))

    def values(self, *exprs: sp.Expr) -> list[list[float]]:
        """The value of each expression at every point where all of them are real."""
        symbols = [_T, *self.rhs]
        functions = [sp.lambdify(symbols, e, "math") for e in exprs]
        rows = []
        for p in self.points:
            try:
                row = [float(f(*(p[s] for s in symbols))) for f in functions]
            except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                continue
            if all(math.isfinite(v) for v in row):
                rows.append(row)
        return rows

    def _by_term(self, a: sp.Expr, b: sp.Expr) -> bool:
        """The terms both sides share are taken away and what is left is compared: a small term counts as much as a large one."""
        one, two = ({k: float(v) for k, v in sp.expand(e).as_coefficients_dict().items() if v} for e in (a.evalf(), b.evalf()))
        shared = {k for k in one.keys() & two.keys() if abs(one[k] - two[k]) <= _LIMIT * max(abs(one[k]), abs(two[k]))}
        left, right = (sp.Add(*(v * k for k, v in side.items() if k not in shared)) for side in (one, two))
        if one.keys() == two.keys() or left == 0 or right == 0:
            return bool(left == 0 and right == 0)
        rows = self.values(left, right)
        size = math.sqrt(sum(max(abs(x), abs(y))**2 for x, y in rows))
        return math.sqrt(sum((x - y)**2 for x, y in rows)) <= _LIMIT * size

    def same(self, a: sp.Expr, b: sp.Expr) -> bool | None:
        rows = self.values(a, b)
        size = math.sqrt(sum(max(abs(x), abs(y))**2 for x, y in rows))
        if len(rows) < 8 or not size:
            return None
        if any(math.sqrt(sum((x - k * y)**2 for x, y in rows)) <= _LIMIT * size * max(1.0, k) for k in _SCALES if k > 0):
            return None  # the same equation with a time or a state in another unit
        return math.sqrt(sum((x - y)**2 for x, y in rows)) <= _LIMIT * size and self._by_term(a, b)

    def keeps(self, expr: sp.Expr) -> bool | None:
        """grad C . f = 0: the parts that each state contributes cancel."""
        parts = [sp.diff(expr, s) * f for s, f in self.rhs.items()]
        rows = self.values(sp.Add(*parts), *parts)
        size = sum(sum(abs(p) for p in row[1:]) for row in rows)
        return None if len(rows) < 8 or not size or not expr.free_symbols & set(self.rhs) else sum(abs(r[0]) for r in rows) <= _LIMIT * size


@dataclass(frozen=True)
class _Written:
    """One relation of the answer: its terms as tokens and as text, and the words before and after it."""

    terms: list[list[Any]]
    tex: list[str]
    lead: str
    after: str
    section: str = ""  # what stands above it under the same heading, the heading included


def _written(answer: str) -> list[_Written]:
    from . import latex_math
    from .math_claims import _clean_tokens, _segments, _split_relations, _split_statements, _tex

    out = []
    for position, body, in_table in _segments(answer):
        if in_table:
            continue
        lead = re.split(r"(?<=[.!?:;])\s|\n\s*\n(?=\S)", answer[max(0, position - 200):position].rstrip())[-1]
        end = max(answer.find(body, position), position) + len(body)
        after = re.split(r"[.;\n]", answer[end:end + 80].lstrip("$\\)] \n,"))[0]
        above = answer[max(0, position - 1500):position]
        section = above[max(above.rfind("\n#"), 0):]
        body = re.sub(r"\\begin\{(?:aligned|align\*?|cases|gathered)\}|\\end\{(?:aligned|align\*?|cases|gathered)\}|&", " ", body)
        body = re.sub(r"\\[,;:!]|\\ ", " ", body)
        for part in re.split(r"\\\\|\\qquad|\\quad|;|,\s*(?=\\(?:d?dot|d?frac\{d))", body):
            try:
                for statement in _split_statements(latex_math.tokenize(part), frozenset()):
                    tokens = _clean_tokens(statement)
                    split = _split_relations(tokens) if tokens else None
                    if split and len(split[0]) > 1 and all(r == "eq" for r in split[1]):
                        out.append(_Written(split[0], [_tex(t) for t in split[0]], lead, after, section))
            except (latex_math.Unsupported, ValueError, RecursionError):
                continue
    return out


def _parse(tokens: list[Any]) -> sp.Expr | None:
    from .latex_math import ParseContext, Unsupported, parse_tokens

    try:
        e = parse_tokens(tokens, ParseContext())
    except (Unsupported, ValueError, TypeError, AttributeError, RecursionError, ZeroDivisionError):
        return None
    return e if isinstance(e, sp.Expr) else None


def _number(tokens: list[Any]) -> float | None:
    """The size of a written value in base units; None for anything else, or for a unit that is not known."""
    from .given_values import _unit_of
    from .math_claims import _strip_unit

    try:
        bare, unit = _strip_unit(list(tokens))
        value = _parse(bare)
        if value is None or not value.is_number or not value.is_real:
            return None
        if unit == "deg":
            return float(value) * math.pi / 180
        size = _unit_of(unit) if unit else (1.0, sp.Integer(1))
        return None if size is None else float(value) * size[0]
    except (ValueError, TypeError, IndexError, AttributeError):
        return None


def _definitions(rows: Sequence[_Written], states: Iterable[str], of_the_run: Iterable[str] = ()) -> dict[str, sp.Expr | None]:
    """What the answer says its symbols are: the number at the end of "k = ... = 0.0024 kg/m", else the expression. None for a
    symbol with two different values."""
    known, out, zero = set(states), {}, set()  # type: set[str], dict[str, sp.Expr | None], set[str]
    for row in rows:
        head = _parse(row.terms[0])
        if not isinstance(head, sp.Symbol) or _plain(head.name) in known:
            continue
        name, numbers = _plain(head.name), [v for t in row.terms[1:] if (v := _number(t)) is not None]
        value: sp.Expr | None = sp.Float(numbers[-1]) if numbers else _parse(row.terms[1])
        if value is None:
            continue
        if value.is_zero:  # "with Q_in = 0": another stage when the run has a number for it, else a value it does not know
            zero.add(name)
            continue
        old = out.get(name, value)
        if old is not None and old.is_number and value.is_number:
            value = value if abs(float(old) - float(value)) <= 0.01 * abs(float(old)) else None
        elif old is not None and old.is_number:
            value = old  # its number says more than its formula
        out[name] = value
    return {**dict.fromkeys(zero - set(of_the_run)), **out}


def _along(expr: sp.Expr, flow: _Flow, defined: Mapping[str, sp.Expr | None], depth: int = 0) -> sp.Expr | None:
    """A written expression in the states of the run; None when it holds a symbol that nobody defines."""
    from sympy.core.function import AppliedUndef

    from .latex_math import split_deriv

    put: dict[sp.Basic, sp.Expr] = {}
    for d in expr.atoms(sp.Derivative):
        state = flow.states.get(_plain(str(d.expr)))
        if state is None or set(d.variables) != {_T}:
            return None
        rate: sp.Expr = state
        for _ in d.variables:
            rate = flow.rate(rate)
        put[d] = rate
    for f in expr.atoms(AppliedUndef):
        name, order = split_deriv(f.func.__name__) or (f.func.__name__, 0)
        state = flow.states.get(_plain(name))
        if state is None or f.args != (_T,):
            return None
        rate = state
        for _ in range(order):
            rate = flow.rate(rate)
        put[f] = rate
    expr = expr.xreplace(put) if put else expr
    swap: dict[sp.Basic, sp.Expr] = {}
    for s in expr.free_symbols - set(flow.rhs) - {_T}:
        name = _plain(s.name)
        if name in flow.states:
            swap[s] = flow.states[name]
        elif name in defined:
            value = defined[name]
            inner = _along(value, flow, defined, depth + 1) if value is not None and depth < 4 else None
            if inner is None:
                return None
            swap[s] = inner
        elif name in flow.numbers:
            swap[s] = sp.Float(flow.numbers[name])
        else:
            return None
    return expr.xreplace(swap)


def _has_rate(expr: sp.Expr) -> bool:
    from sympy.core.function import AppliedUndef

    from .latex_math import split_deriv

    return bool(expr.atoms(sp.Derivative)) or any(split_deriv(f.func.__name__) for f in expr.atoms(AppliedUndef))


def other_equations(answer: str, tool_results: Mapping[str, Any] | None) -> list[dict[str, str]]:
    """{stated, kind, ran} for each equation of motion in the answer that no run of this question solved ("equation"), and each
    quantity it calls conserved that is not ("conserved")."""
    return [{k: str(v) for k, v in row.items() if k != "same"} for row in compared_equations(answer, tool_results) if not row["same"]][:4]


def _states_at_zero(text: str, flow: _Flow) -> dict[sp.Basic, sp.Expr]:
    """The states that the words beside an equation set to zero: "coasting down with i = 0" writes the run's equation without
    its current."""
    named = {_plain(re.sub(r"\\(?:text|mathrm|rm)\b", "", m.group(1))) for m in _SET_TO_ZERO.finditer(text)}
    return {flow.states[n]: sp.Integer(0) for n in named if n in flow.states}


def _held(section: str, flows: Sequence[_Flow]) -> bool:
    """This part of the answer holds the temperature that the runs compute."""
    if not any(re.fullmatch(r"t(?:emp\w*|_?[a-z0-9]{1,3})?", name, re.I) for flow in flows for name in flow.states):
        return False
    return any(not _BESIDE.search(section[max(0, m.start() - 40):m.end() + 20]) for m in _ISOTHERMAL.finditer(section))


def _other_stage(text: str, flows: Sequence[_Flow]) -> bool:
    """The words beside an equation say that it is for another stage than the runs: something stopped, or a parameter that the
    runs give a value is zero now ("With Q_in = 0"). "With v_i = 0" names no parameter of theirs."""
    zero = {_plain(re.sub(r"\\(?:text|mathrm|rm)\b", "", m.group(1))) for m in _SET_TO_ZERO.finditer(text)}
    return bool(_OTHER_STAGE.search(text)) or any(flow.numbers.get(name) for flow in flows for name in zero)


def compared_equations(answer: str, tool_results: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The same with "same": True or False for every equation that could be decided."""
    systems, ranges = systems_that_ran(tool_results), {}  # type: list[System], dict[str, tuple[float, float]]
    if not systems or not answer:
        return []
    for r in (tool_results or {}).values():
        summary = r.data.get("summary") if isinstance(getattr(r, "data", None), Mapping) else None
        for name, s in summary.items() if isinstance(summary, Mapping) else ():
            if isinstance(s, Mapping) and isinstance(s.get("min"), (int, float)) and isinstance(s.get("max"), (int, float)):
                ranges[str(name)] = (float(s["min"]), float(s["max"]))
    flows = []
    for system in systems[:6]:
        try:
            flows.append(_Flow(system, ranges))
        except (ValueError, TypeError, AttributeError, SyntaxError):
            continue
    rows, out = _written(answer), []  # type: list[_Written], list[dict[str, Any]]
    for row in rows:
        lead = re.split(r"\n\s*\n", row.lead)[-1]
        if _OTHER_CASE.search(lead) or _OTHER_CASE.search(row.after) or len(out) >= 20:
            continue
        parsed = [_parse(t) for t in row.terms]
        conserved = bool(_CONSERVED.search(row.lead))
        first = parsed[0]
        for i, (a, b) in enumerate(zip(parsed, parsed[1:], strict=False)):
            if b is None or b.is_number:  # y' = 0 names a moment, and x'(0) = 28 a start
                continue
            verdicts: list[bool | None] = []
            for flow in flows:
                defined = _definitions(rows, flow.states, flow.numbers)
                right = _along(b, flow, defined)
                try:
                    if a is not None and (_has_rate(a) or _has_rate(b)):
                        left = _along(a, flow, defined)
                        if left is not None and isinstance(a, sp.Symbol) and not left.free_symbols:
                            continue  # "v_impact = sqrt(x'^2 + y'^2)" with v_impact = 25.93: a value at one moment
                        if left is not None and right is not None:
                            verdicts.append(flow.same(left, right))
                            zero = _states_at_zero(f"{lead} {row.after}", flow) if verdicts[-1] is False else {}
                            if zero:
                                verdicts.append(flow.same(left.xreplace(zero), right.xreplace(zero)))
                    elif conserved and right is not None and (first is None or isinstance(first, sp.Symbol)):
                        verdicts.append(flow.keeps(right))
                except (ValueError, TypeError, AttributeError, KeyError, NameError, SyntaxError):
                    continue
            if True not in verdicts and (_held(row.section, flows) or any(_other_stage(text, flows) for text in (lead, row.after))):
                continue
            if True in verdicts or False in verdicts:
                rate = a is not None and (_has_rate(a) or _has_rate(b))
                out.append({"kind": "equation" if rate else "conserved", "stated": f"{row.tex[i]} = {row.tex[i + 1]}"[:200],
                            "ran": flows[0].system.text()[:500], "same": True in verdicts})
    return out


__all__ = ["System", "compared_equations", "other_equations", "system_of_call", "system_of_script", "systems_that_ran"]
