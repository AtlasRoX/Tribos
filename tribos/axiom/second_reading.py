"""
The model's reading of a mathematical question, beside the one of the pattern reader (problem.py).

A checked answer to a misread question is wrong. The pattern reader finds most of its own mistakes (ProblemSpec.unaccounted),
but not the ones it has no rule for: "the gradient of x^2 y at (1, 2)" was answered with the gradient at every point, and
called verified. So the model fills in the same task in a fixed form, without seeing the first reading, and `compare` says
whether the two describe one task. The engine computes and checks as before; the model's reading only decides what the
question is, and it is tried in the engine when the two differ (tribos/agentic/math_agent.py).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import sympy as sp
from pydantic import BaseModel, Field, field_validator

from .problem import LINALG_OPS, PARAM_KINDS, ProblemSpec, normalize_math_text, safe_parse_expr
from .safe_expr import separate_unknown

PHASE = "math_reading"
SYSTEM = """[phase:math_reading] You read one mathematical question and write down which task it states, as one JSON object. Do not solve it and give no result.

{"operation": "...", "expression": "...", "variable": "...", "lower": "", "upper": "", "point": "", "order": 1, "conditions": [], "unknowns": [], "matrix": null, "tasks": 1}

- operation, one of: solve, inequality, simplify, factor, expand, evaluate, differentiate, integrate, limit, series, sum, ode, identity, maximum, minimum, tangent, determinant, inverse, eigenvalues, rref, nullspace, charpoly, svd, linear_system, number_theory, recurrence, transform, gradient, divergence, curl, laplacian, probability, statistics, other.
- expression: the formula that the operation is applied to, in plain text: * for every product, ^ for powers, sqrt(), exp(), log() for the natural logarithm, pi, oo. An equation is "lhs = rhs"; several equations are separated by "; ". A differential equation uses y', y''. With numbers put in only where the question gives them.
- variable: what is differentiated, integrated, summed over, or solved for. unknowns: all names to solve for.
- lower, upper: the limits of an integral or a sum. An indefinite integral has none.
- point: where a limit, a series, a tangent or a derivative is taken, or where the result is to be evaluated. "" when the question names no point.
- order: of the derivative, or the highest power of a series.
- conditions: every further condition, each in plain text: "x > 0", "y(0) = 1", "x real", "0 <= x <= 2*pi".
- matrix: rows of the matrix, as text, when there is one.
- tasks: how many separate results the question asks for.
Reply with only the JSON object."""

_KIND = {
    "solve": "solve", "inequality": "inequality", "simplify": "simplify", "factor": "simplify", "expand": "simplify", "evaluate": "evaluate",
    "differentiate": "differentiate", "integrate": "integrate", "limit": "limit", "series": "series", "sum": "sum", "ode": "ode",
    "identity": "identity", "maximum": "optimize", "minimum": "optimize", "tangent": "tangent", "determinant": "linalg", "inverse": "linalg",
    "eigenvalues": "linalg", "rref": "linalg", "nullspace": "linalg", "charpoly": "linalg", "svd": "linalg", "linear_system": "linalg",
    "number_theory": "number_theory", "recurrence": "recurrence", "transform": "transform", "gradient": "vector_calculus",
    "divergence": "vector_calculus", "curl": "vector_calculus", "laplacian": "vector_calculus", "probability": "probability", "statistics": "statistics",
}
_LINALG = {"determinant": "det", "inverse": "inv", "eigenvalues": "eigen", "linear_system": "solve"}
# One task under two names: "solve x^2 < 9" and "the inequality x^2 < 9", the slope of a curve and its derivative there.
_SAME_KIND = ({"solve", "inequality"}, {"simplify", "evaluate"}, {"solve", "linalg"}, {"identity", "simplify"}, {"differentiate", "tangent"})
# With these the task is a calculation on an expression that both readings write down.
_WITH_EXPRESSION = frozenset({"solve", "simplify", "evaluate", "differentiate", "integrate", "limit", "series", "sum", "inequality", "identity"})
_RELATION = re.compile(r"<=|>=|!=|==|=|<|>")
_SAMPLES = (0.7310585786, 1.3722813233, 2.6457513111)


class Reading(BaseModel):
    """The fixed form. Every field is text, because it is read with the same strict parser as the question."""

    operation: str = ""
    expression: str = ""
    variable: str = ""
    lower: str = ""
    upper: str = ""
    point: str = ""
    order: int = 1
    conditions: list[str] = Field(default_factory=list)
    unknowns: list[str] = Field(default_factory=list)
    matrix: list[list[str]] | None = None
    tasks: int = 1

    @field_validator("operation", "expression", "variable", "lower", "upper", "point", mode="before")
    @classmethod
    def _text(cls, value: Any) -> str:
        return "; ".join(map(str, value)) if isinstance(value, list) else "" if value is None else str(value).strip()

    @field_validator("conditions", "unknowns", mode="before")
    @classmethod
    def _texts(cls, value: Any) -> list[str]:
        value = [value] if isinstance(value, str) else value or []
        return [str(v).strip() for v in value if str(v).strip()]

    @field_validator("order", "tasks", mode="before")
    @classmethod
    def _count(cls, value: Any) -> int:
        return 1 if value in (None, "") else int(value)

    @field_validator("matrix", mode="before")
    @classmethod
    def _rows(cls, value: Any) -> list[list[str]] | None:
        """Rows of cells. Models also write a row, or the whole matrix, as text: "2, 1", "[[2, 1], [1, 2]]"."""
        if isinstance(value, str):
            value = re.findall(r"\[([^\[\]]*)\]", value) or value.split(";")
        rows = [re.split(r"\s*[,&]\s*|\s+", row.strip(" []()")) if isinstance(row, str) else [str(x) for x in row] for row in value or []]
        return [row for row in rows if any(row)] or None

    @property
    def usable(self) -> bool:
        return self.operation.lower() in {*_KIND, "other"}


@dataclass(frozen=True)
class Comparison:
    """`same`: True, False, or None when the two cannot be compared field by field."""

    same: bool | None
    why: str = ""


def worth_a_second_reading(spec: ProblemSpec) -> bool:
    """Not for a sum of numbers, which can be read in one way only, nor for a question with its own definitions and parts, which
    has no fixed form here (definitions.py reads it, and refuses what it cannot place)."""
    return spec.kind != "structured" and not (spec.kind in ("evaluate", "simplify") and not re.search(r"[A-Za-z]", re.sub(r"sqrt|pi", "", spec.expression or "")))


async def read_question(llm: Any, question: str) -> Reading | None:
    """The model's reading, or None when there is none (no model, no budget, an unusable reply): then the pattern reader
    stands alone, as it does without a model."""
    try:
        reading = await llm.json(SYSTEM, f"Question:\n{question}", schema=Reading, phase=PHASE)
    except Exception as exc:  # noqa: BLE001
        if type(exc).__name__ == "RunCancelled":
            raise
        return None
    return reading if reading.usable else None


def _plain(text: str) -> str:
    return normalize_math_text(text).strip().rstrip(".")


def _sides(text: str) -> tuple[str, str, str]:
    """(left, relation, right) of an equation or an inequality; ("the text", "", "0") of an expression."""
    found = _RELATION.search(text)
    if not found:
        return text, "", "0"
    return text[: found.start()], found[0].replace("==", "="), text[found.end():]


def _numbers(a: sp.Basic, b: sp.Basic) -> list[tuple[complex, complex]] | None:
    """The values of both at a few points, or None when they cannot be calculated."""
    names = sorted(a.free_symbols | b.free_symbols, key=str)
    out = []
    for n, start in enumerate(_SAMPLES):
        at = {s: sp.Float(start + 0.137 * k * (n + 1)) for k, s in enumerate(names)}
        try:
            out.append((complex(sp.N(a.subs(at))), complex(sp.N(b.subs(at)))))
        except (TypeError, ValueError, OverflowError, ZeroDivisionError):
            return None
        if not all(math.isfinite(abs(v)) for v in out[-1]):
            return None
    return out


def _near(x: complex, y: complex) -> bool:
    return abs(x - y) <= 1e-9 * max(1.0, abs(x), abs(y))


def _parsed(text: str, letters: set[str]) -> sp.Basic:
    return safe_parse_expr(separate_unknown(_plain(text), letters, letters))


def same_formula(first: str, second: str, letters: set[str] = frozenset()) -> bool | None:  # type: ignore[assignment]
    """Whether two formulas say the same: equal expressions, or relations whose sides differ by a constant factor. None when one
    of them cannot be read."""
    if re.sub(r"\s|\*\*|\^", "", _plain(first)) == re.sub(r"\s|\*\*|\^", "", _plain(second)):
        return True
    (la, ra, right_a), (lb, rb, right_b) = _sides(_plain(first)), _sides(_plain(second))
    try:
        a = _parsed(la, letters) - _parsed(right_a, letters)
        b = _parsed(lb, letters) - _parsed(right_b, letters)
    except Exception:  # noqa: BLE001 - the strict parser refuses it: nothing is said about it
        return None
    if bool(ra) != bool(rb) or {ra, rb} & {"<", ">", "<=", ">=", "!="} and {ra, rb} & {"=", ""}:
        return False
    values = _numbers(a, b)
    if values is None:
        return True if a == b else None
    if not ra:
        return all(_near(x, y) for x, y in values)
    if any(abs(y) < 1e-12 for _x, y in values):
        return all(_near(x, y) for x, y in values)
    ratio = values[0][0] / values[0][1]
    if abs(ratio) < 1e-12 or not all(_near(x, ratio * y) for x, y in values):
        return False
    if ra == "=" and rb == "=":
        return True
    turned = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}
    return abs(ratio.imag) < 1e-9 and (ra == rb if ratio.real > 0 else ra == turned.get(rb))


def _same_value(first: str | None, second: str) -> bool | None:
    if not first or not second:
        return not first and not second
    first, second = (re.sub(r"^\s*[A-Za-z]\w*\s*(?:=|->)\s*", "", t).replace("infinity", "oo") for t in (first, second))
    return same_formula(first, second)


def _formulas(text: str) -> list[str]:
    return [t for t in re.split(r"\s*;\s*|\n", text) if t.strip()]


def compare(spec: ProblemSpec, reading: Reading) -> Comparison:
    """Whether the pattern reader's task is the one that the model reads in the question."""
    kind = _KIND.get(reading.operation.lower(), "")
    if not kind:
        return Comparison(None, "the model finds no task of a known form in the question")
    if spec.kind == "structured":
        return Comparison(None, "a task with definitions has no fixed form to compare")
    if kind != spec.kind and not any({kind, spec.kind} <= pair for pair in _SAME_KIND):
        return Comparison(False, f"the task is {_named(spec)} in one reading and {reading.operation} in the other")
    if reading.tasks > 1 and spec.kind != "solve":
        return Comparison(False, f"the question asks for {reading.tasks} results, and one of them was read")
    form = {"factor": "factor", "expand": "expand"}.get(reading.operation.lower())
    if form and spec.kind == "simplify" and spec.form != form:
        return Comparison(False, f"the result is to be in the form '{form}'")
    if kind == "linalg" and spec.kind == "linalg":
        if _LINALG.get(reading.operation.lower(), reading.operation.lower()) != spec.linalg_op:
            return Comparison(False, f"the task is {_named(spec)} in one reading and {reading.operation} in the other")
        theirs = reading.matrix or (Reading._rows(reading.expression) if "[" in reading.expression else None)
        if theirs is None or spec.matrix is None:
            return Comparison(None, "no matrix to compare")
        cells = [[same_formula(a, b) for a, b in zip(r, s, strict=True)] for r, s in zip(spec.matrix, theirs, strict=False) if len(r) == len(s)]
        same = len(spec.matrix) == len(theirs) == len(cells) and all(all(c) for c in cells)
        return Comparison(same, "" if same else "the matrix is different")
    if spec.kind in PARAM_KINDS or kind != spec.kind and spec.kind == "linalg":
        return _compare_given(spec, reading)
    if spec.kind == "ode":
        return _compare_ode(spec, reading)
    return _compare_expression(spec, reading)


def _named(spec: ProblemSpec) -> str:
    return {"linalg": spec.linalg_op or "linalg", "simplify": spec.form}.get(spec.kind, spec.kind)


def _compare_expression(spec: ProblemSpec, reading: Reading) -> Comparison:
    letters = {n for n in (spec.variable, *spec.variables, reading.variable, *reading.unknowns) if n and len(n) == 1}
    mine, theirs = spec.equations or [spec.expression or ""], _formulas(reading.expression)
    if len(mine) != len(theirs):
        return Comparison(False, f"{len(mine)} formula(s) in one reading and {len(theirs)} in the other")
    left = list(theirs)
    for formula in mine:
        verdicts = {t: same_formula(formula, t, letters) for t in left}
        if not (found := next((t for t, v in verdicts.items() if v), None)):
            return Comparison(None if None in verdicts.values() else False, f"the formula is {formula} in one reading and {'; '.join(theirs)} in the other")
        left.remove(found)
    if spec.kind in ("differentiate", "integrate", "limit", "sum", "series") or (spec.kind == "solve" and len(mine) == 1):
        if reading.variable and spec.variable and _plain(reading.variable) != spec.variable:
            return Comparison(False, f"the variable is {spec.variable} in one reading and {reading.variable} in the other")
    for name, first, second in (("lower limit", spec.lower, reading.lower), ("upper limit", spec.upper, reading.upper),
                                ("point", spec.point, reading.point)):
        if name == "point" and spec.kind == "series" and not (first and second):
            first, second = first or "0", second or "0"
        if name == "point" and not first and second and any(_same_value(second, said.strip(" .")) for said in spec.unaccounted):
            continue  # "at x = 0": the first reader has no field for it and says so, and the engine evaluates there
        if (same := _same_value(first, second)) is not True:
            return Comparison(same, f"the {name} is {first or 'not stated'} in one reading and {second or 'not stated'} in the other")
    if spec.kind in ("differentiate", "series") and spec.order != reading.order:
        # "up to x^5" and "to order 5": the engine counts one more for a series.
        if not (spec.kind == "series" and abs(spec.order - reading.order) <= 1):
            return Comparison(False, f"the order is {spec.order} in one reading and {reading.order} in the other")
    return _compare_conditions(spec, reading)


def _condition_numbers(text: str) -> set[str]:
    out = set()
    for number in re.findall(r"\d+(?:\.\d+)?", text):
        out.add(repr(float(number)))
    return out


def _compare_conditions(spec: ProblemSpec, reading: Reading) -> Comparison:
    """A condition that the model reads and the pattern reader has nowhere: no field of the task holds its numbers."""
    held = " ".join([str(spec.domain), str(spec.assumptions), str(spec.ics), str(spec.params), spec.expression or "", *spec.equations,
                     spec.lower or "", spec.upper or "", spec.point or ""])
    for said in reading.conditions:
        text = _plain(said)
        if not _RELATION.search(text):
            continue  # "x real": what the engine assumes, or says itself
        limited = bool(spec.assumptions) or str(spec.domain).startswith(("[", "(")) or bool(spec.ics)
        if not limited and spec.kind in ("solve", "inequality", "optimize"):
            return Comparison(False, f"the condition {said} is in one reading only")
        if not _condition_numbers(text) - {"0.0"} <= _condition_numbers(held):
            return Comparison(False, f"the condition {said} is in one reading only")
    return Comparison(True)


def _compare_ode(spec: ProblemSpec, reading: Reading) -> Comparison:
    """The conditions, and the equations with a letter in the place of each derivative."""
    ics = re.compile(r"\w'*\s*\(\s*[^()]*\)\s*=")
    conditions = [c for c in (*reading.conditions, *_formulas(reading.expression)[1:]) if ics.search(c)]
    if len(conditions) != len(spec.ics):
        return Comparison(False, f"{len(spec.ics)} initial condition(s) in one reading and {len(conditions)} in the other")
    theirs = (_formulas(reading.expression) or [""])[0]
    function = (spec.func or "y").split("(")[0]
    same = same_formula(*_without_derivatives(function, spec.expression or "", theirs), {function})
    return Comparison(same, "" if same else f"the equation is {spec.expression} in one reading and {theirs} in the other")


def _without_derivatives(function: str, *equations: str) -> list[str]:
    """Differential equations with a letter for each derivative, so that they compare as formulas: y'' + 2y' becomes b + 2a."""
    plain = [separate_unknown(_plain(e), {function}, {function}) for e in equations]
    free = [c for c in "abcdghjkmpqrsuvw" if not any(re.search(rf"(?<![A-Za-z]){c}(?![A-Za-z])", e) for e in plain) and c != function]
    name = rf"(?<![A-Za-z]){re.escape(function)}"
    for order in (4, 3, 2, 1):
        plain = [re.sub(rf"{name}'{{{order}}}(?:\(\w\))?", f" {free[order - 1]} " if len(free) >= order else function, e) for e in plain]
    return [re.sub(rf"{name}\(\w\)", function, e) for e in plain]


def _compare_given(spec: ProblemSpec, reading: Reading) -> Comparison:
    """Tasks whose inputs are a list of numbers and names: each number the model reads must be in the first reading."""
    if spec.kind == "optimize" and spec.params.get("kind") and reading.operation.lower()[:3] != str(spec.params["kind"])[:3]:
        return Comparison(False, "a maximum in one reading and a minimum in the other")
    held = " ".join([str(spec.params), spec.expression or "", spec.point or "", spec.lower or "", spec.upper or "", str(spec.domain), str(spec.order), str(spec.ics)])
    said = " ".join([reading.expression, reading.lower, reading.upper, reading.point, *reading.conditions])
    if spec.kind == "probability":
        said = re.sub(r"\^\s*\{?2\}?\s*\)", ")", said)  # N(100, 15^2) gives the standard deviation 15
    missing = sorted(_condition_numbers(_plain(said)) - _condition_numbers(held) - {"0.0", "1.0"})
    if missing:
        return Comparison(None if spec.kind == "probability" else False,
                          f"the first reading leaves out {', '.join(m.removesuffix('.0') for m in missing)}")
    if reading.point and spec.kind == "vector_calculus" and not spec.point and not spec.params.get("point"):
        return Comparison(False, f"the result is asked for at {reading.point}")
    return _compare_conditions(spec, reading) if spec.kind == "optimize" else Comparison(True)


def as_problem(reading: Reading, question: str) -> ProblemSpec | None:
    """The model's reading as a problem for the engine; None for a kind that the fixed form does not describe completely."""
    operation = reading.operation.lower()
    kind = _KIND.get(operation, "")
    if kind not in _WITH_EXPRESSION | {"linalg", "ode"}:
        return None
    spec = ProblemSpec(text=question, kind=kind)  # type: ignore[arg-type]
    letters = {n for n in (reading.variable, *reading.unknowns) if n and len(n) == 1}
    formulas = [separate_unknown(_plain(f), letters, letters) if letters else _plain(f) for f in _formulas(reading.expression)]
    if kind == "linalg":
        spec.matrix, spec.linalg_op = reading.matrix, _LINALG.get(operation, operation)
        return spec if spec.matrix and spec.linalg_op in LINALG_OPS and spec.linalg_op != "solve" else None
    if not formulas:
        return None
    if kind == "ode":
        function = (reading.unknowns or [""])[0].split("(")[0] or (re.findall(r"([A-Za-z])'", formulas[0]) or ["y"])[0]
        variable = reading.variable if reading.variable and reading.variable != function else "x"
        spec.expression, spec.func, spec.variable = formulas[0], f"{function}({variable})", variable
        for condition in (*reading.conditions, *formulas[1:]):
            if m := re.fullmatch(r"\s*(\w'*\s*\([^()]*\))\s*=\s*(.+)", _plain(condition)):
                spec.ics[re.sub(r"\s", "", m[1])] = m[2].strip()
        return spec
    if kind == "solve" and len(formulas) > 1:
        spec.equations, spec.variables = formulas, list(reading.unknowns)
        return spec
    if len(formulas) != 1:
        return None
    try:  # only what the strict parser of the engine reads; a name in capitals or a word is refused there
        for side in _sides(formulas[0])[::2]:
            safe_parse_expr(side)
    except Exception:  # noqa: BLE001
        return None
    spec.expression, spec.variable = formulas[0], reading.variable or (reading.unknowns or [None])[0]
    spec.lower, spec.upper, spec.point = reading.lower or None, reading.upper or None, reading.point or None
    spec.order = max(1, reading.order)
    spec.form = operation if operation in ("factor", "expand") else "simplify"  # type: ignore[assignment]
    if any(_RELATION.search(c) for c in reading.conditions):
        spec.unaccounted = [c for c in reading.conditions if _RELATION.search(c)]
    if spec.point and kind not in ("limit", "series"):
        spec.unaccounted = [*spec.unaccounted, f"at {spec.point}"]
    return spec


def described(reading: Reading) -> str:
    """The model's reading in a sentence, for the notes of the run."""
    parts = [f"{reading.operation} {reading.expression}".strip()]
    if reading.variable:
        parts.append(f"for {reading.variable}" if reading.operation.lower() == "solve" else f"in {reading.variable}")
    if reading.lower or reading.upper:
        parts.append(f"from {reading.lower or '?'} to {reading.upper or '?'}")
    if reading.point:
        parts.append(f"at {reading.point}")
    if reading.conditions:
        parts.append("with " + ", ".join(reading.conditions))
    return " ".join(parts)


__all__ = ["PHASE", "Comparison", "Reading", "as_problem", "compare", "described", "read_question", "same_formula", "worth_a_second_reading"]
