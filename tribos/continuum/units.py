"""Quantities with units, normalised to SI before any solver sees them.

A physical input is written with its unit ("12 mm", "250 MPa", {"value": 5, "unit": "kN"}). A bare number is refused:
a length of 12 could be millimetres or metres, and a solver would accept either. The models hold SI floats; dumping a
model writes them back as "0.012 m", so a stored spec can be validated again without loss.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable, Mapping
from typing import Annotated, Any

import pint
from pydantic import BeforeValidator, PlainSerializer, WithJsonSchema

from tribos.physis.units import get_unit_registry

_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_QUANTITY_RE = re.compile(rf"\s*({_NUMBER})\s*([A-Za-zµμΩ°%][\w\s*/^.µμΩ°%()-]*)\s*")
_NUMBER_RE = re.compile(rf"\s*({_NUMBER})\s*")
_MAX_CHARS = 200


def to_si(value: Any, unit: str) -> float:
    """The magnitude of a quantity in `unit`, an SI unit. Raises ValueError when it is not one or does not fit."""
    if isinstance(value, Mapping):
        if set(value) != {"value", "unit"}:
            raise ValueError('a quantity has the form {"value": 5, "unit": "mm"}')
        number, text = value["value"], str(value["unit"])
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise ValueError("the value of a quantity must be a number")
    elif isinstance(value, str):
        match = _QUANTITY_RE.fullmatch(value) if len(value) <= _MAX_CHARS else None
        if match is None:
            if unit == "dimensionless" and _NUMBER_RE.fullmatch(value):
                return _finite(float(value))
            raise ValueError(f"{value[:60]!r} is not a number with a unit, for example '5 {unit}'")
        number, text = float(match.group(1)), match.group(2)
    elif unit == "dimensionless" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return _finite(float(value))
    else:
        raise ValueError(f"write the unit too, for example '5 {unit}'")
    try:
        converted = get_unit_registry().Quantity(float(number), text.strip()).to(unit)
    except pint.DimensionalityError as exc:
        raise ValueError(f"{text.strip()!r} cannot be converted to {unit}") from exc
    except Exception as exc:  # noqa: BLE001 - Pint raises several types for text it cannot read
        raise ValueError(f"{text.strip()!r} is not a unit") from exc
    return _finite(float(converted.magnitude))


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("the value must be finite")
    return value


def _schema(unit: str) -> dict[str, Any]:
    return {"type": "string", "description": f"A number with its unit, convertible to {unit}, for example '5 {unit}'."}


def _si(unit: str, check: Callable[[float], bool] | None = None, rule: str = "") -> Any:
    def parse(value: Any) -> float:
        number = to_si(value, unit)
        if check is not None and not check(number):
            raise ValueError(f"the value must be {rule}")
        return number

    return (BeforeValidator(parse), PlainSerializer(lambda v: f"{v!r} {unit}", return_type=str),
            WithJsonSchema(_schema(unit)))


Length = Annotated[float, *_si("m")]
PositiveLength = Annotated[float, *_si("m", lambda v: v > 0, "positive")]
Volume = Annotated[float, *_si("m**3", lambda v: v >= 0, "zero or more")]
Force = Annotated[float, *_si("N")]
Pressure = Annotated[float, *_si("Pa")]
Stiffness = Annotated[float, *_si("Pa", lambda v: v > 0, "positive")]
Density = Annotated[float, *_si("kg/m**3", lambda v: v > 0, "positive")]
Acceleration = Annotated[float, *_si("m/s**2")]
Velocity = Annotated[float, *_si("m/s")]
KinematicViscosity = Annotated[float, *_si("m**2/s", lambda v: v > 0, "positive")]
SpecificHeat = Annotated[float, *_si("J/(kg*K)", lambda v: v > 0, "positive")]
Conductivity = Annotated[float, *_si("W/(m*K)", lambda v: v > 0, "positive")]
Temperature = Annotated[float, *_si("K", lambda v: v > 0, "above absolute zero")]
HeatFlux = Annotated[float, *_si("W/m**2")]
Time = Annotated[float, *_si("s", lambda v: v >= 0, "zero or more")]
PositiveTime = Annotated[float, *_si("s", lambda v: v > 0, "positive")]
Frequency = Annotated[float, *_si("Hz", lambda v: v > 0, "positive")]
Voltage = Annotated[float, *_si("V")]
Current = Annotated[float, *_si("A")]
Angle = Annotated[float, *_si("degree")]
Resistance = Annotated[float, *_si("ohm", lambda v: v > 0, "positive")]
Capacitance = Annotated[float, *_si("F", lambda v: v > 0, "positive")]
Inductance = Annotated[float, *_si("H", lambda v: v > 0, "positive")]
Conductance = Annotated[float, *_si("S")]


# =============================================================================
# Dimensions that refer to parameters


def parse_dimension(value: Any) -> str:
    """Check a dimension's form and return its text: a length ("12 mm") or a formula of parameters ("width/2 - wall")."""
    if isinstance(value, Mapping):
        return f"{to_si(value, 'm')!r} m"
    if not isinstance(value, str) or not value.strip() or len(value) > _MAX_CHARS:
        raise ValueError("a dimension is a length with its unit ('12 mm') or a formula of parameters ('width/2')")
    text = value.strip()
    if _QUANTITY_RE.fullmatch(text) and not _is_formula(text):
        return f"{to_si(text, 'm')!r} m"
    if _NUMBER_RE.fullmatch(text):
        if float(text) == 0:
            return "0.0 m"
        raise ValueError(f"write the unit too, for example '{text} mm'")
    _check(ast.parse(text, mode="eval").body if _is_formula(text) else None, text)
    return text


def _is_formula(text: str) -> bool:
    try:
        ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return False
    return True


def _check(node: ast.AST | None, text: str) -> None:
    """Only numbers, names and + - * / are allowed."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        _check(node.left, text)
        _check(node.right, text)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        _check(node.operand, text)
    elif isinstance(node, ast.Name) or (
        isinstance(node, ast.Constant) and type(node.value) in (int, float)
    ):
        return
    else:
        raise ValueError(f"{text[:60]!r} is neither a length with its unit nor a formula of parameters with + - * /")


def dimension_names(text: str) -> set[str]:
    """The parameters a checked dimension refers to."""
    if not _is_formula(text):
        return set()
    return {node.id for node in ast.walk(ast.parse(text, mode="eval")) if isinstance(node, ast.Name)}


def evaluate_dimension(text: str, parameters: Mapping[str, float]) -> float:
    """The length in metres of a checked dimension. The formula must have the dimension of a length."""
    if not _is_formula(text):
        return to_si(text, "m")

    def walk(node: ast.AST) -> tuple[float, int]:  # the value, and the power of length it has
        if isinstance(node, ast.Constant):
            return float(node.value), 0  # type: ignore[arg-type]
        if isinstance(node, ast.Name):
            if node.id not in parameters:
                raise ValueError(f"{text!r} refers to {node.id!r}, which is not a parameter")
            return parameters[node.id], 1
        if isinstance(node, ast.UnaryOp):
            value, power = walk(node.operand)
            return (-value if isinstance(node.op, ast.USub) else value), power
        assert isinstance(node, ast.BinOp)
        (a, p), (b, q) = walk(node.left), walk(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if p != q:
                raise ValueError(f"{text!r} adds a length and a number without a unit")
            return (a + b if isinstance(node.op, ast.Add) else a - b), p
        if isinstance(node.op, ast.Mult):
            return a * b, p + q
        if b == 0:
            raise ValueError(f"{text!r} divides by zero")
        return a / b, p - q

    value, power = walk(ast.parse(text, mode="eval").body)
    if power != 1:
        raise ValueError(f"{text!r} is not a length")
    return _finite(value)


Dimension = Annotated[str, BeforeValidator(parse_dimension), WithJsonSchema({
    "type": "string",
    "description": "A length with its unit ('12 mm') or a formula of parameters with + - * / ('width/2 - wall').",
})]
