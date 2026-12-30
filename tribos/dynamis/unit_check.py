"""Whether the units on both sides of an ODE agree, checked before the system is solved.

In a live run of 2026-12-27 a reactor's energy balance reached the solver without the concentration of 4000 mol/m^3. The
reaction heat was 4000 times too small, the temperature stayed at 300.002 K instead of rising to 319.18 K, and a second
integration agreed, because it solved the same wrong equation. The units show the mistake: one term is in J/(mol s), the
other in W.

The check reads each equation as it was written and works out the unit of every term from the units of its names. It
refuses only what the units prove:

- two terms of a sum, or the two sides of an equation, with unlike dimensions;
- like dimensions in units of another size (kJ next to J, 1/min next to s), because the solver converts nothing;
- an exponent or the argument of exp or sin that has a dimension, or has a size ("E/(R*T)" with E in kJ and R in J);
- a temperature in °C that is divided by or raised to a power.

A quantity of the question whose value is 1, such as a volume of 1.0 m^3, may be left out of an equation (`left_out`): that
changes no number, so it is recorded and not refused.

A number written into an equation can carry a unit that nobody stated ("4000.0*(T - 300.0)", "-4*x"). Then the units prove
nothing, and the equation is reported as undecided instead of refused.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from typing import Any

from tribos.axiom.safe_expr import spreadsheet_ifs

DISAGREE = "The units do not agree, so nothing was run."
NOT_STATED = "The units are not all stated, so nothing was run."

_CELSIUS = re.compile(r"^(?:°\s*C|℃|deg(?:rees?)?[\s_]*C(?:elsius)?|celsius)$", re.I)
_CELSIUS_IN = re.compile(r"°\s*C\b|℃|\bdeg(?:rees?)?[\s_]*C(?:elsius)?\b|\bcelsius\b", re.I)  # "1/deg C": a difference, so kelvin
_FAHRENHEIT = re.compile(r"^(?:°\s*F|℉|deg_?F|degree_?Fahrenheit|fahrenheit)$", re.I)
_NO_UNIT = frozenset({"", "-", "–", "—", "1", "none", "unitless", "dimensionless", "no unit", "[-]", "(-)"})
_UNIT_TEXT = re.compile(r"[A-Za-zµμΩ°%_0-9^*/().\s\-]{1,60}")
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
# "J/mol K" and "W/m^2*K" are written for J/(mol K) and W/(m^2 K), but read as (J/mol) K and (W/m^2) K.
_AMBIGUOUS = re.compile(r"/[^/()*\s]+\s*[*\s]\s*[A-Za-z(]")

_NUMBER_NAMES = {"pi": math.pi, "E": math.e, "e": math.e}
_PLAIN_ARGUMENT = frozenset({"exp", "sin", "cos", "tan", "sec", "csc", "cot", "sinh", "cosh", "tanh", "sech", "erf", "erfc"})
_SAME_UNIT = frozenset({"abs", "Abs", "fabs", "re"})
_LIKE_A_SUM = frozenset({"Max", "Min", "max", "min"})
_NO_DIMENSION = frozenset({"sign", "Heaviside", "asin", "acos", "atan", "atan2"})

# A value with a unit in a question: "300 K", "4.0 kW/K", "2 kg". "2 in" and "3 a" are usually words.
_QUANTITY = re.compile(
    r"(?<![\w.])\d+(?:[.,]\d+)?(?:\s*[x×*]\s*10\s*\^?\s*\{?[-−]?\d+\}?|[eE][-+]?\d+)?\s*"
    r"(?:[kMGmµμunc]?(?:Pa|N|W|J|V|A|Hz|F|H|m|g|L|s|mol|M)|kg|bar|atm|psi|lbf?|ft|°\s?[CF]|K|Ω|ohms?|k?Wh|rpm|hp|rad|"
    r"min(?:utes?)?|h(?:ours?|r)?|days?|seconds?|met(?:er|re)s?|lit(?:er|re)s?)(?![A-Za-z])")


# A value with one plain unit: "1.0 m³", "200 kg", but not "1.0 mol/m³".
_SIMPLE_QUANTITY = re.compile(r"(?<![\w.^/])(\d[\d,]*(?:\.\d+)?)(?![\d.]*\s*[x×*eE]\s*[-+\d])\s*([A-Za-zµμΩ]{1,5}(?:\s?\^\s?[23]|[23²³])?)(?!\s?[/·^*(²³]|\w)")


class UnitsDisagree(ValueError):
    """The units of an equation contradict each other."""


@dataclass(frozen=True)
class _Value:
    """What is known of a part of an equation: its unit (None when that cannot be told) or, for a number, its value."""

    unit: Any = None
    number: float | None = None
    usual: bool = True  # a number that formulas hold for no physical reason: 1/2, 4/3, pi
    given: bool = False  # it holds a parameter
    celsius: bool = False
    beside_number: bool = False  # a sum with a bare number, "50 - x": the number and the factor 1 of x can carry units


_UNKNOWN = _Value()


@dataclass
class _Reader:
    units: Mapping[str, Any]
    parameters: frozenset[str]
    definitions: Mapping[str, str]
    left_out: Mapping[str, str] = field(default_factory=dict)  # quantities whose value is 1, with their units
    undecided: list[str] = field(default_factory=list)
    assumed: list[str] = field(default_factory=list)
    _known: dict[str, _Value] = field(default_factory=dict)
    where: str = ""
    side: str = ""

    def note(self, text: str) -> None:
        line = f"{self.side}: {text}"
        if line not in self.undecided:
            self.undecided.append(line)

    def refuse(self, text: str) -> None:
        raise UnitsDisagree(f"{DISAGREE} In {self.where}, {text}")

    # Parts of an equation -----------------------------------------------------------------------------------------
    def read(self, node: ast.AST) -> _Value:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                return self._cannot(node)
            return _Value(number=float(node.value), usual=_usual(float(node.value)))
        if isinstance(node, ast.Name):
            return self._name(node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            return self._sum(_terms(node))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            return self._power(node)
        if isinstance(node, (ast.BinOp, ast.UnaryOp)) and (isinstance(node, ast.UnaryOp) or isinstance(node.op, (ast.Mult, ast.Div))):
            return self._product(node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            return self._call(node.func.id, node)
        if isinstance(node, ast.IfExp):
            self._condition(node.test)
            return self._sum([node.body, node.orelse])  # both cases are of one kind, as the terms of a sum are
        return self._cannot(node)

    def _condition(self, node: ast.AST) -> None:
        """The two sides of each comparison in "a if K*i > T_load or omega > 0 else b"."""
        if isinstance(node, ast.BoolOp):
            for part in node.values:
                self._condition(part)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            self._condition(node.operand)
        elif isinstance(node, ast.Compare):
            for left, right in zip([node.left, *node.comparators], node.comparators, strict=False):
                self._sum([left, right])

    def _cannot(self, node: ast.AST) -> _Value:
        self.note(f"{_text(node)} was not read")
        return _UNKNOWN

    def _name(self, name: str) -> _Value:
        if name in self._known:
            return self._known[name]
        if name in self.definitions:
            self._known[name] = _UNKNOWN  # a circle of definitions is refused by the engine
            value = self.read(_parse(self.definitions[name]))
            stated = parse_unit(self.units.get(name))
            if value.number is None and value.unit is None:
                value = _Value(unit=stated, given=value.given)
            elif value.beside_number and stated is not None and _ratio(value.unit, stated) is None:
                self.note(f"a number in {name} = {self.definitions[name][:60]} may carry a unit")
                value = _Value(unit=stated, given=value.given)
        elif name in _NUMBER_NAMES and name not in self.units and name not in self.parameters:
            value = _Value(number=_NUMBER_NAMES[name])
        else:
            stated = self.units.get(name)
            value = _Value(unit=parse_unit(stated), given=name in self.parameters, celsius=bool(_CELSIUS.match(str(stated or "").strip())))
            if value.unit is None:
                self.note(f"{name} has no unit" if stated is None else f"the unit {str(stated)[:30]!r} of {name} was not read")
        self._known[name] = value
        return value

    def _sum(self, terms: list[ast.AST]) -> _Value:
        values = [self.read(t) for t in terms]
        if all(v.number is not None for v in values):
            return _Value(number=1.0, usual=False)
        given = any(v.given for v in values)
        known = [(t, v) for t, v in zip(terms, values, strict=True) if v.unit is not None]
        if not known:
            return _Value(given=given)
        first_term, first = known[0]
        for term, value in known[1:]:
            self._compare(_text(first_term), first.unit, _text(term), value.unit)
        for term, value in zip(terms, values, strict=True):
            if value.number and not first.unit.dimensionless:
                self.note(f"the number {_text(term)} has no unit")
        beside_number = not first.unit.dimensionless and any(v.number for v in values)
        if beside_number and all(_names(_text(t)) == {"t"} for t, _v in known):
            # The mass of a rocket that burns 1 kg/s is "50 - 1.0*t": the factor 1 is a rate, and the sum is no time.
            return _Value(given=given)
        return _Value(unit=first.unit, given=given, beside_number=beside_number)

    def _product(self, node: ast.AST) -> _Value:
        factors = [(part, sign, self.read(part)) for part, sign in _factors(node)]
        numbers = [v for _p, _s, v in factors if v.number is not None]
        rest = [(p, s, v) for p, s, v in factors if v.number is None]
        if not rest:
            return _Value(number=math.prod(1.0 / v.number if s < 0 and v.number else float(v.number or 0.0) for _p, s, v in factors),
                          usual=all(v.usual for v in numbers))
        for part, sign, value in rest:
            if sign < 0 and value.celsius:
                self.refuse(f"{_text(part)} is in °C and something is divided by it. Give that temperature in K, with its value in K.")
        given = any(v.given for _p, _s, v in rest)
        if any(v.unit is None for _p, _s, v in rest):
            return _Value(given=given)
        # A number can stand for a quantity whose unit nobody stated: 4000.0*(T - 300.0), or -4*x for -(k/m)*x.
        hidden = [p for p, _s, v in factors if v.number is not None and (not v.usual or (abs(v.number) != 1 and not given))]
        if hidden:
            self.note(f"the number {_text(hidden[0])} may carry a unit")
            return _Value(given=given)
        unit = _registry().Unit("dimensionless")
        for _part, sign, value in rest:
            unit = unit * value.unit if sign > 0 else unit / value.unit
        return _Value(unit=unit, given=given, celsius=len(rest) == 1 and rest[0][2].celsius)

    def _power(self, node: ast.BinOp) -> _Value:
        base, exponent = self.read(node.left), self.read(node.right)
        if exponent.unit is not None:
            self._plain(exponent.unit, f"the exponent {_text(node.right)}")
        if base.number is not None:
            return _Value(number=1.0, usual=False) if exponent.number is not None else _Value(given=exponent.given)
        if base.celsius and exponent.number != 1:
            self.refuse(f"{_text(node.left)} is in °C and is raised to a power. Give that temperature in K, with its value in K.")
        if base.unit is None:
            return _Value(given=base.given)
        if exponent.number is not None:
            return _Value(unit=base.unit ** exponent.number, given=base.given)
        if _is_one(base.unit):
            return _Value(unit=base.unit, given=True)
        self.note(f"the exponent of {_text(node)} is no number")
        return _Value(given=True)

    def _call(self, name: str, node: ast.Call) -> _Value:
        if len(node.args) == 1 and (name in self.definitions or name in self.parameters or name in self.units):
            return self._product(ast.BinOp(ast.Name(name), ast.Mult(), node.args[0]))  # as the solver reads it
        values = [self.read(a) for a in node.args]
        given = any(v.given for v in values)
        one = values[0] if len(values) == 1 else _UNKNOWN
        if name in _SAME_UNIT and len(values) == 1:
            return one
        if name in ("sqrt", "cbrt") and len(values) == 1:
            if one.number is not None:
                return _Value(number=1.0, usual=False)
            return _Value(unit=None if one.unit is None else one.unit ** (0.5 if name == "sqrt" else 1 / 3), given=given)
        if name in _LIKE_A_SUM and node.args:
            return self._sum(list(node.args))
        if name in _PLAIN_ARGUMENT and len(values) == 1:
            if one.number is not None:
                return _Value(number=1.0, usual=False)
            if one.unit is not None:
                self._plain(one.unit, f"the argument {_text(node.args[0])} of {name}")
            return _Value(unit=_registry().Unit("dimensionless"), given=given)
        if name in _NO_DIMENSION:
            return _Value(unit=_registry().Unit("dimensionless"), given=given)
        return self._cannot(node)

    # What the units prove -----------------------------------------------------------------------------------------
    def _compare(self, left: str, a: Any, right: str, b: Any) -> None:
        ratio = _ratio(a, b)
        if ratio is None and self._is_left_out(a, b):
            return
        if ratio is None:
            self.refuse(f"{left} is in {_shown(a)}, but {right} is in {_shown(b)}. {self._remedy(left, a, right, b)} That holds also for a "
                        "quantity whose value is 1. Or a unit in \"units\" is wrong.")
        elif not math.isclose(ratio, 1.0, rel_tol=1e-6):
            self.refuse(f"{left} is in {_shown(a)}, but {right} is in {_shown(b)}, which differs by a factor of {max(ratio, 1 / ratio):.6g}. "
                        "The solver converts nothing: give the values in units that fit together, such as SI units.")

    def _is_left_out(self, a: Any, b: Any) -> bool:
        """Whether a quantity whose value is 1 is all that the two units differ by."""
        for name, text in self.left_out.items():
            one = parse_unit(text)
            for power in (1, -1, 2, -2) if one is not None else ():
                ratio = _ratio(a * one ** power, b)
                if ratio is not None and math.isclose(ratio, 1.0, rel_tol=1e-6):
                    line = f"{self.side}: {name} is left out, which changes no number"
                    if line not in self.assumed:
                        self.assumed.append(line)
                    return True
        return False

    def _remedy(self, left: str, a: Any, right: str, b: Any) -> str:
        """Which side lacks which factor. A live run that read only "a factor is missing" put the volume on the wrong side."""
        lacks, other, factor = left, right, b / a
        base = _registry().Quantity(1.0, factor).to_base_units().units
        if sum(1 if p > 0 else -1 for p in base.dimensionality.values()) < 0:
            lacks, other, factor, base = right, left, a / b, _registry().Quantity(1.0, a / b).to_base_units().units
        names = [n for n, u in self.units.items() if n != "t" and (unit := parse_unit(u)) is not None and _ratio(unit, factor) is not None]
        what = f"a quantity in {_shown(base)}" + (f", such as {' or '.join(names[:2])}" if names else "")
        if lacks == self.side:  # nothing can be multiplied to the derivative itself
            return f"Divide {other} by {what}."
        return f"Multiply {lacks} by {what}" + ("." if other == self.side else f", or divide {other} by it.")

    def _plain(self, unit: Any, what: str) -> None:
        ratio = _ratio(unit, _registry().Unit("dimensionless"))
        if ratio is None:
            self.refuse(f"{what} is in {_shown(unit)}, but it has to be a plain number.")
        elif not math.isclose(ratio, 1.0, rel_tol=1e-6):
            self.refuse(f"{what} is in {_shown(unit)}, which is {ratio:.6g} and not 1. The solver converts "
                        "nothing: give the values in units that fit together, such as SI units.")

    def equation(self, state: str, text: str) -> None:
        self.side = f"d{state}/dt"
        self.where = f"{self.side} = {text if len(text) <= 120 else text[:117] + '...'}"
        self._known = {}  # so that a name without a unit is reported for each equation that uses it
        tree = _parse(text)
        value = self.read(tree)
        left, time = self._name(state), self._name("t")
        if left.unit is None or time.unit is None:
            return
        if value.unit is not None:
            self._compare(self.side, left.unit / time.unit, "the right-hand side", value.unit)
        elif value.number:
            self.note(f"the number {_text(tree)} has no unit")

    def condition(self, text: str) -> None:
        self.side, self.where, self._known = "stop_when", f"stop_when = {text[:120]}", {}
        self.read(_parse(text))


# Units --------------------------------------------------------------------------------------------------------------
def _registry() -> Any:
    from ..physis.units import get_unit_registry

    return get_unit_registry()


@lru_cache(maxsize=1024)
def _parsed_unit(text: str) -> Any:
    if text.lower() in _NO_UNIT:
        return _registry().Unit("dimensionless")
    if _CELSIUS.match(text):
        return _registry().Unit("kelvin")  # a difference; dividing by such a temperature is refused where it happens
    if _FAHRENHEIT.match(text):
        return _registry().Unit("degree_Rankine")
    text = _CELSIUS_IN.sub("K", text)
    text = re.sub(r"([²³⁴⁵⁶⁷⁸⁹⁰¹⁻]+)", lambda m: "^" + m[1].translate(_SUPERSCRIPTS), text)
    text = re.sub(r"\s*[·⋅×]\s*", "*", text).replace("**", "^").replace("−", "-").replace("Ω", "ohm").replace("℃", "K")
    text = re.sub(r"°\s*C|deg_?C\b", "K", text)
    text = re.sub(r"(?<=[A-Za-zµμ])(-?\d)", r"^\1", text)  # m3, s-1
    text = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", "*", text)  # N-m
    if not _UNIT_TEXT.fullmatch(text) or re.search(r"\d{3}", text) or _AMBIGUOUS.search(text):
        return None
    try:
        unit = _registry().Unit(text)
        _registry().Quantity(1.0, unit).to_base_units()
    except Exception:  # noqa: BLE001 - Pint raises many types for text that is no unit
        return None
    return unit


def parse_unit(value: Any) -> Any:
    """The Pint unit of a text such as "J/(mol K)", "m3" or "-"; None for no text, and for a text that is no unit."""
    return None if value is None else _parsed_unit(str(value).strip())


def _ratio(a: Any, b: Any) -> float | None:
    """How many of unit b one of unit a is; None when their dimensions differ."""
    quotient = _registry().Quantity(1.0, a / b).to_base_units()
    if any(abs(float(power)) > 1e-6 for power in quotient.dimensionality.values()):
        return None
    return float(quotient.magnitude)


def _is_one(unit: Any) -> bool:
    ratio = _ratio(unit, _registry().Unit("dimensionless"))
    return ratio is not None and math.isclose(ratio, 1.0, rel_tol=1e-6)


def _shown(unit: Any) -> str:
    text = f"{unit:~C}"
    return text.replace("**", "^") if text not in ("", "dimensionless") else "1 (no unit)"


# Text ---------------------------------------------------------------------------------------------------------------
def _parse(text: str) -> ast.AST:
    return ast.parse(spreadsheet_ifs(str(text)).strip().replace("^", "**").replace("−", "-"), mode="eval").body


def _text(node: ast.AST) -> str:
    text = ast.unparse(node).replace(" ** ", "**").replace(" * ", "*").replace(" / ", "/")
    return text if len(text) <= 90 else text[:87] + "..."


def _terms(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return [*_terms(node.left), *_terms(node.right)]
    return [node]


def _factors(node: ast.AST, sign: int = 1) -> list[tuple[ast.AST, int]]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        return [*_factors(node.left, sign), *_factors(node.right, -sign if isinstance(node.op, ast.Div) else sign)]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _factors(node.operand, sign)
    return [(node, sign)]


def _usual(value: float) -> bool:
    """A number that formulas hold for no physical reason: 1/2, 4/3, 6 pi. 24 and 60 can convert a time."""
    for x in (value, value / math.pi):
        near = Fraction(x).limit_denominator(8)
        if abs(near.numerator) <= 16 and math.isclose(x, float(near), rel_tol=1e-9, abs_tol=0.0 if x else 1e-12):
            return True
    return False


def _names(text: str) -> set[str]:
    return set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", str(text)))


def without_arguments(text: str, definitions: Mapping[str, str]) -> str:
    """ "k(T)*(1 - X)" as "k*(1 - X)" when k is a definition that uses T. The solver read it as k times T, which made a
    reaction 300 times too fast. "k(T)" stays as it is when k does not depend on T: there it can be a product."""
    for name in definitions:
        inside = _used({"": definitions[name]}, definitions) | {"t"}

        def plain(match: re.Match[str], inside: set[str] = inside) -> str:
            return match[1] if {a.strip() for a in match[2].split(",")} <= inside else match[0]

        text = re.sub(rf"(?<![\w.])({re.escape(name)})\s*\(\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*\)", plain, text)
    return text


def _used(rhs: Mapping[str, str], definitions: Mapping[str, str]) -> set[str]:
    """The names that the equations use, also through the definitions."""
    used, new = set(), {n for text in rhs.values() for n in _names(text)}
    while new:
        used |= new
        new = {n for d in new & set(definitions) for n in _names(definitions[d])} - used
    return used


# What the solver and the agents call ----------------------------------------------------------------------------------
def check_units(rhs: Mapping[str, str], units: Mapping[str, Any] | None, parameters: Mapping[str, Any] | None = None,
                definitions: Mapping[str, str] | None = None, stop_when: str | None = None,
                left_out: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    """{"status": "checked" | "partly" | "not_checked", "undecided": [...], "assumed": [...]}, or None when no units were given.
    Raises UnitsDisagree when the units of an equation contradict each other."""
    if not units:
        return None
    definitions = {str(k): str(v) for k, v in (definitions or {}).items()}
    definitions = {k: without_arguments(v, definitions) for k, v in definitions.items()}
    rhs = {k: without_arguments(str(v), definitions) for k, v in rhs.items()}
    reader = _Reader(units={str(k): v for k, v in with_time_unit(units).items()}, parameters=frozenset(map(str, parameters or {})),
                     definitions=definitions, left_out={str(k): str(v) for k, v in (left_out or {}).items()})
    decided = 0
    for state, text in rhs.items():
        before = len(reader.undecided)
        try:
            reader.equation(str(state), str(text))
        except UnitsDisagree:
            raise
        except Exception:  # noqa: BLE001 - an equation this check cannot read is for the solver to judge
            reader.note("the equation was not read")
        decided += len(reader.undecided) == before
    undecided = list(reader.undecided)
    if stop_when:
        try:
            reader.condition(str(stop_when))
        except UnitsDisagree:
            raise
        except Exception:  # noqa: BLE001 - see above
            pass
    status = "checked" if decided == len(rhs) else "partly" if decided else "not_checked"
    return {"status": status, "equations": len(rhs), "decided": decided, "undecided": undecided[:8],
            **({"assumed": reader.assumed} if reader.assumed else {})}


def states_units(question: str) -> bool:
    """Whether a question gives its values with units (two or more), so that its equations have units to check."""
    return len(_QUANTITY.findall(question or "")) >= 2


def quantities_of_one(question: str) -> dict[str, str]:
    """The quantities a question gives as 1 of a unit ("constant volume 1.0 m³"), as {"1 m^3": "m^3"}. One is kept only
    when the question gives no other value of its dimension, which could be the one that is missing. A time or a temperature
    is no factor of an equation."""
    ones: dict[str, str] = {}
    others = []
    for m in _SIMPLE_QUANTITY.finditer(re.sub(r"\\(?:mathrm|text|rm)\b|\\[,;! ]|[{}$~]", " ", question or "").replace(" ^ ", "^")):
        unit = parse_unit(m[2])
        if unit is None or unit.dimensionless or m[2] in ("in", "a") or set(unit.dimensionality) <= {"[time]", "[temperature]"}:
            continue
        if float(m[1].replace(",", "")) == 1.0:
            ones[f"1 {_shown(unit)}"] = _shown(unit)
        else:
            others.append(unit)
    return {n: u for n, u in ones.items() if not any(_ratio(parse_unit(u), o) is not None for o in others)
            and not any(k != n and _ratio(parse_unit(u), parse_unit(v)) is not None for k, v in ones.items())}


_MOMENT = re.compile(r"(?:\bt\s*=|\b(?:at|after)(?:\s+(?:a\s+)?time)?(?:\s+t\s*=)?)\s*(\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*([A-Za-zµμ]+)?")


def asked_times(question: str, call: Mapping[str, Any]) -> list[float]:
    """The times that a simulation call reports: those it names, and those the question names ("at t = 1.0 s", "after
    10 min") inside its time span, in the unit of its t. A time without a unit, or a t without one, is taken as written."""
    def number(value: Any) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    named = call.get("report_at")
    times = [v for x in (named if isinstance(named, (list, tuple)) else [named]) if (v := number(x)) is not None]
    span = call.get("t_span")
    if not isinstance(span, (list, tuple)) or len(span) != 2 or None in (ends := [number(x) for x in span]):
        return times
    of_t = parse_unit((call.get("units") or {}).get("t")) if isinstance(call.get("units"), Mapping) else None
    for m in _MOMENT.finditer(re.sub(r"\\(?:mathrm|text|rm)\b|\\[,;! ]|[{}$~]", " ", question or "")):
        value, unit = float(m[1].replace(",", "")), parse_unit(m[2]) if m[2] else None
        if unit is not None and of_t is not None:
            if (ratio := _ratio(unit, of_t)) is None:
                continue  # "at 25 °C"
            value *= ratio
        elif "=" not in m[0] and (unit is None or set(unit.dimensionality) != {"[time]"}):
            continue  # "at 3 points"
        if ends[0] < value <= ends[1]:
            times.append(value)
    return list(dict.fromkeys(times))[:20]


def with_time_unit(units: Mapping[str, Any]) -> dict[str, Any]:
    """The units with t in seconds when only its unit is missing and the others count time in seconds alone ("ohm" and "N"
    do too). A unit in minutes or hours leaves t open: which of the two it is only the question tells."""
    if units.get("t") is not None or not units:
        return dict(units)
    written = [str(u) for u in units.values()]
    if any(re.search(r"\b(?:ms|min|minutes?|h|hr|hours?|days?|d|weeks?|yr|years?)\b", u) for u in written):
        return dict(units)
    parsed = [parse_unit(u) for u in written]
    return {**units, "t": "s"} if any(p is not None and "[time]" in p.dimensionality for p in parsed) else dict(units)


def unstated_units(call: Mapping[str, Any]) -> str:
    """What a simulation call has to add before its units can be checked, or "" when nothing is missing. A preset has
    its own equations and is not asked for units."""
    rhs = call.get("rhs")
    if call.get("model_name") or not isinstance(rhs, Mapping) or not rhs:
        return ""
    units: dict[str, Any] = with_time_unit(dict(call.get("units") or {}))
    definitions = {str(k): str(v) for k, v in dict(call.get("definitions") or {}).items()}
    used = _used({str(k): str(v) for k, v in rhs.items()}, definitions)
    names = ["t", *map(str, rhs), *(str(p) for p in call.get("parameters") or {} if str(p) in used and str(p) not in rhs)]
    missing = [n for n in dict.fromkeys(names) if units.get(n) is None]
    unclear = [f"{n}: {str(units[n])[:30]}" for n in dict.fromkeys(names)
               if units.get(n) is not None and parse_unit(units[n]) is None and _AMBIGUOUS.search(str(units[n]))]
    if not missing and not unclear:
        return ""
    parts = [f"Add {', '.join(missing[:20])} to \"units\"."] if missing else []
    if unclear:
        parts.append(f"Write {'; '.join(unclear[:5])} with brackets, as in J/(mol*K).")
    return (f"{NOT_STATED} {' '.join(parts)} \"units\" needs the unit of t, of every state and of every parameter, in the unit "
            "its value is given in, and \"1\" for a plain number. The equations are checked with them.")


__all__ = ["DISAGREE", "NOT_STATED", "UnitsDisagree", "asked_times", "check_units", "parse_unit", "quantities_of_one", "states_units", "unstated_units", "with_time_unit", "without_arguments"]
