"""Check only unit statements whose symbols and quantities can be bound without guessing."""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from typing import Any

import pint
import sympy as sp

from tribos.axiom.engine import safe_parse_expr
from tribos.physis.units import get_unit_registry

from .digit_groups import join_digit_groups
from .given_values import numbers_put_in
from .latex_math import parse_latex
from .moments import changing_names, event_times, places, plain_name
from .second_values import (
    CASE,
    FOR_CASE,
    IN_LABEL,
    ONE_PHASE,
    SIGNS,
    cue_of,
    is_choice,
    is_of_one_phase,
    mark,
)
from .stated_units import pint_text
from .statements import as_read

_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
# The units a quantity can have by its name alone: a speed is also one of rotation, an energy also one per volume, mass, mole
# or area. The first one is named where none fits.
_LABEL_UNITS = {
    "pressure": ("Pa",), "force": ("N",),
    "energy": ("J", "J/m**3", "J/kg", "J/mol", "J/m**2", "1/m"),
    "power": ("W", "W/m", "W/m**2", "W/m**3", "W/kg"),
    "mass": ("kg", "kg/m", "kg/m**2", "kg/mol"),
    "distance": ("m",), "length": ("m",),
    "speed": ("m/s", "1/s"), "velocity": ("m/s", "1/s"), "acceleration": ("m/s**2", "1/s**2"),
}
# An "e" belongs to the number as an exponent only: "2.48 eV" is no 2.48 e V.
_NUMBER_UNIT = re.compile(r"^([+\-]?(?:\d|\.)(?:[\d.+\-*/^{}\s()]|(?<=[\d.])[eE](?=[+\-]?\d))*)\s*([A-Za-zµ°Ω][A-Za-zµ°Ω0-9^{}()*./\s+\-]*)$")

# A difference or a step at the end of a text: \Delta t, Δt, \delta x.
_DIFFERENCE = re.compile(r"(?:\\[Dd]elta(?![A-Za-z])|[Δδ∆])\s*[A-Za-z][A-Za-z_0-9]*(?:_\{[^}]+\})?$")
# A rate at the end of a text: \dot x, \ddot{y}, \dot v_x.
_RATE = re.compile(r"\\d{1,2}ot(?![A-Za-z])\s*(?:\{[^{}]*\}|[A-Za-z])(?:_(?:\{[^}]+\}|[A-Za-z0-9]))?$")
# A name for a difference of temperatures: \Delta T, dT, T_{lm}, LMTD, T_1 - T_2.
_TEMPERATURE_DIFFERENCE = re.compile(r"\\Delta|[Δ∆]|^\s*d[Tt]\b|LMTD|_\{?(?:lm|ln|ml)|[Tt](?:_\{?\w+\}?)?\s*-\s*[Tt](?:_|\b)")
# Words that join two statements of one sentence, and that no formula holds.
_PROSE = re.compile(r"\b(?:with|for|the|is|are|by|when|where|from|of|at|has|have|then|so|gives|if|while|to)\b")

_PLAIN_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_FOR_A_VALUE = re.compile(r"\W*(?:[Ff]or|[Ww]hen)\s+\$?\s*\\?[A-Za-z]\w*(?:_\{\w+\})?\s*=\s*(\d+(?:\.\d+)?)")
# Numbers in a formula that convert units: 60 of "2 pi n/60", 9550 of "9550 P/n", 1000 of "pi d n/1000".
_CONVERTS = re.compile(r"(?<![\w.^{])(?:\{\s*)?(?:3\.6|9\.55|30|60|600|3600|95(?:49|50)|[1-9]0{3,6})(?![\w.])")


class NotEvaluated(ValueError):
    pass


def _clean(text: str) -> str:
    text = join_digit_groups(text)
    text = re.sub(r"\\(?:mathrm|textrm|text)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[,;! ]", " ", text)
    text = text.replace("\\times", "*").replace("\\cdot", "*").replace("·", "*").replace("⋅", "*")
    return text.replace("−", "-").replace("²", "^2").replace("³", "^3").replace("$", "").strip(" .:")


def _quantity(text: str) -> Any | None:
    cleaned = _clean(text)
    match = _NUMBER_UNIT.fullmatch(cleaned)
    if not match:
        return None
    number, unit = match.groups()
    try:
        scalar = safe_parse_expr(number.replace("{", "(").replace("}", ")"))
        if scalar.free_symbols or not scalar.is_real or not math.isfinite(float(scalar)):
            return None
        units = get_unit_registry().parse_units(pint_text(unit.replace("{", "").replace("}", "")))
        return get_unit_registry().Quantity(float(scalar), units)
    except (ValueError, TypeError, KeyError, pint.PintError):  # KeyError: Pint, for a unit to the power 0 ("4e^{0}")
        return None


def _everyday_reading(value: Any, other: Any) -> Any:
    """`value` with a unit in its everyday sense, where only that one has the dimension of `other`: the pound of "50 ft·lb" and
    "30 lb/in^2" is a force, and "5.0 g" beside m/s^2 is five times the acceleration of gravity."""
    if value.dimensionality == other.dimensionality:
        return value
    ureg = get_unit_registry()
    readings = [value * (ureg.force_pound / ureg.pound), value * (ureg.force_kilogram / ureg.kilogram), value * (ureg.standard_gravity / ureg.gram)]
    names = dict(value.unit_items())
    allowed = ["pound" in names, "kilogram" in names and names.get("centimeter") == -2, names == {"gram": 1}]
    return next((r for r, ok in zip(readings, allowed, strict=True) if ok and r.dimensionality == other.dimensionality), value)


def _turns_as_radians(left: Any, right: Any) -> tuple[Any, Any]:
    """A plain value in Hz beside one in rad/s or rpm: one turn a second is 2 pi rad/s. To Pint both are just 1/s."""
    def cycles(q: Any) -> bool:
        return q.check("1/[time]") and "hertz" in str(q.units)

    def angular(q: Any) -> bool:
        return q.check("1/[time]") and re.search(r"radian|revolution|turn|degree", str(q.units)) is not None

    if cycles(left) and angular(right):
        return left * 2 * math.pi, right
    if cycles(right) and angular(left):
        return left / (2 * math.pi), right
    return left, right


def _as_difference(value: Any) -> Any:
    """Degrees Celsius or Fahrenheit of a temperature difference: 50 °C is 50 K there, and not 323.15 K."""
    ureg = get_unit_registry()
    step = {"degree_Celsius": ureg.delta_degree_Celsius, "degree_Fahrenheit": ureg.delta_degree_Fahrenheit}.get(str(value.units))
    return value if step is None else ureg.Quantity(float(value.magnitude), step)


@dataclass(frozen=True)
class _Place:
    """Where a statement stands: the number of its case, whether that began with "For ...", whether this "For ..." gives a name a
    value that was not there before ("For m = 5 kg", "**Steel (E = 200 GPa):**"), and what its sentence says."""

    case: int = 0
    for_case: bool = False
    new_value: bool = False
    cue: str = ""
    of_one_phase: bool = False


def _placed_statements(text: str, question: str = "") -> list[tuple[list[str], _Place]]:
    """The statements of an answer and where each one stands (second_values.py)."""
    out: list[tuple[list[str], _Place]] = []
    case, for_case, new_value = 0, False, False
    marked = mark(_CODE.sub("", text or ""))
    values = [_FOR_A_VALUE.match(marked, m.end()) for m in re.finditer(FOR_CASE, marked)]
    numbers = set(_PLAIN_NUMBER.findall(_clean(question or "")))
    for chain in _chains(marked):
        if len(chain) == 1:
            case, for_case, new_value = case + 1, chain[0] == FOR_CASE, False
            if for_case and (value := values.pop(0)) is not None:
                new_value = value[1] not in numbers
            continue
        numbers.update(_PLAIN_NUMBER.findall(" ".join(chain)))
        new_value = new_value or IN_LABEL in chain[0]
        place = _Place(case, for_case, new_value, cue_of(chain[0]), ONE_PHASE in chain[0])
        out += [([SIGNS.sub("", p).strip() for p in parts], place if n == 0 else _Place(case, for_case, new_value))
                for n, parts in enumerate(_one_at_a_time(chain))]
    return out[:400]


_VALUE_THEN_WORDS = re.compile(r"(?P<value>[-+]?\d\S*(?:\s+\S+){0,3}?)\s+(?:on|with|and|at|of|in|for|from|to|is|has|by|over|under|through|a|an|the)\s(?:.*\s)?(?P<name>\S+)")


def _parted_by_words(chain: list[str]) -> list[list[str]]:
    """"A mass m = 1 kg on a spring k = 16 N/m", with no comma in between: two values, not one for m."""
    out, current = [], chain[:1]
    for part in chain[1:]:
        m = _VALUE_THEN_WORDS.fullmatch(part.strip())
        if m and _quantity(m["value"]) is not None:
            out.append([*current, m["value"]])
            current = [m["name"]]
        else:
            current.append(part)
    return [*out, current] if len(current) > 1 else out or [chain]


def _statements(text: str) -> list[list[str]]:
    return [statement for chain in _chains(_CODE.sub("", text or "")) for statement in _one_at_a_time(chain)][:400]


def _chains(text: str) -> list[list[str]]:
    """The sides of every "=" in a text; a sign that starts a case is a chain of its own."""
    text = re.sub(r"\\(?:quad|qquad)|\\\\|\\\[|\\\]|\\\(|\\\)", ";", text)
    text = text.replace("$$", ";").replace("$", ";")
    text = _clean(text)
    segments = re.split(r"[\n;,|]|\band\b|(?<!\d)\.(?!\d)", text)
    return [[p.strip(" .:") for p in re.split(r"(?<![<>!])=(?!=)", s)] for s in segments if "=" in s or s in (CASE, FOR_CASE)]


def _one_at_a_time(chain: list[str]) -> list[list[str]]:
    """The statements in a chain of "=". "From t = 0 both faces are cooled by a fluid with h = 450 W/(m^2 K)" is two
    statements, t = 0 and h = 450 W/(m^2 K), and not t = ... = 450 W/(m^2 K)."""
    out, current = [], chain[:1]
    for part in chain[1:-1]:
        prose = _PROSE.search(part)
        name = re.search(r"((?:[Δδ∆]\s*)?[A-Za-z][A-Za-z_0-9]*(?:_\{[^}]+\})?)$", part)
        if prose and name and "\\" not in part:
            out.append([*current, part[:prose.start()].strip(" .:")])
            current = [name[1]]
        else:
            current.append(part)
    return [*out, [*current, *chain[1:][-1:]]]


def _unitless_number(text: str) -> bool:
    """A side that is a pure number however it is typeset ("25", "\\sqrt{\\frac{50}{2}}", "3/(2*sqrt(100))"): a number
    written without its unit may follow an unstated convention, so it is never compared dimensionally."""
    cleaned = _clean(text)
    cleaned = re.sub(r"(?<=\d)[eE](?=[+\-]?\d)", "*10^", cleaned)
    if re.fullmatch(r"[+\-\d.\s*/^{}()×⁰¹⁴⁵⁶⁷⁸⁹⁻]+", cleaned):
        return True
    if not re.search(r"\d", cleaned) or re.search(r"[A-Za-zµ°Ω]", re.sub(r"\\[A-Za-z]+|\b(?:sqrt|pi)\b", "", cleaned)):
        return False
    try:
        expr = parse_latex(cleaned) if "\\" in cleaned else safe_parse_expr(cleaned)
    except (ValueError, TypeError, SyntaxError):
        return False
    return not getattr(expr, "free_symbols", {1})


def _unit_symbol_clash(text: str, names: set[str]) -> bool:
    """A variable name that is also written as a unit after a number ("m = 2 kg" and "0.1 m"): which one is
    meant cannot be decided, so the statement is not evaluated rather than read with the wrong meaning."""
    cleaned = _clean(text)
    ureg = get_unit_registry()
    for name in names:
        # "2 m * F": the force, and no farad.
        if re.search(rf"(?:\d|\))\s*{re.escape(name)}\b(?!\s*[(=])", cleaned) or (
                name.isupper() and re.search(rf"[A-Za-z] +\* +{re.escape(name)}$", cleaned)):
            try:
                ureg.parse_units(name)
                return True
            except (pint.PintError, ValueError, TypeError, AttributeError):
                continue
    return False


def _first(text: str, bindings: dict[str, Any]) -> str:
    text = _clean(text)
    difference = _DIFFERENCE.search(text)
    if difference:
        # "the time step \Delta t" is no value of t. It is not bound to a name either: a text may give one per step.
        return difference[0]
    rate = _RATE.search(text)
    if rate:
        return rate[0]  # "\dot x = v_x" says nothing about x itself
    words = text.split()
    if len(words) > 1 and any(w not in bindings for w in words):
        # Prose before a statement, e.g. "the resulting force F = ...".
        last = re.search(r"([A-Za-z][A-Za-z_0-9]*(?:_\{[^}]+\})?)$", text)
        if last and not any(op in text for op in "*/^+"):
            return last[1]
    return text


def _expression(text: str, bindings: dict[str, Any], ambiguous: set[str]) -> Any:
    quantity = _quantity(text)
    if quantity is not None:
        return quantity
    cleaned = _clean(text)
    calls = re.findall(r"([A-Za-z_][A-Za-z_0-9]*)\s*\(", cleaned)
    if any(name not in ("sqrt", "sin", "cos", "tan", "exp", "log") for name in calls):
        raise NotEvaluated("a function value has not been bound")
    try:
        names = set(re.findall(r"\b[A-Za-z][A-Za-z_0-9]*\b", cleaned))
        local = {n: sp.Symbol(n) for n in names - {"sqrt", "sin", "cos", "tan", "exp", "log", "pi"}}
        expr = safe_parse_expr(cleaned, local_dict=local) if "\\" not in cleaned else parse_latex(cleaned)
        # Plain implicit products such as mc^2 are common in typeset equations.
        if any(str(s) not in bindings for s in expr.free_symbols):
            alternative = parse_latex(cleaned)
            if all(str(s) in bindings for s in alternative.free_symbols):
                expr = alternative
        if any(str(s) not in bindings or str(s) in ambiguous for s in expr.free_symbols):
            raise NotEvaluated("unbound or ambiguous symbols")
    except (ValueError, TypeError, SyntaxError) as exc:
        raise NotEvaluated("unsupported expression") from exc
    ureg = get_unit_registry()

    def evaluate(node: sp.Expr) -> Any:
        if node.is_Number or node in (sp.pi, sp.E):
            return ureg.Quantity(float(node))
        if isinstance(node, sp.Symbol):
            if str(node) not in bindings:
                raise NotEvaluated("unbound symbol")
            return bindings[str(node)]
        functions = {sp.sin: math.sin, sp.cos: math.cos, sp.tan: math.tan, sp.exp: math.exp, sp.log: math.log}
        if not isinstance(node, (sp.Add, sp.Mul, sp.Pow)) and node.func not in functions:
            raise NotEvaluated("unsupported operation")
        args = [evaluate(a) for a in node.args]
        if isinstance(node, sp.Add):
            result = args[0]
            for arg in args[1:]:
                result = result + arg
            return result
        if isinstance(node, sp.Mul):
            result = ureg.Quantity(1)
            for arg in args:
                result = result * arg
            return result
        if isinstance(node, sp.Pow):
            return args[0] ** float(args[1].to("").magnitude)
        if node.func in functions and len(args) == 1:
            return ureg.Quantity(functions[node.func](float(args[0].to("").magnitude)))
        raise NotEvaluated("unsupported operation")
    return evaluate(expr)


def _printed_tolerance(text: str, quantity: Any) -> float:
    match = re.match(r"[+\-]?(\d+(?:\.(\d+))?)(?:[eE]([+\-]?\d+)|\s*\*\s*10\s*\^\{?([+\-]?\d+)\}?)?", _clean(text))
    if match:
        decimals = len(match[2] or "")
        exponent = int(match[3] or match[4] or 0)
        return max(1e-300, 0.51 * 10.0**max(-300, min(300, exponent-decimals)))
    return max(1e-300, abs(float(quantity.magnitude))*1e-8)


def _rounding(parts: list[str], quantity: Any) -> tuple[float, bool]:
    """Half a unit in the last place of a value the answer states, and whether formulas that use the value must allow
    for it. "m = 2.5 kg" is given and exact; a value worked out in the statement or with three digits or more is not."""
    number = re.match(r"[+\-]?([\d.]+)", _clean(parts[-1]))
    digits = len(number[1].replace(".", "").lstrip("0")) if number and "." in number[1] else 0
    return _printed_tolerance(parts[-1], quantity), digits >= (2 if len(parts) > 2 else 3)


def _values_that_fit(left: str, right: str, bindings: dict[str, Any], rounding: dict[str, tuple[float, bool]],
                     more: dict[str, list[tuple[Any, tuple[float, bool]]]], ambiguous: set[str]) -> tuple[dict[str, Any], dict[str, tuple[float, bool]]]:
    """The bindings to check a relation with, where a name has several values (the calculated and the chosen diameter, the loads
    of two cases): those with which it holds best, so that it is wrong only when it is wrong for all of them."""
    used = [n for n in more if re.search(rf"(?<![A-Za-z_]){re.escape(n)}(?![A-Za-z_0-9])", _clean(f"{left} = {right}"))]
    options = [[(bindings[n], rounding[n]), *reversed(more[n])] for n in used]
    if not used or math.prod(len(o) for o in options) > 32:
        return bindings, rounding
    best, distance = (bindings, rounding), math.inf
    for values in itertools.product(*options):
        with_these = {**bindings, **{n: v for n, (v, _places) in zip(used, values, strict=True)}}
        try:
            lhs, rhs = _expression(left, with_these, ambiguous), _expression(right, with_these, ambiguous)
            off = abs(float(lhs.to(rhs.units).magnitude) - float(rhs.magnitude))
        except (NotEvaluated, ValueError, TypeError, OverflowError, ZeroDivisionError, pint.PintError):
            continue
        if off < distance:
            best, distance = (with_these, {**rounding, **{n: places for n, (_v, places) in zip(used, values, strict=True)}}), off
    return best


def _converts_by_itself(text: str, bindings: dict[str, Any]) -> bool:
    """"2 pi n/60" with n = 3000 rpm, "pi d n/1000" with d = 50 mm: a formula for numbers in units of its own, with the conversion
    in it. With the quantities it would convert twice. math_claims checks its numbers."""
    if _quantity(text) is not None or not _CONVERTS.search(_clean(text)):
        return False
    names = [n for n in bindings if re.search(rf"(?<![A-Za-z_]){re.escape(n)}(?![A-Za-z_0-9])", _clean(text))]
    return any(not math.isclose(float(get_unit_registry().Quantity(1.0, bindings[n].units).to_base_units().magnitude), 1.0) for n in names)


def _in_the_middle(before: str, left: str, lhs: Any, rhs: Any, tolerance: float) -> str:
    """The verdict on "10/3 = 3.33 A = 3333 mA": the last value comes from the calculation and not from the rounded one in the
    middle, whose whole rounding is allowed. "open" for one or two digits, where the calculation cannot be read. ""
    where rounding does not explain the difference."""
    number = re.match(r"[+\-]?([\d.]+)", _clean(left))
    if number is None or _quantity(left) is None or lhs.dimensionality != rhs.dimensionality:
        return ""
    value, stated = float(lhs.to(rhs.units).magnitude), float(rhs.magnitude)
    moved = get_unit_registry().Quantity(float(lhs.magnitude) + _printed_tolerance(left, lhs), lhs.units)
    if abs(value - stated) > tolerance + abs(float(moved.to(rhs.units).magnitude) - value):
        return ""
    digits = number[1].replace(".", "").lstrip("0")
    if "." in number[1] and len(digits) >= 3:
        return "holds"
    if _unitless_number(before):
        try:
            cleaned = _clean(before)
            exact = float(parse_latex(cleaned) if "\\" in cleaned else safe_parse_expr(cleaned))
        except (ValueError, TypeError, SyntaxError):
            return "open"
        for scale in (10.0 ** (3 * k) for k in range(-4, 5)):
            if abs(exact * scale - float(lhs.magnitude)) <= _printed_tolerance(left, lhs) * 1.001:
                fits = float(get_unit_registry().Quantity(exact * scale, lhs.units).to(rhs.units).magnitude)
                return "holds" if abs(fits - stated) <= tolerance else ""
    return "open"


def _rounding_of_the_left(left: str, lhs: Any, rhs: Any, tolerance: float) -> float:
    """What the rounding of a plain value on the left adds: "14.7 psi = 1.013 bar" is 14.696 psi. No more than another half unit
    of the right side, and nothing for a value of one or two digits or a whole one, which is exact."""
    number = re.match(r"[+\-]?([\d.]+)", _clean(left))
    if _quantity(left) is None or number is None or "." not in number[1] or len(number[1].replace(".", "").lstrip("0")) < 3:
        return 0.0
    if lhs.dimensionality != rhs.dimensionality:
        return 0.0
    moved = get_unit_registry().Quantity(float(lhs.magnitude) + _printed_tolerance(left, lhs), lhs.units)
    return min(tolerance, abs(float(moved.to(rhs.units).magnitude) - float(lhs.to(rhs.units).magnitude)))


def _moved_by_rounding(text: str, bindings: dict[str, Any], ambiguous: set[str],
                       rounding: dict[str, tuple[float, bool]], units: Any) -> float:
    """How far the rounding of the values stated earlier can move an expression, in `units`."""
    cleaned = _clean(text)
    if _quantity(text) is not None:
        return 0.0
    base, moved = float(_expression(text, bindings, ambiguous).to(units).magnitude), 0.0
    for name, (half_unit, in_formulas) in rounding.items():
        if name == cleaned or (in_formulas and name in cleaned):
            value = bindings[name]
            shifted = get_unit_registry().Quantity(float(value.magnitude) + half_unit, value.units)
            result = _expression(text, {**bindings, name: shifted}, ambiguous)
            moved += abs(float(result.to(units).magnitude) - base)
    return moved


def _own_calculation(parts: list[str]) -> bool:
    """"M = 8 * 3 = 24 kN m": a value with a calculation of its own before it."""
    return any(_unitless_number(p) and re.search(r"\d.*[*/+^\\-].*\d", _clean(p)) for p in parts[1:-1])


def _another_value(name: str, parts: list[str], old: Any, value: Any, old_text: str, homes: dict[str, _Place], place: _Place,
                   given: list[Any]) -> bool:
    """Whether a second value of a name is one that the text explains: chosen after the calculation (or before it), one phase of
    three, or the value of another case that has its own calculation or stands in the question."""
    before, after = float(old.to(value.units).magnitude), float(value.magnitude)
    home = homes[name]
    dims = {unit: float(power) for unit, power in value.to_base_units().unit_items()}
    if len(parts) == 2 and is_choice(place.cue, before, after, old_text, parts[-1], name, dims):
        return True
    if len(parts) > 2 and is_choice(home.cue, after, before, parts[-1], old_text, name, dims):
        return True
    if place.of_one_phase and is_of_one_phase("per phase", before, after):
        return True
    if home.case == place.case:
        return False
    return place.new_value or (place.for_case and home.for_case) or _own_calculation(parts) or any(
        q.dimensionality == value.dimensionality and math.isclose(float(q.to(value.units).magnitude), after, rel_tol=1e-9) for q in given)


_IN_TEXT = re.compile(r"(?<![\w.^])\d+(?:\.\d+)?(?:[eE][+\-]?\d+)?\s*[A-Za-zµ°Ω][A-Za-zµ°Ω0-9^*/]*")


def audit_units(answer: str, question: str = "", changing: frozenset[str] | None = None) -> dict[str, Any]:
    """`changing`: names whose value differs from one instant to the next, when the caller knows the whole answer."""
    answer = as_read(answer)
    if changing is None:
        changing = frozenset(changing_names(answer, question) | places(question))
    events = event_times(answer)
    bindings: dict[str, Any] = {}
    ambiguous: set[str] = set()
    rounding: dict[str, tuple[float, bool]] = {}
    homes: dict[str, _Place] = {}  # where the answer gave a name its first value; no entry for one that the question gives
    texts: dict[str, str] = {}
    more: dict[str, list[tuple[Any, tuple[float, bool]]]] = {}  # the values a name also has, chosen or of other cases
    given = [q for m in _IN_TEXT.finditer(_clean(question or "")) if (q := _quantity(m[0])) is not None]
    put_in = numbers_put_in(float(q.magnitude) for q in given if not q.dimensionless)
    asked_at: set[str] = {"t"} if len(event_times(question)) > 1 else set()  # "at t = 0", "at t = 3600 s": t names no one value
    report: dict[str, Any] = {"checked": 0, "consistent": 0, "inconsistent": [], "not_evaluated": 0}
    statements = _placed_statements(answer, question)
    for source, items in (("question", [(parts, _Place()) for chain in _statements(question) for parts in _parted_by_words(chain)]), ("answer", statements)):
        for parts, place in items:
            name = _first(parts[0], bindings)
            value = _quantity(parts[-1])
            if value is not None and _TEMPERATURE_DIFFERENCE.search(_clean(parts[0])):
                value = _as_difference(value)
            if re.fullmatch(r"[A-Za-z][A-Za-z_0-9]*", name) and value is not None:
                if name in bindings:
                    old = bindings[name]
                    if source == "question" and (old.dimensionality != value.dimensionality or
                            not math.isclose(float(old.to_base_units().magnitude), float(value.to_base_units().magnitude))):
                        ambiguous.add(name)
                    if (source == "answer" and old.dimensionality == value.dimensionality
                            and (plain_name(name) in changing or (name == "t" and (name in asked_at or float(value.magnitude) in events)))
                            and abs(float(old.to(value.units).magnitude) - float(value.magnitude))
                            > _printed_tolerance(parts[-1], value)):
                        ambiguous.add(name)  # t = 2.068 s at the top, t = 4.470 s at the ground: two instants
                    elif (source == "answer" and name in homes and old.dimensionality == value.dimensionality
                            and abs(float(old.to(value.units).magnitude) - float(value.magnitude)) > _printed_tolerance(parts[-1], value)
                            and _another_value(name, parts, old, value, texts[name], homes, place, given)):
                        more.setdefault(name, []).append((value, _rounding(parts, value)))
                else:
                    bindings[name] = value
                    if source == "answer":
                        rounding[name] = _rounding(parts, value)
                        homes[name], texts[name] = place, parts[-1]

    def compare(left: Any, right: Any, statement: str, tolerance: float = 0) -> None:
        report["checked"] += 1
        if left.dimensionality != right.dimensionality:
            report["inconsistent"].append({"statement": statement, "lhs_dim": str(left.dimensionality),
                "rhs_dim": str(right.dimensionality), "reason": "Inconsistent units: physical dimensions differ."})
        elif abs(float(left.to(right.units).magnitude)-float(right.magnitude)) > max(tolerance, 1e-300):
            report["inconsistent"].append({"statement": statement, "lhs_dim": str(left.dimensionality),
                "rhs_dim": str(right.dimensionality), "reason": f"Unit conversion gives {left.to(right.units):~}; the stated result is {right:~}."})
        else:
            report["consistent"] += 1

    # Every name of the answer, "$m = 5$ kg" included, whose unit stands outside its formula, and the mass that the question gives.
    names = set(bindings) | {n for parts, _place in statements if re.fullmatch(r"[A-Za-z][A-Za-z_0-9]*", n := _first(parts[0], bindings))}
    if any(q.check("[mass]") for q in given):
        names.add("m")

    def plain(side: str) -> bool:
        return side in bindings or _quantity(side) is not None

    first_values, first_rounding = bindings, rounding
    latest: dict[str, Any] = {}  # the value a name with several values was last given
    for parts, _place in statements:
        # "\Delta T = 70 - 20 = 50 °C = 50 K": a difference, by its name. Without such a name "100 - 30 = 70 °C" can be either.
        difference = _TEMPERATURE_DIFFERENCE.search(_clean(parts[0])) is not None
        maybe_difference = any(re.fullmatch(r"\d[\d.]*\s*(?:°C|K)?\s*-\s*\d[\d.]*\s*(?:°C|K)?", _clean(p)) for p in parts)
        parts[0] = _first(parts[0], bindings)
        if parts[0] in more and (stated := _quantity(parts[-1])) is not None:
            meant = next((q for q in (first_values[parts[0]], *(v for v, _places in more[parts[0]]))
                          if q.dimensionality == stated.dimensionality and abs(float(q.to(stated.units).magnitude) - float(stated.magnitude))
                          <= _printed_tolerance(parts[-1], stated)), None)
            latest[parts[0]] = latest.get(parts[0]) if meant is None else meant
            if meant is not None and len(parts) == 2:
                report["not_evaluated"] += 1
                continue  # one of the values it has; which one is meant here is not known
        if len(parts) > 2 and re.fullmatch(r"[A-Za-z][A-Za-z_0-9]*", parts[0]):
            parts = parts[1:]
        for before, left, right in zip(["", *parts], parts, parts[1:], strict=False):
            statement = f"{left} = {right}"
            checked = dict(report)
            bindings, rounding = _values_that_fit(left, right, first_values, first_rounding, more, ambiguous)
            try:
                # "V = 5000 V = 6 kV": two values of one kind, whatever else the V stands for.
                values = [_quantity(side) for side in (left, right)]
                alike = None not in values and values[0].dimensionality == values[1].dimensionality
                if any(_unitless_number(side) for side in (left, right)) or (
                        not alike and any(_unit_symbol_clash(side, names) for side in (left, right))):
                    # A number without a unit may use an unstated convention; do not infer dimensionlessness. A
                    # name that is both a bound variable and a unit (m) is ambiguous.
                    report["not_evaluated"] += 1
                    continue
                if any(_converts_by_itself(side, bindings) for side in (left, right)):
                    report["not_evaluated"] += 1
                    continue
                lhs, rhs = _expression(left, bindings, ambiguous), _expression(right, bindings, ambiguous)
                if lhs.dimensionless and rhs.dimensionless:
                    continue
                if difference:
                    lhs, rhs = _as_difference(lhs), _as_difference(rhs)
                lhs, rhs = _everyday_reading(lhs, rhs), _everyday_reading(rhs, lhs)
                if lhs.dimensionality != rhs.dimensionality and any(
                        _has_a_value_without_unit(side, bindings, q.dimensionless, put_in) for side, q in ((left, lhs), (right, rhs))):
                    # "16 * 398 / (pi d^3) = 31.7 MPa": the 398 stands for 398 N m, and in "10 * (2 kΩ)/(5 kΩ) = 4 V" the 10 for 10 V.
                    report["not_evaluated"] += 1
                    continue
                if plain(left) and plain(right):
                    lhs, rhs = _turns_as_radians(lhs, rhs)
                tolerance = _printed_tolerance(right, rhs)
                if maybe_difference and not difference and lhs.dimensionality == rhs.dimensionality:
                    as_steps = [_as_difference(q) for q in (lhs, rhs)]
                    if (as_steps != [lhs, rhs] and abs(float(lhs.to(rhs.units).magnitude) - float(rhs.magnitude)) > tolerance
                            and abs(float(as_steps[0].to(as_steps[1].units).magnitude) - float(rhs.magnitude)) <= tolerance):
                        report["not_evaluated"] += 1
                        continue
                tolerance += _rounding_of_the_left(left, lhs, rhs, tolerance)
                if (lhs.dimensionality == rhs.dimensionality
                        and abs(float(lhs.to(rhs.units).magnitude) - float(rhs.magnitude)) > tolerance):
                    # A = 8.213057e-3 m^2 is rounded, so pi*D^2/4 need not give exactly that.
                    tolerance += sum(_moved_by_rounding(side, bindings, ambiguous, rounding, rhs.units)
                                     for side in (left, right))
                    if before and abs(float(lhs.to(rhs.units).magnitude) - float(rhs.magnitude)) > tolerance:
                        verdict = _in_the_middle(before, left, lhs, rhs, tolerance)
                        if verdict == "open":
                            report["not_evaluated"] += 1
                            continue
                        tolerance = math.inf if verdict else tolerance
                compare(lhs, rhs, statement, tolerance)
                if report["consistent"] > checked["consistent"] and any(
                        bindings[n] is not latest.get(n, first_values[n]) for n in more if bindings[n] is not first_values[n] or n in latest):
                    # It holds for the calculated diameter, and the chosen one is the last that was stated.
                    report.update(checked=checked["checked"], consistent=checked["consistent"], not_evaluated=checked["not_evaluated"] + 1)
            except pint.DimensionalityError as exc:
                if any(_has_a_value_without_unit(side, bindings, put_in=put_in) for side in (left, right)):
                    report["not_evaluated"] += 1  # "y = 4.4933 + 0.744 x": a fitted line, whose coefficients have units that are not written
                    continue
                report["checked"] += 1
                report["inconsistent"].append({"statement": statement, "lhs_dim": str(exc.dim1),
                    "rhs_dim": str(exc.dim2), "reason": "Inconsistent units within the expression."})
            except (NotEvaluated, ValueError, TypeError, OverflowError, ZeroDivisionError, pint.PintError):
                report["not_evaluated"] += 1

    cleaned = _clean(_CODE.sub("", answer or ""))
    labels = "|".join(_LABEL_UNITS)
    for match in re.finditer(rf"\b({labels})\s+(?:is|of|=)\s*([^.;\n]+)", cleaned, re.I):
        value = _quantity(match[2])
        if value is not None:
            # Semantic labels check dimensions only, never invent a numerical expected value.
            if re.search("bit|byte|bel", str(value.units)):
                report["not_evaluated"] += 1  # "the word length is 16 bits", "the sound pressure is 94 dB"
            elif not _fits_the_label(match[1].lower(), value):
                compare(get_unit_registry().Quantity(float(value.magnitude), _LABEL_UNITS[match[1].lower()][0]), value, match[0], math.inf)
            else:
                report["checked"] += 1
                report["consistent"] += 1
    return report


def _has_a_value_without_unit(side: str, bindings: dict[str, Any], units_cancel: bool = False,
                              put_in: frozenset[float] = frozenset()) -> bool:
    """A number in a formula that looks like a value put in, and not like a factor of the formula (2, 16, 1/2, 0.5), unless the
    question gives it. Where the units of the formula cancel, any number can be the value."""
    for match in re.finditer(r"(?<![\w.^{\-])(\d+(?:\.\d+)?)(?![\d.])(?:\s*([A-Za-zµΩ°]\w*))?", side):
        value = float(match[1])
        if match[2] and match[2] not in bindings and match[2] not in {"pi", "sqrt"}:
            continue  # it has its unit
        if units_cancel or value >= 100 or value * 4 % 1 or value in put_in:
            return True
    return False


def _fits_the_label(label: str, value: Any) -> bool:
    ureg = get_unit_registry()
    kinds = [ureg.Quantity(1.0, unit) for unit in _LABEL_UNITS[label]]
    if label == "mass" and "electron_volt" in str(value.units):
        return value.check("[energy]") or value.check("[mass]")  # "the mass is 511 keV"
    return any(_everyday_reading(value, kind).dimensionality == kind.dimensionality for kind in kinds)
