"""Dimensional Analysis & Unit Conversion Engine powered by Pint."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import pint

PHYSICAL_VAR_SUBS = [
    (re.compile(r"\bcos\s*\([^)]*\)", re.I), "1"),
    (re.compile(r"\bsin\s*\([^)]*\)", re.I), "1"),
    (re.compile(r"\bexp\s*\([^)]*\)", re.I), "1"),
    (re.compile(r"x\'\'", re.I), "(m/s**2)"),
    (re.compile(r"x\'", re.I), "(m/s)"),
    (re.compile(r"\bm\s*\*", re.I), "kg * "),
    (re.compile(r"\bc\s*\*", re.I), "(N*s/m) * "),
    (re.compile(r"\bk\s*\*", re.I), "(N/m) * "),
    (re.compile(r"\bx\b", re.I), "m"),
    (re.compile(r"\bF0\b", re.I), "N"),
    (re.compile(r"\bF\b", re.I), "N"),
]


def _parse_side_expression(ureg: pint.UnitRegistry, s_expr: str) -> pint.Quantity:
    s = s_expr.strip()
    try:
        if any(ch.isdigit() for ch in s[:2]):
            return ureg.Quantity(s)
        return 1.0 * ureg.parse_expression(s)
    except Exception:
        # Fall back to physical ODE variable substitutions
        subbed = s
        for pat, sub in PHYSICAL_VAR_SUBS:
            subbed = pat.sub(sub, subbed)
        try:
            return 1.0 * ureg.parse_expression(subbed)
        except Exception as exc:
            raise ValueError(f"Could not parse unit expression {s_expr!r}: {exc}") from exc

_UREG: pint.UnitRegistry | None = None


# "m3", "cm4", "ft2": a length or a time with its power written behind it. "H2O" is no such unit.
_POWER = r"(?:\s?(?:\*\*|\^)?\s?[234]|[²³⁴])?"
_POWERED = re.compile(r"(?<![\w.])((?:[kcdmunµμ]?m|in|inch|ft|yd|mi|s|kg)|(?<=/)h)([234])(?![0-9])(?=\b|K\b|s\b)")
# "W/m2K", "W/m K", "J/kg.K", "kg/m-s": everything behind the slash divides, as in every textbook. A "*" is left alone.
_PER_KELVIN = re.compile(rf"(?<=[A-Za-z)])/\s?((?:m|cm|mm|ft|in){_POWER}|kg|g|k?mol|lbm?)\s?[·⋅.\s-]?\s?(K|°C|degC|°F|degF)\b")
_HEAT = re.compile(r"\b[kMGmµμu]?[JW]/|\bk?cal/|\bbtu/", re.I)
_PER_HYPHENS = re.compile(rf"/\s?([A-Za-z]+{_POWER}(?:-[A-Za-z°]+{_POWER})+)")
_NEGATIVE_POWER = re.compile(r"(?<![\w.])([A-Za-zµμΩ]+)-([1-4])\b")
_HYPHEN = re.compile(r"(?<=[A-Za-z234)])-(?=[A-Za-z])")
_POUND_FORCE = re.compile(r"(?<!\w)(?:(ft|in)[-·⋅]?lbf?|lbf?[-·⋅]?(ft|in))(?!\w)")
_NEWTON_METRE = re.compile(r"(?<!\w)([kMGmµμu]?)N[.·⋅]?(mm|cm|m)(?!\w)")
_DEGREES = re.compile(r"\bdeg(?:rees?)?\s+([CF])\b")

# Names of trade units that Pint lacks or reads as something else ("cfm" as centifermi).
_DEFINITIONS = (
    "gallon_per_minute = gallon / minute = gpm = GPM",
    "liter_per_minute = liter / minute = lpm = LPM",
    "cubic_foot_per_minute = foot ** 3 / minute = cfm = CFM",
    "cubic_foot_per_second = foot ** 3 / second = cfs",
    "rev = revolution",
    "lbm = pound",
    "RPM = revolutions_per_minute",
    "ton_refrigeration = 12000 * Btu / hour",
    "reactive_volt_ampere = volt * ampere = var = VAr = VAR",
    # Pint's own gauss is the one of the Gaussian system, which is no part of a tesla.
    "gauss_of_tesla = 1e-4 * tesla",
    "oersted_of_ampere = 1000 / (4 * pi) * ampere / meter",
)

ATMOSPHERE = 101325.0  # Pa; between a gauge pressure and an absolute one
_PRESSURE_KIND = re.compile(
    r"(?P<number>\s*(?:[-+]?[\d.,]+(?:[eE][-+]?\d+)?)?\s*)"
    r"(?P<unit>[mkM]?bar|psi|ksi|atm|[kMGh]?Pa|PSI|Psi|KSI|BAR|Bar|ATM|kgf?\s?/\s?cm\s?(?:\^|\*\*)?\s?[2²])"
    r"(?:\s?\(\s*(?P<bracket>[A-Za-z]+)\.?\s*\)|\s?(?P<letter>[gGaA]|(?<!\s)[dD])|\s(?P<word>gauge|gage|abs\.?|absolute|differential))\s*")
_KINDS = {"g": "gauge", "ga": "gauge", "gauge": "gauge", "gage": "gauge", "a": "absolute", "abs": "absolute", "absolute": "absolute",
          "d": "difference", "diff": "difference", "differential": "difference"}


def pressure_kind(text: str) -> tuple[str, str]:
    """("20 bar", "gauge") for "20 barg" or "20 bar(g)"; the kind is "gauge", "absolute" or "difference", and "" for a unit
    without such a suffix. Pint reads bar(g) as bar times gram."""
    m = _PRESSURE_KIND.fullmatch(text)
    kind = _KINDS.get((m["bracket"] or m["letter"] or m["word"]).lower().rstrip("."), "") if m else ""
    if m is None or not kind:
        return text, ""
    unit = m["unit"].lower() if m["unit"] in ("PSI", "Psi", "KSI", "BAR", "Bar", "ATM") else m["unit"]
    return m["number"] + ("kgf/cm**2" if unit.startswith("kg") else unit), kind


_MIL = re.compile(r"(?<![A-Za-z_])mils?(?![A-Za-z_])")
_MAGNETIC = re.compile(r"(?<![A-Za-z_])(kilo|milli|micro|[kmuµμ])?(?:(G|[Gg]auss)|Oe|[Oo]ersteds?)(?![A-Za-z_])")
_PREFIXES = {"k": "kilo", "m": "milli", "u": "micro", "µ": "micro", "μ": "micro"}


def mil_as_length(text: str) -> str:
    """The mil of a circuit board is 0.001 inch; Pint's mil is an angle."""
    return _MIL.sub("thou", text)


def _magnetic_in_si(text: str) -> str:
    """Pint's own gauss and oersted belong to the Gaussian system, where a field has no ampere, and convert to nothing here."""
    return _MAGNETIC.sub(lambda m: _PREFIXES.get(m[1] or "", m[1] or "") + ("gauss_of_tesla" if m[2] else "oersted_of_ampere"), text)


def read_unit_text(text: str) -> str:
    """A unit as people write it ("m3/h", "W/m2K", "Nm", "ft-lb", "m s-2") in the notation Pint reads."""
    text = _DEGREES.sub(r"deg\1", text)
    text = _POUND_FORCE.sub(lambda m: f"({m[1] or m[2]}*lbf)", text)
    if _HEAT.search(text):
        text = _PER_KELVIN.sub(r"/(\1*\2)", text)
    text = _PER_HYPHENS.sub(lambda m: "/(" + m[1].replace("-", "*") + ")", text)
    text = _NEGATIVE_POWER.sub(r"\1**-\2", text)
    text = _HYPHEN.sub("*", text)
    text = _NEWTON_METRE.sub(r"(\1N*\2)", text)
    text = _POWERED.sub(r"\1**\2 ", text)
    return text.strip()


def get_unit_registry() -> pint.UnitRegistry:
    """Return a shared Pint UnitRegistry instance."""
    global _UREG
    if _UREG is None:
        registry = pint.UnitRegistry(autoconvert_offset_to_baseunit=True, preprocessors=[read_unit_text])
        for definition in _DEFINITIONS:
            registry.define(definition)
        _UREG = registry
    return _UREG


def _canonical_unit_id(payload: str) -> str:
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return f"pint_{digest}"


def check_dimensional_homogeneity(equation: str) -> dict[str, Any]:
    """Check whether both sides of an equation ('lhs = rhs') have identical physical dimensions."""
    ureg = get_unit_registry()
    raw = (equation or "").strip()
    if "==" in raw:
        parts = raw.split("==", 1)
    elif "=" in raw:
        parts = raw.split("=", 1)
    else:
        raise ValueError("check_equation must contain '=' separating left-hand and right-hand expressions.")

    lhs_str, rhs_str = parts[0].strip(), parts[1].strip()
    if not lhs_str or not rhs_str:
        raise ValueError("Both left-hand and right-hand expressions must be non-empty.")
    # "F = m*a": Pint would read the variables as units (farad, annum) and report a false mismatch.
    symbolic = [side for side in (lhs_str, rhs_str) if _is_symbolic_term(side)]
    if symbolic:
        raise ValueError(_variables_message(raw, symbolic))

    lhs_q = _parse_side_expression(ureg, lhs_str)
    rhs_q = _parse_side_expression(ureg, rhs_str)

    lhs_base = lhs_q.to_base_units()
    rhs_base = rhs_q.to_base_units()
    lhs_dim = str(lhs_base.dimensionality)
    rhs_dim = str(rhs_base.dimensionality)
    homogeneous = lhs_base.dimensionality == rhs_base.dimensionality

    return {
        "equation": raw,
        "lhs": lhs_str,
        "rhs": rhs_str,
        "lhs_base_si_unit": f"{lhs_base.units:~}",
        "rhs_base_si_unit": f"{rhs_base.units:~}",
        "lhs_dimensionality": lhs_dim,
        "rhs_dimensionality": rhs_dim,
        "dimensionality": lhs_dim if homogeneous else f"{lhs_dim} != {rhs_dim}",
        "compatible": homogeneous,
        "equation_homogeneous": homogeneous,
        "canonical_id": _canonical_unit_id(f"eq:{lhs_str}={rhs_str}"),
    }


# One-letter SI unit symbols; any other lone letter in a part ("c x'", "k x") is a physical variable, not a unit.
_SI_LETTERS = frozenset("m s g K A N J W V C F H T L".split())
# Units of two and more letters that stand beside a bare m2, s2 or h2 when those are powers ("kg*m2/s2").
_LONG_UNITS = re.compile(r"(?<![A-Za-z_])(?:kg|mg|lb|lbf|slug|k?mol|[kMG]?Pa|[kM]?N|[kMm]?J|[kMGm]?W|[kMG]?Hz|bar|atm|psi|rad|[kcmµμ]m|ft|in|yd|min|ms|"
                         r"deg[CF]|[km]?[AV]|ohm|Ohm|newton|joule|watt|pascal|meter|metre|second)(?=[\s*/^()·⋅.\d]|$)")
_FUNCTION_RE = re.compile(r"\b(?:sin|cos|tan|exp|log|ln|sqrt|sinh|cosh|tanh)\s*\(", re.I)


def _is_symbolic_term(part: str) -> bool:
    """A term written with variables ("c x'", "k x", "F0 cos(omega t)") rather than units. Pint would read some of
    these as units (c = speed of light, k = Boltzmann constant), so they are recognised before parsing."""
    if "'" in part or _FUNCTION_RE.search(part):
        return True
    long_unit = any(len(m[0]) > 1 for m in _LONG_UNITS.finditer(part))
    for found in re.finditer(r"[A-Za-z_]+\d*", part):
        token = found[0]
        # "m2*g", "m2 = 5 kg": the second mass. A power of the metre follows a slash or a number, or has a unit beside it.
        if (re.fullmatch(r"[msh][234]", token) and not long_unit and not re.search(r"(?:/\s*\(?|\d\s*[*·⋅]?\s*)$", part[: found.start()])
                and not re.match(r"\s*/\s*(?:s|min|h)\b", part[found.end():])):
            return True
        if re.search(r"[A-Za-z]\d+$", token) and not _POWERED.fullmatch(token):  # "F0", "x1": a symbol with an index, not a unit
            return True
        if len(token) == 1 and token not in _SI_LETTERS:
            return True
    return False


def _variables_message(equation: str, terms: list[str]) -> str:
    return (f"{equation.strip()!r} is written with variables ({', '.join(repr(t) for t in terms[:3])}), not units, so "
            "its dimensions cannot be checked: Pint would read single letters as units (F as farad, a as annum). "
            "Write each side in units, e.g. 'N = kg*m/s^2'.")


def check_equation_set(text: str) -> dict[str, Any]:
    """Several unit equations at once, as models write a dimensional check: 'a = b; c = d' or a chain 'a = b = c' (each
    neighbouring pair is checked). A part that is not a unit expression (a term written before its units, such as
    "c x' = (N*s/m) * (m/s)") is skipped; the result is homogeneous only when every checked pair is."""
    ureg = get_unit_registry()
    checks: list[dict[str, Any]] = []
    symbolic: list[str] = []
    unread: list[str] = []
    for segment in re.split(r"[;\n]+", text or ""):
        units: list[str] = []
        for part in (p.strip() for p in re.split(r"==?", segment)):
            if part and _is_symbolic_term(part):
                symbolic.append(part)
                continue
            if not part:
                continue
            try:
                _parse_side_expression(ureg, part)
            except Exception:  # noqa: BLE001 - not a unit expression: named as unread, never fatal for the other pairs
                unread.append(part)
                continue
            units.append(part)
        checks.extend(check_dimensional_homogeneity(f"{a} = {b}") for a, b in zip(units, units[1:], strict=False))
    if not checks:
        if symbolic:
            raise ValueError(_variables_message(text, symbolic))
        raise ValueError("check_equation has no 'lhs = rhs' pair written in units (e.g. 'kg * m/s^2 = N').")
    ok = all(c["equation_homogeneous"] for c in checks)
    bad = [c["equation"] for c in checks if not c["equation_homogeneous"]]
    return {
        **checks[0],
        "equation": (text or "").strip(),
        "checks": checks,
        "dimensionality": checks[0]["dimensionality"] if ok else "not homogeneous: " + "; ".join(bad),
        "compatible": ok,
        "equation_homogeneous": ok,
        **({"not_checked": [*symbolic, *unread][:20]} if symbolic or unread else {}),
        "canonical_id": _canonical_unit_id(f"eqset:{(text or '').strip()}"),
    }


def _check_equations(text: str) -> dict[str, Any]:
    """One 'lhs = rhs', or a set / chain of them."""
    return check_equation_set(text) if (";" in text or "\n" in text or text.count("=") > 1) else check_dimensional_homogeneity(text)


def _turns(source: pint.Unit, target: pint.Unit, ureg: pint.UnitRegistry) -> float:
    """The factor between an angular speed (rpm, rad/s) and a frequency in hertz. Pint counts the radian as 1 and would
    make 3000 rpm into 314 Hz."""
    def cycles(unit: pint.Unit) -> bool:
        return [name.endswith("hertz") for name in unit._units] == [True]

    def angle(unit: pint.Unit) -> bool:
        return unit.dimensionality == ureg.hertz.dimensionality and "radian" in ureg.Quantity(1.0, unit).to_base_units().units._units

    if angle(source) and cycles(target):
        return 1.0 / (2.0 * math.pi)
    return 2.0 * math.pi if cycles(source) and angle(target) else 1.0


def _agree(ureg: pint.UnitRegistry, source: str, target: str) -> bool:
    """Whether the two units have the same dimensions, and without a target, whether the unit is one of the SI."""
    try:
        unit = ureg.parse_units(source).dimensionality
        return unit == ureg.parse_units(target).dimensionality if target else all(float(p).is_integer() for p in unit.values())
    except Exception:  # noqa: BLE001 - text that is no unit; the conversion itself says so
        return False


def _pressure(qty: pint.Quantity, source: str, target: str) -> tuple[pint.Quantity, float, str]:
    """(the absolute pressure, what to take off it for the target, a note). A difference stays as it is."""
    if "difference" in (source, target):
        if {source, target} & {"gauge", "absolute"}:
            raise ValueError("A pressure difference is neither a gauge nor an absolute pressure. Convert it to a unit without a suffix, such as kPa.")
        return qty, 0.0, "This is a pressure difference, so no atmosphere was added."
    added = ATMOSPHERE if source == "gauge" else 0.0
    absolute = qty.to("Pa") + added * qty._REGISTRY.pascal
    if absolute.magnitude < 0:
        raise ValueError(f"{qty:~P} ({source or 'absolute'}) is below a perfect vacuum.")
    if source == target:
        return (absolute if source == "gauge" else qty), added, ""
    if "gauge" not in (source, target):
        return qty, 0.0, "" if source else "The input was read as an absolute pressure."
    note = f"An atmosphere of {ATMOSPHERE / 1000:g} kPa was assumed between gauge and absolute pressure."
    if source == "gauge":
        return absolute, 0.0, note + f" The result is an absolute pressure; as a gauge pressure the input is {qty.to('kPa').magnitude:.6g} kPa."
    return qty, ATMOSPHERE if target == "gauge" else 0.0, note + ("" if source else " The input was read as an absolute pressure.")


def convert_units(
    value: float = 1.0,
    from_unit: str = "",
    to_unit: str | None = None,
    check_equation: str | None = None,
) -> dict[str, Any]:
    """Convert a physical quantity between units, reduce to base SI units, or check dimensional homogeneity."""
    # If an equation containing '=' was passed as from_unit or check_equation
    equation_input = (check_equation or "").strip()
    if not equation_input and from_unit and ("=" in from_unit or "==" in from_unit):
        equation_input = from_unit.strip()
        from_unit = ""

    if equation_input:
        eq_res = _check_equations(equation_input)
        if not from_unit:
            return {
                "input_value": float(value),
                "input_unit": "",
                "converted_value": float(value),
                "converted_unit": "",
                "base_si_value": float(value),
                "base_si_unit": eq_res.get("lhs_base_si_unit", ""),
                "latex": "",
                **eq_res,
            }

    ureg = get_unit_registry()
    src_unit_str = (from_unit or "").strip()
    if not src_unit_str:
        raise ValueError("Either 'from_unit' or 'check_equation' must be provided.")
    note = ""
    # "F" to "C": no farad becomes a coulomb, so these are the two temperatures.
    ends = (src_unit_str, (to_unit or "").strip())
    if ends[0] != ends[1] and set(ends) <= {"C", "F", "K"}:
        src_unit_str, to_unit = (e if e == "K" else f"deg{e}" for e in ends)
        note = "C and F were read as degrees Celsius and Fahrenheit (Pint's own C and F are coulomb and farad)."

    target_str = (to_unit or "").strip()
    written = (src_unit_str, target_str)
    src_unit_str, source_kind = pressure_kind(src_unit_str)
    target_str, target_kind = pressure_kind(target_str)
    if not _agree(ureg, src_unit_str, target_str):
        # Units that Pint knows with another meaning: the mil as an angle, the gauss without an ampere.
        for reading, said in ((mil_as_length, "mil was read as 0.001 inch"), (_magnetic_in_si, "")):
            other = (reading(src_unit_str), reading(target_str))
            if other != (src_unit_str, target_str) and _agree(ureg, *other):
                (src_unit_str, target_str), note = other, said
    if not target_str and _MIL.search(src_unit_str):
        note = "mil was read as the angle; for 0.001 inch give a length as the target unit, or write thou."

    try:
        qty = ureg.Quantity(float(value), src_unit_str)
    except (pint.UndefinedUnitError, pint.DefinitionSyntaxError) as exc:
        raise ValueError(f"Undefined or invalid source unit '{src_unit_str}': {exc}") from exc

    to_gauge = 0.0
    if (source_kind or target_kind) and _agree(ureg, src_unit_str, target_str or "Pa"):
        qty, to_gauge, note = _pressure(qty, source_kind, target_kind)
    base_qty = qty.to_base_units()
    base_val = float(base_qty.magnitude)
    base_unit = f"{base_qty.units:~}" or "dimensionless"
    dim_str = str(base_qty.dimensionality)

    compatible = True
    error_msg: str | None = None
    if target_str:
        try:
            turns = _turns(qty.units, ureg.parse_units(target_str), ureg)
            if turns != 1.0:
                note = "One turn is one cycle: 1 Hz = 60 rpm = 2 pi rad/s."
            target_qty = ureg.Quantity(qty.magnitude * turns, qty.units)
            target_qty = (target_qty - to_gauge * ureg.pascal if to_gauge else target_qty).to(target_str)
            conv_val = float(target_qty.magnitude)
            conv_unit = f"{target_qty.units:~}" or target_str
            latex_str = f"{target_qty:~L}"
            if target_str != written[1]:  # as it was asked for: "barg", "G"
                conv_unit, latex_str = written[1], rf"{conv_val:.10g}\ \mathrm{{{written[1]}}}"
        except pint.DimensionalityError as exc:
            compatible = False
            conv_val = base_val
            conv_unit = base_unit
            latex_str = f"{base_qty:~L}"
            error_msg = str(exc)
        except (pint.UndefinedUnitError, pint.DefinitionSyntaxError) as exc:
            raise ValueError(f"Undefined or invalid target unit '{target_str}': {exc}") from exc
    else:
        conv_val = base_val
        conv_unit = base_unit
        latex_str = f"{base_qty:~L}"

    result: dict[str, Any] = {
        "input_value": float(value),
        "input_unit": written[0] if (source_kind or src_unit_str != written[0]) else src_unit_str,
        "converted_value": conv_val,
        "converted_unit": conv_unit,
        "base_si_value": base_val,
        "base_si_unit": base_unit,
        "dimensionality": dim_str,
        "compatible": compatible,
        "latex": latex_str,
        "canonical_id": _canonical_unit_id(f"{value}:{src_unit_str}->{to_unit or 'SI'}"),
    }
    if note:
        result["note"] = note
    if error_msg:
        result["error"] = error_msg
    if check_equation and check_equation.strip():
        eq_res = _check_equations(check_equation)
        result["equation_check"] = eq_res
        result["equation_homogeneous"] = eq_res["equation_homogeneous"]
    return result


__all__ = [
    "ATMOSPHERE",
    "PHYSICAL_VAR_SUBS",
    "check_dimensional_homogeneity",
    "check_equation_set",
    "convert_units",
    "get_unit_registry",
    "mil_as_length",
    "pressure_kind",
    "read_unit_text",
]
