"""Uncertainty propagation for physical and engineering models.

Implements first-order GUM (linear Taylor expansion with partial derivatives) and
vectorized Monte Carlo propagation, unit handling with Pint, and NIST CODATA constant autofill.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import numpy as np
import pint
import sympy as sp

from tribos.axiom.engine import safe_parse_expr
from tribos.physis.constants import _SYMBOL_TO_CODATA_KEY, search_constants
from tribos.physis.units import get_unit_registry

# Canonical SI-derived unit names, preferred when a compound unit has a named equivalent.
_NAMED_UNIT_PREFERENCE: tuple[str, ...] = (
    "meter", "second", "kilogram", "ampere", "kelvin", "mole", "candela",
    "newton", "pascal", "joule", "watt", "coulomb", "volt", "farad", "ohm", "henry",
    "hertz", "tesla", "weber", "siemens", "lux",
)
_RADIATION_UNITS = frozenset({"becquerel", "gray", "sievert"})


def _canonical_unit_name(unit: Any, ureg: Any) -> str:
    """The name of a unit when a named SI-derived equivalent exists ("joule"), else its expansion.

    Pint renders a compound unit as its factors ("kilogram * meter ** 2 / second ** 2"); a reader wants the
    name of the quantity. The name is only reported when it is unambiguous, so a unit without a single
    canonical name keeps its expansion.
    """
    try:
        dimensionality = ureg.Quantity(1.0, unit).to_base_units().dimensionality
    except Exception:  # noqa: BLE001
        return str(unit)

    matches: list[str] = []
    for name, definition in ureg._units.items():
        try:
            # The number belongs to the SI base units, so a name counts only when it is worth exactly one of them: a
            # cubic metre is not a liter, and m²/s² is not a gray.
            if ureg.Unit(name).dimensionality != dimensionality or name in _RADIATION_UNITS or (
                    float(ureg.Quantity(1.0, name).to_base_units().magnitude) != 1.0):
                continue
        except Exception:  # noqa: BLE001
            continue
        matches.append(name)

    if not matches:
        return str(unit)
    preferred = [m for m in _NAMED_UNIT_PREFERENCE if m in matches]
    if preferred:
        return preferred[0]
    return str(unit)


def _lookup_codata(symbol: str) -> dict[str, Any] | None:
    """Return the CODATA entry for a symbol (name, symbol or alias), or None when it is unknown."""
    try:
        found = search_constants(symbol, limit=1)
    except Exception:  # noqa: BLE001
        return None
    entries = found.get("constants") or []
    return entries[0] if entries else None


_VARIABLE_KEYS = {"value", "uncertainty", "unit", "distribution"}
# Letters that name a variable (width, velocity, force) far more often than the constant: never filled in.
_NOT_FILLED = frozenset({"b", "u", "F"})


def _in_si(value: float, unit: str, ureg: Any) -> tuple[Any, float]:
    """(the quantity in SI base units, the SI units one unit of a difference stands for): 20 degC is 293.15 K, and an
    uncertainty of 1 degC is 1 K."""
    if not unit:
        return ureg.Quantity(value), 1.0
    units = ureg.parse_units(unit)
    zero, one, two = (float(ureg.Quantity(x, units).to_base_units().magnitude) for x in (0.0, 1.0, 2.0))
    if not math.isclose(two - one, one - zero, rel_tol=1e-9):
        raise ValueError(f"{unit} is not a linear unit; give the value in a linear one")
    return ureg.Quantity(value, units).to_base_units(), one - zero


def _result_unit(shown: Any, si: Any, ureg: Any) -> tuple[str, float]:
    """(name of the result's unit, how many of it make one SI base unit). A result that comes out in one plain unit
    keeps it (centimeter); a compound one is given in SI, by its name where it has one (newton)."""
    if si.dimensionless:
        return ("radian" if str(si.units) == "radian" else ""), 1.0
    units = getattr(shown, "units", None)
    if units is not None and list(units._units.values()) == [1] and ureg.Quantity(1.0, units)._is_multiplicative:
        size = float(ureg.Quantity(1.0, units).to_base_units().magnitude)
        if size != 1.0:
            return str(units), 1.0 / size
    return _canonical_unit_name(si.units, ureg), 1.0


def _correlation_factor(names: list[str], pairs: dict[tuple[str, str], float]) -> np.ndarray | None:
    """L with L L^T = the correlation matrix, also when it is singular (r = 1); None when nothing is correlated."""
    if not pairs:
        return None
    matrix = np.array([[1.0 if a == b else pairs.get((a, b), 0.0) for b in names] for a in names])
    values, vectors = np.linalg.eigh(matrix)
    if values.min() < -1e-9:
        raise ValueError("The correlation coefficients contradict each other: no set of variables can have them all "
                         "(the correlation matrix is not positive semidefinite).")
    return np.asarray(vectors * np.sqrt(np.clip(values, 0.0, None)))


def _coefficient(names: tuple[Any, Any], r: Any, known: dict[str, Any]) -> float:
    value = float(r)
    if not -1.0 <= value <= 1.0:
        raise ValueError(f"A correlation coefficient lies between -1 and 1, not {value:g} ({names[0]}, {names[1]}).")
    unknown = [str(n) for n in names if n not in known]
    if unknown or names[0] == names[1]:
        raise ValueError(f"A correlation names two different variables of the expression, not {names[0]} and {names[1]}.")
    return value


def format_uncertainty_result(
    value: float,
    std_uncertainty: float,
    unit: str = "",
    k: float = 2.0,
) -> str:
    """Format a result as value ± U with k=2, uncertainty to 2 significant figures and value rounded to match."""
    U = k * std_uncertainty
    if not math.isfinite(value) or not math.isfinite(U) or U <= 0.0:
        val_str = f"{value:.6g}"
        unc_str = f"{U:.2g}" if math.isfinite(U) else str(U)
        return f"{val_str} ± {unc_str} {unit}".strip()

    # Determine decimal places for 2 significant figures of U
    order = math.floor(math.log10(U))
    decimals = max(0, 1 - order)

    if -3 <= order <= 4:
        # Standard decimal format
        U_rounded = round(U, decimals)
        val_rounded = round(value, decimals)
        if decimals == 0:
            val_str = f"{int(val_rounded)}"
            unc_str = f"{int(U_rounded)}"
        else:
            val_str = f"{val_rounded:.{decimals}f}"
            unc_str = f"{U_rounded:.{decimals}f}"
        if unit:
            return f"({val_str} ± {unc_str}) {unit}"
        return f"{val_str} ± {unc_str}"
    else:
        # Scientific notation
        scale = 10.0**order
        U_scaled = round(U / scale, 1)
        val_scaled = round(value / scale, 1)
        base = f"({val_scaled:.1f} ± {U_scaled:.1f})e{order:+03d}"
        if unit:
            return f"{base} {unit}"
        return base


def propagate_uncertainty(
    expression: str,
    variables: dict[str, Any],
    correlations: list[dict[str, Any]] | dict[str, Any] | None = None,
    method: str = "both",
    n_samples: int = 50000,
    seed: int | None = None,
    confidence: float = 0.95,
    autofill_constants: bool = True,
) -> dict[str, Any]:
    """Propagate uncertainty through an expression using linear GUM, Monte Carlo, or both."""
    # A given variable is that quantity, also where SymPy has its own meaning for the name (E, I, N, S).
    expr = safe_parse_expr(expression, local_dict={str(k): sp.Symbol(str(k)) for k in variables})
    free_syms = {str(s) for s in expr.free_symbols}

    # Normalize variables dict
    vars_clean: dict[str, dict[str, Any]] = {}
    for k, v in variables.items():
        if isinstance(v, (int, float)):
            vars_clean[k] = {"value": float(v), "uncertainty": 0.0, "unit": "", "distribution": "normal"}
        elif isinstance(v, dict):
            other = sorted(set(map(str, v)) - _VARIABLE_KEYS)
            if other or "value" not in v:
                raise ValueError(f"Variable {k!r}: " + (f"unknown key(s) {', '.join(other)}; " if other else "no value; ")
                                 + "give value, uncertainty (one standard deviation), unit and distribution.")
            val = float(v["value"])
            unc = float(v.get("uncertainty") or 0.0)
            if not (math.isfinite(unc) and unc >= 0):
                raise ValueError(f"Variable {k!r}: an uncertainty is a standard deviation, zero or positive, not {unc:g}.")
            unit_str = str(v.get("unit") or "")
            dist = str(v.get("distribution") or "normal").lower()
            vars_clean[k] = {"value": val, "uncertainty": unc, "unit": unit_str, "distribution": dist}

    # Autofill CODATA constants if requested
    autofilled: list[str] = []
    if autofill_constants:
        for sym_name in sorted(free_syms):
            if sym_name not in vars_clean and sym_name in _SYMBOL_TO_CODATA_KEY and sym_name not in _NOT_FILLED:
                const_data = _lookup_codata(sym_name)
                if const_data and "value" in const_data:
                    c_val = float(const_data["value"])
                    c_unc = float(const_data.get("uncertainty") or 0.0)
                    c_unit = str(const_data.get("unit") or "")
                    vars_clean[sym_name] = {
                        "value": c_val,
                        "uncertainty": c_unc,
                        "unit": c_unit,
                        "distribution": "normal",
                    }
                    autofilled.append(sym_name)

    missing = free_syms - set(vars_clean.keys())
    if missing:
        raise ValueError(f"Variables {sorted(missing)} in expression '{expression}' have no values or uncertainties.")

    # Everything is computed in SI base units: 50 cm + 1 m is 1.5 m, not 51 of anything.
    warnings: list[str] = [f"{k} was not given: the value of the constant ({vars_clean[k]['value']:g} {vars_clean[k]['unit']}) was used."
                           for k in autofilled]
    ureg = get_unit_registry()
    has_units = any(bool(v.get("unit")) for v in vars_clean.values())
    unit_compatible = True
    given = {k: (float(v["value"]), float(v["uncertainty"])) for k, v in vars_clean.items()}
    to_si = dict.fromkeys(vars_clean, 1.0)  # SI units per unit of the variable
    resulting_unit_str, per_si = "", 1.0  # the unit of the result, and how many of it make one SI unit
    if has_units:
        try:
            si = {k: _in_si(v["value"], v["unit"], ureg) for k, v in vars_clean.items()}
            f_unit = sp.lambdify([sp.Symbol(k) for k in vars_clean], expr, modules=["numpy", {"pi": math.pi, "e": math.e}])
            nominal_q = f_unit(*(q for q, _ in si.values()))  # raises when the units do not go together
            shown_q = nominal_q
            with contextlib.suppress(pint.errors.PintError):  # a difference of two temperatures in degC is ambiguous
                shown_q = f_unit(*(ureg.Quantity(given[k][0], ureg.parse_units(v["unit"] or "dimensionless"))
                                   for k, v in vars_clean.items()))
            for k, (q, slope) in si.items():
                vars_clean[k]["value"], vars_clean[k]["uncertainty"] = float(q.magnitude), vars_clean[k]["uncertainty"] * slope
                to_si[k] = slope
            if isinstance(nominal_q, ureg.Quantity):
                resulting_unit_str, per_si = _result_unit(shown_q, nominal_q, ureg)
        except (pint.errors.PintError, TypeError, ValueError, AttributeError) as exc:
            unit_compatible = False
            warnings.append(f"The units do not go together in this expression ({str(exc)[:160]}): the numbers were used as given, "
                            "without units, so the result has no unit and may be wrong.")

    # 1. Linear Propagation (first-order GUM)
    nominal_vals = {sp.Symbol(k): vars_clean[k]["value"] for k in vars_clean}
    nominal_val_sympy = expr.subs(nominal_vals)
    nominal_val = float(nominal_val_sympy.evalf())

    # Build standard uncertainties (converting distributions if needed)
    std_uncs: dict[str, float] = {}
    for k, v in vars_clean.items():
        unc = v["uncertainty"]
        dist = v.get("distribution", "normal")
        if dist == "uniform":
            std_uncs[k] = unc / math.sqrt(3.0)
        else:
            std_uncs[k] = unc

    # Partial derivatives & sensitivity coefficients
    sensitivities: dict[str, float] = {}
    contributions: dict[str, float] = {}
    var_contributions: dict[str, float] = {}
    var_symbols = list(vars_clean.keys())

    for k in var_symbols:
        sym = sp.Symbol(k)
        # The derivative of |x| has a value only for a variable that is known to be real.
        real = {s: sp.Symbol(s.name, real=True) for s in expr.free_symbols}
        deriv = sp.diff(expr.xreplace(real), real.get(sym, sym)).xreplace({v: s for s, v in real.items()})
        deriv_val = float(deriv.subs(nominal_vals).evalf())
        sensitivities[k] = deriv_val
        u_k = std_uncs[k]
        contributions[k] = abs(deriv_val) * u_k
        var_contributions[k] = (deriv_val * u_k) ** 2

    # Process correlations
    corr_matrix: dict[tuple[str, str], float] = {}
    if isinstance(correlations, list):
        for c in correlations:
            v1 = c.get("var1") or c.get("x")
            v2 = c.get("var2") or c.get("y")
            r = _coefficient((v1, v2), c.get("r") or c.get("coefficient") or c.get("correlation", 0.0), vars_clean)
            corr_matrix[(v1, v2)] = corr_matrix[(v2, v1)] = r
    elif isinstance(correlations, dict):
        for pair_key, r_val in correlations.items():
            parts = str(pair_key).replace(":", ",").split(",")
            if len(parts) == 2:
                v1, v2 = parts[0].strip(), parts[1].strip()
                r = _coefficient((v1, v2), r_val, vars_clean)
                corr_matrix[(v1, v2)] = corr_matrix[(v2, v1)] = r

    factor = _correlation_factor(var_symbols, corr_matrix)

    # Total variance: sum c_i^2 u_i^2 + 2 sum c_i c_j u_i u_j r_ij
    total_var = sum(var_contributions.values())
    for i in range(len(var_symbols)):
        for j in range(i + 1, len(var_symbols)):
            v1, v2 = var_symbols[i], var_symbols[j]
            r = corr_matrix.get((v1, v2), 0.0)
            if r != 0.0:
                c1, c2 = sensitivities[v1], sensitivities[v2]
                u1, u2 = std_uncs[v1], std_uncs[v2]
                total_var += 2.0 * c1 * c2 * u1 * u2 * r

    # Terms that cancel (a - b or a/b with r = 1) leave rounding errors, whose root would look like an uncertainty.
    total_var = total_var if total_var > 1e-14 * sum(var_contributions.values()) else 0.0
    linear_std_unc = math.sqrt(total_var)

    # From here on the results are in the unit they are shown in.
    nominal_val *= per_si
    linear_std_unc *= per_si
    linear_expanded_unc = 2.0 * linear_std_unc
    for k in var_symbols:
        sensitivities[k] *= per_si * to_si[k]
        contributions[k] *= per_si
        var_contributions[k] *= per_si**2

    # Budget percentage
    budget = []
    uncorrelated_var_sum = sum(var_contributions.values()) or 1e-30
    for k in var_symbols:
        pct = (var_contributions[k] / uncorrelated_var_sum) * 100.0 if uncorrelated_var_sum > 0 else 0.0
        budget.append(
            {
                "variable": k,
                "value": given[k][0],
                "std_uncertainty": std_uncs[k] / to_si[k],
                "unit": vars_clean[k].get("unit", ""),
                "distribution": vars_clean[k].get("distribution", "normal"),
                "sensitivity": sensitivities[k],
                "contribution": contributions[k],
                "variance_contribution": var_contributions[k],
                "percentage": round(pct, 2),
            }
        )

    linear_result = {
        "nominal_value": nominal_val,
        "standard_uncertainty": linear_std_unc,
        "expanded_uncertainty": linear_expanded_unc,
        "coverage_factor": 2.0,
        "sensitivities": sensitivities,
        "budget": budget,
    }

    # 2. Monte Carlo Propagation. It also runs for method="linear", as the check whether the first order says anything here:
    # at a maximum or a balance point every sensitivity is zero, and "0 ± 0" would call the result exact.
    mc_result: dict[str, Any] | None = None
    first_order_fails = False
    asked_warnings, warnings = warnings, []

    if any(std_uncs.values()) or method != "linear":
        rng = np.random.default_rng(seed)
        n = max(1000, min(n_samples, 500000))

        correlated_z = rng.standard_normal((len(var_symbols), n))
        if factor is not None:
            correlated_z = factor @ correlated_z
            uneven = sorted({k for pair, r in corr_matrix.items() if r for k in pair if vars_clean[k]["distribution"] == "uniform"})
            if uneven:
                warnings.append(f"The Monte Carlo run draws the uniform variables {', '.join(uneven)} independently of the "
                                "others; only the first-order result takes their correlation into account.")

        # Map to distributions
        sample_dict: dict[str, np.ndarray] = {}
        for idx, k in enumerate(var_symbols):
            v_info = vars_clean[k]
            mean_val = v_info["value"]
            dist = v_info.get("distribution", "normal")
            u_std = std_uncs[k]

            if dist == "uniform":
                half_w = u_std * math.sqrt(3.0)
                sample_dict[k] = rng.uniform(mean_val - half_w, mean_val + half_w, size=n)
            elif dist == "lognormal":
                if mean_val > 0 and u_std > 0:
                    s2 = math.log(1.0 + (u_std / mean_val) ** 2)
                    s = math.sqrt(s2)
                    m = math.log(mean_val) - 0.5 * s2
                    sample_dict[k] = np.exp(m + s * correlated_z[idx])
                else:
                    sample_dict[k] = mean_val + u_std * correlated_z[idx]
            else:  # normal
                sample_dict[k] = mean_val + u_std * correlated_z[idx]

        # Vectorized evaluation
        sym_list = [sp.Symbol(k) for k in var_symbols]
        f_eval = sp.lambdify(sym_list, expr, modules=["numpy", {"pi": math.pi, "e": math.e}])
        try:
            samples_y = f_eval(*(sample_dict[k] for k in var_symbols))
            if np.isscalar(samples_y):
                samples_y = np.full(n, float(samples_y))
            else:
                samples_y = np.asarray(samples_y, dtype=float)
            finite = np.isfinite(samples_y)
            if not finite.all():
                warnings.append(f"{100 * (1 - finite.mean()):.2g}% of the Monte Carlo samples have no finite value and were left out.")
            samples_y = samples_y[finite] * per_si
        except Exception as exc:
            samples_y = np.array([])
            warnings.append(f"Monte Carlo evaluation encountered an error: {exc}")

        if len(samples_y) > 10:
            mc_mean = float(np.mean(samples_y))
            mc_std = float(np.std(samples_y, ddof=1))
            alpha = (1.0 - confidence) / 2.0
            p_low = float(np.percentile(samples_y, alpha * 100))
            p_high = float(np.percentile(samples_y, (1.0 - alpha) * 100))

            # Skewness
            m3 = float(np.mean((samples_y - mc_mean) ** 3))
            mc_skew = float(m3 / (mc_std**3)) if mc_std > 0 else 0.0

            # Histogram
            counts, bin_edges = np.histogram(samples_y, bins=25)
            hist_data = {
                "counts": [int(c) for c in counts],
                "bin_edges": [float(b) for b in bin_edges],
            }

            mc_result = {
                "mean": mc_mean,
                "std": mc_std,
                "interval_95": [p_low, p_high],
                "skewness": mc_skew,
                "n_samples": len(samples_y),
                "histogram": hist_data,
            }

            # Half the width that holds 68% of the samples: unlike the standard deviation, a few far samples do not move it.
            spread = float(np.diff(np.percentile(samples_y, [15.87, 84.13]))[0]) / 2.0
            rounding = 1e-6 * sum(contributions.values()) + 1e-13 * abs(nominal_val)  # a - b with r = 1 is 0 to these digits
            first_order_fails = bool(linear_std_unc < 0.2 * spread and spread > rounding)

            # Check nonlinearity
            if method == "both" and linear_std_unc > 0 and not first_order_fails:
                std_diff_pct = abs(mc_std - linear_std_unc) / linear_std_unc
                mean_diff_pct = abs(mc_mean - nominal_val) / linear_std_unc
                if std_diff_pct > 0.05 or mean_diff_pct > 0.1 or abs(mc_skew) > 0.25:
                    warnings.append(
                        f"Nonlinear propagation detected: first-order GUM (std={linear_std_unc:.4g}) and "
                        f"Monte Carlo (std={mc_std:.4g}, skewness={mc_skew:.2f}) disagree by {std_diff_pct * 100:.1f}%."
                    )

    if method == "linear" and not first_order_fails:
        mc_result, warnings = None, []
    warnings = asked_warnings + warnings
    if first_order_fails and mc_result:
        low, high = mc_result["interval_95"]
        warnings.append(
            f"The first-order standard uncertainty ({linear_std_unc:.3g}) says nothing here: the expression is at a maximum, a minimum or a "
            f"balance point. The result given is the Monte Carlo mean and standard deviation; {100 * confidence:g}% of the samples lie "
            f"between {low:.4g} and {high:.4g}. The expression at the given values is {nominal_val:.6g}.")

    # Primary values
    sampled = mc_result if method == "monte_carlo" or first_order_fails else None
    primary_val = sampled["mean"] if sampled else nominal_val
    primary_unc = sampled["std"] if sampled else linear_std_unc
    primary_exp = 2.0 * primary_unc

    formatted_str = format_uncertainty_result(primary_val, primary_unc, unit=resulting_unit_str, k=2.0)

    out: dict[str, Any] = {
        "expression": expression,
        "nominal_value": primary_val,
        "standard_uncertainty": primary_unc,
        "expanded_uncertainty": primary_exp,
        "coverage_factor": 2.0,
        "unit": resulting_unit_str,
        "unit_compatible": unit_compatible,
        "formatted": formatted_str,
        "method": method,
        **({"result_from": "monte_carlo"} if first_order_fails else {}),
        "budget": budget,
        "linear": linear_result,
        "monte_carlo": mc_result,
        "warnings": warnings,
        "autofilled_constants": autofilled,
    }
    return out
