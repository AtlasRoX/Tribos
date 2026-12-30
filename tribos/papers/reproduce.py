"""Reproduce the stated results of a paper from its own equations and parameters.

For each stated result ("we obtain T = 1.42 s"):

- a closed-form claim is re-evaluated with SymPy from the paper's equation for that quantity and the paper's parameter
  values (all converted to SI base units with Pint);
- a claim about a state of an extracted ODE system at a time ("x(10) = 0.37") is re-run with Dynamis from the paper's
  initial conditions ("x(0) = 1") and parameters.

Each claim gets a status: "reproduced" (agrees within the stated precision, at least 0.5%), "differs" (both values and
the relative difference), or "not_reproducible" (which inputs or equations the paper does not give). Nothing is ever
guessed: a missing parameter is never filled with a default, so "reproduced" always means from the paper's own inputs.
"""

from __future__ import annotations

import math
import re
from typing import Any

import sympy as sp

from tribos.axiom.engine import safe_parse_expr
from tribos.papers.quantities import _SUPERSCRIPTS, letters_of_paper

MIN_RELATIVE_TOLERANCE = 0.005
# "= 1.25", "= 1.2e-5", "= 1.2 × 10^{-5}", "= 1.2 \\times 10^-5", "= (1.2 ± 0.1) x 10^-5": the decimals and the power of ten.
_STATED_RE = re.compile(r"=\s*\(?\s*[-+−–]?\s*(?:\d{1,3}(?:[, ]\d{3})+(?!\d)|\d*)(?:\.(\d*))?(?:\(\d+\))?"
                        r"(?:\s*(?:±|\+/-|\\pm)\s*\d+(?:\.\d+)?)?(?:\s*\))?"
                        r"(?:[eE]([-+−]?\d+)|\s*(?:×|x|\*|·|\\times|\\cdot)\s*10\s*(?:(?:\^|\*\*)?\s*[{(]?\s*([-+−–]?\d+)|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))?")
_CALL_RE = re.compile(r"^([A-Za-z]\w*)\(([^()]+)\)$")


def _si(value: float, unit: str) -> tuple[float, str | None]:
    """(value in SI base units, a note when the unit was not recognised)."""
    if not unit:
        return value, None
    try:
        from tribos.physis.units import get_unit_registry

        ureg = get_unit_registry()
        return float(ureg.Quantity(value, unit).to_base_units().magnitude), None
    except Exception:  # noqa: BLE001
        return value, f"unit {unit!r} was not recognised, so it was used as written"


def _stated_tolerance(value: float, text: str) -> float:
    """The relative tolerance a stated number allows: half a unit of its last digit, at least 0.5%."""
    m = _STATED_RE.search(text)
    decimals = len(m.group(1) or "") if m else 0
    power = next((int(re.sub(r"[−–]", "-", p.translate(_SUPERSCRIPTS))) for p in m.groups()[1:] if p), 0) if m else 0
    if not -300 < power < 300:
        return MIN_RELATIVE_TOLERANCE
    half_unit = 0.5 * 10.0 ** (power - decimals)
    return max(MIN_RELATIVE_TOLERANCE, half_unit / abs(value)) if value else MIN_RELATIVE_TOLERANCE


def _compare(stated: float, computed: float, tolerance: float) -> tuple[str, float]:
    rel = abs(computed - stated) / abs(stated) if stated else abs(computed)
    return ("reproduced" if rel <= tolerance else "differs"), rel


def _parameter_table(extracted: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """name -> {value (SI), source}; the first statement of a name wins (a later one is usually a result)."""
    table: dict[str, dict[str, Any]] = {}
    for p in extracted.get("parameters") or []:
        name = str(p.get("name"))
        if name in table:
            continue
        si, note = _si(float(p["value"]), str(p.get("unit") or ""))
        table[name] = {"value": si, "page": p.get("page"), "line": p.get("line"), "note": note,
                       "as_written": f"{p['value']:g} {p.get('unit') or ''}".strip()}
    return table


def _unread(extracted: dict[str, Any], params: dict[str, dict[str, Any]], names: list[str]) -> str:
    """What to add when an input is missing because its value could not be read."""
    texts = [f"'{u['text']}'" for u in extracted.get("unread_values") or [] if u.get("name") in names and u.get("name") not in params]
    return f" that could be read (written: {', '.join(dict.fromkeys(texts))})" if texts else ""


def _letters(extracted: dict[str, Any], params: dict[str, dict[str, Any]], item: dict[str, Any]) -> dict[str, Any]:
    names = [*(o["state"] for o in extracted.get("odes") or []), *(n.split("(")[0] for n in params), *(str(u["name"]).split("(")[0] for u in extracted.get("unread_values") or [])]
    return letters_of_paper(f"{item.get('lhs') or item.get('state')} = {item['rhs']}", names)


def _closed_form(claim: dict[str, Any], extracted: dict[str, Any], params: dict[str, dict[str, Any]]) -> dict[str, Any]:
    name = str(claim["name"])
    candidates = [e for e in extracted.get("equations") or [] if e.get("lhs") == name and e.get("sympy")]
    if not candidates:
        return {"status": "not_reproducible", "reason": f"the paper gives no equation for {name}", "missing": []}
    eq = candidates[0]
    expr = safe_parse_expr(str(eq["sympy"]), local_dict=_letters(extracted, params, eq))
    symbols = sorted(str(s) for s in expr.free_symbols)
    missing = [s for s in symbols if s not in params]
    base = {"equation": f"{name} = {eq['rhs']}", "equation_page": eq.get("page"), "equation_line": eq.get("line")}
    if missing:
        return {**base, "status": "not_reproducible", "missing": missing,
                "reason": f"the paper states no value for {', '.join(missing)}{_unread(extracted, params, missing)}"}
    value = complex(expr.subs({sp.Symbol(s): params[s]["value"] for s in symbols}).evalf())
    if value.imag or not math.isfinite(value.real):
        return {**base, "status": "not_reproducible", "missing": [], "reason": "the equation has no real value for the paper's inputs"}
    value = value.real
    return {**base, "computed": value, "inputs": {s: params[s] for s in symbols}}


def _ode(claim: dict[str, Any], extracted: dict[str, Any], params: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    call = _CALL_RE.match(str(claim["name"]))
    odes = [o for o in extracted.get("odes") or [] if o.get("sympy")]
    states = [o["state"] for o in odes]
    if not call or call.group(1) not in states:
        return None
    try:
        t_end = float(call.group(2))
    except ValueError:
        return {"status": "not_reproducible", "reason": f"the time {call.group(2)!r} is not a number", "missing": []}
    rhs = {o["state"]: o["sympy"] for o in odes}
    initial_keys: dict[str, str] = {}
    missing: list[str] = []
    for s in states:
        key = next((k for k in (f"{s}(0)", f"{s}0", f"{s}_0") if k in params), None)
        if key is None:
            missing.append(f"{s}(0)")
        else:
            initial_keys[s] = key
    names = set().union(*(safe_parse_expr(o["sympy"], local_dict=_letters(extracted, params, o)).free_symbols for o in odes))
    needed = sorted(str(n) for n in names if str(n) not in states and str(n) != "t")
    missing += [n for n in needed if n not in params]
    base = {"equation": "; ".join(f"d{s}/dt = {o['rhs']}" for s, o in zip(states, odes, strict=True)),
            "equation_page": odes[0].get("page"), "method": "Dynamis (solve_ivp)"}
    if missing:
        return {**base, "status": "not_reproducible", "missing": missing,
                "reason": f"the paper states no value for {', '.join(missing)}{_unread(extracted, params, missing)}"}
    from tribos.dynamis.engine import dynamis_simulate_ode

    # t_span as a list: the engine reads a tuple as "the default span" (see tribos/dynamis/interactive.py).
    run = dynamis_simulate_ode(rhs=rhs, initial_state={s: params[k]["value"] for s, k in initial_keys.items()},
                               t_span=[0.0, t_end], parameters={n: params[n]["value"] for n in needed},  # type: ignore[arg-type]
                               num_points=200)
    final = (run.get("summary") or {}).get(call.group(1), {}).get("final")
    if final is None or not math.isfinite(final):
        return {**base, "status": "not_reproducible", "missing": [], "reason": "the integration did not finish"}
    inputs = {n: params[n] for n in [*needed, *initial_keys.values()]}
    return {**base, "computed": float(final), "inputs": inputs}


def _in_percent(claim: dict[str, Any], extracted: dict[str, Any], params: dict[str, dict[str, Any]], outcome: dict[str, Any],
                stated_si: float, tolerance: float) -> dict[str, Any] | None:
    """The claim again with 40 % as 40, for an equation that has the factor 100 in it ("eta = 100*W/Q", "P = eta/100*Q")."""
    if not re.search(r"(?<![\d.])(?:100|0?\.01)(?![\d.])", str(outcome.get("equation") or "")):
        return None
    plain = {k: {**v, "value": v["value"] * 100.0} if str(v.get("as_written") or "").endswith("%") else v for k, v in params.items()}
    again = _outcome(claim, extracted, plain)
    if "computed" not in again:
        return None
    stated = float(claim["value"]) if claim.get("unit") == "%" else stated_si
    status, rel = _compare(stated, again["computed"], tolerance)
    return {**again, "stated_si": stated, "status": status, "relative_difference": rel,
            "note": "the equation has the factor 100 in it, so percentages were used as plain numbers"} if status == "reproduced" else None


def _outcome(claim: dict[str, Any], extracted: dict[str, Any], params: dict[str, dict[str, Any]]) -> dict[str, Any]:
    try:
        return _ode(claim, extracted, params) or _closed_form(claim, extracted, params)
    except Exception as exc:  # noqa: BLE001 - one equation that cannot be worked out must not end the check of the others
        return {"status": "not_reproducible", "missing": [], "reason": f"the equation could not be evaluated ({str(exc)[:200]})"}


def reproduce_paper(extracted: dict[str, Any], targets: list[str] | None = None) -> dict[str, Any]:
    params = _parameter_table(extracted)
    # A result the paper states (T = 0.314 s) may be the input of a later equation (f = 1/T): it is still the paper's
    # own value, and it is labelled as a stated result.
    for c in extracted.get("claims") or []:
        if str(c["name"]) not in params and "(" not in str(c["name"]):
            si, note = _si(float(c["value"]), str(c.get("unit") or ""))
            params[str(c["name"])] = {"value": si, "page": c.get("page"), "line": c.get("line"), "note": note,
                                      "as_written": f"{c['value']:g} {c.get('unit') or ''}".strip(),
                                      "stated_result": True}
    wanted = {t.strip() for t in targets or [] if t and t.strip()}
    results: list[dict[str, Any]] = []
    for claim in extracted.get("claims") or []:
        if wanted and claim["name"] not in wanted and claim["name"].split("(")[0] not in wanted:
            continue
        stated_si, unit_note = _si(float(claim["value"]), str(claim.get("unit") or ""))
        outcome = _outcome(claim, extracted, params)
        row: dict[str, Any] = {
            "name": claim["name"], "stated": claim["value"], "unit": claim.get("unit") or "", "stated_si": stated_si,
            "page": claim.get("page"), "line": claim.get("line"), **outcome,
        }
        if "computed" in outcome:
            tol = _stated_tolerance(float(claim["value"]), str(claim.get("text") or ""))
            row["status"], row["relative_difference"] = _compare(stated_si, outcome["computed"], tol)
            row["tolerance"] = tol
            if row["status"] == "differs" and (percent := _in_percent(claim, extracted, params, outcome, stated_si, tol)):
                row.update(percent)
        notes = [n for n in [unit_note, row.pop("note", None), *(i.get("note") for i in (outcome.get("inputs") or {}).values() if isinstance(i, dict))] if n]
        if notes:
            row["notes"] = notes
        results.append(row)
    for u in extracted.get("unread_values") or []:
        if u.get("stated_result") and (not wanted or u["name"] in wanted or u["name"].split("(")[0] in wanted):
            results.append({"name": u["name"], "stated": None, "unit": "", "stated_si": None, "page": u.get("page"), "line": u.get("line"),
                            "status": "not_reproducible", "missing": [], "reason": f"the stated result '{u['text']}' could not be read"})
    counts = {s: sum(1 for r in results if r["status"] == s) for s in ("reproduced", "differs", "not_reproducible")}
    return {
        "claims": results,
        "counts": counts,
        "parameters": [{"name": k, **v} for k, v in params.items()],
        "note": "Values are compared in SI base units; only the paper's own equations and parameter values are used, "
                "so a claim whose inputs the paper does not state is reported as not reproducible, never guessed.",
    }


__all__ = ["reproduce_paper"]
