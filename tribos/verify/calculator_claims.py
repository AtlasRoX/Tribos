"""
The answer's values that an engineering calculation of the run computed.

A calculator's result is no source document, so the evidence check has nothing to say about it, and the usual written
form ("delta = P L^3 / 3 E I = ... = 28 mm") stays undecided in the mathematics check because its symbols are not bound
to values. This compares the numbers directly: a value with a unit in the answer that equals a computed result, within
the digits it is written with, is a checked statement.

Only agreement is reported. A number that matches no result may be an input, a limit or another quantity; whether an
equation around it holds is decided by tribos.verify.math_claims.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ..harness.engineering_gates import convert_unit

CALCULATOR_TOOL = "physis_engineering_calc"
LOOP_TOOL = "engineering_loop"
MAX_CLAIMS = 12

_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_UNIT = r"[A-Za-zµμΩ°%][A-Za-zµμΩ°0-9^/*·²³⁴⁻¹()-]*"
_VALUE = re.compile(rf"(?<![\w.^])([-+]?\d+(?:\.\d+)?)(?:e([-+]?\d+))?\s*({_UNIT})")


def _plain(answer: str) -> str:
    """The answer with its LaTeX numbers and units as text: "2.81\\times10^{-2}\\ \\text{m}" -> "2.81e-2 m"."""
    text = re.sub(r"```.*?```", " ", answer or "", flags=re.S)
    text = re.sub(r"\\(?:text|mathrm|textrm|rm|operatorname)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\(?:cdot|cdotp)\b", "·", text)
    text = re.sub(r"\\[,;:! ]|~|\\q?quad\b", " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))|(?<=\d)\{,\}(?=\d{3})", "", text)
    text = re.sub(r"\s*(?:\\times|×)\s*10\s*(?:\^\s*\{?\s*([-−+]?\d+)\s*\}?|([⁻⁰¹²³⁴-⁹]+))",
                  lambda m: "e" + (m.group(1) or m.group(2).translate(_SUPERSCRIPTS)).replace("−", "-"), text)
    return re.sub(r"[*_$]{1,2}(?=\S)|(?<=\S)[*_$]{1,2}(?=[\s.,;:)]|$)", "", text)


def _computed(tool_results: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every computed result with a unit: {key, name, value, unit, by}. A result that only repeats a given input (the
    load as the shear force) is left out: finding it in the answer shows nothing."""
    out: list[dict[str, Any]] = []
    for key, res in tool_results.items():
        data = getattr(res, "data", None)
        if not getattr(res, "success", False) or not isinstance(data, Mapping):
            continue
        tool = getattr(res, "tool_name", "")
        if tool == CALCULATOR_TOOL:
            given = [(i["value"], i["unit"]) for i in data.get("inputs") or []
                     if isinstance(i, Mapping) and isinstance(i.get("value"), (int, float)) and i.get("unit")]
            rows, by = data.get("results") or [], str(data.get("title") or data.get("calculator") or "the calculator")
        elif tool == LOOP_TOOL:
            given = []
            rows, by = data.get("confirmed_results") or [], "the engineering steps"
        else:
            continue
        for row in rows:
            if not isinstance(row, Mapping) or isinstance(row.get("value"), bool) or not isinstance(row.get("value"), (int, float)):
                continue
            value, unit = float(row["value"]), str(row.get("unit") or "")
            if unit in ("", "1") or value == 0.0:
                continue
            if any((g := convert_unit(v, u, unit)) is not None and abs(g - value) <= 1e-9 * abs(value) for v, u in given):
                continue
            out.append({"key": key, "name": str(row.get("label") or row.get("quantity") or row.get("name") or "result"),
                        "value": value, "unit": unit, "by": by,
                        "shown": f"{row.get('display_value', value):.6g} {row.get('display_unit') or unit}"})
    return out


def calculator_claims(answer: str, tool_results: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """One record per computed result the answer states: {key, text, name, reason}."""
    computed = _computed(tool_results or {})
    if not computed:
        return []
    text = _plain(answer)
    found: dict[int, dict[str, Any]] = {}
    for m in _VALUE.finditer(text):
        digits, exponent = m.group(1), int(m.group(2) or 0)
        value = float(digits) * 10.0 ** exponent
        half = 0.5 * 10.0 ** (exponent - (len(digits.split(".")[1]) if "." in digits else 0))
        near = min(half * 1.0000001, 0.05 * abs(value))
        unit = m.group(3).rstrip("-(*/^·").translate(_SUPERSCRIPTS)
        if unit.count("(") != unit.count(")"):
            unit = unit.replace("(", "").replace(")", "")
        for i, row in enumerate(computed):
            if i in found:
                continue
            here = convert_unit(row["value"], row["unit"], unit)
            if here is not None and abs(here - value) <= near:
                found[i] = {"key": row["key"], "name": row["name"], "text": f"{row['name']}: {digits}"
                            + (f"e{exponent}" if exponent else "") + f" {unit}",
                            "reason": f"equals the computed value {row['shown']} ({row['by']})"}
    # The same quantity can come from a calculator and again from the loop's confirmed results: it is one statement.
    unique: dict[str, dict[str, Any]] = {}
    for i in sorted(found):
        row = computed[i]
        same = next((k for k, u in unique.items() if (c := convert_unit(row["value"], row["unit"], u["unit"])) is not None
                     and abs(c - u["value"]) <= 0.006 * abs(u["value"])), None)
        if same is None:
            unique[str(i)] = {**found[i], "value": row["value"], "unit": row["unit"]}
    return list(unique.values())[:MAX_CLAIMS]


__all__ = ["calculator_claims"]
