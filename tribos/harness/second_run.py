"""
Runs a script that the model wrote a second time, with a stricter setting and another method, and compares the results.

No model is involved: SciPy's solve_ivp and odeint are replaced, for the second run only, by versions that use tight
tolerances and another integrator; a time step that the script sets itself is halved. A script with neither (an exact
formula, a series) has no such setting and is reported as not repeated.

This finds numerical errors: a loose tolerance, a large step, a chaotic system. It does not find a wrong equation or a
misread number, because both runs share them. The engineering loop therefore still asks for an independent step.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from ..dynamis.cross_check import differs
from .engineering_gates import convert_unit

TIMEOUT_S = 45.0
_MARK = "TRIBOS-SECOND-RUN"
_PRELUDE = f'''import scipy.integrate as tribos_si
tribos_ivp, tribos_odeint, tribos_seen = tribos_si.solve_ivp, tribos_si.odeint, []
def tribos_note(name):
    if not tribos_seen:
        tribos_seen.append(name)
        print("{_MARK}", name)
def tribos_second_ivp(fun, t_span, y0, method="RK45", *args, **kw):
    other = {{"DOP853": "LSODA", "Radau": "LSODA", "BDF": "LSODA", "LSODA": "Radau"}}.get(str(method), "DOP853")
    kw["rtol"], kw["atol"] = {{"DOP853": (1e-11, 1e-13), "LSODA": (1e-10, 1e-12), "Radau": (1e-9, 1e-11)}}[other]
    tribos_note(other)
    return tribos_ivp(fun, t_span, y0, other, *args, **kw)
def tribos_second_odeint(*args, **kw):
    kw["rtol"], kw["atol"] = 1e-11, 1e-13
    tribos_note("odeint")
    return tribos_odeint(*args, **kw)
tribos_si.solve_ivp, tribos_si.odeint = tribos_second_ivp, tribos_second_odeint
'''
_SOLVER = re.compile(r"\b(?:solve_ivp|odeint)\b")
_STEP = re.compile(r"^(?P<head>[ \t]*(?P<name>dt|DT|delta_t|time_step)[ \t]*=[ \t]*)(?P<value>\d*\.?\d+(?:[eE][-+]?\d+)?)(?P<tail>[ \t]*(?:[#;].*)?)$", re.M)
_PRINTED_UNITS = ("m", "s", "kg", "K", "rad", "Pa", "N", "J", "W", "V", "A", "m/s")  # a unit converts to one of them at most
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def stricter(code: str) -> tuple[str, str] | None:
    """(the script with stricter settings, what was changed); None when it has no setting to change."""
    if _SOLVER.search(code):
        return _PRELUDE + code, "another integrator and tight tolerances"
    step = _STEP.search(code)
    # The number of steps has to follow from the step, or half the step would simulate half the time.
    if step and len(_STEP.findall(code)) == 1 and re.search(rf"/\s*{step['name']}\b|\bwhile\b|\barange\([^)]*\b{step['name']}\b", code):
        return _STEP.sub(lambda m: f"{m['head']}{m['value']} / 2{m['tail']}", code), "half the time step"
    return None


def run_again(code: str, inputs: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """The output of the stricter run {stdout, result, method}; None when there is nothing to change or it did not finish."""
    from ..agentic.sandbox.gateway import execute

    changed = stricter(str(code or ""))
    if changed is None:
        return None
    report = execute(changed[0], data=dict(inputs) if inputs else None, timeout_s=TIMEOUT_S)
    if report.get("status") != "ok":
        return None
    stdout, method = str(report.get("stdout") or "").replace("\r\n", "\n"), changed[1]
    if changed[0].startswith(_PRELUDE):
        mark = re.search(rf"^{_MARK} (\w+)\n?", stdout, re.M)
        if mark is None:
            return None  # the script imports the solver and never calls it
        stdout = stdout[:mark.start()] + stdout[mark.end():]
        method = f"{mark.group(1)} at tight tolerances"
    return {"stdout": stdout, "result": report.get("result"), "method": method}


def _named(value: Any, path: str = "") -> dict[str, float]:
    if isinstance(value, bool) or value is None:
        return {}
    if isinstance(value, (int, float)):
        return {path: float(value)}
    items = value.items() if isinstance(value, Mapping) else enumerate(value) if isinstance(value, (list, tuple)) and len(value) <= 50 else ()
    return {k: v for key, item in items for k, v in _named(item, f"{path}/{key}").items()}


def _pairs(first: Mapping[str, Any], second: Mapping[str, Any]) -> list[tuple[float, float]]:
    """The numbers of two runs of one script that stand for the same thing: under the same name in "result", or at the same
    place in what was printed when both printed equally many."""
    a, b = _named(first.get("result")), _named(second.get("result"))
    pairs = [(x, b[name]) for name, x in a.items() if name in b]
    printed = [[float(n) for n in _NUMBER.findall(str(run.get("stdout") or "")[:20_000])] for run in (first, second)]
    if len(printed[0]) == len(printed[1]):
        pairs += list(zip(printed[0], printed[1], strict=True))
    return pairs


def compare(value: float, unit: str, first: Mapping[str, Any], second: Mapping[str, Any]) -> dict[str, Any] | None:
    """{value, again, agrees} for a stated value of the first run; None when the second run has no counterpart for it."""
    pairs = _pairs(first, second)
    targets = [(value, 1.0)]  # (the value as the script may have printed it, that unit per stated unit)
    for to in _PRINTED_UNITS if unit else ():
        zero, there = convert_unit(0.0, unit, to), convert_unit(value, unit, to)
        if zero is not None and there is not None and there != zero and value:
            targets.append((there, (there - zero) / value))
    near = [(abs(x - target) / abs(target), scale, x, y) for target, scale in targets for x, y in pairs
            if target and abs(x - target) <= 0.005 * abs(target)]
    if not near:
        return None
    _gap, scale, x, y = min(near, key=lambda row: row[0])
    again = value + (y - x) / scale
    return {"value": value, "again": again, "agrees": not differs(value, again)}


def session_second_run(cells: Sequence[Mapping[str, Any]], final: str) -> dict[str, Any] | None:
    """The cells of a Python session, run again as one stricter script and compared in the values its final answer states."""
    ran = [c for c in cells if c.get("status") == "ok"]
    code = "\n".join(str(c.get("code") or "") for c in ran)
    # The same thing is computed once more, so it takes as long again: a slow session is not repeated.
    if not ran or sum(float(c.get("seconds") or 0.0) for c in ran) > TIMEOUT_S:
        return None
    again = run_again(code)
    if again is None:
        return None
    first = {"stdout": "\n".join(str(c.get("stdout") or "") for c in ran)}
    rows = []
    for text in dict.fromkeys(_NUMBER.findall(final or "")):
        if len(re.sub(r"\D", "", text.lower().partition("e")[0]).lstrip("0")) >= 3:  # fewer digits match by chance
            row = compare(float(text), "", first, {"stdout": again["stdout"]})
            if row is not None:
                rows.append(row)
    return {"method": again["method"], "agrees": all(r["agrees"] for r in rows), "values": rows[:8]} if rows else None


__all__ = ["compare", "run_again", "session_second_run", "stricter"]
