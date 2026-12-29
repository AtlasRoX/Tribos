"""The model a question asks to fit to its data, read from the equation it states.

"Fit dN/dt = r N (1 - N/K) to my data. Give r and K" names no value for r and K, so it is not a simulation the question
specifies (stated_ode needs every value) and no preset. The rate equations, the unknown constants and the attached
columns are enough to fit it: `stated_rates` reads the equations, `complete` adds the start of the run and first guesses
from the measurements. Both return None for anything they cannot read whole; a part of a model is never fitted.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from ..axiom.engine import safe_parse_expr
from .fitting import TIME_COLUMNS

FIT_WORD_RE = re.compile(r"\b(?:fit(?:s|ted|ting)?|estimat\w*|calibrat\w*|infer(?:red|ring)?|regress\w*|least[- ]squares)\b", re.I)
_GUESS_RE = re.compile(r"\b(?:guess|start(?:ing)?\s+(?:from|at|with|values?)|initial\s+estimates?)\b", re.I)
_FUNCTIONS = frozenset({"exp", "log", "ln", "sqrt", "sin", "cos", "tan", "tanh", "sinh", "cosh", "abs"})
_RATE_RE = re.compile(r"\bd\s*([A-Za-z]\w*)\s*(?:\(\s*t\s*\))?\s*/\s*d\s*t\s*=\s*")
_TOKEN_RE = re.compile(r"\s*(?:(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|\.\d+)|([A-Za-z_]\w*)|(\*\*|[-+*/(),]))")
# Words that end an equation written inside a sentence.
_END_RE = re.compile(r"\s+(?:to|with|where|and|using|for|from|on|against|given|give|in|by|so|then|is|as|find|starting)\b|[;:\n?]|\.(?!\d)")
_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "κ": "kappa", "λ": "lamda", "μ": "mu", "µ": "mu",
          "ν": "nu", "ρ": "rho", "σ": "sigma", "τ": "tau", "φ": "phi", "ω": "omega"}
MAX_PARAMETERS = 8


def _plain(text: str) -> str:
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "**" + m.group(0).translate(_SUPERSCRIPT), text or "")
    for sign, name in _GREEK.items():
        text = text.replace(sign, f" {name} ")
    return re.sub(r"[−–]", "-", text).replace("·", "*").replace("×", "*").replace("^", "**").replace("$", "")


def _ends_at(text: str) -> int:
    """Where the right-hand side at the start of text ends: a word of the sentence or a comma outside brackets."""
    end = _END_RE.search(text)
    stop = end.start() if end else len(text)
    depth = 0
    for i, ch in enumerate(text[:stop]):
        depth += (ch == "(") - (ch == ")")
        if depth < 0 or (ch == "," and depth == 0):
            return i
    return stop


def _with_products(text: str, states: list[str]) -> str | None:
    """The expression with its unwritten products written: "r N (1 - N/K)" is r*N*(1 - N/K)."""
    out: list[str] = []
    at, ended, called = 0, False, False
    text = re.sub(r"\b([A-Za-z]\w*)\s*\(\s*t\s*\)", lambda m: m.group(1) if m.group(1) in states else m.group(0), text.strip())
    while at < len(text):
        m = _TOKEN_RE.match(text, at)
        if not m:
            return None
        at = m.end()
        number, name, sign = m.groups()
        if name and len(name) == 2 and name.isalpha() and name[1] in states and name not in states:
            parts = [name[0], name[1]]  # "rN"; "Ta" beside a state T is a name of its own
        else:
            parts = [number or name or sign]
        for part in parts:
            begins = part == "(" or part[0].isalnum() or part[0] in "._"
            if ended and begins and not called:
                out.append("*")
            out.append("log" if part == "ln" else part)
            ended = part == ")" or part[0].isalnum() or part[0] in "._"
            called = part in _FUNCTIONS
    return "".join(out)


def stated_rates(question: str) -> dict[str, Any] | None:
    """{"rhs": {state: expression}, "unknown": [names], "known": {name: value}} of the rate equations a question asks to
    fit; None when it asks for no fit, or when an equation or its constants cannot be read."""
    import sympy as sp

    if not FIT_WORD_RE.search(question or ""):
        return None
    text = _plain(question)
    found = list(_RATE_RE.finditer(text))
    states = list(dict.fromkeys(m.group(1) for m in found))
    if not found or len(states) != len(found) or len(states) > 6:
        return None
    rhs: dict[str, str] = {}
    names: list[str] = []
    for m in found:
        rest = text[m.end():]
        expression = _with_products(rest[:_ends_at(rest)], states)
        if not expression:
            return None
        used = [n for n in re.findall(r"[A-Za-z_]\w*", re.sub(r"\b\d+(?:\.\d+)?[eE][-+]?\d+", "0", expression))
                if n not in _FUNCTIONS and n not in _CONSTANTS]
        try:
            parsed = safe_parse_expr(expression, local_dict={n: sp.Symbol(n) for n in used})
        except Exception:  # noqa: BLE001 - not an equation this can fit
            return None
        if {str(s) for s in parsed.free_symbols} - set(used):
            return None
        rhs[m.group(1)] = expression
        names += [n for n in used if n not in states and n != "t" and n not in names]
    known: dict[str, float] = {}
    for name in names:
        value = re.search(rf"(?<![\w/]){re.escape(name)}\s*=\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", text)
        if value:
            known[name] = float(value.group(1))
    guesses = known if _GUESS_RE.search(question) else {}
    known = {} if guesses else known
    unknown = [n for n in names if n not in known]
    if not unknown or len(unknown) > MAX_PARAMETERS:
        return None
    start = {}
    for state in states:
        value = re.search(rf"(?<!\w){re.escape(state)}\s*\(\s*0\s*\)\s*=\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", text)
        if value:
            start[state] = float(value.group(1))
    return {"rhs": rhs, "unknown": unknown, "known": known, "guesses": guesses, "start": start}


def _columns(rates: dict[str, Any], frame: Any) -> tuple[str, dict[str, str]] | None:
    """(time column, {state: column}); a single state may have its column under another name."""
    numeric = [str(c) for c in frame if np.issubdtype(frame[c].dtype, np.number)]
    time = next((c for c in numeric if re.sub(r"\s*[\[(].*$", "", c).strip().lower() in (*TIME_COLUMNS, "day", "days", "hour", "hours")), None)
    if time is None:
        return None
    others = [c for c in numeric if c != time]
    mapping = {s: c for s in rates["rhs"] for c in others if c.strip().lower() == s.lower()}
    if not mapping and len(rates["rhs"]) == 1 and len(others) == 1:
        mapping = {next(iter(rates["rhs"])): others[0]}
    return (time, mapping) if mapping else None


def _first_guess(rates: dict[str, Any], times: np.ndarray, values: dict[str, np.ndarray]) -> dict[str, float]:
    """Constants that make the equations match the slopes of the measurements: no integration, so many starts are cheap.
    Falls back to 1 for each constant when a state was not measured."""
    import sympy as sp
    from scipy.optimize import least_squares

    from .engine import ARRAY_MODULES

    unknown, states = rates["unknown"], list(rates["rhs"])
    flat = dict.fromkeys(unknown, 1.0)
    if set(states) - set(values) or times.size < 4:
        return flat
    symbols = {n: sp.Symbol(n) for n in (*states, *unknown, *rates["known"], "t")}
    calls = [sp.lambdify([symbols[n] for n in ("t", *states, *unknown)],
                         safe_parse_expr(e, local_dict=symbols).subs({symbols[k]: v for k, v in rates["known"].items()}),
                         modules=ARRAY_MODULES) for e in rates["rhs"].values()]
    slopes = [np.gradient(values[s], times) for s in states]
    scales = [float(np.std(s)) or 1.0 for s in slopes]

    def off(p: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            parts = [(np.broadcast_to(f(times, *(values[s] for s in states), *p), times.shape) - d) / w
                     for f, d, w in zip(calls, slopes, scales, strict=True)]
        return np.nan_to_num(np.concatenate(parts).astype(float), nan=1e6, posinf=1e6, neginf=-1e6)

    rng = np.random.default_rng(0)
    size = max(float(np.max(np.abs(v))) for v in values.values()) or 1.0
    best, cost = np.ones(len(unknown)), np.inf
    for k in range(40):
        p0 = np.ones(len(unknown)) if k == 0 else 10.0 ** rng.uniform(-3, 1, len(unknown)) * np.where(rng.random(len(unknown)) < 0.5, 1.0, size)
        try:
            found = least_squares(off, p0, x_scale=np.maximum(np.abs(p0), 1e-6), max_nfev=80)
        except (ValueError, FloatingPointError):
            continue
        if found.cost < cost * (1 - 1e-6) and np.isfinite(found.x).all():
            best, cost = found.x, float(found.cost)
    return {n: float(v) for n, v in zip(unknown, best, strict=True)}


def complete(rates: dict[str, Any], frame: Any) -> dict[str, Any] | None:
    """The arguments of the ODE fitter for these measurements; None when the columns do not name the model's states or a
    state is neither measured nor given a start. The first measurement carries the same error as the others, so a start
    the question does not state is fitted too."""
    columns = _columns(rates, frame)
    if columns is None:
        return None
    time, mapping = columns
    frame = frame[[time, *mapping.values()]].dropna().sort_values(time)
    if len(frame) < 3:
        return None
    values = {s: np.asarray(frame[c], dtype=float) for s, c in mapping.items()}
    first = float(frame[time].iloc[0])
    start = {s: v for s, v in rates["start"].items() if first == 0.0}
    if set(rates["rhs"]) - set(start) - set(values):
        return None
    fitted_start = [s for s in rates["rhs"] if s not in start]
    guesses = {**_first_guess(rates, np.asarray(frame[time], dtype=float), values), **rates["guesses"]}
    return {
        "rhs": rates["rhs"], "initial_state": {**{s: float(values[s][0]) for s in fitted_start}, **start},
        "parameters": {**rates["known"], **guesses}, "param_names": rates["unknown"], "initial_guess": guesses,
        "fit_initial_state": fitted_start, "time_column": time, "column_mapping": mapping,
    }


# ---- a formula instead of rate equations: "Fit N(t) = K/(1 + A exp(-r t)) to my data" ----

_CONSTANTS = frozenset({"pi", "e"})
_FORMULA_RE = re.compile(r"(?<![\w/.])([A-Za-z]\w*)\s*(?:\(\s*([A-Za-z]\w*)\s*\))?\s*=\s*(?!=)")


def stated_formula(question: str) -> dict[str, Any] | None:
    """{"output", "argument" or None, "expression", "names"} of the formula a question asks to fit; None when it asks for no
    fit, states rate equations, or states no formula that can be read whole."""
    import sympy as sp

    text = _plain(question)
    word = FIT_WORD_RE.search(text)
    if word is None or _RATE_RE.search(text):
        return None
    for m in _FORMULA_RE.finditer(text):
        rest = text[m.end():]
        expression = _with_products(rest[:_ends_at(rest)], [m.group(1)])
        if not expression:
            continue
        names = list(dict.fromkeys(n for n in re.findall(r"[A-Za-z_]\w*", re.sub(r"\b\d+(?:\.\d+)?[eE][-+]?\d+", "0", expression))
                                   if n not in _FUNCTIONS and n not in _CONSTANTS))
        if len(names) < 2 or m.group(1) in names:  # "r = 0.5" is a value, not a model
            continue
        try:
            parsed = safe_parse_expr(expression, local_dict={n: sp.Symbol(n) for n in names})
        except Exception:  # noqa: BLE001 - not a formula this can fit
            return None
        if {str(s) for s in parsed.free_symbols} - set(names):
            return None
        return {"output": m.group(1), "argument": m.group(2), "expression": expression, "names": names}
    return None


def fit_formula(formula: dict[str, Any], frame: Any) -> dict[str, Any] | None:
    """Least squares for a stated formula, reported like the ODE fitter's result; None when the columns do not name its
    variables. The start values are searched, because one start often ends in a local minimum."""
    import sympy as sp
    from scipy.optimize import least_squares

    from .engine import ARRAY_MODULES

    numeric = {str(c).strip(): str(c) for c in frame if np.issubdtype(frame[c].dtype, np.number)}
    lower = {k.lower(): v for k, v in numeric.items()}
    names = formula["names"]
    columns = {n: numeric.get(n) for n in names if n in numeric}
    argument = formula["argument"] or next((n for n in names if n in TIME_COLUMNS or n == "x"), None)
    output = numeric.get(formula["output"]) or lower.get(formula["output"].lower())
    if not columns and argument in names and len(numeric) == 2:  # the columns have other names; their roles are clear
        time = next((c for k, c in lower.items() if k in TIME_COLUMNS), list(numeric.values())[0])
        output = output or next(c for c in numeric.values() if c != time)
        columns = {argument: next(c for c in numeric.values() if c != output)}
    if output is None and len(numeric) == len(columns) + 1:
        output = next(c for c in numeric.values() if c not in columns.values())
    unknown = [n for n in names if n not in columns]
    if not columns or output is None or output in columns.values() or not unknown or len(unknown) > MAX_PARAMETERS:
        return None
    table = frame[[*columns.values(), output]].dropna()
    n, k = len(table), len(unknown)
    if n <= k:
        return None
    inputs, y = [np.asarray(table[c], dtype=float) for c in columns.values()], np.asarray(table[output], dtype=float)
    symbols = {name: sp.Symbol(name) for name in names}
    call = sp.lambdify([*(symbols[v] for v in columns), *(symbols[p] for p in unknown)],
                       safe_parse_expr(formula["expression"], local_dict=symbols), modules=ARRAY_MODULES)

    def model(p: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.broadcast_to(np.asarray(call(*inputs, *p), dtype=float), y.shape)

    def off(p: np.ndarray) -> np.ndarray:
        return np.nan_to_num(model(p) - y, nan=1e9, posinf=1e9, neginf=-1e9)

    rng, size, best = np.random.default_rng(0), float(np.max(np.abs(y))) or 1.0, None
    for start in range(60):
        p0 = np.ones(k) if start == 0 else 10.0 ** rng.uniform(-2.5, 1.5, k) * np.where(rng.random(k) < 0.5, 1.0, size) * rng.choice([1.0, 1.0, -1.0], k)
        try:
            with np.errstate(all="ignore"):  # a hopeless start overflows; another one is better
                found = least_squares(off, p0, x_scale="jac", max_nfev=300)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if np.isfinite(found.x).all() and (best is None or found.cost < best.cost * (1 - 1e-9)):
            best = found
    if best is None:
        return None
    from .fitting import local_statistics

    fitted, rest = model(best.x), y - model(best.x)
    report = local_statistics(best.x, best.jac, rest, unknown)
    total, order = float(np.sum((y - y.mean()) ** 2)), np.argsort(inputs[0], kind="stable")
    rss = float(np.sum(rest**2))
    shown = order[np.unique(np.linspace(0, n - 1, min(200, n)).astype(int))]
    state = formula["output"]
    return {
        "model_name": f"{state} = {formula['expression']}", "backend": "scipy.least_squares", "converged": bool(best.success),
        "status": "converged" if best.success else "partial", **report,
        "parameters": dict(zip(unknown, map(float, best.x), strict=True)),
        "objective": {"rss": rss, "rmse": float(np.sqrt(rss / n)), "n_points": n}, "rmse": float(np.sqrt(rss / n)),
        "metrics": {state: {"rss": rss, "rmse": float(np.sqrt(rss / n)), "r_squared": 1 - rss / total if total > 0 else 0.0}},
        "fit": {state: {"time": inputs[0][shown].tolist(), "observed": y[shown].tolist(), "simulated": fitted[shown].tolist(),
                        "residuals": rest[shown].tolist()}},
        "column_mapping": {**columns, state: output},
        "spec": {"formula": formula["expression"], "output": state, "inputs": list(columns),
                 "parameters": dict(zip(unknown, map(float, best.x), strict=True))},
        "verified": False,
    }


__all__ = ["FIT_WORD_RE", "complete", "fit_formula", "stated_formula", "stated_rates"]
