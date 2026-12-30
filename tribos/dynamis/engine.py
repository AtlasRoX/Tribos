"""
Dynamis numerics, dynamical systems, ODE simulation, and optimization engine powered by SciPy, NumPy, and SymPy.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

import numpy as np
import sympy as sp
from scipy import optimize

from tribos.axiom.engine import safe_parse_equation, safe_parse_expr
from tribos.axiom.safe_expr import check_math_text
from tribos.dynamis.choice import FREE, Choice, after_failure, choose
from tribos.dynamis.limits import ARRAY_MODULES
from tribos.dynamis.methods import method_of
from tribos.dynamis.pieces import passed_cases, solve_pieces, switch_times

ODE_PRESETS: dict[str, dict[str, Any]] = {
    "harmonic_oscillator": {
        "rhs": {"x": "v", "v": "-omega^2 * x"},
        "initial_state": {"x": 1.0, "v": 0.0},
        "parameters": {"omega": 1.0},
        "t_span": (0.0, 10.0),
        "invariant": "0.5 * v^2 + 0.5 * omega^2 * x^2",
    },
    "damped_oscillator": {
        "rhs": {"x": "v", "v": "-2 * zeta * omega * v - omega^2 * x"},
        "initial_state": {"x": 1.0, "v": 0.0},
        "parameters": {"omega": 2.0, "zeta": 0.15},
        "t_span": (0.0, 15.0),
    },
    "lorenz": {
        "rhs": {
            "x": "sigma * (y - x)",
            "y": "x * (rho - z) - y",
            "z": "x * y - beta * z",
        },
        "initial_state": {"x": 1.0, "y": 1.0, "z": 1.0},
        "parameters": {"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0},
        "t_span": (0.0, 20.0),
    },
    "lotka_volterra": {
        "rhs": {
            "x": "alpha * x - beta * x * y",
            "y": "delta * x * y - gamma_p * y",
        },
        "initial_state": {"x": 10.0, "y": 5.0},
        "parameters": {"alpha": 1.1, "beta": 0.4, "delta": 0.1, "gamma_p": 0.4},
        "t_span": (0.0, 30.0),
    },
    "van_der_pol": {
        "rhs": {"x": "v", "v": "mu * (1 - x^2) * v - x"},
        "initial_state": {"x": 2.0, "v": 0.0},
        "parameters": {"mu": 1.0},
        "t_span": (0.0, 20.0),
    },
    "sir": {
        "rhs": {
            "S": "-beta * S * I",
            "I": "beta * S * I - gamma_r * I",
            "R": "gamma_r * I",
        },
        "initial_state": {"S": 0.99, "I": 0.01, "R": 0.0},
        "parameters": {"beta": 0.5, "gamma_r": 0.1},
        "t_span": (0.0, 60.0),
        "invariant": "S + I + R",
    },
    "pendulum": {
        "rhs": {"theta": "omega", "omega": "-(g / L) * sin(theta)"},
        "initial_state": {"theta": 0.5, "omega": 0.0},
        "parameters": {"g": 9.80665, "L": 1.0},
        "t_span": (0.0, 10.0),
        "invariant": "0.5 * omega^2 - (g / L) * cos(theta)",
    },
    "rc_circuit": {
        "rhs": {"V": "(V_in - V) / (R * C)"},
        "initial_state": {"V": 0.0},
        "parameters": {"V_in": 5.0, "R": 1000.0, "C": 1e-3},
        "t_span": (0.0, 5.0),
    },
    "rlc_circuit": {
        "rhs": {"Q": "I_c", "I_c": "(V_in - R * I_c - Q / C) / L"},
        "initial_state": {"Q": 0.0, "I_c": 0.0},
        "parameters": {"V_in": 10.0, "R": 2.0, "L": 1.0, "C": 0.05},
        "t_span": (0.0, 10.0),
    },
}


def refuse_unused_names(model_name: str, rhs: dict[str, str], parameters: dict[str, Any] | None,
                        initial_state: dict[str, Any] | None) -> None:
    """A preset called with names its equations do not hold ("damped_oscillator" with m, c, k) is refused. It used to run with
    its defaults: a correct solution of another system, which the answer then quoted. A note beside the values would not
    do, since models report values they were warned about (SilentGuard, arXiv 2611.20595)."""
    used = {w for text in rhs.values() for w in re.findall(r"[A-Za-z_]\w*", str(text))}
    preset = ODE_PRESETS[model_name]
    problems = []
    if unknown := sorted(set(map(str, parameters or {})) - used):
        problems.append(f"parameter(s) {', '.join(unknown)} (it takes {', '.join(preset.get('parameters') or {}) or 'none'})")
    if unknown := sorted(set(map(str, initial_state or {})) - set(rhs)):
        problems.append(f"initial value(s) {', '.join(unknown)} (its states are {', '.join(rhs)})")
    if problems:
        equations = ", ".join(f"d{s}/dt = {e}" for s, e in rhs.items())
        raise ValueError(f"The preset {model_name!r} does not use {' or '.join(problems)}. It solves {equations}. Nothing was run. "
                         "Convert the values to the preset's parameters, or leave out model_name and give your own rhs.")


def _canonical_id(tool: str, payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"comp:{tool}:{digest}"


def _build_ode_exprs(
    rhs: dict[str, str],
    state_names: list[str],
    parameters: dict[str, float] | None = None,
) -> tuple[sp.Symbol, list[sp.Symbol], list[sp.Expr]]:
    t_sym = sp.Symbol("t")
    state_syms = [sp.Symbol(n) for n in state_names]
    local_env: dict[str, Any] = {"t": t_sym}
    for n, s in zip(state_names, state_syms, strict=False):
        local_env[n] = s
    param_subs: dict[sp.Symbol, float] = {}
    for pname, pval in (parameters or {}).items():
        psym = sp.Symbol(str(pname))
        local_env[str(pname)] = psym
        param_subs[psym] = float(pval)

    exprs: list[sp.Expr] = []
    for name in state_names:
        if name not in rhs:
            raise ValueError(f"Missing RHS equation for state variable {name!r}.")
        expr = safe_parse_expr(rhs[name], local_dict=local_env)
        if param_subs:
            expr = expr.subs(param_subs)
        unresolved = expr.free_symbols - ({t_sym} | set(state_syms))
        if unresolved:
            missing_names = sorted(str(s) for s in unresolved)
            raise ValueError(f"Unresolved parameter(s) in ODE RHS for {name!r}: {missing_names}. A number goes in parameters; a quantity "
                             f"worked out from the states goes in definitions, e.g. {{\"{missing_names[0]}\": \"<expression>\"}}.")
        if expr.has(sp.DiracDelta):
            raise ValueError(f"The equation of {name!r} holds DiracDelta, which has no value at a time. Give the impulse as the jump it causes: "
                             "start the run after it with the changed initial value (v + J/m), or write a short pulse such as "
                             "\"J/0.001 if 1 < t < 1.001 else 0\".")
        exprs.append(expr)
    return t_sym, state_syms, exprs


def inline_definitions(rhs: dict[str, str], definitions: dict[str, str] | None) -> dict[str, str]:
    """The right-hand sides with each helper quantity ("speed": "sqrt(vx**2 + vy**2)") written out. The system that is solved,
    recorded and checked then holds only states and parameters."""
    if not definitions:
        return dict(rhs)
    clash = sorted(set(definitions) & set(rhs))
    if clash:
        raise ValueError(f"{', '.join(clash)}: a quantity is either a state in rhs or a definition, not both.")
    bad = [n for n in definitions if not re.fullmatch(r"[A-Za-z_]\w*", str(n))]
    if bad:
        raise ValueError(f"Not a valid name in definitions: {', '.join(map(str, bad))}.")
    from .unit_check import without_arguments

    definitions = {str(n): str(e) for n, e in definitions.items()}
    definitions = {n: without_arguments(e, definitions) for n, e in definitions.items()}
    pattern = re.compile(r"(?<![\w.])(" + "|".join(sorted(map(re.escape, definitions), key=len, reverse=True)) + r")(?!\w)")

    def written_out(text: str) -> str:
        for _ in range(len(definitions) + 1):
            new = pattern.sub(lambda m: f"({definitions[m[1]]})", text)
            if new == text:
                return text
            if len(new) > 20_000:
                break
            text = new
        raise ValueError("The definitions refer to each other in a circle.")

    return {name: written_out(without_arguments(str(expr), definitions)) for name, expr in rhs.items()}


def _as_zero(condition: str) -> str:
    """ "T = 40" and "h <= 0" as the expression that is zero at that moment."""
    parts = re.split(r"<=|>=|==|=|<|>", condition)
    return f"({parts[0]}) - ({parts[1]})" if len(parts) == 2 and all(p.strip() for p in parts) else condition


def _dense_times(dense: Any, t0: float, tf: float, count: int) -> np.ndarray:
    """Where extremes are looked for: an even grid, and points within each step of the solver. A short event in a long run
    (the starting current of a motor that then runs for ten minutes) lies between two points of any even grid, but the
    solver took small steps through it."""
    even = np.linspace(t0, tf, count)
    steps = np.asarray(getattr(dense, "ts", ()), dtype=float)
    if steps.size < 2:
        return even
    inside = max(1, min(8, 200_000 // steps.size))
    fine = (steps[:-1, None] + np.diff(steps)[:, None] * (np.arange(inside) / inside)).ravel()
    return np.unique(np.concatenate([even, fine, steps]))


def _between_the_points(dense: Any, times: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """More places to look for extremes at, and the values there. An extreme lies between two points of the grid; the vertex of
    the parabola through the best point and its neighbours is far nearer. For each state its three lowest and highest places,
    since the best of the grid need not be the best."""
    places = []
    for row in values:
        for side in (row, -row):
            low = np.flatnonzero((side[1:-1] <= side[:-2]) & (side[1:-1] <= side[2:])) + 1
            for k in low[np.argsort(side[low])[:3]] if len(low) > 3 else low:
                left, right = times[k] - times[k - 1], times[k + 1] - times[k]
                down, up = (side[k] - side[k - 1]) / left, (side[k + 1] - side[k]) / right
                if up > down:
                    places.append(np.clip((times[k - 1] + times[k]) / 2 - down * (left + right) / 2 / (up - down), times[k - 1], times[k + 1]))
    more = np.unique(np.array(places, dtype=float))
    return more, dense(more) if len(more) else np.empty((len(values), 0))


def _add_up_to_zero(expressions: list[sp.Expr], t: sp.Symbol, states: list[sp.Symbol], times: np.ndarray, values: np.ndarray) -> bool:
    """Whether the rates add up to zero, so that the sum of the states is conserved. Numbers show in a moment when they do not;
    simplify() alone took 70 s on the equations of a nerve cell."""
    function = sp.lambdify((t, states), expressions, modules=ARRAY_MODULES)
    for k in np.linspace(0, len(times) - 1, 5).astype(int):
        with np.errstate(all="ignore"):
            # A little beside the solution: on it the rates can all be zero.
            rates = np.asarray(function(np.float64(times[k]), values[:, k] * (1 + 0.01 * np.arange(1, len(states) + 1))), dtype=float).ravel()
        if np.isfinite(rates).all() and abs(math.fsum(rates)) > 1e-6 * float(np.abs(rates).sum()):
            return False
    return bool(sp.simplify(sum(expressions)) == 0)


def has_jumps(expressions: Any) -> bool:
    """Whether an equation switches between cases, so that its right-hand side can jump."""
    return any(e.has(sp.Piecewise, sp.Heaviside, sp.sign, sp.floor, sp.ceiling, sp.Mod) for e in expressions)


def suited_method(rhs: dict[str, str], names: list[str], parameters: dict[str, float] | None, initial: dict[str, float],
                  t_span: tuple[float, float], method: str) -> tuple[str, str | None]:
    """The solver to use, and why it is not the one asked for (tribos.dynamis.choice). "auto" leaves the choice free. Another
    method is kept unless it is wrong or very slow on these equations:

    - Radau and BDF take a step across a jump of the equations without noticing it (a motor held by friction got 94 A
      instead of 87.8 A). LSODA and the explicit methods reduce their step there.
    - An explicit method on a fast decay in a long run takes its small steps to the end, also when the decay only gets
      fast later: about 3.3 / |rate| each.
    """
    chosen = choose(rhs, names, parameters, initial, t_span, asked=method)
    return chosen.method, chosen.reason if chosen.changed or not chosen.asked else None


class FiniteTimeBlowUp(RuntimeError):
    """The adaptive solver stalled while the solution grew without bound: a finite-time singularity near t_last."""

    def __init__(self, t_last: float, growth: float, message: str) -> None:
        super().__init__(f"solution blows up near t = {t_last:.6g} (grew by a factor {growth:.3g}; {message})")
        self.t_last, self.growth = t_last, growth


def _slopes(t: sp.Symbol, states: list[sp.Symbol], expressions: list[sp.Expr]) -> Any:
    """The right-hand side as function(t, y). The time goes in as a number of NumPy: with one of Python, which LSODA gives,
    the unused case of "1/(50 - t) if t < 20 else 0" raises ZeroDivisionError at t = 50 instead of being infinite."""
    function = sp.lambdify((t, states), expressions, modules=ARRAY_MODULES)

    def slopes(time: float, y: np.ndarray) -> np.ndarray:
        return np.asarray(function(np.float64(time), y), dtype=float).ravel()

    return slopes


def integrate_system(
    rhs: dict[str, str], initial_state: dict[str, float], t_span: tuple[float, float],
    parameters: dict[str, float] | None, method: str, times: np.ndarray, *, dense_output: bool = False,
    step_size: float | None = None, num_steps: int | None = None,
) -> tuple[Any, list[sp.Expr], list[sp.Symbol]]:
    """Shared safe integrator for trajectories and parameter estimation. method: any name of tribos.dynamis.methods, or "auto"."""
    names = list(rhs)
    if str(method).strip().lower() in FREE:
        method = suited_method(rhs, names, parameters, initial_state, t_span, "auto")[0]
    entry = method_of(method)
    t_sym, syms, exprs = _build_ode_exprs(rhs, names, parameters)
    slopes = _slopes(t_sym, syms, exprs)
    if entry.fixed is not None:
        more: dict[str, Any] = {}
        if entry.needs == "separable":
            from .methods.structure import separable_pairs

            if (pairs := separable_pairs(rhs, names, parameters)) is None:
                raise ValueError(f"{entry.name} holds only for x' = v, v' = f(t, x), which these equations are not. Use GaussLegendre4 or RK4.")
            more["pairs"] = pairs
        solution = entry.fixed(slopes, [float(initial_state[n]) for n in names], t_span, step_size=step_size, num_steps=num_steps, **more)
        return solution, exprs, syms
    from .stepping import Watch, refuse_undefined_start, sized_tolerances

    start = np.array([float(initial_state[n]) for n in names])
    refuse_undefined_start(slopes(float(t_span[0]), start), names)
    switches = switch_times(exprs, t_sym, t_span)
    watch = Watch(names, t_span)

    def run(atol: Any, counted: Any) -> tuple[Any, np.ndarray]:
        watched = Watch(names, t_span)  # switches: as they are known when it is called
        done = solve_pieces(
            counted(slopes), t_span, start, switches, t_eval=times, method=entry.name,
            rtol=1e-8, atol=atol, dense_output=dense_output, events=watched,
        )
        if watch.steps and not done.success:
            raise RuntimeError(done.message)  # the run before this one stands
        watch.__dict__.update(watched.__dict__)
        return done, watched.largest if done.success else np.ones(len(names))

    solution, solution_atol = sized_tolerances(run, start)
    passed: list[float] = []
    for _ in range(MOST_LOOKS if dense_output else 0):
        if not solution.success or not (passed := passed_cases(exprs, t_sym, syms, solution.sol)):
            break
        switches = sorted({*switches, *passed})
        try:
            solution, solution_atol = sized_tolerances(run, start)
        except RuntimeError:
            break  # the run without them stands, and says that it passed over them
        passed = []
    else:
        passed = passed_cases(exprs, t_sym, syms, solution.sol) if dense_output and solution.success else []
    solution.atol, solution.switches, solution.passed_over = solution_atol, switches, passed
    solution.too_coarse = [n for n, size, tolerance, first in zip(names, watch.largest, np.broadcast_to(solution_atol, start.shape), np.abs(start), strict=True)
                           if tolerance > 1e-3 * size > 0 and (first > 0 or size > 1e-12 * float(np.max(watch.largest)))]
    if not solution.success or solution.y.shape[1] != len(times) or not np.isfinite(solution.y).all():
        # The step size collapsing while |y| has grown by many orders of magnitude is a singularity, not a solver
        # fault: y' = y^3 from y(0) = 1 stops at t = 1/2 whatever the tolerance.
        y0 = max(1.0, float(np.max(np.abs([float(initial_state[n]) for n in names]))))
        dense = solution.sol if dense_output else None
        t_last = float(dense.ts[-1]) if dense is not None and len(dense.ts) > 1 else None
        if solution.status == -1 and t_last is not None and t_last > t_span[0]:
            peak = float(np.max(np.abs(dense(t_last))))
            if not np.isfinite(peak):  # it says nothing about growth: the root of a negative number is no number either
                peak = float(np.max(watch.largest))
            if peak > 1e6 * y0:
                raise FiniteTimeBlowUp(t_last, peak / y0, solution.message)
        advice = watch.advice()
        if watch.y is not None:
            with np.errstate(all="ignore"):
                beyond = slopes(watch.t + 1e-6 * (float(t_span[1]) - float(t_span[0])), watch.y)
            if bad := [n for n, v in zip(names, beyond, strict=True) if not np.isfinite(v)]:
                advice = (f"The equation of {' and '.join(bad)} has no real, finite value beyond t = {watch.t:.6g}: a root or power of a negative "
                          "number, or a division by zero. End the run before it, with a shorter t_span or stop_when.")
        raise RuntimeError(f"ODE integration failed ({solution.message}) {watch.where()}. {advice}")
    return solution, exprs, syms


MOST_LOOKS = 3  # at cases that a run passed over
MORE_METHODS = 2  # tried after one that failed
_SWITCH = re.compile(r"\bif\b|\bPiecewise\b|\bHeaviside\b|\bsign\b")


def dynamis_simulate_ode(
    rhs: dict[str, str] | None = None,
    initial_state: dict[str, float] | None = None,
    t_span: tuple[float, float] = (0.0, 10.0),
    parameters: dict[str, float] | None = None,
    method: str = "RK45",
    num_points: int = 200,
    model_name: str | None = None,
    step_size: float | None = None,
    num_steps: int | None = None,
    analytic_reference: bool = False,
    units: dict[str, str] | None = None,
    definitions: dict[str, str] | None = None,
    stop_when: str | None = None,
    left_out: dict[str, str] | None = None,
    report_at: list[float] | None = None,
) -> dict[str, Any]:
    """Integrate a stated ODE system with the method asked for.

    method: "auto" for the one that fits the equations (tribos.dynamis.choice), or a name of tribos.dynamis.methods. RK4 and
    the other fixed-step methods need step_size or num_steps.
    definitions: helper quantities worked out from the states, usable in rhs and stop_when. stop_when: an expression of the
    states; the run ends at the first time after the start at which it becomes zero, and the final values are those there.
    units: of t, the states and the parameters. An equation whose units contradict each other is not solved (unit_check).
    left_out: quantities whose value is 1, with their units, that the equations may leave out.
    report_at: times at which the result states the value of every state ("at")."""
    given: dict[str, Any] = {
        "rhs": rhs, "initial_state": initial_state, "t_span": t_span, "parameters": parameters, "method": method,
        "num_points": num_points, "model_name": model_name, "step_size": step_size, "num_steps": num_steps,
        "analytic_reference": analytic_reference, "units": units, "definitions": definitions, "stop_when": stop_when, "left_out": left_out,
        "report_at": report_at,
    }
    from .stepping import STEPS_AHEAD_ON_A_SWITCH, StandsStill, patience

    equations = [*(rhs or {}).values(), *(definitions or {}).values()] if isinstance(rhs, dict) else []
    if not _SWITCH.search(" ".join(map(str, equations))):
        return _simulate_ode(**given)
    try:
        with patience(STEPS_AHEAD_ON_A_SWITCH):
            return _simulate_ode(**given)
    except StandsStill:
        return _simulate_ode(**given)  # no other way was found: slowly, then


def _simulate_ode(
    rhs: dict[str, str] | None = None,
    initial_state: dict[str, float] | None = None,
    t_span: tuple[float, float] = (0.0, 10.0),
    parameters: dict[str, float] | None = None,
    method: str = "RK45",
    num_points: int = 200,
    model_name: str | None = None,
    step_size: float | None = None,
    num_steps: int | None = None,
    analytic_reference: bool = False,
    units: dict[str, str] | None = None,
    definitions: dict[str, str] | None = None,
    stop_when: str | None = None,
    left_out: dict[str, str] | None = None,
    report_at: list[float] | None = None,
    check_again: bool = True,
    choice: Choice | None = None,
) -> dict[str, Any]:
    """check_again: False for a run that is itself part of a check. choice: the method to take after another one failed."""
    given, begun = dict(locals()), time.monotonic()
    invariant_expr_str: str | None = None
    preset_defaults: dict[str, float] = {}
    given_state = dict(initial_state or {})
    if model_name:
        key = str(model_name).strip().lower()
        if key not in ODE_PRESETS:
            raise ValueError(f"Unknown ODE preset {model_name!r}. Available presets: {sorted(ODE_PRESETS)}")
        preset = ODE_PRESETS[key]
        rhs = dict(rhs) if rhs is not None else dict(preset["rhs"])
        refuse_unused_names(key, inline_definitions(rhs, definitions), parameters, initial_state)
        base_init = dict(preset["initial_state"])
        if initial_state:
            base_init.update(initial_state)
        initial_state = base_init
        base_params = dict(preset.get("parameters") or {})
        if parameters:
            base_params.update(parameters)
        if parameters or given_state:
            preset_defaults = {n: v for n, v in {**base_params, **base_init}.items()
                               if n not in (parameters or {}) and n not in (given_state or {})}
        parameters = base_params
        # t_span is an execution contract. An explicit (0, 10) must not become a preset's (0, 15).
        invariant_expr_str = preset.get("invariant")

    if not rhs or not isinstance(rhs, dict):
        raise ValueError("rhs must be a non-empty dict of state variable -> derivative expression.")
    if not initial_state or not isinstance(initial_state, dict):
        raise ValueError("initial_state must be a non-empty dict of state variable -> initial float value.")

    from .stepping import IntegrationStopped, StandsStill, run_until, time_limit_since
    from .switches import solve_with_narrow_switches
    from .unit_check import check_units

    unit_check = check_units(rhs, units, parameters, definitions, _as_zero(str(stop_when)) if stop_when else None, left_out)  # as written; refuses what they rule out
    rhs = inline_definitions(rhs, definitions)
    state_names = list(rhs.keys())
    for name in state_names:
        if name not in initial_state:
            raise ValueError(f"initial_state is missing initial value for state variable {name!r}. If {name} is no state but worked "
                             f"out from the others, move it from rhs to definitions: {{\"{name}\": \"<expression>\"}}.")

    t0, tf = float(t_span[0]), float(t_span[1])
    if tf <= t0:
        raise ValueError(f"t_span end ({tf}) must be greater than start ({t0}).")

    n_pts = max(2, min(10000, int(num_points)))
    t_eval = np.linspace(t0, tf, n_pts)
    asked_method, method_note = str(method), None
    stepped = step_size is not None or num_steps is not None
    if asked_method.strip().lower() in FREE:
        asked_method = "auto"
        method = "RK4" if stepped else "auto"
        method_note = "RK4 was used, since a step was given." if stepped else None
    else:
        method = method_of(asked_method).name  # ValueError for an unknown name
    fixed = method != "auto" and not method_of(method).adaptive
    if stepped and not fixed:
        raise ValueError("A fixed step/count requires method='RK4' or another fixed-step method; adaptive output samples are not solver steps.")
    # Fixed steps are asked for to see that method, so only one that does not hold for the equations is replaced. The runs of
    # solve_with_narrow_switches keep LSODA, since Radau checks it there.
    if choice is None and (method_of(method).needs if fixed else check_again or method != "LSODA"):
        choice = choose(rhs, state_names, parameters, initial_state, (t0, tf), asked=method)
    if choice is not None:
        method = choice.method
        if choice.changed or choice.tried or asked_method == "auto":
            method_note = choice.reason
    stopped: dict[str, Any] | None = None
    equations_end = False
    requested_end = tf
    related = bool(stop_when) and _as_zero(str(stop_when)) != str(stop_when)
    reached = str(stop_when) if related else f"{stop_when} = 0"

    def with_another_method(stall: Exception) -> dict[str, Any]:
        """The same run with the next method that can help, within the same time limit. Where this one failed, a result counts only
        when the second integration confirms it: a method can also step over the place where the equations end."""
        following = after_failure(choice, stall) if choice is not None and check_again and not fixed and len(choice.tried) < MORE_METHODS else None
        if following is None:
            raise stall
        if choice is not None and choice.tried:
            following = replace(following, reason=f"{choice.reason} {following.reason}")
        try:
            with time_limit_since(begun):
                done = _simulate_ode(**{**given, "choice": following})
        except (RuntimeError, ValueError, ArithmeticError):
            raise stall from None
        if (done.get("cross_check") or {}).get("agrees") is not True:
            raise stall
        return done

    def on_the_switch(stall: RuntimeError) -> dict[str, Any]:
        """The run again with its switches spread over a narrow band (tribos.dynamis.switches), reported for the equations as given."""
        ends = inline_definitions({"stop_when": _as_zero(str(stop_when))}, definitions)["stop_when"] if stop_when else None
        done = solve_with_narrow_switches(_simulate_ode, rhs, initial_state, parameters, t_span=(t0, requested_end),
                                          num_points=num_points, stop_when=ends, report_at=report_at)
        if done is None:
            return with_another_method(stall)
        if done.get("stopped"):
            done["stopped"]["when"] = reached
        done["spec"] = {**done["spec"], "rhs": dict(rhs), "model_name": model_name}
        if asked_method.upper() != "LSODA":
            done.update(requested_method=asked_method, method_note=(method_note if method == "LSODA" else None) or "LSODA was used for a system that stays on a switch")
        done["canonical_id"] = _canonical_id("dynamis_simulate_ode", {"rhs": rhs, "initial_state": initial_state, "t_span": done["t_span"],
                                                                      "parameters": parameters or {}, "switches": done["switches"]["rhs"]})
        return {**done, "units": dict(units or {}), "model_name": model_name,
                **({"preset_defaults": preset_defaults} if preset_defaults else {}),
                **({"unit_check": unit_check} if unit_check is not None else {})}

    if stop_when:
        if fixed:
            raise ValueError(f"stop_when needs an adaptive method such as DOP853, not {method}.")
        t_symbol, symbols, derivatives = _build_ode_exprs(rhs, state_names, parameters)
        text = inline_definitions({"stop_when": _as_zero(str(stop_when))}, definitions)["stop_when"]
        condition = safe_parse_expr(text, local_dict={**{str(k): sp.Float(float(v)) for k, v in (parameters or {}).items()},
                                                      **dict(zip(state_names, symbols, strict=True))})
        if not condition.free_symbols or condition.free_symbols - set(symbols):
            raise ValueError(f"stop_when {stop_when!r} must be an expression of the states, such as \"y\" for the moment y is zero again.")
        try:
            found, how = run_until(_slopes(t_symbol, symbols, derivatives), sp.lambdify(symbols, condition, modules=ARRAY_MODULES),
                              [float(initial_state[n]) for n in state_names], (t0, tf), str(method), state_names,
                              rtol=1e-8, switches=switch_times(derivatives, t_symbol, (t0, tf)))
            equations_end = how == "ends"
        except RuntimeError as stall:
            if isinstance(stall, IntegrationStopped) and not isinstance(stall, StandsStill):
                raise  # out of time
            return on_the_switch(stall)
        except ValueError as failed:
            return with_another_method(failed)  # a matrix that cannot be inverted; raises it again where the equations are at fault
        if found is None:
            raise ValueError(f"{'The condition ' + reached + ' is not met' if related else str(stop_when) + ' does not become zero'} between t = "
                             f"{t0:g} and {tf:g}. " + ("It comes nearer to zero than the solver can tell. Give a higher level, a longer t_span, or the "
                                                       "equation for the logarithm of the state." if how == "fades" else "Give a longer t_span."))
        stopped = {"when": reached, "t": found, "requested_t_end": tf,
                   "note": f"the final values are those at this moment. The run ended here: it gives no value for any later time, "
                           f"also not for t = {tf:g}. For what happens after it, start another run from these final values"
                           + (". The condition only touches zero here and turns back; that it reaches zero is known to 1e-6 of its size" if how == "touches" else "")}
        tf = found
        t_eval = np.linspace(t0, tf, n_pts)
    blow_up: dict[str, Any] | None = None
    if stopped and equations_end:
        # Where the equations end with the condition (sqrt(h) at h = 0) the last step may not reach it: stop just before.
        for before in (0.0, 1e-11, 1e-9, 1e-7):
            nearly = t0 + (stopped["t"] - t0) * (1 - before)
            try:
                integrate_system(rhs, initial_state, (t0, nearly), parameters, str(method), np.array([t0, nearly]))
            except RuntimeError as failed:
                if isinstance(failed, IntegrationStopped) and not isinstance(failed, StandsStill):
                    raise
                continue
            tf = nearly
            t_eval = np.linspace(t0, tf, n_pts)
            break
    try:
        sol, exprs, state_syms = integrate_system(rhs, initial_state, (t0, tf), parameters, str(method), t_eval,
                                                 dense_output=not fixed, step_size=step_size, num_steps=num_steps)
    except IntegrationStopped as stall:
        if not isinstance(stall, StandsStill):
            raise  # out of time
        return on_the_switch(stall)
    except FiniteTimeBlowUp as exc:
        # Report the singularity and the trajectory up to just before it, rather than a failed run.
        t_stop = t0 + (exc.t_last - t0) * 0.99
        blow_up = {"t_blow_up_estimate": exc.t_last, "requested_t_end": tf, "integrated_to": t_stop,
                   "growth_factor": exc.growth,
                   "note": f"The solution grows without bound as t approaches about {exc.t_last:.6g}; the trajectory "
                           f"is reported up to t = {t_stop:.6g}. This is numerical evidence of a singularity, not a "
                           "proof of one."}
        tf = t_stop
        t_eval = np.linspace(t0, tf, n_pts)
        sol, exprs, state_syms = integrate_system(rhs, initial_state, (t0, tf), parameters, str(method), t_eval,
                                                 dense_output=True)
    except RuntimeError as stall:
        return on_the_switch(stall)  # a solver can also give up at once on a switch; raises it again where there is none
    except ValueError as failed:
        return with_another_method(failed)
    n_pts = len(sol.t)
    # The output samples are where the solution is reported, not where the solver stepped: extremes between samples
    # are found on the solver's dense (interpolating) output over a fine grid, and both are reported.
    n_dense = int(min(200_000, max(20 * n_pts, 20_001)))
    t_dense = _dense_times(sol.sol, t0, tf, n_dense)
    n_dense = len(t_dense)
    y_dense = sol.sol(t_dense) if sol.sol is not None else None
    if y_dense is not None:
        t_more, y_more = _between_the_points(sol.sol, t_dense, y_dense)
        t_dense, y_dense = np.concatenate([t_dense, t_more]), np.concatenate([y_dense, y_more], axis=1)  # only for the extremes: out of order
    internal_steps = n_pts - 1 if fixed else (int(len(sol.sol.ts) - 1) if sol.sol is not None and hasattr(sol.sol, "ts") else None)

    t_list = sol.t.tolist()
    trajectories: dict[str, list[float]] = {}
    summary: dict[str, dict[str, float]] = {}

    extrema: dict[str, dict[str, float | int]] = {}
    for idx, name in enumerate(state_names):
        series = sol.y[idx]
        trajectories[name] = series.tolist()
        summary[name] = {
            "initial": float(series[0]),
            "final": float(series[-1]),
            "min": float(np.min(series)),  # over the output samples (see "extrema" for the dense-output values)
            "max": float(np.max(series)),
            "mean": float(np.mean(series)),
        }
        entry: dict[str, float | int] = {
            "sampled_min": float(np.min(series)), "sampled_max": float(np.max(series)),
            "t_sampled_min": float(sol.t[int(np.argmin(series))]), "t_sampled_max": float(sol.t[int(np.argmax(series))]),
            "samples": int(len(series)),
        }
        if y_dense is not None:
            dense = y_dense[idx]
            entry.update({
                "dense_min": float(np.min(dense)), "dense_max": float(np.max(dense)),
                "t_dense_min": float(t_dense[int(np.argmin(dense))]), "t_dense_max": float(t_dense[int(np.argmax(dense))]),
                "dense_grid_points": n_dense,
            })
        extrema[name] = entry

    at: list[dict[str, float]] = []
    for moment in sorted({float(m) for m in report_at or [] if t0 <= float(m) <= tf})[:20]:
        if sol.sol is not None:
            values = np.asarray(sol.sol(moment), dtype=float).ravel()
        elif len(near := np.flatnonzero(np.isclose(sol.t, moment, rtol=1e-9, atol=1e-9 * (tf - t0)))):
            values = sol.y[:, near[0]]  # fixed steps have no values between them
        else:
            continue
        at.append({"t": moment, **{n: float(v) for n, v in zip(state_names, values, strict=True)}})

    from .cross_check import second_integration

    cross_check = None if blow_up is not None or not check_again else second_integration(
        _slopes(sp.Symbol("t"), state_syms, exprs), [float(initial_state[n]) for n in state_names], (t0, tf),
        str(method), state_names, summary, extrema, jumps=has_jumps(exprs), switches=getattr(sol, "switches", ()),
        sizes=1.0 if fixed else sol.atol / 1e-10, stiff=choice is not None and choice.facts.stiff,
        calls=None if fixed else int(sol.nfev), path=sol.sol, needed=choice is not None and bool(choice.tried))
    coarse, passed = getattr(sol, "too_coarse", []), getattr(sol, "passed_over", [])
    checks = []
    if coarse:
        checks.append({"name": "tolerance", "ok": False, "detail":
                       f"{' and '.join(coarse)} is smaller than the absolute tolerance the solver could work with (a finer one took too many steps "
                       f"with {method}), so its values are not reliable. Use another method, such as RK45 or Radau, or a larger unit for it"})
    if passed:
        checks.append({"name": "cases", "ok": False, "detail":
                       f"a case of the equations holds only for a short time near t = {passed[0]:.6g} and could not be followed, so it may be missing "
                       "in the result"})

    atol = None if fixed else float(np.min(sol.atol))

    # Check conservation law (either explicit preset invariant or sum of derivatives == 0)
    conserved_check: dict[str, Any] = {"checked": False, "conserved": True, "drift": 0.0}
    try:
        if check_again and invariant_expr_str is None and len(exprs) > 1 and _add_up_to_zero(exprs, sp.Symbol("t"), state_syms, sol.t, sol.y):
            invariant_expr_str = " + ".join(state_names)
        if invariant_expr_str is not None:
            local_env: dict[str, Any] = dict(zip(state_names, state_syms, strict=False))
            for pname, pval in (parameters or {}).items():
                local_env[str(pname)] = float(pval)
            inv_expr = safe_parse_expr(invariant_expr_str, local_dict=local_env)
            inv_fn = sp.lambdify(state_syms, inv_expr, modules=ARRAY_MODULES)
            init_inv = float(inv_fn(*sol.y[:, 0]))
            final_inv = float(inv_fn(*sol.y[:, -1]))
            drift = abs(final_inv - init_inv)
            conserved_check = {
                "checked": True,
                "invariant": invariant_expr_str,
                "initial_value": init_inv,
                "final_value": final_inv,
                "drift": drift,
                "conserved": bool(drift <= 1e-4 * max(1.0, abs(init_inv))),
            }
    except Exception:
        pass

    cid = _canonical_id(
        "dynamis_simulate_ode",
        {"rhs": rhs, "initial_state": initial_state, "t_span": [t0, tf], "parameters": parameters or {},
         "method": method, "step_size": step_size, "num_steps": num_steps, "num_points": n_pts},
    )
    result = {
        "units": dict(units or {}),
        "model_name": model_name,
        "spec": {"rhs": dict(rhs), "parameters": dict(parameters or {}), "initial_state": dict(initial_state),
                 "t_span": [t0, tf], "method": str(method), "model_name": model_name,
                 **({"step_size": (tf - t0) / (n_pts - 1), "num_steps": n_pts - 1} if fixed else {})},
        "state_variables": state_names,
        **({"preset_defaults": preset_defaults} if preset_defaults else {}),
        **({"stopped": stopped} if stopped else {}),
        "t_span": [t0, tf],
        "method": method,
        **({"requested_method": asked_method, "method_note": method_note} if method_note else {}),
        "rtol": None if fixed else 1e-8,
        "atol": atol,
        "t": t_list,
        "trajectories": trajectories,
        "summary": summary,
        "extrema": extrema,
        **({"at": at} if at else {}),
        "solver": {
            "method": str(method), "rtol": None if fixed else 1e-8, "atol": atol, "t_span": [t0, tf],
            "output_samples": n_pts, "output_spacing": (tf - t0) / (n_pts - 1),
            "internal_steps": internal_steps, "function_evaluations": int(sol.nfev),
            "step_control": f"fixed; output times are the actual {method} steps" if fixed else "adaptive (error-controlled); output times are interpolated, not solver steps",
            "extrema_note": f"sampled_* are over the actual {method} steps; no dense interpolant" if fixed else "sampled_* are over the output samples; dense_* over the solver's dense output on a fine grid",
        },
        "conserved_check": conserved_check,
        # A fixed step has the error of its step by design; the second run states it and does not call the run wrong.
        "verified": bool(sol.success and not checks and conserved_check.get("conserved", True)
                         and (fixed or cross_check is None or cross_check["agrees"] is not False)),
        "canonical_id": cid,
    }
    if cross_check is not None:
        result["cross_check"] = cross_check
    if checks:
        result["checks"] = checks
    if unit_check is not None:
        result["unit_check"] = unit_check
    if blow_up is not None:
        result["blow_up"] = blow_up
    if analytic_reference:
        from .fixed_step import linear_endpoint_reference

        reference = linear_endpoint_reference(exprs, state_syms, [float(initial_state[n]) for n in state_names], (t0, tf))
        if reference is not None:
            reference["absolute_errors"] = {
                n: abs(summary[n]["final"] - reference["endpoint"][n]) for n in state_names
            }
        result["analytical_reference"] = reference
    return result


_UNDECIDED = "undecided_by_linearisation"


def _eigenvalues(jacobian: list[list[Any]]) -> np.ndarray:
    """Eigenvalues worked out to 50 digits: at double precision a zero real part of a repeated pair comes out as 1e-8."""
    import mpmath

    size = len(jacobian)
    if size == 1:
        return np.array([complex(float(jacobian[0][0]))])
    if size > 12:
        return np.linalg.eigvals(np.array([[float(v) for v in row] for row in jacobian]))
    with mpmath.workdps(50):
        values = mpmath.eig(mpmath.matrix(jacobian), left=False, right=False)
        noise = max([abs(v) for v in values], default=0) * mpmath.mpf(10) ** -20
        return np.array([complex(v.real if abs(v.real) > noise else 0, v.imag if abs(v.imag) > noise else 0) for v in values])


_LAST_DIGITS = 1e-14  # relative: how exactly a coefficient such as 0.2 + 0.1 - 0.3 is known
_POSITION = 1e-12  # relative: how exactly a double root is known, where the slope is zero only at the root itself


def _neutral(jacobian: list[list[Any]], sizes: list[list[Any]], eigenvalues: np.ndarray, beside: Iterable[list[list[Any]]] = ()) -> np.ndarray:
    """Which eigenvalues have a real part of zero: those whose sign the last digits of the coefficients decide.

    A share of the largest eigenvalue cannot tell that. A time constant of an hour beside one of 1e-10 s is slow, not zero.
    sizes holds how large the terms of each coefficient are, beside the Jacobian at points as near as the position is known."""
    reals = np.real(eigenvalues)
    if len(reals) > 12:
        return np.abs(reals) <= 1e-9 * float(np.max(np.abs(eigenvalues), initial=0.0))
    order, shift, rng = np.argsort(reals), np.zeros(len(reals)), np.random.default_rng(0)
    changed = list(beside)
    for _ in range(3):
        signs = rng.choice([-1.0, 1.0], (len(reals), len(reals)))
        changed.append([[v + _LAST_DIGITS * float(s) * size for v, s, size in zip(*row, strict=True)] for row in zip(jacobian, signs, sizes, strict=True)])
    for moved in changed:
        shift[order] = np.maximum(shift[order], np.abs(np.sort(np.real(_eigenvalues(moved))) - reals[order]))
    return np.abs(reals) <= 2 * shift


def _classify_stability(eigenvalues: np.ndarray, neutral: np.ndarray, jacobian: np.ndarray | None = None, linear: bool = True) -> str:
    """The type of the fixed point. neutral says which eigenvalues have a real part of zero."""
    reals = np.real(eigenvalues)
    imags = np.imag(eigenvalues)
    largest = float(np.max(np.abs(eigenvalues), initial=0.0))
    has_pos = bool(np.any(reals[~neutral] > 0))
    has_neg = bool(np.any(reals[~neutral] < 0))
    has_zero = bool(np.any(neutral))
    turning = np.abs(imags) > 1e-7 * np.abs(eigenvalues)

    if has_pos and has_neg:
        return "saddle"
    if has_pos and has_zero:
        return "unstable"
    if has_neg and not has_zero:
        return "stable_spiral" if turning.any() else "stable_node"
    if has_pos:
        return "unstable_spiral" if turning.any() else "unstable_node"
    if not linear:
        return _UNDECIDED  # the terms that the linearisation leaves out decide
    if jacobian is not None and _grows(jacobian, eigenvalues[neutral], largest):
        return "unstable"
    return "center" if turning.all() and not has_neg else "marginally_stable"


def _grows(jacobian: np.ndarray, neutral: np.ndarray, largest: float) -> bool:
    """Whether a linear system without a growing exponential grows like t: x' = v, v' = 0. It does when an eigenvalue with a
    zero real part has fewer eigenvectors than its multiplicity."""
    if largest == 0:
        return bool(np.any(jacobian))
    from scipy.linalg import matrix_balance

    with np.errstate(all="ignore"):
        balanced = np.asarray(matrix_balance(jacobian, permute=False)[0], dtype=float)  # x' = v, v' = -1e-20 x is an oscillator too
    size = float(np.max(np.abs(balanced)))
    scaled, values = balanced / size, neutral / size
    for value in values:
        same = int(np.sum(np.abs(values - value) <= 1e-9))
        free = int(np.sum(np.linalg.svd(scaled - value * np.eye(len(scaled)), compute_uv=False) <= 1e-9))
        if 0 < free < same:
            return True
    return False


def _sizes_of_terms(rhs: dict[str, str], names: list[str], parameters: dict[str, float] | None, point: list[Any]) -> list[list[Any]] | None:
    """How large the terms of each entry of the Jacobian are at the point: 2e8 for a - b with a = b = 1e8."""
    from .roots import term_sizes

    given = {str(k): float(v) for k, v in (parameters or {}).items()}
    try:  # with the parameters as names, because numbers are added up at once
        _t, symbols, exprs = _build_ode_exprs({**dict.fromkeys(given, "0"), **rhs}, [*names, *given])
        jacobian = sp.Matrix(exprs[:len(names)]).jacobian(symbols[:len(names)])
        return term_sizes(jacobian.tolist(), symbols, [*point, *given.values()])
    except Exception:  # noqa: BLE001 - no derivative, or one without a value: the entries themselves are taken
        return None


def dynamis_equilibrium(
    rhs: dict[str, str],
    guess: dict[str, float],
    parameters: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Find a fixed point f(x*) = 0, compute the Jacobian J(x*) and its eigenvalues, and classify stability."""
    if not rhs:
        raise ValueError("rhs must be a non-empty dict.")
    state_names = list(rhs.keys())
    for name in state_names:
        if name not in guess:
            raise ValueError(f"guess is missing starting value for state variable {name!r}.")

    t_sym, state_syms, exprs = _build_ode_exprs(rhs, state_names, parameters)
    if timed := [n for n, e in zip(state_names, exprs, strict=True) if t_sym in e.free_symbols]:
        raise ValueError(f"The equation of {' and '.join(timed)} depends on the time t, so the system has no equilibrium. Leave the "
                         "time-dependent term out, or give its value at one time as a number.")
    sym_jac = sp.Matrix(exprs).jacobian(state_syms)

    from .roots import find_root, with_the_same_totals

    x0 = np.array([float(guess[n]) for n in state_names], dtype=float)
    found = find_root(exprs, state_syms, x0)
    x_star, converged = found["x"], bool(found["found"])
    res_norm = float(np.linalg.norm(found["residuals"]))
    notes = [found["note"].replace("No root", "No equilibrium").replace("no root", "no equilibrium")] if found["note"] else []

    try:
        J_exact = found["system"].jacobian_at(found["exact"])
        J_num = np.array([[float(v) for v in row] for row in J_exact])
        eigvals = _eigenvalues(J_exact)
        beside = []
        for k, value in enumerate(found["exact"] if sym_jac.free_symbols & set(state_syms) else ()):
            for side in (1, -1):
                near = [*found["exact"][:k], value * (1 + side * _POSITION), *found["exact"][k + 1:]]
                try:
                    beside.append(found["system"].jacobian_at(near))
                except (ValueError, ArithmeticError, TypeError):
                    continue
        neutral = _neutral(J_exact, _sizes_of_terms(rhs, state_names, parameters, found["exact"]) or J_exact, eigvals, beside)
    except (ValueError, ArithmeticError, TypeError):  # sqrt(x) has no derivative at 0
        J_num, eigvals = np.full((len(state_names), len(state_names)), np.nan), np.array([], dtype=complex)
        if converged:
            notes.append("The equations have no finite derivative at this point, so the linearisation says nothing about its stability.")
    linear = not sym_jac.free_symbols & set(state_syms)
    line = int(np.sum(neutral & (np.abs(np.imag(eigvals)) <= 1e-9 * np.max(np.abs(eigvals), initial=0.0)))) if linear and converged and len(eigvals) else 0
    if line:
        same = with_the_same_totals(found["system"], J_exact, x0, line) if len(x0) <= 12 else None
        if same is not None:
            x_star = np.array([float(v) for v in same])
            res_norm = float(np.linalg.norm(found["system"].residual(x_star)))
        notes = ["This equilibrium is not the only one: every point of a line fulfils the equations, and a conserved quantity such as the total "
                 "decides which one is reached. " + ("The values are those for the total of the guess; for another total give its start values as the guess."
                                                    if same is not None else "Give the total as an equation in dynamis_root_find, or simulate from the start values.")]
    if not converged:
        stability = "unknown"
    else:
        stability = _classify_stability(eigvals, neutral, J_num, linear) if len(eigvals) else _UNDECIDED
        if len(eigvals) and stability == _UNDECIDED:
            notes.append("An eigenvalue has a zero real part and the system is not linear, so the terms that the linearisation leaves out "
                         "decide whether the point is stable. Check it with a Lyapunov function, a conserved quantity or a simulation.")

    largest = float(np.max(np.abs(eigvals), initial=0.0))
    eig_out = [
        {"real": float(np.real(ev)), "imag": float(np.imag(ev)), "str": f"{np.real(ev):.6g}{np.imag(ev):+.6g}j" if abs(np.imag(ev)) > 1e-12 * largest else f"{np.real(ev):.6g}"}
        for ev in eigvals
    ]
    fixed_point = {name: float(val) for name, val in zip(state_names, x_star, strict=False)}
    cid = _canonical_id(
        "dynamis_equilibrium",
        {"rhs": rhs, "guess": guess, "parameters": parameters or {}, "fixed_point": fixed_point},
    )
    return {
        "fixed_point": fixed_point,
        "jacobian": [[float(J_num[i, j]) for j in range(len(state_names))] for i in range(len(state_names))] if np.isfinite(J_num).all() else None,
        "jacobian_symbolic": [[str(sym_jac[i, j]) for j in range(len(state_names))] for i in range(len(state_names))],
        "eigenvalues": eig_out,
        "stability": stability,
        **({"note": " ".join(notes)} if notes else {}),
        "residual_norm": res_norm,
        "converged": converged,
        "verified": converged,
        "canonical_id": cid,
    }


def dynamis_parameter_scan(
    rhs: dict[str, str],
    initial_state: dict[str, float],
    parameter: str,
    scan_range: tuple[float, float],
    num_points: int = 10,
    t_span: tuple[float, float] = (0.0, 10.0),
    base_parameters: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Scan a parameter across scan_range and record final, peak, min, and mean states for each value."""
    p_min, p_max = float(scan_range[0]), float(scan_range[1])
    n_pts = max(2, min(200, int(num_points)))
    param_values = np.linspace(p_min, p_max, n_pts)
    base_params = dict(base_parameters or {})
    if not any(re.search(rf"(?<!\w){re.escape(parameter)}(?!\w)", str(text)) for text in rhs.values()):
        raise ValueError(f"The parameter {parameter!r} is in no equation, so a scan over it would change nothing.")

    scan_results: list[dict[str, Any]] = []
    for pval in param_values:
        params = dict(base_params)
        params[parameter] = float(pval)
        sim = dynamis_simulate_ode(
            rhs=rhs,
            initial_state=initial_state,
            t_span=t_span,
            parameters=params,
            num_points=100,
        )
        scan_results.append({
            "parameter_value": float(pval),
            "final_state": {k: v["final"] for k, v in sim["summary"].items()},
            "peak_state": {k: v["max"] for k, v in sim["summary"].items()},
            "min_state": {k: v["min"] for k, v in sim["summary"].items()},
            "mean_state": {k: v["mean"] for k, v in sim["summary"].items()},
        })

    cid = _canonical_id(
        "dynamis_parameter_scan",
        {"rhs": rhs, "parameter": parameter, "scan_range": [p_min, p_max], "num_points": n_pts},
    )
    return {
        "parameter": parameter,
        "spec": {"rhs": dict(rhs), "parameters": base_params, "initial_state": dict(initial_state),
                 "t_span": list(t_span), "method": "RK45", "model_name": None},
        "scan_range": [p_min, p_max],
        "num_points": n_pts,
        "parameter_values": [float(v) for v in param_values],
        "scan_results": scan_results,
        "verified": len(scan_results) == n_pts,
        "canonical_id": cid,
    }


_RELATION_RE = re.compile(r"(<=|>=|==|=|<|>)")


def _constraint_function(text: str, ctype: str, local_env: dict[str, Any]) -> tuple[str, sp.Expr]:
    """(SLSQP type, fun) for one constraint. A relation decides the type: "lhs >= rhs" is ineq with fun = lhs - rhs
    (SLSQP requires fun >= 0), "lhs <= rhs" is ineq with fun = rhs - lhs (strict < and > are read as their closures,
    which is all a continuous optimiser can enforce), and "lhs = rhs" / "lhs == rhs" is eq with fun = lhs - rhs. A
    bare expression keeps the declared type ("eq": fun = 0, "ineq": fun >= 0)."""
    cleaned = check_math_text(text)
    if cleaned.startswith("Eq("):
        _lhs, _rhs, eq = safe_parse_equation(cleaned, local_dict=local_env)
        return "eq", eq.lhs - eq.rhs
    if "!=" in cleaned:
        raise ValueError(f"Constraint {text!r}: '!=' cannot be enforced by a continuous optimiser.")
    parts = _RELATION_RE.split(cleaned)
    if len(parts) == 1:
        if ctype not in ("eq", "ineq"):
            raise ValueError(f"Constraint type must be 'eq' or 'ineq', got {ctype!r}.")
        return ctype, safe_parse_expr(cleaned, local_dict=local_env)
    if len(parts) != 3:
        raise ValueError(f"Constraint {text!r} must have exactly one relation (=, ==, <=, >=, <, >).")
    lhs = safe_parse_expr(parts[0], local_dict=local_env)
    rhs = safe_parse_expr(parts[2], local_dict=local_env)
    op = parts[1]
    if op in (">=", ">"):
        return "ineq", lhs - rhs
    if op in ("<=", "<"):
        return "ineq", rhs - lhs
    return "eq", lhs - rhs


def dynamis_optimize(
    objective: str,
    variables: list[str],
    bounds: dict[str, tuple[float | None, float | None]] | None = None,
    initial_guess: dict[str, float] | None = None,
    constraints: list[dict[str, Any]] | None = None,
    minimize: bool = True,
) -> dict[str, Any]:
    """Perform constrained or unconstrained numerical optimization using scipy.optimize.minimize."""
    if not variables:
        raise ValueError("variables list must not be empty.")
    var_syms = [sp.Symbol(str(v).strip(), real=True) for v in variables]
    local_env = {s.name: s for s in var_syms}
    obj_expr = safe_parse_expr(objective, local_dict=local_env)
    unresolved = obj_expr.free_symbols - set(var_syms)
    if unresolved:
        raise ValueError(f"Objective contains undeclared variable(s): {sorted(str(s) for s in unresolved)}. Write the number of a constant "
                         "into the objective, or add the name to variables if it is to be chosen.")

    sign = 1.0 if minimize else -1.0
    grad_exprs = [sp.diff(obj_expr, s) for s in var_syms]
    f_obj = sp.lambdify(var_syms, obj_expr, modules=ARRAY_MODULES)
    f_grad = sp.lambdify(var_syms, grad_exprs, modules=ARRAY_MODULES)

    def _fun(x_arr: np.ndarray) -> float:
        return sign * float(f_obj(*x_arr))

    def _jac(x_arr: np.ndarray) -> np.ndarray:
        return sign * np.asarray(f_grad(*x_arr), dtype=float).ravel()

    x0_list: list[float] = []
    scipy_bounds: list[tuple[float | None, float | None]] | None = None
    if bounds:
        scipy_bounds = []
    for s in var_syms:
        val = float((initial_guess or {}).get(s.name, 0.0))
        if bounds and s.name in bounds:
            lo, hi = bounds[s.name]
            lo_f = float(lo) if lo is not None else None
            hi_f = float(hi) if hi is not None else None
            if lo_f is not None and val < lo_f:
                val = lo_f
            if hi_f is not None and val > hi_f:
                val = hi_f
            scipy_bounds.append((lo_f, hi_f))  # type: ignore[union-attr]
        elif scipy_bounds is not None:
            scipy_bounds.append((None, None))
        x0_list.append(val)

    x0 = np.array(x0_list, dtype=float)

    scipy_constraints = []
    for c in constraints or []:
        cexpr_str = str(c.get("expr") or c.get("fun") or "").strip()
        if not cexpr_str:
            continue
        ctype, cexpr = _constraint_function(cexpr_str, str(c.get("type", "eq")).strip().lower(), local_env)
        c_fn = sp.lambdify(var_syms, cexpr, modules=ARRAY_MODULES)
        scipy_constraints.append({
            "type": ctype,
            "fun": lambda x_arr, _fn=c_fn: float(_fn(*x_arr)),
        })

    if scipy_constraints:
        method = "SLSQP"
        opts: dict[str, Any] = {"ftol": 1e-12, "maxiter": 500}
    elif scipy_bounds:
        method = "L-BFGS-B"
        opts = {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500}
    else:
        method = "BFGS"
        opts = {"gtol": 1e-8, "maxiter": 500}

    from .minimum import minimise

    res = minimise(_fun, _jac, x0, method=method, bounds=scipy_bounds, constraints=scipy_constraints, options=opts,
                   exact=sp.lambdify(var_syms, obj_expr if minimize else -obj_expr, modules="mpmath"))
    x_opt = res["x"]
    opt_val = float(f_obj(*x_opt))
    grad_at_opt = np.asarray(f_grad(*x_opt), dtype=float).ravel()
    grad_norm = float(np.linalg.norm(grad_at_opt))
    opt_point = {s.name: float(v) for s, v in zip(var_syms, x_opt, strict=False)}

    cid = _canonical_id(
        "dynamis_optimize",
        {"objective": objective, "variables": variables, "minimize": minimize, "optimal_point": opt_point},
    )
    return {
        "objective": objective,
        "minimize": minimize,
        "optimal_point": opt_point,
        "optimal_value": opt_val,
        "gradient_norm": grad_norm,
        "converged": res["found"],
        "iterations": res["iterations"],
        "message": res["message"],
        **({"note": res["note"]} if res["note"] else {}),
        **({"optimum_kind": res["kind"]} if res["found"] else {}),
        # A valley floor is not the answer to "the minimum": that needs searches of the whole range that agree.
        "verified": bool(res["found"] and res["kind"] != "local"),
        "canonical_id": cid,
    }


def dynamis_fit_parameters(
    model_expr: str | None = None,
    independent_var: str = "t",
    param_names: list[str] | None = None,
    x_data: list[float] | None = None,
    y_data: list[float] | None = None,
    initial_guess: dict[str, float] | None = None,
    *, rhs: dict[str, str] | None = None, initial_state: dict[str, float] | None = None,
    parameters: dict[str, float] | None = None, model_name: str | None = None,
    data: dict[str, Any] | None = None, data_path: str | None = None,
    time_column: str | None = None, column_mapping: dict[str, str] | None = None,
    bounds: dict[str, tuple[float, float]] | None = None, n_starts: int = 1, loss: str = "linear",
    fit_initial_state: bool | list[str] = False, seed: int = 0, max_nfev: int = 200, method: str = "RK45",
    y_sigma: list[float] | None = None,
) -> dict[str, Any]:
    """Fit a safe expression or ODE system to measurements, with covariance and identifiability diagnostics.

    For an expression model, `y_sigma` (one standard uncertainty per y value) weights the fit and makes the
    parameter standard errors absolute; without it they are scaled by the residual variance. A standard error is None
    when it is not estimable (no degrees of freedom, or a singular covariance from unidentifiable parameters), never 0.
    """
    if rhs or model_name:
        from .fitting import fit_ode

        return fit_ode(rhs=rhs, initial_state=initial_state, parameters=parameters, model_name=model_name,
                       param_names=param_names, initial_guess=initial_guess, data=data, data_path=data_path,
                       time_column=time_column, column_mapping=column_mapping, bounds=bounds, n_starts=n_starts,
                       loss=loss, fit_initial_state=fit_initial_state, seed=seed, max_nfev=max_nfev, method=method)
    if not model_expr or not param_names or x_data is None or y_data is None:
        raise ValueError("Supply model_expr and x_data/y_data, or an ODE system and measurements.")
    if len(x_data) != len(y_data):
        raise ValueError(f"x_data length ({len(x_data)}) and y_data length ({len(y_data)}) must match.")
    if len(x_data) < len(param_names):
        raise ValueError(f"Need at least {len(param_names)} data points to fit {len(param_names)} parameters.")

    x_sym = sp.Symbol(str(independent_var).strip())
    p_syms = [sp.Symbol(str(p).strip()) for p in param_names]
    local_env = {x_sym.name: x_sym, **{s.name: s for s in p_syms}}
    expr = safe_parse_expr(model_expr, local_dict=local_env)

    f_model = sp.lambdify((x_sym, *p_syms), expr, modules=ARRAY_MODULES)
    x_arr = np.asarray(x_data, dtype=float)
    y_arr = np.asarray(y_data, dtype=float)
    p0 = np.array([float((initial_guess or {}).get(p.name, 1.0)) for p in p_syms], dtype=float)

    def _curve_fn(x_in: np.ndarray, *params: float) -> np.ndarray:
        return np.asarray(f_model(x_in, *params), dtype=float)

    sigma_arr = None
    if y_sigma is not None:
        sigma_arr = np.asarray(y_sigma, dtype=float)
        if sigma_arr.shape != y_arr.shape or not np.all(np.isfinite(sigma_arr)) or np.any(sigma_arr <= 0):
            raise ValueError("y_sigma must give one positive, finite uncertainty per y value.")
    popt, pcov, _info, mesg, ier = optimize.curve_fit(
        _curve_fn, x_arr, y_arr, p0=p0, maxfev=10000, sigma=sigma_arr, absolute_sigma=sigma_arr is not None,
        full_output=True,
    )
    converged = ier in (1, 2, 3, 4)
    y_pred = _curve_fn(x_arr, *popt)
    residuals = y_arr - y_pred
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-15 else (1.0 if ss_res < 1e-15 else 0.0)
    dof = len(x_arr) - len(p_syms)

    std_errs: dict[str, float | None] = {}
    for idx, p in enumerate(p_syms):
        var = pcov[idx, idx] if pcov is not None else np.inf
        std_errs[p.name] = float(np.sqrt(var)) if dof > 0 and np.isfinite(var) and var >= 0 else None

    fitted_params = {p.name: float(val) for p, val in zip(p_syms, popt, strict=False)}
    # Parameters whose estimates are almost perfectly correlated cannot be separated by the data (e.g. a*b*x).
    max_corr = None
    if len(p_syms) > 1 and all(v is not None and v > 0 for v in std_errs.values()):
        sd = np.sqrt(np.diag(pcov))
        corr = pcov / np.outer(sd, sd)
        max_corr = float(np.max(np.abs(corr[~np.eye(len(p_syms), dtype=bool)])))
    estimable = all(v is not None for v in std_errs.values()) and (max_corr is None or max_corr < 0.999)
    # Verified means: the optimiser converged, the uncertainties are estimable, and the model explains the data
    # better than its mean (R^2 > 0). It does not certify that the model form is right.
    verified = bool(converged and estimable and math.isfinite(rmse) and r_squared > 0.0)
    issues = []
    if not converged:
        issues.append(f"the optimiser did not converge: {mesg}")
    if dof <= 0:
        issues.append("no degrees of freedom (as many parameters as points): standard errors are not estimable")
    elif not estimable:
        issues.append("at least one parameter is not identifiable from these data (singular covariance or parameter "
                      f"correlation {max_corr:.4f})" if max_corr is not None else
                      "singular covariance: at least one parameter is not identifiable from these data")
    if r_squared <= 0.0:
        issues.append(f"R^2 = {r_squared:.3g}: the model does not explain the data better than its mean")
    cid = _canonical_id(
        "dynamis_fit_parameters",
        {"model_expr": model_expr, "param_names": param_names, "parameters": fitted_params},
    )
    return {
        "model_expr": model_expr,
        "independent_var": independent_var,
        "parameters": fitted_params,
        "std_errors": std_errs,
        "std_error_basis": "absolute (from y_sigma)" if sigma_arr is not None else "scaled by residual variance",
        "degrees_of_freedom": dof,
        "max_parameter_correlation": max_corr,
        "rmse": rmse,
        "r_squared": r_squared,
        "residuals": [float(r) for r in residuals],
        "predictions": [float(y) for y in y_pred],
        "converged": converged,
        "verified": verified,
        "issues": issues,
        "canonical_id": cid,
    }


def dynamis_root_find(
    equations: str | list[str],
    initial_guess: dict[str, float],
    parameters: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Find a numerical root of a nonlinear equation or system of equations (scipy.optimize, checked in tribos/dynamis/roots.py)."""
    eq_list = [equations] if isinstance(equations, str) else list(equations)
    if not eq_list:
        raise ValueError("equations must not be empty.")
    if not initial_guess:
        raise ValueError("initial_guess must not be empty.")

    var_names = list(initial_guess.keys())
    var_syms = [sp.Symbol(n) for n in var_names]
    local_env: dict[str, Any] = dict(zip(var_names, var_syms, strict=False))
    param_subs: dict[sp.Symbol, float] = {}
    for pname, pval in (parameters or {}).items():
        psym = sp.Symbol(str(pname))
        local_env[str(pname)] = psym
        param_subs[psym] = float(pval)

    res_exprs: list[sp.Expr] = []
    for eq_str in eq_list:
        lhs, rhs, _ = safe_parse_equation(eq_str, local_dict=local_env)
        if isinstance(lhs, (sp.Tuple, tuple, list)) or isinstance(rhs, (sp.Tuple, tuple, list)):
            if not (isinstance(lhs, (sp.Tuple, tuple, list)) and isinstance(rhs, (sp.Tuple, tuple, list))):
                raise ValueError("Shape mismatch in equation: cannot equate container to scalar")
            if len(lhs) != len(rhs):
                raise ValueError(f"Shape length mismatch in equation: {len(lhs)} != {len(rhs)}")
            for l_item, r_item in zip(lhs, rhs, strict=True):
                try:
                    expr = l_item - r_item
                except TypeError as exc:
                    raise ValueError(f"Cannot equate incompatible types in equation: {exc}") from exc
                if param_subs:
                    expr = expr.subs(param_subs)
                res_exprs.append(expr)
            continue
        try:
            expr = lhs - rhs
        except TypeError as exc:
            raise ValueError(f"Cannot equate incompatible types in equation: {exc}") from exc
        if param_subs:
            expr = expr.subs(param_subs)
        res_exprs.append(expr)

    if unset := sorted({s.name for e in res_exprs for s in e.free_symbols} - set(var_names)):
        raise ValueError(f"{', '.join(unset)} {'has' if len(unset) == 1 else 'have'} no value. Give it in parameters, or a start value in "
                         "initial_guess when it is an unknown.")
    if len(res_exprs) < len(var_names):
        raise ValueError(f"{len(res_exprs)} equations cannot fix {len(var_names)} unknowns ({', '.join(var_names)}). Add the missing "
                         "equation, or give one of them as a parameter instead of a guess.")
    from .roots import find_root

    x0 = np.array([float(initial_guess[n]) for n in var_names], dtype=float)
    found = find_root(res_exprs, var_syms, x0)
    residuals = found["residuals"]
    res_norm = float(np.linalg.norm(residuals))
    roots = {name: float(val) for name, val in zip(var_names, found["x"], strict=False)}

    cid = _canonical_id(
        "dynamis_root_find",
        {"equations": eq_list, "initial_guess": initial_guess, "roots": roots},
    )
    return {
        "equations": eq_list,
        "roots": roots,
        "residuals": [float(r) for r in residuals],
        "residual_norm": res_norm,
        **({"note": found["note"]} if found["note"] else {}),
        "converged": found["found"],
        "verified": found["found"],
        "canonical_id": cid,
    }


class DynamisEngine:
    """Object-oriented facade over Dynamis numerical simulation and optimization tools."""

    simulate_ode = staticmethod(dynamis_simulate_ode)
    equilibrium = staticmethod(dynamis_equilibrium)
    parameter_scan = staticmethod(dynamis_parameter_scan)
    optimize = staticmethod(dynamis_optimize)
    fit_parameters = staticmethod(dynamis_fit_parameters)
    root_find = staticmethod(dynamis_root_find)


DynamisSimulationEngine = DynamisEngine

__all__ = [
    "DynamisEngine",
    "DynamisSimulationEngine",
    "ODE_PRESETS",
    "dynamis_equilibrium",
    "dynamis_fit_parameters",
    "dynamis_optimize",
    "dynamis_parameter_scan",
    "dynamis_root_find",
    "dynamis_simulate_ode",
]
