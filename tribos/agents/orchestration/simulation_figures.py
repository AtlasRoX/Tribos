"""
The figures of a simulation, drawn by matplotlib from the trajectory the solver returned.

No model writes anything here: the curves are the samples of the run itself, so a figure cannot show another system than
the one that was solved. A run gets its time courses (with the steady amplitude and period of an oscillation measured on
them), a phase portrait with the direction field for two states or the orbit in space for three, and a runnable script
that solves the same system again and draws the same views.

The result is the "plot" artifact, as for a plot the question asks for (plot_stage). When that stage drew one, or the
question wants no simulation, nothing is drawn here.
"""

from __future__ import annotations

import asyncio
import base64
import io
import math
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ..result_keys import DYNAMIS
from .context import RunContext, logger
from .plot_stage import ARTIFACT

MAX_CURVES = 8  # one axis with more curves than this cannot be read
PANELS = 3  # up to this many states get a panel each
FIELD_GRID = 22
SETTLED = 1e-3  # successive peaks and periods that agree to this are the steady oscillation
COLOURS = ("#1b66ad", "#c2500f", "#0b7a5b", "#935000", "#5a4bb0", "#0f7f93", "#b03468", "#55752a")
# The page's own type and ink; the page shows these figures on its own surface in both themes.
STYLE = {
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10.5, "mathtext.fontset": "dejavusans",
    "text.color": "#12212c", "axes.labelcolor": "#12212c", "xtick.color": "#4a5e6d", "ytick.color": "#4a5e6d",
    "axes.edgecolor": "#9aa9b4", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#dde4e9", "grid.linewidth": 0.8, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "legend.frameon": False, "legend.fontsize": 10, "lines.solid_capstyle": "round",
}
NOTE = "#4a5e6d"


def simulation_of(run: RunContext) -> dict[str, Any] | None:
    """The simulation the answer rests on: the one shown with it, else the last one that ran."""
    found = [getattr(run.tool_results.get(DYNAMIS), "data", None) if getattr(run.tool_results.get(DYNAMIS), "success", False) else None]
    found.append(getattr(run, "stated_run", None))
    found += [r.data for r in reversed(list(run.tool_results.values()))
              if getattr(r, "success", False) and getattr(r, "tool_name", "") == "dynamis_simulate_ode"]
    for data in found:
        if isinstance(data, dict) and isinstance(data.get("trajectories"), dict) and len(data.get("t") or []) > 2:
            return data
    return None


_SAME_STATE = 2e-3  # of the largest value of a state: the model copies the end of one run into the next with a few digits


def _gap(first: dict[str, Any], second: dict[str, Any]) -> float | None:
    """How far the start of the second run is from the end of the first one, relative to the size of the states; None when it is
    no continuation. The second run may count its time from the start again, and one of them may have a state more: the mass of
    a rocket is a state during the burn and a constant after it."""
    one, two = first["trajectories"], second["trajectories"]
    shared = [n for n in two if n in one]
    if len(shared) < min(len(one), len(two)) or (len(shared) < 2 and len(one) != len(two)):
        return None
    units = first.get("units") or {}, second.get("units") or {}
    if any(units[0].get(n) and units[1].get(n) and units[0][n] != units[1][n] for n in (*shared, "t")):
        return None
    if abs(first["t"][-1] - second["t"][0]) > 1e-4 * (second["t"][-1] - first["t"][0]) and second["t"][0] != first["t"][0]:
        return None

    def apart(at: int) -> float:
        return max(abs(one[n][at] - two[n][0]) / (max(abs(v) for v in (*one[n], *two[n])) or 1.0) for n in shared)

    # A run that starts where the first one started is the same process again, not its next phase.
    return gap if (gap := apart(-1)) <= _SAME_STATE and apart(0) > _SAME_STATE else None


def phases_of(run: RunContext, data: dict[str, Any]) -> list[dict[str, Any]]:
    """The runs that together are one process, in order of time: the burn of a rocket and its coast. The run shown with the
    answer is often only one of them, and its figure then left out how the process began or ended."""
    def whole(d: Any) -> bool:
        return (isinstance(d, dict) and isinstance(d.get("trajectories"), dict) and bool(d["trajectories"]) and len(d.get("t") or []) > 2
                and all(len(v) == len(d["t"]) and np.isfinite(v).all() for v in d["trajectories"].values()))

    others = [r.data for r in reversed(list(run.tool_results.values()))
              if getattr(r, "success", False) and getattr(r, "tool_name", "") == "dynamis_simulate_ode" and whole(r.data)]
    found = [data]
    if not whole(data):
        return found

    def nearest(gap: Callable[[dict[str, Any]], float | None]) -> dict[str, Any] | None:
        """Of several runs that fit, the closest: a draft of the coast can start from 6025 m instead of 6025.73 m."""
        fits = [(g, i) for i, d in enumerate(others) if not any(d is f for f in found) and (g := gap(d)) is not None]
        return others[min(fits)[1]] if fits else None

    while len(found) < 8 and (before := nearest(lambda d: _gap(d, found[0]))):
        found.insert(0, before)
    while len(found) < 8 and (after := nearest(lambda d: _gap(found[-1], d))):
        found.append(after)
    return found


def joined(phases: list[dict[str, Any]]) -> dict[str, Any]:
    """The runs as one trajectory of the states that all of them have. It has no equations of its own: each phase has other ones."""
    names = [n for n in phases[-1]["trajectories"] if all(n in d["trajectories"] for d in phases)]
    times, joints, units = [float(v) for v in phases[0]["t"]], [], dict(phases[0].get("units") or {})
    for d in phases[1:]:
        joints.append(times[-1])
        times += [joints[-1] + float(v) - float(d["t"][0]) for v in d["t"]]
        units = {**(d.get("units") or {}), **units}
    return {"t": times, "trajectories": {n: [v for d in phases for v in d["trajectories"][n]] for n in names},
            "units": units, "joints": joints, "first": phases[0]}


def oscillation(t: np.ndarray, x: np.ndarray) -> dict[str, float] | None:
    """{"peak", "period"} of the oscillation a run settled into, from the maxima of a spline through the samples; None when
    the last peaks or periods still change."""
    from scipy.interpolate import CubicSpline

    span = float(np.ptp(x))
    if not np.isfinite(span) or span <= 1e-9 * max(1.0, float(np.max(np.abs(x)))):
        return None
    i = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:])) + 1
    i = i[x[i] > float(np.min(x)) + 0.5 * span]
    if i.size < 4 or float(np.min(np.diff(i))) < 8:  # too few peaks, or too few samples between them to place one
        return None
    curve = CubicSpline(t, x)
    slope, bend = curve.derivative(), curve.derivative(2)
    times = t[i].astype(float)
    for _ in range(6):  # Newton steps from the highest sample to the maximum, never further than the sample beside it
        turn = bend(times)
        if np.any(turn == 0):
            return None
        times = np.clip(times - slope(times) / turn, t[i - 1], t[i + 1])
    peaks = curve(times)
    periods = np.diff(times)
    if np.ptp(peaks[-3:]) > SETTLED * span or np.ptp(periods[-3:]) > SETTLED * float(np.mean(periods[-3:])):
        return None
    return {"peak": float(peaks[-1]), "period": float(np.mean(periods[-3:]))}


_GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "theta": "θ", "lambda": "λ", "mu": "μ", "rho": "ρ", "sigma": "σ",
          "tau": "τ", "phi": "φ", "omega": "ω", "Omega": "Ω", "Theta": "Θ", "Phi": "Φ"}
_RAISED = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


_SMOOTH_TURN = 0.12  # radians between two pieces of a drawn curve; above about twice that the eye sees corners
_MOST_POINTS = 20_001
_MOST_WORK = 100_000  # calls of the equations in the run: a few seconds


def finer(data: dict[str, Any]) -> dict[str, Any]:
    """The same run with more points where its samples draw a polygon: 300 points of a chaotic run of 60 s are five in each turn.
    The equations are solved again as they were, and the new curve counts only when it goes through every sample of the run."""
    from ...dynamis.engine import integrate_system
    from ...dynamis.methods import method_of

    spec, t = data.get("spec") or {}, np.asarray(data["t"], dtype=float)
    names = list(data["trajectories"])
    values = np.array([data["trajectories"][n] for n in names], dtype=float)
    size = np.ptp(values, axis=1) if values.ndim == 2 and values.shape[1] == t.size and np.isfinite(values).all() else np.zeros(1)
    if data.get("joints") or not spec.get("rhs") or t.size < 5 or not size.any():
        return data
    pieces = np.diff(values[size > 0] / size[size > 0, None], axis=1)
    if len(pieces) == 1:
        pieces = np.vstack([np.diff(t) / (t[-1] - t[0]), pieces])
    length = np.linalg.norm(pieces, axis=0)
    moving = (length[1:] > 1e-4) & (length[:-1] > 1e-4)  # noise about a state of rest has no direction
    if not moving.any():
        return data
    cosine = (pieces[:, 1:] * pieces[:, :-1]).sum(axis=0)[moving] / (length[1:] * length[:-1])[moving]
    turn = float(np.quantile(np.arccos(np.clip(cosine, -1, 1)), 0.9))
    more = min(math.ceil(turn / _SMOOTH_TURN), (_MOST_POINTS - 1) // (t.size - 1))
    if turn <= 2 * _SMOOTH_TURN or more < 2 or not np.allclose(np.diff(t), (t[-1] - t[0]) / (t.size - 1), rtol=1e-6):
        return data
    try:
        method = str(data.get("method") or spec.get("method") or "auto")
        cost = data.get("solver") or {}
        if not method_of(method).adaptive or (cost.get("function_evaluations") or 0) > _MOST_WORK or (cost.get("internal_steps") or 0) > _MOST_WORK / 10:
            return data  # with fixed steps the steps are the result, and a run that took long is not made twice for its figure
        rhs = (data.get("switches") or {}).get("rhs") or spec["rhs"]
        times = np.linspace(t[0], t[-1], more * (t.size - 1) + 1)
        solved = integrate_system(rhs, spec["initial_state"], (float(t[0]), float(t[-1])), spec.get("parameters"), method, times, dense_output=True)[0].y
        curve = {n: solved[list(rhs).index(n)] for n in names}
        if any(np.abs(curve[n][::more] - v).max() > 1e-3 * (s or 1.0) for n, v, s in zip(names, values, size, strict=True)):
            return data
    except Exception:  # noqa: BLE001 - the samples of the run are drawn
        return data
    return {**data, "t": times.tolist(), "trajectories": {n: v.tolist() for n, v in curve.items()}}


def _label(name: str, units: dict[str, str]) -> str:
    unit = re.sub(r"\bdeg(?:rees?)?[ _]?C(?:elsius)?\b", "°C", str(units.get(name) or ""))
    unit = re.sub(r"(?:\*\*|\^)(-?\d+)", lambda m: m[1].translate(_RAISED), unit).replace("*", "·")
    head, _, tail = name.partition("_")
    shown = _GREEK.get(head, head) + (f"_{tail}" if tail else "")
    return f"{shown} ({unit})" if unit and unit != "1" else shown


def opening(data: dict[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray]] | None:
    """The first moments of a run whose extreme lies in them, solved again on a fine grid: the starting current of a motor
    peaks after 15 ms, which is no more than a line at the edge of a plot of ten minutes. None when there is no such extreme."""
    from ...dynamis.engine import integrate_system

    t0, t1 = (float(v) for v in data.get("t_span") or (data["t"][0], data["t"][-1]))
    span, early = t1 - t0, []
    for name, found in (data.get("extrema") or {}).items():
        for at, value in ((found.get("t_dense_max"), found.get("dense_max")), (found.get("t_dense_min"), found.get("dense_min"))):
            values = np.asarray(data["trajectories"].get(name) or [0.0], dtype=float)
            height = float(found.get("dense_max", 0)) - float(found.get("dense_min", 0))
            if at is None or not 0 < at - t0 < 0.01 * span or height <= 0:
                continue
            if min(abs(value - values[0]), abs(value - values[-1])) > 0.3 * height:
                early.append(at - t0)
    if not early:
        return None
    spec = data.get("spec") or {}
    rhs = (data.get("switches") or {}).get("rhs") or spec.get("rhs")
    window = np.linspace(t0, t0 + min(40 * max(early), 0.2 * span), 1200)
    try:
        solved = integrate_system(rhs, spec["initial_state"], (float(window[0]), float(window[-1])), spec.get("parameters"), "LSODA", window)[0].y
    except Exception:  # noqa: BLE001 - the figure of the whole run stands without it
        return None
    return window, dict(zip(rhs, solved, strict=True))


def _field(spec: dict[str, Any], names: list[str], xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The derivatives of a two-state system on a grid; None when they depend on time or cannot be evaluated."""
    import sympy as sp

    from ...dynamis.engine import ARRAY_MODULES, _build_ode_exprs

    try:
        t, symbols, exprs = _build_ode_exprs(spec["rhs"], names, spec.get("parameters"))
        if any(t in e.free_symbols for e in exprs):
            return None
        gx, gy = np.meshgrid(xs, ys)
        u, v = (np.broadcast_to(np.asarray(sp.lambdify(symbols, e, modules=ARRAY_MODULES)(gx, gy), dtype=float), gx.shape) for e in exprs)
    except Exception:  # noqa: BLE001 - the portrait is drawn without its field
        return None
    return (u, v) if np.isfinite(u).all() and np.isfinite(v).all() else None


def draw(data: dict[str, Any]) -> list[dict[str, Any]]:
    """[{"name", "png_base64", "axes"}] for one simulation result."""
    from matplotlib import rc_context

    with rc_context(STYLE):
        return _draw(data)


def _roomy(fig: Any) -> None:
    fig.get_layout_engine().set(w_pad=0.14, h_pad=0.14, hspace=0.04)


def _one_axis(names: list[str], series: dict[str, np.ndarray], units: dict[str, str]) -> bool:
    """Whether these states can share an axis: more of them than panels are drawn, all in one unit, or without units and of
    one size (the groups of an epidemic). A current, a speed and an energy on one axis show only the largest."""
    if len(names) <= PANELS:
        return False
    stated = {str(units.get(n) or "").strip() for n in names}
    size = [float(np.ptp(series[n])) for n in names]
    alike = min(size) > 0 and max(size) <= 30 * min(size)
    return len(names) > MAX_CURVES or (len(stated) == 1 and (stated != {""} or alike))


def _time_courses(t: np.ndarray, series: dict[str, np.ndarray], names: list[str], units: dict[str, str], title: str,
                  keep: Any, file: str, joints: Sequence[float] = ()) -> None:
    """A panel for each state (in two columns when they are more than three), or one axis for states of one kind."""
    from matplotlib.figure import Figure

    panels: list[Any] = [None] if _one_axis(names, series, units) else list(names)
    columns = 1 if len(panels) <= PANELS else 2
    rows = math.ceil(len(panels) / columns)
    fig = Figure(figsize=(8.6 if columns == 1 else 10.4, 2.1 + 1.75 * rows), layout="constrained")
    axes = np.atleast_1d(fig.subplots(rows, columns, sharex=True)).ravel()
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    for k, (ax, state) in enumerate(zip(axes, panels, strict=False)):
        for j, n in enumerate([state] if state else names[:MAX_CURVES]):
            ax.plot(t, series[n], lw=1.8, color=COLOURS[(k + j) % len(COLOURS)], label=_label(n, {}))
        ax.margins(x=0)
        for joint in joints:  # where one phase ends and the next begins
            ax.axvline(joint, color=NOTE, lw=0.9, ls=(0, (2, 3)))
        if k + columns >= len(panels):  # the last panel of its column; the axis is shared, so its numbers are switched on
            ax.set_xlabel(_label("t", units))
            ax.tick_params(labelbottom=True)
        if state is None:
            ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.4)
            if len(set(filter(None, (units.get(n) for n in names)))) == 1:
                ax.set_ylabel(_label("", units | {"": units[names[0]]}).strip())
            continue
        ax.set_ylabel(_label(state, units))
        settled = oscillation(t, series[state])
        if settled:
            ax.axhline(settled["peak"], color=NOTE, lw=0.9, ls=(0, (4, 3)))
            ax.set_title(f"steady peak {settled['peak']:.5g}, period {settled['period']:.5g}", fontsize=10, fontweight="normal", loc="right", color=NOTE, pad=6)
    if panels[0] is not None:
        axes[0].set_title(title, pad=12 if len(panels) == 1 else 10)
    keep(fig, file, title)


def _draw(data: dict[str, Any]) -> list[dict[str, Any]]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    t = np.asarray(data["t"], dtype=float)
    units = data.get("units") or {}
    series = {str(k): np.asarray(v, dtype=float) for k, v in data["trajectories"].items() if len(v) == t.size}
    names = [n for n in series if np.isfinite(series[n]).all()]
    if not names:
        return []
    out: list[dict[str, Any]] = []
    joints = data.get("joints") or []
    start = opening(data.get("first") or data)

    def keep(fig: Figure, name: str, title: str) -> None:
        FigureCanvasAgg(fig)
        _roomy(fig)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=150, facecolor="white")
        out.append({"name": name, "png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"), "axes": [{"title": title}]})

    def courses(t: np.ndarray, series: dict[str, np.ndarray], title: str, file: str, joints: Sequence[float] = ()) -> None:
        _time_courses(t, series, names, units, title, keep, file, joints)

    # 1. Time courses, and the first moments on their own when an extreme lies in them.
    if start is not None:
        courses(*start, "The start", "start.png")
    courses(t, series, "Time course", "time_course.png", joints)

    # 2. The orbit in state space.
    if len(names) == 2 and len(data["trajectories"]) == 2:
        a, b = names
        fig = Figure(figsize=(7.0, 5.6), layout="constrained")
        ax = fig.subplots()
        pad = [0.12 * (float(np.ptp(series[n])) or 1.0) for n in names]
        xs = np.linspace(series[a].min() - pad[0], series[a].max() + pad[0], FIELD_GRID)
        ys = np.linspace(series[b].min() - pad[1], series[b].max() + pad[1], FIELD_GRID)
        field = _field(data.get("spec") or {}, names, xs, ys)
        if field is not None:
            ax.streamplot(xs, ys, *field, color="#c3ced6", linewidth=0.8, density=1.1, arrowsize=0.8)
        ax.grid(False)
        ax.plot(series[a], series[b], lw=2, color=COLOURS[0], label="trajectory")
        ax.plot(series[a][0], series[b][0], "o", color=COLOURS[2], ms=7, label="start")
        if joints:
            at = np.searchsorted(t, joints)
            ax.plot(series[a][at], series[b][at], "D", color=NOTE, ms=5, label="next phase")
        ax.plot(series[a][-1], series[b][-1], "s", color=COLOURS[1], ms=6, label="end")
        ax.set(xlabel=_label(a, units), ylabel=_label(b, units), xlim=(xs[0], xs[-1]), ylim=(ys[0], ys[-1]))
        ax.set_title("Phase portrait")
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=4 if joints else 3, borderaxespad=0.4, handletextpad=0.5, columnspacing=1.4)
        keep(fig, "phase_portrait.png", "Phase portrait")
    elif len(names) == 3 and len(data["trajectories"]) == 3 and len({str(units.get(n) or "") for n in names}) == 1:  # one kind of quantity
        import mpl_toolkits.mplot3d  # noqa: F401 - registers the projection

        fig = Figure(figsize=(7.0, 6.0), layout="constrained")
        ax = fig.add_subplot(projection="3d")
        ax.plot(*(series[n] for n in names), lw=0.9, color=COLOURS[0])
        ax.set(xlabel=_label(names[0], units), ylabel=_label(names[1], units), zlabel=_label(names[2], units))
        ax.set_title("Orbit in state space")
        keep(fig, "orbit.png", "Orbit in state space")
    return out


def script(data: dict[str, Any]) -> str:
    """A runnable script that solves the same system and draws the same views; "" when it cannot be written as NumPy."""
    import sympy as sp
    from sympy.printing.numpy import NumPyPrinter

    from ...axiom.engine import safe_parse_expr
    from ...dynamis.methods import scipy_method

    spec = data.get("spec") or {}
    rhs, start, parameters = (data.get("switches") or {}).get("rhs") or spec.get("rhs") or {}, spec.get("initial_state") or {}, spec.get("parameters") or {}
    names = list(rhs)
    if not names or data.get("stopped") or data.get("blow_up") or not all(str(n).isidentifier() for n in (*names, *parameters)):
        return ""
    symbols = {n: sp.Symbol(n) for n in (*names, *parameters, "t")}
    printer = NumPyPrinter({"fully_qualified_modules": True, "allow_unknown_functions": False})
    try:
        lines = [printer.doprint(safe_parse_expr(rhs[n], local_dict=symbols)).replace("numpy.", "np.") for n in names]
    except Exception:  # noqa: BLE001 - no script rather than a wrong one
        return ""
    if any("\n" in line or "Not supported" in line for line in lines):
        return ""
    t0, t1 = spec["t_span"]
    given = "\n".join(f"{n} = {v!r}" for n, v in parameters.items())
    series = {n: np.asarray(data["trajectories"].get(n) or [0.0], dtype=float) for n in names}
    panels = 1 if _one_axis(names, series, data.get("units") or {}) else len(names)
    code = f"""import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

{given + chr(10) if given else ''}names = {names!r}


def rhs(t, state):
    {', '.join(names)}{',' if len(names) == 1 else ''} = state
    return [{', '.join(lines)}]


t = np.linspace({t0!r}, {t1!r}, {min(len(data['t']), 4001)})
sol = solve_ivp(rhs, (t[0], t[-1]), {[start[n] for n in names]!r}, t_eval=t, method={"LSODA" if scipy_method(str(data.get("method") or "")) in ("LSODA", "Radau", "BDF") else "DOP853"!r}, rtol=1e-10, atol=1e-12)

fig, axes = plt.subplots({panels}, 1, sharex=True, figsize=(8.6, {2.1 + 1.75 * panels:g}), squeeze=False)
for i, name in enumerate(names):
    ax = axes[i if {panels} > 1 else 0, 0]
    ax.plot(sol.t, sol.y[i], label=name)
    ax.grid(alpha=0.25)
    ax.legend()
axes[-1, 0].set_xlabel("t")
fig.suptitle("Time course")
"""
    if len(names) == 2:
        code += """
fig, ax = plt.subplots(figsize=(7, 5.6))
ax.plot(sol.y[0], sol.y[1])
ax.set(xlabel=names[0], ylabel=names[1], title="Phase portrait")
ax.grid(alpha=0.25)
"""
    elif len(names) == 3:
        code += """
fig, ax = plt.subplots(subplot_kw={"projection": "3d"}, figsize=(7, 6))
ax.plot(*sol.y, lw=0.9)
ax.set(xlabel=names[0], ylabel=names[1], zlabel=names[2], title="Orbit in state space")
"""
    return code.strip()


def measured(data: dict[str, Any]) -> str:
    """The numbers a reader checks against the figure, one per line."""
    t, lines = np.asarray(data["t"], dtype=float), []
    for name, values in list(data["trajectories"].items())[:PANELS]:
        if len(values) == t.size and (settled := oscillation(t, np.asarray(values, dtype=float))):
            curve, line = np.asarray(values, dtype=float), f"{name}: steady peak = {settled['peak']:.6g}, period = {settled['period']:.6g}"
            top = int(np.argmax(curve))
            if curve[top] - settled["peak"] > 1e-3 * abs(settled["peak"]):  # "the largest x" is the overshoot at the start, not the steady peak
                when, highest = float(t[top]), float(curve[top])
                if 0 < top < t.size - 1 and (bend := curve[top - 1] - 2 * curve[top] + curve[top + 1]) < 0:
                    aside = float((curve[top - 1] - curve[top + 1]) / (2 * bend))  # the top of the parabola through the three points there
                    when, highest = when + aside * float(t[top + 1] - t[top]), highest - float(curve[top - 1] - curve[top + 1]) * aside / 4
                line += f", largest value of the run = {highest:.5g} at t = {when:.3g}"
            lines.append(line)
    return "\n".join(lines)


def draw_fit(fit: dict[str, Any]) -> list[dict[str, Any]]:
    """The measurements with the fitted curve, and the residuals under it, for each measured state."""
    from matplotlib import rc_context

    with rc_context(STYLE):
        return _draw_fit(fit)


def _draw_fit(fit: dict[str, Any]) -> list[dict[str, Any]]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from ...dynamis.engine import integrate_system

    spec, observed = fit["spec"], fit["fit"]
    states = list(observed)[:PANELS]
    if spec.get("formula") and len(spec["inputs"]) != 1:
        return []  # a surface over several variables has no single curve
    if spec.get("formula"):
        import sympy as sp

        from ...axiom.engine import safe_parse_expr
        from ...dynamis.engine import ARRAY_MODULES

        x = sp.Symbol(spec["inputs"][0])
        values = observed[states[0]]["time"]
        fine = np.linspace(min(values), max(values), 400)
        expression = safe_parse_expr(spec["formula"], local_dict={x.name: x, **{k: sp.Float(v) for k, v in spec["parameters"].items()}})
        curves = np.broadcast_to(np.asarray(sp.lambdify(x, expression, modules=ARRAY_MODULES)(fine), dtype=float), fine.shape)[None, :]
    else:
        t0, t1 = spec["t_span"]
        fine = np.linspace(t0, t1, 400)
        curves = integrate_system(spec["rhs"], spec["initial_state"], (t0, t1), spec["parameters"], spec.get("method") or "RK45", fine)[0].y
    fig = Figure(figsize=(8.6, 1.0 + 3.9 * len(states)), layout="constrained")
    axes = np.atleast_1d(fig.subplots(2 * len(states), 1, sharex=True, height_ratios=[3, 1] * len(states)))
    for i, state in enumerate(states):
        top, low, points = axes[2 * i], axes[2 * i + 1], observed[state]
        top.plot(fine, curves[0 if spec.get("formula") else list(spec["rhs"]).index(state)], lw=1.8, color=COLOURS[0], label="fit")
        top.plot(points["time"], points["observed"], "o", ms=4.5, color=COLOURS[1], label="data")
        top.set_ylabel(state)
        top.legend(loc="best")
        top.set_title(f"$R^2$ = {fit['metrics'][state]['r_squared']:.5f}, RMSE = {fit['metrics'][state]['rmse']:.3g}", fontsize=10, fontweight="normal", loc="right", color=NOTE)
        low.axhline(0, color=NOTE, lw=0.9)
        low.vlines(points["time"], 0, points["residuals"], color="#9aa9b4", lw=1)
        low.plot(points["time"], points["residuals"], "o", ms=3.5, color=NOTE)
        low.set_ylabel("data − fit")
    axes[-1].set_xlabel(spec["inputs"][0] if spec.get("formula") else "t")
    axes[0].set_title("Fit to the data")
    FigureCanvasAgg(fig)
    _roomy(fig)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, facecolor="white")
    return [{"name": "fit.png", "png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"), "axes": [{"title": "Fit to the data"}]}]


def fit_script(fit: dict[str, Any]) -> str:
    """A runnable script that repeats the fit on the same measurements; "" when it cannot be written as NumPy."""
    import sympy as sp
    from sympy.printing.numpy import NumPyPrinter

    from ...axiom.engine import safe_parse_expr

    spec, observed = fit["spec"], fit["fit"]
    formula = spec.get("formula")
    rows = [str(p["name"]) for p in fit.get("parameters") or []]
    constants = [r for r in rows if not r.startswith("initial:")]
    if len(observed) != 1 or fit["objective"]["n_points"] != len(next(iter(observed.values()))["time"]) or (formula and len(spec["inputs"]) != 1):
        return ""  # several states, or more points than the figure keeps
    state, points = next(iter(observed.items()))
    states = [state] if formula else list(spec["rhs"])
    if not formula and (len(states) != 1 or set(rows) - set(constants) - {f"initial:{state}"}):
        return ""
    x = spec["inputs"][0] if formula else "t"
    fixed = {k: v for k, v in spec["parameters"].items() if k not in constants}
    symbols = {name: sp.Symbol(name) for name in (x, state, *spec["parameters"])}
    if not all(name.isidentifier() for name in symbols):
        return ""
    try:
        line = NumPyPrinter({"fully_qualified_modules": True, "allow_unknown_functions": False}).doprint(
            safe_parse_expr(formula or spec["rhs"][state], local_dict=symbols)).replace("numpy.", "np.")
    except Exception:  # noqa: BLE001 - no script rather than a wrong one
        return ""
    if "\n" in line or "Not supported" in line:
        return ""
    start = [float(f"{next(p['estimate'] for p in fit['parameters'] if p['name'] == r):.3g}") for r in rows]
    names = [r.replace("initial:", "") + ("0" if r.startswith("initial:") else "") for r in rows]
    given = "".join(f"{k} = {v!r}\n" for k, v in fixed.items())
    if formula:
        model = f"def model({x}, p):\n    {', '.join(names)}{',' if len(names) == 1 else ''} = p\n    return ({line}) * np.ones_like({x})\n"
    else:
        first = f"{state}0" if f"initial:{state}" in rows else repr(spec["initial_state"][state])
        model = (f"def model({x}, p):\n    {', '.join(names)}{',' if len(names) == 1 else ''} = p\n\n    def rate({x}, {state}):\n        return {line}\n\n"
                 f"    return solve_ivp(rate, ({x}[0], {x}[-1]), [{first}], t_eval={x}, rtol=1e-9, atol=1e-11).y[0]\n")
    return f"""import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from scipy.stats import t as student_t

{x}_data = np.array({points["time"]!r})
{state}_data = np.array({points["observed"]!r})
{given}

{model}

fit = least_squares(lambda p: model({x}_data, p) - {state}_data, {start!r}, x_scale="jac", xtol=1e-12, ftol=1e-12)
free = {x}_data.size - fit.x.size
error = np.sqrt(np.diag(2 * fit.cost / free * np.linalg.inv(fit.jac.T @ fit.jac)))
for name, value, e in zip({names!r}, fit.x, error):
    half = student_t.ppf(0.975, free) * e
    print(f"{{name}} = {{value:.6g}}, standard error {{e:.3g}}, 95% CI {{value - half:.6g}} to {{value + half:.6g}}")

fine = np.linspace({x}_data.min(), {x}_data.max(), 400)
fig, (top, low) = plt.subplots(2, 1, sharex=True, height_ratios=[3, 1], figsize=(8.6, 4.9))
top.plot(fine, model(fine, fit.x), label="fit")
top.plot({x}_data, {state}_data, "o", ms=4, label="data")
top.set_ylabel("{state}")
top.legend()
low.plot({x}_data, {state}_data - model({x}_data, fit.x), "o", ms=3)
low.axhline(0, lw=0.9)
low.set(xlabel="{x}", ylabel="data - fit")
""".strip()


async def _fit_figure(run: RunContext, fit: dict[str, Any]) -> None:
    try:
        figures, code = await asyncio.to_thread(draw_fit, fit), await asyncio.to_thread(fit_script, fit)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Fit figure not drawn: %s", exc)
        return
    if not figures:
        return
    printed = "\n".join(
        f"{p['name'].replace('initial:', '')}{'(0)' if p['name'].startswith('initial:') else ''} = {p['estimate']:.5g}"
        + (f" (95% CI {p['ci_low']:.5g} to {p['ci_high']:.5g})" if p.get("ci_low") is not None else "")
        for p in fit.get("parameters") or [])
    run.execution_artifacts[ARTIFACT] = {"source": "fit", "code": code, "stdout": printed, "figures": figures}
    run.scope_notes = [*(getattr(run, "scope_notes", None) or []),
                       "A figure of the data with the fitted curve and its residuals is shown with the answer: do not draw ASCII plots or "
                       "chart blocks and do not say you cannot plot."]
    await run.emit("plot", "Drew the data with the fitted curve", "matplotlib", status="done")


async def run_simulation_figures(run: RunContext) -> None:
    """Figures for the simulation of this run, unless a plot was drawn already. A figure never costs the answer."""
    if run.execution_artifacts.get(ARTIFACT) or getattr(run.ctx, "scope", "research") != "research":
        return
    data = simulation_of(run)
    fit = run.execution_artifacts.get("model_calibration")
    if isinstance(fit, dict) and isinstance(fit.get("fit"), dict) and fit["fit"]:
        await _fit_figure(run, fit)
        return
    if data is None:
        return
    try:
        phases = [data] if data is getattr(run, "stated_run", None) else phases_of(run, data)
        phases = [await asyncio.to_thread(finer, d) for d in phases]
        data = phases[0] if len(phases) == 1 else data
        whole = joined(phases) if len(phases) > 1 else data
        figures = await asyncio.to_thread(draw, whole)
        # A script of the last phase alone would draw another picture than the one shown.
        code, printed = "" if whole is not data else await asyncio.to_thread(script, data), measured(whole)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Simulation figures not drawn: %s", exc)
        return
    if not figures:
        return
    run.execution_artifacts[ARTIFACT] = {"source": "simulation", "code": code, "stdout": printed, "figures": figures}
    panel = run.execution_artifacts.get("answer_ui")
    if data is getattr(run, "stated_run", None) and isinstance(panel, dict) and len(figures) > 1:
        # The figure shows the orbit better than the small chart of the panel. The time series stays: it has the table of values.
        panel = {**panel, "blocks": [b for b in panel.get("blocks") or [] if not b.get("parametric")]}
        run.execution_artifacts["answer_ui"] = panel
        await run.send({"type": "answer_ui", "ui": panel})
    run.scope_notes = [*(getattr(run, "scope_notes", None) or []),
                       "Figures of the simulation (time course" + (", phase portrait" if len(figures) > 1 else "") + ") are shown with "
                       "the answer: do not draw ASCII plots or chart blocks and do not say you cannot plot."
                       + (f" Measured on the trajectory: {printed}." if printed else "")]
    await run.emit("plot", f"Drew {len(figures)} figure{'s' if len(figures) != 1 else ''} of the simulation", "matplotlib", status="done")


__all__ = ["draw", "measured", "oscillation", "run_simulation_figures", "script", "simulation_of"]
