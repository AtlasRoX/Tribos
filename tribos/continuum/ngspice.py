"""Circuit simulation with ngspice, and the verifier of its waveforms.

The netlist comes from the typed spec (circuits.py). ngspice runs isolated, once for the operating point and once for
each analysis. Nothing it says about its own success is believed: its exit code is 0 even after a singular matrix. A
result passes only when

- it stopped without an error, and its log names no failure (e = 0, s = 0);
- every value is finite and the operating point is there;
- the currents at every node add up to zero, at the operating point, along a sweep and through a transient;
- every requirement holds, each measured here from the waveform.

An AC analysis is the circuit linearised at its operating point, so its balance is the operating point's.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tribos.verify.physical import PhysicalReport, Requirement, unavailable, verify_circuit

from . import store
from .circuits import (
    CircuitRequirement,
    CircuitSpec,
    CurrentSignal,
    VoltageSource,
    netlist,
    node,
    number,
    terminals,
)
from .mesh import Array
from .models import ContinuumResult, SolverSummary
from .runner import SolverJob, SolverRunner, Step, default_runner
from .study import conclude

logger = logging.getLogger(__name__)

MAX_RAW_BYTES = 300_000_000
_ERROR_RE = re.compile(r"^\s*(?:.*\bfatal error\b.*|error\b.*|.*\binterrupted due to error\b.*)$", re.IGNORECASE)
_FAILURE_RE = re.compile(
    r"singular matrix|timestep too small|simulation\(s\) aborted|\baborted\b|source stepping failed|no convergence|"
    r"resistance to[o]? low|iteration limit",
    re.IGNORECASE,
)


class RawError(ValueError):
    """The file is not a complete ngspice result."""


@dataclass(frozen=True)
class Waveforms:
    """The vectors of one analysis. `axis` is the swept quantity: a voltage, a time or a frequency."""

    vectors: dict[str, Array]
    axis: Array

    def __getitem__(self, name: str) -> Array:
        """A vector; "-name" is its negative."""
        key = name.removeprefix("-")
        if key not in self.vectors:
            raise RawError(f"the result has no {key}")
        return -self.vectors[key] if name.startswith("-") else self.vectors[key]


def read_raw(path: Path) -> Waveforms:
    """Read an ASCII raw file."""
    if path.stat().st_size > MAX_RAW_BYTES:
        raise RawError("the result is too large")
    text = path.read_bytes().replace(b"\r", b"").decode("ascii", "replace")
    header, found, body = text.partition("\nValues:\n")
    if not found:
        raise RawError("the result has no values")
    fields = dict(re.findall(r"^(Flags|No\. Variables|No\. Points):\s*(.*?)\s*$", header, re.MULTILINE))
    try:
        variables, points = int(fields["No. Variables"]), int(fields["No. Points"])
        names = [line.split()[1].lower() for line in header.partition("\nVariables:\n")[2].splitlines()]
        tokens = body.split()
        table = np.array(tokens, dtype="S60").reshape(points, variables + 1)
        numbers = table[:, 1:]  # the first column counts the points
        if "complex" in fields["Flags"]:
            # A real quantity in a complex result has no imaginary part.
            pairs = [t.partition(b",")[::2] for t in numbers.ravel().tolist()]
            values: Array = np.array([complex(float(a), float(b or 0)) for a, b in pairs]).reshape(points, variables)
        else:
            values = numbers.astype(float)
    except (KeyError, ValueError, IndexError):
        raise RawError("the result is damaged or cut off") from None
    if len(names) != variables or points < 1:
        raise RawError("the result is damaged or cut off")
    vectors = {name: values[:, i] for i, name in enumerate(names)}
    return Waveforms(vectors, np.real(values[:, 0]))


def read_log(text: str) -> tuple[list[str], list[str]]:
    """(errors, failures) that the log names, each once."""
    errors, failures = [], []
    for line in text.splitlines():
        shown = " ".join(line.split())[:160]
        if _FAILURE_RE.search(line):
            failures.append(shown)
        elif _ERROR_RE.match(line):
            errors.append(shown)
    return list(dict.fromkeys(errors)), list(dict.fromkeys(failures))


def current_error(spec: CircuitSpec, results: list[Waveforms]) -> float | None:
    """The largest sum of currents at any node and point, relative to the largest current anywhere. None when a current
    is missing or not a number."""
    worst, largest = 0.0, 0.0
    for waves in results:
        sums: dict[str, Array] = {}
        for component in spec.components:
            for at, name in terminals(component):
                try:
                    current = waves[name]
                except RawError:
                    return None
                largest = max(largest, float(np.abs(current).max()))
                sums[at] = sums.get(at, np.zeros(len(current))) + current
        # An op-amp's supply is not modelled, so ground takes the return currents of everything and still balances.
        worst = max([worst, *(float(np.abs(s).max()) for s in sums.values())])
    if not np.isfinite([worst, largest]).all():
        return None
    return worst / largest if largest > 0 else 0.0


# =============================================================================
# Measurements


def _signal(requirement: CircuitRequirement, spec: CircuitSpec, waves: Waveforms) -> Array:
    signal = requirement.signal
    if isinstance(signal, CurrentSignal):
        component = spec.component(signal.component)
        return waves[terminals(component)[0][1]]
    voltages = [np.zeros(len(waves.axis)) if node(n) == "0" else waves[f"v({node(n)})"]
                for n in (signal.node, signal.reference)]
    return np.asarray(voltages[0] - voltages[1])


def _crossing(x: Array, y: Array, level: float) -> float:
    """Where y first passes a level, by linear interpolation; not a number when it never does."""
    above = y >= level
    changes = np.flatnonzero(above[1:] != above[:-1])
    if not len(changes):
        return float("nan")
    i = int(changes[0])
    return float(x[i] + (level - y[i]) / (y[i + 1] - y[i]) * (x[i + 1] - x[i]))


def _at(x: Array, y: Array, where: float) -> float:
    """y at a point inside the range that was simulated."""
    slack = 1e-9 * float(abs(x[-1]) + abs(x[0]))
    if not float(x[0]) - slack <= where <= float(x[-1]) + slack:
        return float("nan")
    return float(np.interp(where, x, y))


def _rise_time(x: Array, y: Array) -> float:
    change = y[-1] - y[0]
    progress = (y - y[0]) / change if change != 0 else np.full(len(y), np.nan)
    return _crossing(x, progress, 0.9) - _crossing(x, progress, 0.1)


def _settling_time(x: Array, y: Array) -> float:
    """From the start of the simulation until the value stays within 2% of its change around the final value."""
    change = abs(y[-1] - y[0])
    outside = np.flatnonzero(np.abs(y - y[-1]) > 0.02 * change)
    if change == 0:
        return float("nan")
    return float(x[int(outside[-1]) + 1]) if len(outside) else 0.0


def _overshoot(x: Array, y: Array) -> float:
    change = y[-1] - y[0]
    if change == 0:
        return float("nan")
    return max(0.0, float(((y - y[-1]) / change).max() * 100))


def _frequency(x: Array, y: Array) -> float:
    """The mean frequency over the second half, from the upward passes through the middle."""
    late = x >= (x[0] + x[-1]) / 2
    x, y = x[late], y[late]
    middle = (y.max() + y.min()) / 2
    up = np.flatnonzero((y[:-1] < middle) & (y[1:] >= middle))
    if len(up) < 2:
        return float("nan")
    times = x[up] + (middle - y[up]) / (y[up + 1] - y[up]) * (x[up + 1] - x[up])
    return float((len(times) - 1) / (times[-1] - times[0]))


_MEASURED: dict[str, Callable[[Array, Array], float]] = {
    "final_value": lambda x, y: float(y[-1]),
    "maximum": lambda x, y: float(y.max()),
    "minimum": lambda x, y: float(y.min()),
    "average": lambda x, y: float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)) / (x[-1] - x[0])),
    "peak_to_peak": lambda x, y: float(y.max() - y.min()),
    "rise_time": _rise_time,
    "settling_time": _settling_time,
    "overshoot_pct": _overshoot,
    "frequency": _frequency,
}


def _measure_ac(requirement: CircuitRequirement, spec: CircuitSpec, waves: Waveforms, y: Array, at: float) -> float:
    driven = [c.ac for c in spec.components if isinstance(c, VoltageSource) and c.ac]
    amplitude = abs(driven[0]) if len(driven) == 1 else 1.0  # with several sources the response is absolute
    decades = np.log10(waves.axis)
    with np.errstate(divide="ignore"):
        gain = 20 * np.log10(np.abs(y) / amplitude)
    if requirement.measure == "gain_db":
        return _at(decades, gain, float(np.log10(at)))
    if requirement.measure == "phase_deg":
        return _at(decades, np.degrees(np.unwrap(np.angle(y))), float(np.log10(at)))
    half = gain[0] - 10 * np.log10(2)
    return float(10 ** _crossing(decades, gain, float(half)))


def measure(requirement: CircuitRequirement, spec: CircuitSpec, waves: Waveforms | None) -> Requirement:
    """The measured value of a requirement beside its bounds. One that cannot be measured has no value and fails."""
    value: float | None = None
    try:
        if waves is not None:
            y, at = _signal(requirement, spec, waves), number(requirement.at)
            if requirement.analysis == "op":
                value = float(y[0])
            elif requirement.analysis == "ac":
                value = _measure_ac(requirement, spec, waves, y, at or 0.0)
            elif requirement.measure == "value":
                value = _at(waves.axis, y, at or 0.0)
            else:
                value = _MEASURED[requirement.measure](waves.axis, y)
    except (RawError, ValueError, IndexError, ZeroDivisionError) as exc:
        logger.info("Continuum: requirement %s was not measured: %s", requirement.name, exc)
    if value is not None and not np.isfinite(value):
        value = None
    return Requirement(name=requirement.name, value=value, unit=_shown_unit(requirement),
                       minimum=number(requirement.minimum), maximum=number(requirement.maximum))


def _shown_unit(requirement: CircuitRequirement) -> str:
    return requirement.unit or {"gain_db": "dB", "phase_deg": "deg", "overshoot_pct": "%"}.get(requirement.measure, "")


# =============================================================================
# The study


def run_circuit(spec: CircuitSpec, runner: SolverRunner | None = None, *, title: str = "") -> ContinuumResult:
    """Simulate and verify a circuit. It is verified only when it is sound and every requirement holds."""
    runner = runner if runner is not None else default_runner()
    run_id, keep = store.new_run()
    (keep / "spec.json").write_text(spec.model_dump_json(indent=1), encoding="utf-8")
    base: dict[str, Any] = {"kind": "circuit", "run_id": run_id, "title": title, "wanted_seal": "solver_converged"}
    cases: dict[str, bytes] = {"op": netlist(spec, None), **{a.kind: netlist(spec, a) for a in spec.analyses}}
    job = SolverJob(
        program="The circuit simulator (ngspice)",
        steps=tuple(
            Step(name, ("ngspice", "-b", "-r", f"{name}.raw", "-o", f"{name}.txt", f"{name}.cir"), may_fail=True)
            for name in cases
        ),
        files={f"{name}.cir": text for name, text in cases.items()},
        outputs=("*.cir", "*.raw", "*.txt"),
    )
    run = runner.run(job, keep)
    if run.status == "solver_unavailable":
        return conclude(base, unavailable("circuit", run.error or ""), run, keep)
    waves: dict[str, Waveforms] = {}
    errors: list[str] = []
    failures: list[str] = []
    for name in cases:
        found = read_log(run.text(f"{name}.txt") + "\n" + run.text(f"{name}.log"))
        errors += [f"{name}: {e}" for e in found[0]]
        failures += [f"{name}: {f}" for f in found[1]]
        path = run.files.get(f"{name}.raw")
        try:
            if path is None:
                raise RawError("there is no result")
            waves[name] = read_raw(path)
        except RawError as exc:
            errors.append(f"{name}: {exc}")
    sums = [w for name, w in waves.items() if name != "ac"]
    requirements = [measure(r, spec, waves.get(r.analysis)) for r in spec.requirements]
    balance = current_error(spec, sums) if sums else None
    report = PhysicalReport(domain="circuit", checks=verify_circuit(
        exit_codes=[run.exit_code(name) for name in cases],
        errors=errors,
        warnings=failures,
        values=[float(np.abs(v).max()) for w in waves.values() for v in w.vectors.values()],
        operating_point="op" in waves and len(waves["op"].axis) == 1,
        current_error=balance,
        balance_tolerance=spec.balance_tolerance,
    ))
    solver = SolverSummary(
        converged="solver_converged" in report.seals,
        conservation_error_pct=balance * 100 if balance is not None else None,
        values={f"{r.name}[{r.unit}]" if r.unit else r.name: r.value for r in requirements if r.value is not None},
    )
    notes = [f"Simulated at {spec.temperature_c:g} degrees Celsius with simple device models: no temperature or tolerance "
             "spread."]
    if any(c.kind == "opamp" for c in spec.components):
        notes.append("The op-amps are ideal at their output: no supply rails, slew rate or offset.")
    if any(c.kind in ("diode", "bipolar", "mosfet") for c in spec.components):
        notes.append("The semiconductors have no capacitance of their own, so fast switching is faster than in reality.")
    return conclude(base, report, run, keep, requirements=requirements, solver=solver, notes=notes)


__all__ = ["RawError", "Waveforms", "current_error", "measure", "read_log", "read_raw", "run_circuit"]
