"""Typed circuits: components, sources, analyses and requirements, and the netlist made from them.

The language model describes components; it never writes netlist text. ngspice netlists can read and write files and
start programs (.include, .control, shell), so nothing the model writes reaches one: names match a strict pattern and
get a prefix, values are numbers in SI, and only the statements below exist.

A device model has no charge storage of its own (junction or gate capacitance). Such a capacitance is a capacitor of the
circuit, which is also what lets the current balance at every node be checked in a transient.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .models import Name, Spec
from .units import (
    Angle,
    Capacitance,
    Conductance,
    Current,
    Frequency,
    Inductance,
    PositiveLength,
    PositiveTime,
    Resistance,
    Time,
    Voltage,
    to_si,
)

GROUND = ("0", "gnd")
Node = Annotated[str, Field(pattern=r"^(0|[A-Za-z][A-Za-z0-9_]{0,29})$")]
Positive = Annotated[float, Field(gt=0)]


class _Component(Spec):
    name: Name


class Resistor(_Component):
    kind: Literal["resistor"]
    nodes: tuple[Node, Node]
    value: Resistance


class Capacitor(_Component):
    kind: Literal["capacitor"]
    nodes: tuple[Node, Node]
    value: Capacitance


class Inductor(_Component):
    kind: Literal["inductor"]
    nodes: tuple[Node, Node]
    value: Inductance


class VoltageStep(Spec):
    """From `low` to `high` at `delay`; with a width and a period, a pulse train."""

    kind: Literal["pulse"]
    low: Voltage = 0.0
    high: Voltage
    delay: Time = 0.0
    rise: PositiveTime = 1e-9
    fall: PositiveTime = 1e-9
    width: PositiveTime | None = None
    period: PositiveTime | None = None

    @model_validator(mode="after")
    def _repeats(self) -> VoltageStep:
        if (self.width is None) != (self.period is None):
            raise ValueError("a repeated pulse needs both a width and a period")
        if self.width is not None and self.period is not None and self.rise + self.width + self.fall > self.period:
            raise ValueError("the pulse is longer than its period")
        return self


class VoltageSine(Spec):
    kind: Literal["sine"]
    offset: Voltage = 0.0
    amplitude: Voltage
    frequency: Frequency


class VoltageSource(_Component):
    """nodes: (positive, negative). `dc` is its value at the operating point; `ac` the amplitude of an AC analysis."""

    kind: Literal["voltage_source"]
    nodes: tuple[Node, Node]
    dc: Voltage = 0.0
    ac: Voltage | None = None
    ac_phase: Angle = 0.0
    waveform: Annotated[VoltageStep | VoltageSine, Field(discriminator="kind")] | None = None


class CurrentSource(_Component):
    """The current flows from the first node through the source to the second."""

    kind: Literal["current_source"]
    nodes: tuple[Node, Node]
    dc: Current


class Diode(_Component):
    """nodes: (anode, cathode)."""

    kind: Literal["diode"]
    nodes: tuple[Node, Node]
    saturation_current: Current = 1e-14
    emission: float = Field(default=1.0, ge=0.5, le=10)
    series_resistance: Resistance | None = None
    breakdown_voltage: Voltage | None = None


class Bipolar(_Component):
    """nodes: (collector, base, emitter)."""

    kind: Literal["bipolar"]
    polarity: Literal["npn", "pnp"]
    nodes: tuple[Node, Node, Node]
    saturation_current: Current = 1e-15
    gain: Positive = 100.0
    early_voltage: Voltage | None = None


class Mosfet(_Component):
    """nodes: (drain, gate, source); the body is tied to the source. The square-law (level 1) model."""

    kind: Literal["mosfet"]
    polarity: Literal["nmos", "pmos"]
    nodes: tuple[Node, Node, Node]
    threshold: Voltage
    transconductance: float = Field(gt=0, description="KP in A/V^2")
    width: PositiveLength
    length: PositiveLength
    channel_modulation: float = Field(default=0.0, ge=0, lt=1, description="lambda in 1/V")


class OpAmp(_Component):
    """nodes: (non-inverting input, inverting input, output). Ideal inputs and output, one pole when a gain-bandwidth
    product is given. Its supply is not modelled, so the output does not saturate."""

    kind: Literal["opamp"]
    nodes: tuple[Node, Node, Node]
    gain: float = Field(default=1e5, gt=1, le=1e9)
    gain_bandwidth: Frequency | None = None


class Transconductance(_Component):
    """A current of gm times v(c, d) from the first node through the source to the second. nodes: (a, b, c, d)."""

    kind: Literal["transconductance"]
    nodes: tuple[Node, Node, Node, Node]
    value: Conductance


Component = Annotated[
    Resistor | Capacitor | Inductor | VoltageSource | CurrentSource | Diode | Bipolar | Mosfet | OpAmp | Transconductance,
    Field(discriminator="kind"),
]
_PREFIX = {
    "resistor": "r", "capacitor": "c", "inductor": "l", "voltage_source": "v", "current_source": "i", "diode": "d",
    "bipolar": "q", "mosfet": "m", "opamp": "e", "transconductance": "g",
}

# =============================================================================
# Analyses


class DcSweep(Spec):
    kind: Literal["dc"]
    source: Name
    start: Voltage
    stop: Voltage
    points: int = Field(default=101, ge=3, le=5000)


class AcSweep(Spec):
    kind: Literal["ac"]
    start: Frequency
    stop: Frequency
    points_per_decade: int = Field(default=50, ge=5, le=1000)


class Transient(Spec):
    """`max_step` limits the solver's step; without it, a two-thousandth of `stop`."""

    kind: Literal["tran"]
    stop: PositiveTime
    max_step: PositiveTime | None = None

    @property
    def step(self) -> float:
        return self.max_step if self.max_step is not None else self.stop / 2000


AnalysisKind = Literal["op", "dc", "ac", "tran"]

# =============================================================================
# Requirements


class VoltageSignal(Spec):
    """The voltage at a node, against ground or another node."""

    kind: Literal["voltage"]
    node: Node
    reference: Node = "0"


class CurrentSignal(Spec):
    """The current into a component's first terminal (for a transistor, the collector or drain; for an op-amp, its
    output)."""

    kind: Literal["current"]
    component: Name


Measure = Literal[
    "value", "final_value", "maximum", "minimum", "average", "peak_to_peak", "rise_time", "settling_time", "overshoot_pct",
    "frequency", "gain_db", "phase_deg", "bandwidth",
]
_MEASURES: dict[AnalysisKind, tuple[Measure, ...]] = {
    "op": ("value",),
    "dc": ("value", "maximum", "minimum"),
    "ac": ("gain_db", "phase_deg", "bandwidth"),
    "tran": ("value", "final_value", "maximum", "minimum", "average", "peak_to_peak", "rise_time", "settling_time",
             "overshoot_pct", "frequency"),
}
_UNITS: dict[Measure, str] = {
    "rise_time": "s", "settling_time": "s", "overshoot_pct": "", "frequency": "Hz", "gain_db": "", "phase_deg": "",
    "bandwidth": "Hz",
}


def number(value: float | str | None) -> float | None:
    """The number of a requirement's bound or place, which is in SI already."""
    return float(value.split()[0]) if isinstance(value, str) else value


class CircuitRequirement(Spec):
    """One thing the circuit must do: a measured quantity between `minimum` and `maximum` (at least one of them).

    `at` is where a value is read: a voltage for a dc sweep, a time for tran, a frequency for ac. A bound has the unit of
    its quantity ("2.5 V", "10 us", "1 kHz"); gain_db, phase_deg and overshoot_pct are plain numbers.
    """

    name: Name
    analysis: AnalysisKind
    signal: Annotated[VoltageSignal | CurrentSignal, Field(discriminator="kind")]
    measure: Measure
    at: float | str | None = None
    minimum: float | str | None = None
    maximum: float | str | None = None

    @property
    def unit(self) -> str:
        return _UNITS.get(self.measure, "V" if self.signal.kind == "voltage" else "A")

    @model_validator(mode="after")
    def _checked(self) -> CircuitRequirement:
        if self.measure not in _MEASURES[self.analysis]:
            raise ValueError(f"{self.measure!r} cannot be measured in a {self.analysis} analysis; it has "
                             f"{', '.join(_MEASURES[self.analysis])}")
        placed = self.measure in ("gain_db", "phase_deg") or (self.measure == "value" and self.analysis != "op")
        if placed != (self.at is not None):
            raise ValueError(f"{self.measure!r} in a {self.analysis} analysis {'needs' if placed else 'has no'} `at`")
        if self.minimum is None and self.maximum is None:
            raise ValueError("a requirement needs a minimum or a maximum")
        where = {"dc": "V", "tran": "s", "ac": "Hz"}.get(self.analysis, "")
        self.at, self.minimum, self.maximum = (
            None if v is None else self._number(v, u)
            for v, u in ((self.at, where), (self.minimum, self.unit), (self.maximum, self.unit))
        )
        low, high = number(self.minimum), number(self.maximum)
        if low is not None and high is not None and low > high:
            raise ValueError("the minimum is above the maximum")
        return self

    @staticmethod
    def _number(value: float | str, unit: str) -> float | str:
        """A quantity in SI. One with a unit stays text ("0.0025 V"), so that a stored spec reads back the same."""
        if not unit:
            if isinstance(value, str):
                raise ValueError(f"{value!r} must be a plain number")
            return float(value)
        return f"{to_si(value, unit)!r} {unit}"


class CircuitSpec(Spec):
    """A circuit, what to simulate, and what it must achieve. The operating point is always solved."""

    components: list[Component] = Field(min_length=2, max_length=200)
    analyses: list[Annotated[DcSweep | AcSweep | Transient, Field(discriminator="kind")]] = Field(
        default_factory=list, max_length=3)
    requirements: list[CircuitRequirement] = Field(min_length=1, max_length=40)
    temperature_c: float = Field(default=27.0, ge=-100, le=300)
    balance_tolerance: float = Field(default=1e-4, gt=0, le=1e-3)

    def component(self, name: str) -> Component:
        return next(c for c in self.components if c.name.lower() == name.lower())

    @model_validator(mode="after")
    def _consistent(self) -> CircuitSpec:
        names = [c.name.lower() for c in self.components]  # ngspice ignores the case of names
        if len(set(names)) != len(names):
            raise ValueError("two components have the same name (upper and lower case are the same)")
        used: dict[str, int] = {}
        for c in self.components:
            for n in c.nodes:
                used[node(n)] = used.get(node(n), 0) + 1
            if isinstance(c, (VoltageSource, Inductor)) and node(c.nodes[0]) == node(c.nodes[1]):
                raise ValueError(f"both ends of {c.name!r} are on the same node")
        if "0" not in used:
            raise ValueError("no component is connected to ground (node '0' or 'gnd')")
        loose = sorted(n.removeprefix("n_") for n, count in used.items() if count < 2)
        if loose:
            raise ValueError(f"only one terminal is connected to: {', '.join(loose)}")
        kinds = [a.kind for a in self.analyses]
        if len(set(kinds)) != len(kinds):
            raise ValueError("an analysis is there twice")
        self._check_analyses()
        labels = [r.name for r in self.requirements]
        if len(set(labels)) != len(labels):
            raise ValueError("two requirements have the same name")
        for r in self.requirements:
            if r.analysis != "op" and r.analysis not in kinds:
                raise ValueError(f"requirement {r.name!r} reads a {r.analysis} analysis, which is not listed")
            if isinstance(r.signal, VoltageSignal):
                missing = [n for n in (r.signal.node, r.signal.reference) if node(n) not in used]
                if missing:
                    raise ValueError(f"requirement {r.name!r} reads a node that does not exist: {missing[0]}")
            else:
                found = next((c for c in self.components if c.name.lower() == r.signal.component.lower()), None)
                if found is None:
                    raise ValueError(f"requirement {r.name!r} reads a component that does not exist: {r.signal.component}")
                if r.analysis == "ac" and found.kind not in ("voltage_source", "inductor", "opamp"):
                    raise ValueError("an ac analysis has the currents of voltage sources, inductors and op-amps only")
        return self

    def _check_analyses(self) -> None:
        for a in self.analyses:
            if isinstance(a, DcSweep):
                if not any(c.kind == "voltage_source" and c.name.lower() == a.source.lower() for c in self.components):
                    raise ValueError(f"the dc sweep needs a voltage source; there is none named {a.source!r}")
                if a.start >= a.stop:
                    raise ValueError("the dc sweep must go from a lower to a higher voltage")
            elif isinstance(a, AcSweep):
                if a.start >= a.stop:
                    raise ValueError("the ac sweep must go from a lower to a higher frequency")
                if not any(isinstance(c, VoltageSource) and c.ac for c in self.components):
                    raise ValueError("an ac analysis needs a voltage source with an ac amplitude")
            elif a.stop / a.step > 200_000:
                raise ValueError("the transient has more than 200,000 steps; choose a larger max_step")


# =============================================================================
# The netlist


def node(name: str) -> str:
    """A node's name in the netlist. The prefix keeps it apart from ngspice's own words."""
    return "0" if name.lower() in GROUND else f"n_{name.lower()}"


def element(component: Component) -> str:
    """A component's name in the netlist."""
    return f"{_PREFIX[component.kind]}_{component.name.lower()}"


def terminals(component: Component) -> list[tuple[str, str]]:
    """(node, the saved current that flows from it into the component) for every terminal that carries one."""
    name, on = element(component), [node(n) for n in component.nodes]
    if component.kind == "bipolar":
        return [(on[0], f"i(@{name}[ic])"), (on[1], f"i(@{name}[ib])"), (on[2], f"i(@{name}[ie])")]
    if component.kind == "mosfet":
        # The body is on the source node.
        return [(on[0], f"i(@{name}[id])"), (on[1], f"i(@{name}[ig])"), (on[2], f"i(@{name}[is])"),
                (on[2], f"i(@{name}[ib])")]
    if component.kind == "opamp":  # its output stage stands between the output and ground
        return [(on[2], f"i({name})"), ("0", f"-i({name})")]
    current = {"voltage_source": f"i({name})", "inductor": f"i({name})", "current_source": f"i(@{name}[current])",
               "diode": f"i(@{name}[id])"}.get(component.kind, f"i(@{name}[i])")
    return [(on[0], current), (on[1], f"-{current}")]


def _lines(c: Component) -> list[str]:
    name, on = element(c), " ".join(node(n) for n in c.nodes)
    if isinstance(c, (Resistor, Capacitor, Inductor)):
        return [f"{name} {on} {c.value!r}"]
    if isinstance(c, VoltageSource):
        text = f"{name} {on} dc {c.dc!r}"
        if c.ac is not None:
            text += f" ac {c.ac!r} {c.ac_phase!r}"
        w = c.waveform
        if isinstance(w, VoltageSine):
            text += f" sin({w.offset!r} {w.amplitude!r} {w.frequency!r})"
        elif isinstance(w, VoltageStep):
            text += f" pulse({w.low!r} {w.high!r} {w.delay!r} {w.rise!r} {w.fall!r}"
            text += f" {w.width!r} {w.period!r})" if w.width is not None else " 1e9 2e9)"
        return [text]
    if isinstance(c, CurrentSource):
        return [f"{name} {on} dc {c.dc!r}"]
    if isinstance(c, Diode):
        extra = f" rs={c.series_resistance!r}" if c.series_resistance is not None else ""
        extra += f" bv={abs(c.breakdown_voltage)!r}" if c.breakdown_voltage else ""
        return [f"{name} {on} x{name}", f".model x{name} d(is={c.saturation_current!r} n={c.emission!r}{extra})"]
    if isinstance(c, Bipolar):
        extra = f" vaf={abs(c.early_voltage)!r}" if c.early_voltage else ""
        return [f"{name} {on} x{name}", f".model x{name} {c.polarity}(is={c.saturation_current!r} bf={c.gain!r}{extra})"]
    if isinstance(c, Mosfet):
        source = node(c.nodes[2])
        return [f"{name} {on} {source} x{name} w={c.width!r} l={c.length!r}",
                f".model x{name} {c.polarity}(level=1 vto={c.threshold!r} kp={c.transconductance!r} "
                f"lambda={c.channel_modulation!r})"]
    plus, minus, out = (node(n) for n in c.nodes[:3])
    if isinstance(c, OpAmp):
        if c.gain_bandwidth is None:
            return [f"{name} {out} 0 {plus} {minus} {c.gain!r}"]
        # gm into R (the gain) in parallel with C (the pole), then a buffer.
        inner, gm = f"x_{name}", 1e-3
        return [f"g{inner} 0 {inner} {plus} {minus} {gm!r}", f"r{inner} {inner} 0 {c.gain / gm!r}",
                f"c{inner} {inner} 0 {gm / (2 * math.pi * c.gain_bandwidth)!r}", f"{name} {out} 0 {inner} 0 1.0"]
    return [f"{name} {on} {c.value!r}"]


def statement(analysis: DcSweep | AcSweep | Transient | None) -> str:
    if analysis is None:
        return ".op"
    if isinstance(analysis, DcSweep):
        step = (analysis.stop - analysis.start) / (analysis.points - 1)
        return f".dc v_{analysis.source.lower()} {analysis.start!r} {analysis.stop!r} {step!r}"
    if isinstance(analysis, AcSweep):
        return f".ac dec {analysis.points_per_decade} {analysis.start!r} {analysis.stop!r}"
    return f".tran {analysis.step!r} {analysis.stop!r} 0 {analysis.step!r}"


def netlist(spec: CircuitSpec, analysis: DcSweep | AcSweep | Transient | None) -> bytes:
    """The circuit with one analysis."""
    lines = ["Tribos circuit, SI units"]
    for component in spec.components:
        lines += _lines(component)
    lines += [f".options savecurrents filetype=ascii reltol=1e-5 temp={spec.temperature_c!r}", ".save all",
              statement(analysis), ".end", ""]
    return "\n".join(lines).encode()


__all__ = ["AcSweep", "CircuitRequirement", "CircuitSpec", "Component", "CurrentSignal", "DcSweep", "Transient",
           "VoltageSignal", "element", "netlist", "node", "number",
           "terminals"]
