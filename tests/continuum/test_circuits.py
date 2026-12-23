"""Circuits: the typed netlist, the measurements and the verdict (circuits.py, ngspice.py)."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from tests.continuum.fakes import FakeRunner, Files
from tribos.continuum import store
from tribos.continuum.circuits import CircuitSpec, netlist
from tribos.continuum.ngspice import RawError, read_log, read_raw, run_circuit
from tribos.continuum.runner import SolverJob, SolverRun, SolverRunner, UnavailableRunner
from tribos.verify.physical import PhysicalReport, Requirement, circuit_passes, meets_seal

R, C = 1e3, 100e-9


@pytest.fixture(autouse=True)
def _store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path / "runs"))
    yield


def _v(node: str) -> dict[str, Any]:
    return {"kind": "voltage", "node": node}


def low_pass(**changes: Any) -> dict[str, Any]:
    """1 kohm and 100 nF: a time constant of 0.1 ms and a bandwidth of 1.59 kHz."""
    return {
        "components": [
            {"kind": "voltage_source", "name": "vin", "nodes": ["in", "0"], "ac": "1 V",
             "waveform": {"kind": "pulse", "high": "5 V"}},
            {"kind": "resistor", "name": "r1", "nodes": ["in", "out"], "value": "1 kohm"},
            {"kind": "capacitor", "name": "c1", "nodes": ["out", "gnd"], "value": "100 nF"},
        ],
        "analyses": [{"kind": "ac", "start": "10 Hz", "stop": "100 kHz"}, {"kind": "tran", "stop": "1 ms"}],
        "requirements": [
            {"name": "bandwidth", "analysis": "ac", "signal": _v("out"), "measure": "bandwidth",
             "minimum": "1.58 kHz", "maximum": "1.60 kHz"},
            {"name": "rise", "analysis": "tran", "signal": _v("out"), "measure": "rise_time",
             "minimum": "0.218 ms", "maximum": "0.221 ms"},
        ],
        **changes,
    }


def raw(vectors: dict[str, np.ndarray], *, cut: int = 0) -> bytes:
    """An ASCII raw file as ngspice writes it."""
    names, columns = list(vectors), [np.atleast_1d(v) for v in vectors.values()]
    complex_ = any(np.iscomplexobj(c) for c in columns)
    lines = ["Title: x", "Plotname: x", f"Flags: {'complex' if complex_ else 'real'}", f"No. Variables: {len(names)}",
             f"No. Points: {len(columns[0])}       ", "Variables:", *(f"\t{i}\t{n}\tvoltage" for i, n in enumerate(names)),
             "Values:"]
    for i in range(len(columns[0])):
        for j, column in enumerate(columns):
            v = column[i]
            text = f"{v.real:.15e},{v.imag:.15e}" if np.iscomplexobj(column) else f"{v:.15e}"
            lines.append((f"{i}\t\t" if j == 0 else "\t") + text)
    return "\r\n".join(lines[: len(lines) - cut]).encode()


def low_pass_answer(job: SolverJob) -> Files:
    """The exact solution of the low pass."""
    t = np.linspace(0, 1e-3, 2001)
    out = 5 * (1 - np.exp(-t / (R * C)))
    source = np.where(t > 0, 5.0, 0.0)
    f = np.logspace(1, 5, 201)
    response = 1 / (1 + 2j * np.pi * f * R * C)
    current = (source - out) / R
    zero = np.zeros(1)

    def table(axis: dict[str, np.ndarray], vin: np.ndarray, vout: np.ndarray, i: np.ndarray) -> bytes:
        return raw({**axis, "v(n_in)": vin, "v(n_out)": vout, "i(v_vin)": -i, "i(@r_r1[i])": i, "i(@c_c1[i])": i})

    logs = {f"{s.name}.txt": b"No. of Data Rows : 1\n" for s in job.steps}
    return {**logs, "op.raw": table({}, zero, zero, zero), "tran.raw": table({"time": t}, source, out, current),
            "ac.raw": table({"frequency": f + 0j}, np.ones(201) + 0j, response, np.zeros(201))}


def _run(spec: dict[str, Any], runner: SolverRunner) -> Any:
    return run_circuit(CircuitSpec.model_validate(spec), runner)


def test_a_low_pass_is_measured_and_verified() -> None:
    runner = FakeRunner(low_pass_answer)
    result = _run(low_pass(), runner)
    assert result.status == "verified", result.message
    assert result.seals == ["solver_converged"] and result.solver.conservation_error_pct < 1e-9
    values = {r.name: r.value for r in result.requirements}
    assert values["bandwidth"] == pytest.approx(1 / (2 * np.pi * R * C), rel=2e-3)
    assert values["rise"] == pytest.approx(np.log(9) * R * C, rel=1e-3)
    assert store.load(result.run_id) == result
    assert [s.name for s in runner.jobs[0].steps] == ["op", "ac", "tran"]
    assert "geometry_valid" not in result.seals and not meets_seal(result.report, "mesh_independent")[0]


@pytest.mark.parametrize(
    ("measure", "changes", "expected"),
    [
        ("final_value", {}, 5 * (1 - np.exp(-10))), ("maximum", {}, 5 * (1 - np.exp(-10))), ("minimum", {}, 0.0),
        ("value", {"at": "0.1 ms"}, 5 * (1 - np.exp(-1))), ("average", {}, 5 * (1 - 0.1 * (1 - np.exp(-10)))),
        ("overshoot_pct", {}, 0.0), ("settling_time", {}, np.log(50) * R * C), ("value", {"at": "2 ms"}, None),
        ("frequency", {}, None),
    ],
)
def test_measures_of_a_transient(measure: str, changes: dict[str, Any], expected: float | None) -> None:
    unit = {"overshoot_pct": 1e6, "settling_time": "1 s", "frequency": "1 GHz"}.get(measure, "100 V")
    wanted = {"name": "m", "analysis": "tran", "signal": _v("out"), "measure": measure, "maximum": unit, **changes}
    found = _run(low_pass(requirements=[wanted]), FakeRunner(low_pass_answer)).requirements[0]
    assert found.value == (None if expected is None else pytest.approx(expected, rel=6e-3, abs=1e-9))
    assert found.passed is (expected is not None)


@pytest.mark.parametrize(("measure", "expected"), [("gain_db", -3.0103), ("phase_deg", -45.0)])
def test_measures_of_an_ac_sweep(measure: str, expected: float) -> None:
    wanted = {"name": "m", "analysis": "ac", "signal": _v("out"), "measure": measure, "at": f"{1 / (2 * np.pi * R * C)} Hz",
              "maximum": 0}
    assert _run(low_pass(requirements=[wanted]), FakeRunner(low_pass_answer)).requirements[0].value == pytest.approx(
        expected, abs=0.02)


def test_one_requirement_that_fails_fails_the_circuit() -> None:
    spec = low_pass()
    spec["requirements"].append(
        {"name": "fast", "analysis": "tran", "signal": _v("out"), "measure": "rise_time", "maximum": "1 us"})
    result = _run(spec, FakeRunner(low_pass_answer))
    assert result.status == "not_verified" and result.message.startswith("fast: 0.0002197 s, required at most 1e-06 s")
    assert result.seals == ["solver_converged"]  # the simulation itself is sound


# =============================================================================
# Failures


Spoil = Callable[[Files], Any]


def _edit(name: str, change: Callable[[bytes], bytes]) -> Spoil:
    def spoil(files: Files) -> None:
        files[name] = change(files[name])

    return spoil


@pytest.mark.parametrize(
    ("spoil", "check"),
    [
        (_edit("op.txt", lambda d: b"Warning: singular matrix:  check node n_out\n"), "warnings"),
        (_edit("tran.txt", lambda d: b"doAnalyses: TRAN:  Timestep too small; time = 1e-9\n"), "warnings"),
        (_edit("ac.txt", lambda d: b"Error: unknown subckt: x1 a 0\n    Simulation interrupted due to error!\n"), "solver_exit"),
        (lambda f: f.pop("tran.raw"), "solver_exit"),
        (_edit("tran.raw", lambda d: d[: len(d) // 2]), "solver_exit"),
        (_edit("tran.raw", lambda d: d.replace(b"\t5.000000000000000e+00", b"\tnan", 1)), "bad_values"),
        (lambda f: f.pop("op.raw"), "operating_point"),
        (_edit("op.raw", lambda d: raw({n: np.full(1, v) for n, v in {
            "v(n_in)": 1.0, "v(n_out)": 0.5, "i(v_vin)": -1e-3, "i(@r_r1[i])": 1e-3, "i(@c_c1[i])": 0.9e-3}.items()})),
         "current_balance"),
        (_edit("op.raw", lambda d: raw({"v(n_in)": np.zeros(1), "v(n_out)": np.zeros(1)})), "current_balance"),
    ],
)
def test_each_fault_of_a_simulation_is_caught(spoil: Spoil, check: str) -> None:
    def answer(job: SolverJob) -> Files:
        files = low_pass_answer(job)
        spoil(files)
        return files

    result = _run(low_pass(), FakeRunner(answer))
    report = PhysicalReport.model_validate(result.report)
    assert check in [c.name for c in report.checks if not c.passed]
    assert result.status == "not_verified" and result.seals == [] and not result.solver.converged


def test_an_exit_code_other_than_zero_fails() -> None:
    result = _run(low_pass(), FakeRunner(low_pass_answer, exit_code=1))
    assert result.seals == [] and "solver_exit" in result.message


def test_a_missing_simulator_is_said() -> None:
    result = _run(low_pass(), UnavailableRunner("no container engine"))
    assert result.status == "solver_unavailable" and result.requirements == [] and result.solver is None
    stopped = SolverRun("timeout", "op passed its time limit", steps=[{"name": "op", "exit": 124}])
    assert _run(low_pass(), FakeRunner(lambda job: stopped)).status == "failed"


def test_the_verdict_is_a_conjunction() -> None:
    good = _run(low_pass(), FakeRunner(low_pass_answer))
    report = PhysicalReport.model_validate(good.report)
    holds, fails = Requirement(name="a", value=1, minimum=0), Requirement(name="b", value=2, maximum=1)
    assert circuit_passes(report, [holds]) == (True, "")
    assert not circuit_passes(report, [holds, fails])[0]
    assert not circuit_passes(report, [])[0]
    assert not circuit_passes(PhysicalReport(domain="circuit"), [holds])[0]
    for unknown in (Requirement(name="c", value=None, minimum=0), Requirement(name="c", value=float("nan"), minimum=0),
                    Requirement(name="c", value=1)):
        assert not circuit_passes(report, [holds, unknown])[0]
    assert not Requirement.model_validate({"name": "b", "value": 2, "maximum": 1, "passed": True}).passed


def test_the_log_is_read_without_false_alarms() -> None:
    assert read_log("Note: No compatibility mode selected!\nTrying gmin = 1E-3 Note: One successful gmin step\n") == ([], [])
    assert read_log("Warning: singular matrix: check node a\n" * 3) == ([], ["Warning: singular matrix: check node a"])


def test_a_raw_file_of_the_wrong_shape_is_refused(tmp_path: Path) -> None:
    good = raw({"time": np.arange(3.0), "v(n_a)": np.arange(3.0)})
    for data in (b"", b"Title: x", raw({"v(n_a)": np.zeros(3)}, cut=1), good.replace(b"No. Points: 3", b"No. Points: 4"),
                 good.replace(b"1.000000000000000e+00", b"xyz")):
        (tmp_path / "a.raw").write_bytes(data)
        with pytest.raises(RawError):
            read_raw(tmp_path / "a.raw")


# =============================================================================
# The spec and the netlist


def _changed(**component: Any) -> dict[str, Any]:
    spec = copy.deepcopy(low_pass())
    spec["components"][1].update(component)
    return spec


def _required(**changes: Any) -> dict[str, Any]:
    return low_pass(requirements=[{**low_pass()["requirements"][1], **changes}])


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        (_changed(value="1 kF"), "ohm"), (_changed(value=1000), "unit"), (_changed(value="-1 ohm"), "positive"),
        (_changed(name="r1\n.control"), "pattern"), (_changed(nodes=["in", "out;shell"]), "pattern"),
        (_changed(name="C1"), "same name"), (_changed(nodes=["in", "nowhere"]), "only one terminal"),
        (_changed(model="x"), "Extra inputs"), (low_pass(requirements=[]), "at least 1"),
        (low_pass(analyses=[]), "not listed"), (low_pass(analyses=[{"kind": "tran", "stop": "1 s", "max_step": "1 us"}]),
                                                "200,000 steps"),
        (low_pass(analyses=[{"kind": "dc", "source": "r1", "start": "0 V", "stop": "1 V"}]), "voltage source"),
        (_required(signal=_v("nope")), "does not exist"), (_required(minimum=None, maximum=None), "minimum or a maximum"),
        (_required(minimum="1 ms", maximum="0.9 ms"), "above"), (_required(minimum="999 us", maximum="1001 us", at="1 s"),
                                                                 "has no `at`"),
        (_required(measure="gain_db"), "cannot be measured"), (_required(minimum="1 V"), "convert"),
        (_required(analysis="ac", signal={"kind": "current", "component": "r1"}, measure="bandwidth", minimum="1 Hz",
                   maximum=None), "currents of voltage sources"),
    ],
)
def test_a_wrong_circuit_is_refused_with_the_reason(spec: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        CircuitSpec.model_validate(spec)


def test_a_stored_circuit_reads_back_the_same() -> None:
    spec = CircuitSpec.model_validate(_required(minimum="999 us", maximum="1001 us"))
    assert CircuitSpec.model_validate(spec.model_dump(mode="json")) == spec
    assert netlist(CircuitSpec.model_validate(spec.model_dump()), None) == netlist(spec, None)


def test_a_circuit_without_ground_is_refused() -> None:
    spec = low_pass()
    spec["components"][0]["nodes"] = spec["components"][2]["nodes"] = ["in", "x"]
    with pytest.raises(ValidationError, match="ground"):
        CircuitSpec.model_validate(spec)


def test_the_netlist_has_only_our_statements() -> None:
    spec = CircuitSpec.model_validate(low_pass())
    text = netlist(spec, spec.analyses[1]).decode()
    lines = text.splitlines()
    assert lines[1] == "v_vin n_in 0 dc 0.0 ac 1.0 0.0 pulse(0.0 5.0 0.0 1e-09 1e-09 1e9 2e9)"
    assert lines[2] == "r_r1 n_in n_out 1000.0"
    assert [line.split()[0] for line in lines if line.startswith(".")] == [".options", ".save", ".tran", ".end"]
