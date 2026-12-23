"""Circuits in the real ngspice."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.continuum.test_circuits import low_pass
from tribos.continuum.circuits import CircuitSpec
from tribos.continuum.ngspice import run_circuit
from tribos.continuum.runner import SolverRunner

pytestmark = pytest.mark.integration


def _c(kind: str, name: str, *nodes: str, **values: Any) -> dict[str, Any]:
    return {"kind": kind, "name": name, "nodes": nodes, **values}


def _need(name: str, analysis: str, measure: str, signal: Any, **bounds: Any) -> dict[str, Any]:
    signal = {"kind": "voltage", "node": signal} if isinstance(signal, str) else signal
    return {"name": name, "analysis": analysis, "measure": measure, "signal": signal, **bounds}


AMPLIFIER = {
    "components": [
        _c("voltage_source", "vcc", "vcc", "0", dc="12 V"),
        _c("voltage_source", "sig", "s", "0", ac="1 mV", waveform={"kind": "sine", "amplitude": "1 mV", "frequency": "1 kHz"}),
        _c("capacitor", "cin", "s", "b", value="10 uF"), _c("resistor", "r1", "vcc", "b", value="47 kohm"),
        _c("resistor", "r2", "b", "0", value="10 kohm"), _c("resistor", "rc", "vcc", "c", value="4.7 kohm"),
        _c("resistor", "re", "e", "0", value="1 kohm"), _c("bipolar", "q1", "c", "b", "e", polarity="npn"),
    ],
    "analyses": [{"kind": "ac", "start": "10 Hz", "stop": "100 kHz"}, {"kind": "tran", "stop": "5 ms"}],
    "requirements": [
        _need("gain", "ac", "gain_db", "c", at="1 kHz", minimum=12.5, maximum=13.5),
        _need("frequency", "tran", "frequency", "c", minimum="999 Hz", maximum="1001 Hz"),
        _need("collector", "op", "value", {"kind": "current", "component": "q1"}, minimum="1 mA", maximum="1.5 mA"),
    ],
}
# Every kind of component, so that the sign of each current is tested by the balance.
EVERYTHING = {
    "components": [
        _c("voltage_source", "v", "in", "0", dc="0.1 V", ac="1 V"), _c("resistor", "ri", "in", "m", value="1 kohm"),
        _c("resistor", "rf", "m", "out", value="10 kohm"), _c("opamp", "u", "0", "m", "out", gain_bandwidth="1 MHz"),
        _c("mosfet", "m1", "d", "in", "0", polarity="nmos", threshold="0.05 V", transconductance=1e-3, width="10 um",
           length="1 um"),
        _c("resistor", "rd", "out", "d", value="1 kohm"), _c("diode", "d1", "0", "d"),
        _c("transconductance", "g", "d", "0", "in", "0", value="1 mS"), _c("current_source", "i", "0", "d", dc="1 uA"),
        _c("inductor", "l", "d", "x", value="1 mH"), _c("resistor", "rl", "x", "0", value="1 Mohm"),
        _c("bipolar", "q", "0", "x", "d", polarity="pnp", early_voltage="50 V"),
    ],
    "analyses": [{"kind": "ac", "start": "10 Hz", "stop": "10 MHz"}, {"kind": "dc", "source": "v", "start": "-1 V", "stop": "1 V"}],
    "requirements": [
        _need("inverts", "dc", "value", "out", at="0.5 V", minimum="-5.01 V", maximum="-4.99 V"),
        _need("bandwidth", "ac", "bandwidth", "out", minimum="89 kHz", maximum="92 kHz"),
    ],
}


@pytest.mark.parametrize("spec", [low_pass(), AMPLIFIER, EVERYTHING], ids=["low_pass", "amplifier", "everything"])
def test_real_circuits(spec: dict[str, Any], solvers: SolverRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path))
    result = run_circuit(CircuitSpec.model_validate(spec), solvers)
    assert result.status == "verified", result.message


def test_a_floating_node_is_caught_though_ngspice_reports_success(
    solvers: SolverRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path))
    result = run_circuit(CircuitSpec.model_validate({
        "components": [_c("voltage_source", "v", "a", "0", dc="1 V"), _c("resistor", "r", "a", "0", value="1 kohm"),
                       _c("capacitor", "c1", "a", "b", value="1 nF"), _c("capacitor", "c2", "b", "0", value="1 nF")],
        "requirements": [_need("a", "op", "value", "a", minimum="0.9 V")],
    }), solvers)
    assert result.environment["backend"] and result.seals == [] and "singular matrix" in result.message
