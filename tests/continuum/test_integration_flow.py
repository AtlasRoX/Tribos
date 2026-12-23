"""Laminar pipe flow in the real OpenFOAM, against theory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.continuum.fakes import ALUMINIUM
from tribos.continuum.models import FlowSpec
from tribos.continuum.openfoam import run_flow
from tribos.continuum.runner import SolverRunner

pytestmark = [pytest.mark.integration, pytest.mark.slow]

DIAMETER, LENGTH, SPEED, DENSITY, VISCOSITY = 0.01, 0.05, 0.005, 1000.0, 1e-6  # SI; Reynolds number 50


def _pipe(**changes: Any) -> FlowSpec:
    ends = [{"name": n, "where": {"kind": "extreme", "side": s}} for n, s in (("inflow", "<Z"), ("outflow", ">Z"))]
    return FlowSpec.model_validate({
        "geometry": {"parameters": {"bore": "10 mm"}, "parts": [{"name": "pipe", "material": ALUMINIUM, "features": [
            {"kind": "cylinder", "diameter": "bore", "height": "50 mm"}]}]},
        "mesh": {"element_size": "1.6 mm", "patches": ends},
        "fluid": {"density": "1000 kg/m^3", "kinematic_viscosity": "1e-6 m^2/s"},
        "conditions": [{"kind": "inlet", "patch": "inflow", "velocity": ["0 m/s", "0 m/s", "5 mm/s"]},
                       {"kind": "outlet", "patch": "outflow"}],
        "quantities": [{"kind": "pressure_drop", "upstream": "inflow", "downstream": "outflow"}],
        "refinement": {"levels": 3, "ratio": 1.4, "tolerance_pct": 15}, **changes})


def test_the_pressure_drop_of_a_pipe(solvers: SolverRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path))
    result = run_flow(_pipe(), solvers)
    assert result.status == "verified", result.message
    assert result.solver is not None and (result.solver.conservation_error_pct or 0) < 0.1
    # Fully developed friction, and the extra loss of an even inflow that becomes a parabola (about 1.25 dynamic heads).
    head = DENSITY * SPEED**2 / 2
    expected = head * (64 / (SPEED * DIAMETER / VISCOSITY) * LENGTH / DIAMETER + 1.25)
    assert result.solver.values["pressure_drop_inflow_outflow[Pa] mesh 3"] == pytest.approx(expected, rel=0.12)


def test_a_duct_heated_from_one_side(solvers: SolverRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path))
    spec = _pipe().model_dump(mode="json")
    spec["geometry"]["parts"][0]["features"] = [{"kind": "box", "size": ["bore", "10 mm", "50 mm"]}]
    spec["fluid"] |= {"conductivity": "0.6 W/(m*K)", "specific_heat": "4180 J/(kg*K)"}
    spec["conditions"][0]["temperature"] = "300 K"
    spec["mesh"]["patches"].append({"name": "heated", "where": {"kind": "extreme", "side": "<X"}})
    spec["conditions"].append({"kind": "wall", "patch": "heated", "heat_flux": "10 kW/m^2"})
    spec["quantities"] = [{"kind": "outlet_temperature", "patch": "outflow"}]
    result = run_flow(FlowSpec.model_validate(spec), solvers)
    assert result.status == "verified", result.message
    # What goes in through the wall leaves through the outlet: q W L = rho cp U W^2 dT.
    rise = 1e4 * LENGTH / (DENSITY * 4180 * SPEED * 0.01)
    assert result.solver is not None
    assert result.solver.values["outlet_temperature_outflow[K] mesh 3"] - 300 == pytest.approx(rise, rel=0.02)
