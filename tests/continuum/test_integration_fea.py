"""Stress studies with the real CAD kernel, mesher and CalculiX, against textbook answers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.continuum.fakes import ALUMINIUM
from tribos.continuum.fea_calculix import run_fea
from tribos.continuum.models import FeaSpec
from tribos.continuum.runner import SolverRunner

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def _face(name: str, side: str) -> dict[str, Any]:
    return {"name": name, "where": {"kind": "extreme", "side": side}}


def _bar(patches: list[dict[str, Any]], conditions: list[dict[str, Any]], *features: dict[str, Any], **changes: Any) -> FeaSpec:
    return FeaSpec.model_validate({
        "geometry": {"parameters": {"length": "100 mm"}, "parts": [{"name": "bar", "material": ALUMINIUM, "features": [
            {"kind": "box", "size": ["length", "10 mm", "10 mm"]}, *features]}]},
        "mesh": {"element_size": "5 mm", "patches": patches}, "conditions": conditions, **changes})


def test_a_bar_in_tension(solvers: SolverRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path))
    result = run_fea(_bar(
        [_face("left", "<X"), _face("right", ">X"), _face("side", "<Y"), _face("bottom", "<Z")],
        [{"kind": "fixed", "patch": "left", "directions": ["x"]}, {"kind": "fixed", "patch": "side", "directions": ["y"]},
         {"kind": "fixed", "patch": "bottom", "directions": ["z"]},
         {"kind": "force", "patch": "right", "force": ["1 kN", "0 N", "0 N"]}]), solvers)
    assert result.status == "verified", result.message
    assert result.solver is not None and result.solver.max_von_mises_MPa == pytest.approx(10, rel=1e-4)


def test_a_cantilever(solvers: SolverRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path))
    result = run_fea(_bar(
        [_face("left", "<X"), _face("right", ">X")],
        [{"kind": "fixed", "patch": "left"}, {"kind": "force", "patch": "right", "force": ["0 N", "0 N", "-100 N"]}],
        quantities=["max_displacement", "max_von_mises_away_from_supports"], support_distance="10 mm"), solvers)
    assert result.status == "verified", result.message
    # Timoshenko: F L^3 / 3 E I + F L / (5/6 G A), and M c / I at 10 mm from the support.
    inertia, shear = 0.01**4 / 12, 68.9e9 / 2.66
    exact = 100 * 0.1**3 / (3 * 68.9e9 * inertia) + 100 * 0.1 / (5 / 6 * shear * 1e-4)
    assert result.solver is not None and result.solver.max_displacement_mm == pytest.approx(exact * 1e3, rel=0.01)
    assert result.solver.values["max_von_mises_away_from_supports[Pa] mesh 3"] == pytest.approx(54e6, rel=0.02)
