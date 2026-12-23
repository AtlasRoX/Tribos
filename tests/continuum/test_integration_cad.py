"""The gates on geometry built by the real CAD kernel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.continuum.fakes import ALUMINIUM
from tribos.continuum.cad import build_geometry, summarise
from tribos.continuum.models import GeometrySpec
from tribos.continuum.runner import SolverRunner
from tribos.verify.physical import PhysicalReport

pytestmark = pytest.mark.integration


def _plate(*features: dict[str, Any], at: str = "0 mm", name: str = "p") -> dict[str, Any]:
    return {"name": name, "material": ALUMINIUM, "translate": ["0", "0", at],
            "features": [{"kind": "box", "size": ["w", "40 mm", "6 mm"]}, *features]}


HOLE = {"kind": "hole", "name": "h", "diameter": "6 mm", "at": ["20 mm", "20 mm", "0"]}


@pytest.mark.parametrize(
    ("parts", "failed"),
    [
        ([_plate(HOLE, {"kind": "fillet", "radius": "2 mm", "edges": "|Z"})], None),
        ([_plate(), _plate(at="6 mm", name="q")], None),  # touching is not colliding
        ([_plate(), _plate(at="5 mm", name="q")], "collisions"),
        ([_plate({"kind": "box", "op": "cut", "size": ["40 mm", "30 mm", "5.8 mm"], "at": ["5 mm", "5 mm", "0.2 mm"]})],
         "min_wall"),
        ([_plate(HOLE, {"kind": "box", "size": ["10 mm", "10 mm", "2 mm"], "at": ["15 mm", "15 mm", "0"]})],
         "through_holes"),
        ([_plate({"kind": "box", "size": ["5 mm", "5 mm", "5 mm"], "at": ["90 mm", "0", "0"]})], "one_solid"),
    ],
)
def test_real_geometry(parts: list[dict[str, Any]], failed: str | None, solvers: SolverRunner, tmp_path: Path) -> None:
    geometry = build_geometry(GeometrySpec.model_validate({"parameters": {"w": "50 mm"}, "parts": parts}), solvers, tmp_path)
    assert geometry.run.ok, geometry.run.error
    report = PhysicalReport(domain="solid", checks=geometry.checks)
    if failed is None:
        assert report.seals == ["geometry_valid"], report.why_not("geometry_valid")
        summary = summarise(geometry)
        assert summary is not None and summary.bbox_mm[0] == pytest.approx(50, abs=1e-3)
        assert {"top.svg", "front.svg", "right.svg", "iso.svg"} <= set(geometry.run.files)
    else:
        assert report.seals == [] and failed in [c.name for c in report.checks if not c.passed]
