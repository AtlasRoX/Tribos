"""Building a geometry and passing it to the gates (tribos/continuum/cad.py), with a fake kernel."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.continuum.fakes import (
    ALUMINIUM,
    FakeRunner,
    Files,
    box_triangles,
    cad_files,
    plate_files,
    plate_spec,
    solid_facts,
    stl,
)
from tribos.continuum.cad import Geometry, build_geometry, rebuild_variants, summarise
from tribos.continuum.models import GeometrySpec
from tribos.continuum.runner import SolverRun, SolverRunner, UnavailableRunner
from tribos.verify.physical import PhysicalReport


def _build(spec: dict[str, Any], runner: SolverRunner | Files, keep: Path) -> tuple[Geometry, PhysicalReport]:
    runner = FakeRunner(runner) if isinstance(runner, dict) else runner
    geometry = build_geometry(GeometrySpec.model_validate(spec), runner, keep)
    return geometry, PhysicalReport(domain="solid", checks=geometry.checks)


def _failed(report: PhysicalReport) -> list[str]:
    return [c.name for c in report.checks if not c.passed]


def test_a_sound_plate(tmp_path: Path) -> None:
    runner = FakeRunner(plate_files())
    geometry, report = _build(plate_spec(), runner, tmp_path)
    assert report.seals == ["geometry_valid"]
    assert geometry.step_file("plate") == tmp_path / "plate.step"
    summary = summarise(geometry)
    assert summary is not None
    assert summary.bbox_mm == pytest.approx((50, 40, 6))
    assert summary.mass_kg == pytest.approx(1.2e-5 * 2700, rel=1e-3)
    assert summary.min_wall_mm == pytest.approx(6, rel=1e-5) and summary.collision_pairs == []
    # The kernel gets the design and both changed designs, in metres.
    sent = json.loads(runner.jobs[0].files["geometry.json"])  # type: ignore[arg-type]
    assert [v["label"] for v in sent["variants"]] == ["design", "width -5%", "width +5%"]
    assert [v["parts"][0]["features"][0]["size"][0] for v in sent["variants"]] == pytest.approx([0.05, 0.0475, 0.0525])


def test_a_missing_kernel_is_said_and_nothing_is_guessed(tmp_path: Path) -> None:
    geometry, report = _build(plate_spec(), UnavailableRunner("no container engine"), tmp_path)
    assert geometry.run.status == "solver_unavailable" and "no container engine" in (geometry.run.error or "")
    assert geometry.checks == [] and report.seals == [] and summarise(geometry) is None


def test_a_kernel_that_crashes_earns_nothing(tmp_path: Path) -> None:
    geometry, report = _build(plate_spec(), FakeRunner({"cad.log": b"Segmentation fault"}, "error", 139), tmp_path)
    assert report.seals == [] and "exit code 139" in report.why_not("geometry_valid")
    assert summarise(geometry) is None


@pytest.mark.parametrize("cad_json", [b"", b"{", b"[1, 2]", b'{"parts": []}'])
def test_broken_kernel_output_earns_nothing(cad_json: bytes, tmp_path: Path) -> None:
    geometry, report = _build(plate_spec(), {**plate_files(), "cad.json": cad_json}, tmp_path)
    assert report.seals == [] and summarise(geometry) is None


def test_a_solid_that_leaks_or_drifts(tmp_path: Path) -> None:
    files = plate_files()
    leaky = {**files, "plate.stl": stl(box_triangles((0, 0, 0), (0.05, 0.04, 0.006))[1:])}
    assert "watertight_surface" in _failed(_build(plate_spec(), leaky, tmp_path / "leak")[1])
    lost = solid_facts("plate", (0.05, 0.04, 0.006), step={"solids": 1, "valid": True, "volume_m3": 1.19e-5})
    assert _failed(_build(plate_spec(), plate_files(parts=[lost]), tmp_path / "drift")[1]) == ["step_drift"]


def _two_plates() -> dict[str, Any]:
    part = plate_spec()["parts"][0]
    return plate_spec(parts=[part, {**part, "name": "lid", "translate": ["0 mm", "0 mm", "5 mm"]}])


def test_parts_that_collide(tmp_path: Path) -> None:
    size = (0.05, 0.04, 0.006)
    blocks = {"plate": (size, (0, 0, 0)), "lid": (size, (0, 0, 0.005))}
    pairs = [{"parts": ["plate", "lid"], "overlap_m3": 0.05 * 0.04 * 0.001, "distance_m": 0.0}]
    geometry, report = _build(_two_plates(), cad_files(blocks, ["width -5%", "width +5%"], pairs=pairs), tmp_path)
    assert _failed(report) == ["collisions"] and "plate and lid" in report.why_not("geometry_valid")
    summary = summarise(geometry)
    assert summary is not None and summary.collision_pairs == ["plate and lid"] and summary.part_count == 2


def test_a_change_that_cannot_even_be_resolved_is_a_failed_rebuild(tmp_path: Path) -> None:
    spec = plate_spec(parameters={"width": "50 mm", "slot": "49 mm"})
    spec["parts"][0]["features"].append({"kind": "box", "op": "cut", "size": ["width - slot", "1 mm", "1 mm"]})
    variants, labels = rebuild_variants(GeometrySpec.model_validate(spec))
    assert labels == ["width -5%", "width +5%", "slot -5%", "slot +5%"]
    assert [v["label"] for v in variants] == ["width +5%", "slot -5%"]
    _, report = _build(spec, cad_files({"plate": ((0.05, 0.04, 0.006), (0, 0, 0))}, ["width +5%", "slot -5%"]), tmp_path)
    assert _failed(report) == ["rebuilds"] and "width -5%" in report.why_not("geometry_valid")


# =============================================================================
# Holes


def _drilled(low: float, high: float) -> np.ndarray:
    """A plate of 50 x 40 x 6 mm with a square opening of 10 mm at its centre, from z = `low` to `high`."""
    x0, x1, y0, y1 = 0.02, 0.03, 0.015, 0.025
    plate, tool = box_triangles((0, 0, 0), (0.05, 0.04, 0.006)), box_triangles((x0, y0, low), (x1, y1, high), inside_out=True)
    keep = []
    for z, up in ((0.0, False), (0.006, True)):
        if low <= z <= high:  # the opening breaks this face: a frame replaces it
            outer = [(0, 0), (0.05, 0), (0.05, 0.04), (0, 0.04)]
            inner = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            for i in range(4):
                a, b, c, d = outer[i], outer[(i + 1) % 4], inner[(i + 1) % 4], inner[i]
                keep += [[(*p, z) for p in (t if up else t[::-1])] for t in ((a, b, c), (a, c, d))]
    flat = lambda t, z: np.all(np.isclose(t[:, 2], z))  # noqa: E731
    open_faces = [z for z in (0.0, 0.006) if low <= z <= high]
    rest = [t for t in (*plate, *tool) if not any(flat(t, z) for z in open_faces)]
    return np.array([*rest, *keep], dtype=float)


@pytest.mark.parametrize(
    ("low", "removed", "failed"),
    [(0.0, 6e-7, []), (0.001, 5e-7, ["through_holes"]), (0.0, 0.0, ["through_holes"]), (0.0, None, ["through_holes"])],
)
def test_a_through_hole_must_be_open_and_cut_something(
    low: float, removed: float | None, failed: list[str], tmp_path: Path
) -> None:
    spec = plate_spec(dfm={"min_hole_diameter": "2 mm", "max_hole_depth_ratio": 6, "max_size": "300 mm"})
    spec["parts"][0]["features"].append(
        {"kind": "hole", "name": "h", "diameter": "10 mm", "at": ["25 mm", "20 mm", "0 mm"]})
    volume = 1.2e-5 - 1e-4 * (0.006 - low)
    part = solid_facts("plate", (0.05, 0.04, 0.006), volume_m3=volume, holes=[{"name": "h", "removed_volume_m3": removed}],
                       step={"solids": 1, "valid": True, "volume_m3": volume})
    files = {**plate_files(parts=[part]), "plate.stl": stl(_drilled(low, 0.006))}
    geometry, report = _build(spec, files, tmp_path)
    assert geometry.surfaces["plate"]["open_edges"] == 0
    assert _failed(report) == failed
    assert {c.name for c in report.checks} >= {"hole_diameter", "hole_depth_ratio", "size"}


def test_a_run_that_was_stopped_has_no_seal(tmp_path: Path) -> None:
    stopped = SolverRun("timeout", "the job passed its limit", steps=[{"name": "cad", "exit": 124}])
    assert _build(plate_spec(), FakeRunner(lambda job: stopped), tmp_path)[1].seals == []


def test_the_material_is_part_of_the_mass(tmp_path: Path) -> None:
    spec = plate_spec()
    spec["parts"][0]["material"] = {**ALUMINIUM, "density": "1000 kg/m^3"}
    summary = summarise(_build(spec, plate_files(), tmp_path)[0])
    assert summary is not None and summary.mass_kg == pytest.approx(0.012)
