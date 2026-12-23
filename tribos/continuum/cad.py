"""Phase one of every study in space: build the geometry, measure it, and check it (L0 and L1).

The CAD kernel runs isolated (drivers/build_cad.py). This side writes its input, reads what it measured, measures the
exported surfaces again independently (surface.py), and passes both to the gates in tribos.verify.physical.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tribos.verify.physical import Check, verify_assembly, verify_geometry

from . import render
from .models import GeometrySpec, GeometrySummary, resolve
from .runner import SolverJob, SolverRun, SolverRunner, Step
from .surface import Surface, SurfaceError, placed, read_stl

logger = logging.getLogger(__name__)

PERTURBATION = 0.05
AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


@dataclass
class Geometry:
    """A built geometry: what was measured, the checks on it, and where its files are."""

    spec: GeometrySpec
    resolved: dict[str, Any]
    run: SolverRun
    cad: dict[str, Any] = field(default_factory=dict)
    surfaces: dict[str, dict[str, Any]] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)

    def part(self, name: str) -> dict[str, Any]:
        """What the kernel measured on one part."""
        return next((p for p in self.cad.get("parts") or [] if p.get("name") == name), {})

    def step_file(self, name: str) -> Path | None:
        return self.run.files.get(f"{name}.step")


def rebuild_variants(spec: GeometrySpec) -> tuple[list[dict[str, Any]], list[str]]:
    """The design with each parameter 5% smaller and larger: (the variants that can be resolved, every label)."""
    variants, labels = [], []
    for name, value in spec.parameters.items():
        for factor in (1 - PERTURBATION, 1 + PERTURBATION):
            label = f"{name} {factor - 1:+.0%}"
            labels.append(label)
            try:
                variants.append({"label": label, **resolve(spec, {**spec.parameters, name: value * factor})})
            except ValueError as exc:  # it stays in the labels, so it counts as a failed rebuild
                logger.info("Continuum: the design cannot be resolved with %s: %s", label, exc)
    return variants, labels


def build_geometry(spec: GeometrySpec, runner: SolverRunner, keep: Path) -> Geometry:
    """Build, measure and check a geometry. `keep` receives the STEP, STL and drawing files."""
    resolved = resolve(spec)
    variants, labels = rebuild_variants(spec)
    job = SolverJob(
        program="The CAD kernel (CadQuery)",
        steps=(Step("cad", ("{python}", "{in}/build_cad.py", "geometry.json")),),
        files={"geometry.json": json.dumps({"variants": [{"label": "design", **resolved}, *variants]}).encode()},
        outputs=("cad.json", "*.step", "*.stl", "*.svg"),
    )
    geometry = Geometry(spec, resolved, runner.run(job, keep))
    if geometry.run.status == "solver_unavailable":
        return geometry
    try:
        cad = json.loads(geometry.run.text("cad.json") or "{}")
        geometry.cad = cad if isinstance(cad, dict) else {}
    except ValueError:
        geometry.cad = {}
    names = [part.name for part in spec.parts]
    parts = {part["name"]: part for part in resolved["parts"]}
    surfaces: dict[str, Surface] = {}
    for name in names:
        path = geometry.run.files.get(f"{name}.stl")
        try:
            surfaces[name] = read_stl(path.read_bytes() if path is not None else b"")
        except SurfaceError as exc:
            logger.info("Continuum: no surface for part %s: %s", name, exc)
            continue
        geometry.surfaces[name] = {
            "open_edges": surfaces[name].open_edges(),
            "volume_m3": surfaces[name].volume,
            "min_wall_m": surfaces[name].min_wall(),
        }
    geometry.checks = verify_geometry(
        geometry.cad, geometry.surfaces, parts=names, exit_code=geometry.run.exit_code("cad")
    ) + _check_assembly(geometry, parts, surfaces, labels)
    if surfaces:
        render.keep_picture(keep / "views.png", lambda: render.shape_picture([s.triangles for s in surfaces.values()]))
    return geometry


def _check_assembly(
    geometry: Geometry, parts: Mapping[str, dict[str, Any]], surfaces: Mapping[str, Surface], labels: list[str]
) -> list[Check]:
    spec, rules = geometry.spec, geometry.spec.dfm
    holes = [(name, f) for name, part in parts.items() for f in part["features"] if f["kind"] == "hole"]
    through = {
        f"{name}.{hole['name']}": _is_open(hole, parts[name], surfaces.get(name), geometry.part(name))
        for name, hole in holes if hole["through"]
    }
    sizes = {name: _extent(geometry.part(name)) for name in parts}
    ratios = [
        (hole["depth"] if hole["depth"] is not None else float(max(sizes[name]))) / hole["diameter"]
        for name, hole in holes
    ]
    return verify_assembly(
        geometry.cad,
        geometry.surfaces,
        parts=list(parts),
        clearances=[(*c.parts, c.minimum) for c in spec.clearances],
        interference_tolerance_m3=spec.interference_tolerance,
        rebuilds=labels,
        through_holes=through,
        min_wall_m=rules.min_wall_thickness,
        min_hole_diameter=(min(h["diameter"] for _, h in holes), rules.min_hole_diameter)
        if rules.min_hole_diameter is not None and holes else None,
        max_hole_depth_ratio=(max(ratios), rules.max_hole_depth_ratio)
        if rules.max_hole_depth_ratio is not None and ratios else None,
        max_size=(float(max(max(s) for s in sizes.values())), rules.max_size) if rules.max_size is not None else None,
    )


def _extent(part: Mapping[str, Any]) -> list[float]:
    """The part's size in x, y and z; not a number when it was not measured, which fails any rule on it."""
    try:
        low, high = part["bbox_m"]
        return [float(b) - float(a) for a, b in zip(low, high, strict=True)]
    except (KeyError, TypeError, ValueError):
        return [float("nan")] * 3


def _is_open(
    hole: Mapping[str, Any], part: dict[str, Any], surface: Surface | None, measured: Mapping[str, Any]
) -> bool | None:
    """Whether one can look through a hole, and drilling it removed something. None when that is not known."""
    removed = {h.get("name"): h.get("removed_volume_m3") for h in measured.get("holes") or []}.get(hole["name"])
    if surface is None or not isinstance(removed, (int, float)):
        return None
    axis = np.asarray(AXES[hole["axis"]])
    # Not exactly the centre line: a triangle edge could lie on it.
    point = np.asarray(hole["at"]) + hole["diameter"] * 1e-3 * np.asarray([0.37, 0.61, 0.23]) * (1 - axis)
    return removed > 0 and not surface.blocked(placed(point, part)[0], placed(axis, part, direction=True)[0])


def summarise(geometry: Geometry) -> GeometrySummary | None:
    """The compact numbers of a geometry, or None when it was not measured."""
    parts = [geometry.part(p.name) for p in geometry.spec.parts]
    if not all(p.get("bbox_m") and p.get("volume_m3") is not None for p in parts):
        return None
    low = np.min([p["bbox_m"][0] for p in parts], axis=0)
    high = np.max([p["bbox_m"][1] for p in parts], axis=0)
    walls = [s.get("min_wall_m") for s in geometry.surfaces.values()]
    limit = geometry.spec.interference_tolerance
    x, y, z = (float(v) for v in (high - low) * 1e3)
    return GeometrySummary(
        bbox_mm=(x, y, z),
        volume_m3=sum(p["volume_m3"] for p in parts),
        mass_kg=sum(p["volume_m3"] * (s.material.density or 0.0) for p, s in zip(parts, geometry.spec.parts, strict=True)),
        surface_area_m2=sum(p["area_m2"] for p in parts),
        part_count=len(parts),
        collision_pairs=[
            f"{p['parts'][0]} and {p['parts'][1]}" for p in geometry.cad.get("pairs") or [] if p["overlap_m3"] > limit
        ],
        min_wall_mm=min(w for w in walls if w is not None) * 1e3 if walls and None not in walls else None,
    )


__all__ = ["AXES", "Geometry", "PERTURBATION", "build_geometry", "rebuild_variants", "summarise"]
