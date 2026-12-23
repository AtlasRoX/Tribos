"""Phase two: the meshes of a solid, one per refinement level, each measured and checked (L2).

Gmsh runs isolated (drivers/build_mesh.py). Every level uses the same settings with all lengths divided by the ratio,
so the levels differ in resolution only, which the grid convergence index assumes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tribos.verify.physical import Check, verify_mesh

from .cad import AXES, Geometry
from .mesh import Mesh, MeshError, measure, read_msh
from .models import BoxFaces, ExtremeFace, MeshSpec, MeshSummary
from .runner import SolverJob, SolverRun, SolverRunner, Step
from .surface import placed

logger = logging.getLogger(__name__)

# About the largest second-order mesh a direct solver manages in the default 4 GB.
MAX_ELEMENTS = 250_000
_PER_TURN = 16  # elements around a full circle on the coarsest level
_REGULAR_TETRAHEDRON = 0.1178511301977579  # its volume, for edges of length 1


@dataclass
class MeshLevel:
    """One mesh. `size` is a representative cell size in metres; `measured` and `checks` are the host's."""

    index: int
    file: str
    mesh: Mesh | None = None
    size: float = 0.0
    measured: dict[str, Any] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)

    @property
    def sound(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)


@dataclass
class MeshStudy:
    """The levels from the coarsest to the finest."""

    run: SolverRun
    levels: list[MeshLevel] = field(default_factory=list)

    @property
    def finest(self) -> MeshLevel | None:
        return self.levels[-1] if self.levels else None


def estimated_elements(volume_m3: float, element_size: float) -> float:
    return volume_m3 / (_REGULAR_TETRAHEDRON * element_size**3)


def _faces(geometry: Geometry, spec: MeshSpec) -> list[dict[str, Any]]:
    """The patches as the mesher needs them. The holes of a pattern become lines in space."""
    part = geometry.resolved["parts"][0]
    out: list[dict[str, Any]] = []
    for patch in spec.patches:
        where = patch.where
        if isinstance(where, ExtremeFace):
            out.append({"name": patch.name, "kind": "extreme", "axis": "XYZ".index(where.side[1]),
                        "high": where.side[0] == ">"})
        elif isinstance(where, BoxFaces):
            out.append({"name": patch.name, "kind": "box", "low": list(where.low), "high": list(where.high)})
        else:
            holes = [f for f in part["features"] if f["kind"] == "hole" and f["group"] == where.name]
            if not holes:
                raise ValueError(f"patch {patch.name!r} is on the hole {where.name!r}, which the part does not have")
            out.append({"name": patch.name, "kind": "cylinder", "holes": [
                {"point": placed(h["at"], part)[0].tolist(), "radius": h["diameter"] / 2,
                 "axis": placed(AXES[h["axis"]], part, direction=True)[0].tolist()} for h in holes
            ]})
    return out


def build_meshes(
    geometry: Geometry, spec: MeshSpec, runner: SolverRunner, keep: Path, *, levels: int = 1, ratio: float = 1.5,
    non_orthogonality: bool = False, other_faces: str = "",
) -> MeshStudy:
    """Mesh the only part of a geometry on every level. `other_faces` names the faces no patch has. Raises ValueError when the finest mesh would be too large."""
    part = geometry.spec.parts[0]
    step = geometry.step_file(part.name)
    volume = geometry.part(part.name).get("volume_m3")
    if step is None or not isinstance(volume, float):
        raise ValueError("there is no solid to mesh")
    sizes = [spec.element_size / ratio**i for i in range(levels)]
    expected = estimated_elements(volume, sizes[-1])
    if expected > MAX_ELEMENTS:
        coarse = spec.element_size * (expected / MAX_ELEMENTS) ** (1 / 3)
        raise ValueError(
            f"the finest mesh would have about {expected:,.0f} elements, more than {MAX_ELEMENTS:,}. "
            f"Use an element_size of at least {coarse * 1e3:.3g} mm, or fewer refinement levels."
        )
    job = SolverJob(
        program="The mesher (Gmsh)",
        steps=(Step("mesh", ("{python}", "{in}/build_mesh.py", "mesh_job.json")),),
        files={
            "part.step": step,
            "mesh_job.json": json.dumps({
                "step": "part.step", "order": spec.order, "patches": _faces(geometry, spec), "sizes": sizes, "other_faces": other_faces,
                "per_turn": [round(_PER_TURN * ratio**i) for i in range(levels)],
            }).encode(),
        },
        outputs=("mesh.json", "mesh_*.msh"),
    )
    study = MeshStudy(runner.run(job, keep))
    if study.run.status == "solver_unavailable":
        return study
    for index in range(levels):
        level = MeshLevel(index, f"mesh_{index}.msh")
        study.levels.append(level)
        path = study.run.files.get(level.file)
        if path is not None:
            try:
                level.mesh = read_msh(path)
                level.measured = measure(level.mesh)
                level.size = (level.measured["volume_m3"] / level.measured["elements"]) ** (1 / 3)
            except MeshError as exc:
                logger.info("Continuum: %s: %s", level.file, exc)
        level.checks = verify_mesh(
            level.measured, exit_code=study.run.exit_code("mesh"), patches=[p.name for p in spec.patches],
            solid_volume_m3=volume, min_scaled_jacobian=spec.limits.min_scaled_jacobian,
            max_skewness=spec.limits.max_skewness,
            max_non_orthogonality=spec.limits.max_non_orthogonality if non_orthogonality else None,
        )
    return study


def summarise(level: MeshLevel | None) -> MeshSummary | None:
    if level is None or not level.measured:
        return None
    m = level.measured
    return MeshSummary(
        element_count=m["elements"], node_count=m["nodes"], min_jacobian=m["min_jacobian"],
        min_scaled_jacobian=m["min_scaled_jacobian"], max_skewness=m["max_skewness"],
        max_non_orthogonality_deg=m["max_non_orthogonality_deg"], bc_patches=m["patches"],
    )


__all__ = ["MAX_ELEMENTS", "MeshLevel", "MeshStudy", "build_meshes", "estimated_elements", "summarise"]
