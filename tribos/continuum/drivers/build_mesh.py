"""Meshes one STEP solid with Gmsh, once per level. Runs inside the isolated environment.

    python build_mesh.py mesh_job.json

mesh_job.json: {"step": file, "order": 1 | 2, "patches": [...], "sizes": [edge length per level, coarse to fine],
"per_turn": [elements around a full turn, per level], "other_faces": a name for the faces no patch has, or ""}. A patch is {"name": ..., "kind": "extreme", "axis": 0-2,
"high": bool}, {"kind": "box", "low": [...], "high": [...]} or {"kind": "cylinder", "holes": [{"point", "axis",
"radius"}, ...]}, everything in metres.

Writes mesh_<level>.msh (MSH 2.2 text) and mesh.json, which says how many faces of the solid each patch found. A patch
that found none, or a hole without a wall, is left out of the mesh, so the host's gate reports it as missing.
"""

import json
import math
import sys
from typing import Any

import gmsh


def spread(tag: int) -> list[list[float]]:
    """Points spread over the surface that carries a face."""
    (u0, v0), (u1, v1) = gmsh.model.getParametrizationBounds(2, tag)
    out = []
    for i in range(1, 6):
        for j in range(1, 4):
            out.append(list(gmsh.model.getValue(2, tag, [u0 + (u1 - u0) * i / 6, v0 + (v1 - v0) * j / 4])))
    return out


def on_cylinder(points: list[list[float]], hole: dict[str, Any], tolerance: float) -> bool:
    axis, origin = hole["axis"], hole["point"]
    for p in points:
        d = [a - b for a, b in zip(p, origin)]  # noqa: B905 - always three
        along = sum(a * b for a, b in zip(d, axis))  # noqa: B905
        away = math.sqrt(max(0.0, sum(x * x for x in d) - along * along))
        if abs(away - hole["radius"]) > tolerance:
            return False
    return True


def select(patch: dict[str, Any], faces: list[int], whole: list[float], tolerance: float) -> list[int]:
    """The faces a patch means; none when any of its holes has no wall."""
    boxes = {tag: gmsh.model.getBoundingBox(2, tag) for tag in faces}
    if patch["kind"] == "extreme":
        axis, high = patch["axis"], patch["high"]
        limit = whole[axis + 3] if high else whole[axis]
        return [t for t, b in boxes.items() if abs(b[axis] - limit) < tolerance and abs(b[axis + 3] - limit) < tolerance]
    if patch["kind"] == "box":
        low, top = patch["low"], patch["high"]
        return [t for t, b in boxes.items()
                if all(b[i] >= low[i] - tolerance and b[i + 3] <= top[i] + tolerance for i in range(3))]
    round_faces = {t: spread(t) for t in faces if gmsh.model.getType(2, t) == "Cylinder"}
    found: list[int] = []
    for hole in patch["holes"]:
        walls = [t for t, points in round_faces.items() if on_cylinder(points, hole, tolerance)]
        if not walls:
            return []
        found += walls
    return sorted(set(found))


def elements() -> list[int]:
    return [int(t) for block in gmsh.model.mesh.getElements(3)[1] for t in block]


def main(path: str) -> None:
    with open(path, encoding="utf-8") as fh:
        job = json.load(fh)
    gmsh.initialize(["gmsh", "-noenv"])
    try:
        for name, value in {
            "General.Terminal": 1, "General.NumThreads": 1, "Geometry.OCCBoundsUseStl": 0, "Mesh.MshFileVersion": 2.2,
            "Mesh.Binary": 0, "Mesh.Algorithm": 6, "Mesh.Algorithm3D": 1, "Mesh.Optimize": 1,
            "Mesh.MeshSizeExtendFromBoundary": 1,
        }.items():
            gmsh.option.setNumber(name, value)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        gmsh.model.occ.importShapes(job["step"])
        gmsh.model.occ.synchronize()
        solids = [t for _, t in gmsh.model.getEntities(3)]
        faces = [t for _, t in gmsh.model.getEntities(2)]
        whole = list(gmsh.model.getBoundingBox(-1, -1))
        size = max(whole[i + 3] - whole[i] for i in range(3))
        report: dict[str, Any] = {"mesher": f"Gmsh {gmsh.option.getString('General.Version')}", "solids": len(solids),
                                  "faces": {}}
        taken: set[int] = set()
        for patch in job["patches"]:
            found = select(patch, faces, whole, 1e-5 * size)
            report["faces"][patch["name"]] = len(found)
            if found:
                gmsh.model.addPhysicalGroup(2, found, name=patch["name"])
                taken |= set(found)
        rest = [t for t in faces if t not in taken]
        if job.get("other_faces") and rest:
            gmsh.model.addPhysicalGroup(2, rest, name=job["other_faces"])
        gmsh.model.addPhysicalGroup(3, solids, name="volume")
        for level, (edge, turn) in enumerate(zip(job["sizes"], job["per_turn"])):  # noqa: B905 - made together
            gmsh.option.setNumber("Mesh.MeshSizeMax", edge)
            gmsh.option.setNumber("Mesh.MeshSizeMin", edge / 10)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", turn)
            gmsh.model.mesh.clear()
            gmsh.model.mesh.generate(3)
            for method in ("Netgen", "Relocate3D", "Netgen"):
                gmsh.model.mesh.optimize(method)
            if job["order"] == 2:
                gmsh.model.mesh.setOrder(2)
                # Curving the edges can spoil an element at a rounded surface. Smoothing is slow, so only when needed.
                if min(gmsh.model.mesh.getElementQualities(elements(), "minSJ")) < 0.2:
                    gmsh.model.mesh.optimize("HighOrder")
            gmsh.write(f"mesh_{level}.msh")
        with open("mesh.json", "w", encoding="utf-8") as fh:
            json.dump(report, fh)
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    main(sys.argv[1])
