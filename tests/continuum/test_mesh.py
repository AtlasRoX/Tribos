"""Reading and measuring meshes (tribos/continuum/mesh.py), and the mesher's host side (gmsh_mesher.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.continuum.fake_solvers import block, msh
from tests.continuum.fakes import FakeRunner, plate_files, plate_spec
from tribos.continuum.cad import build_geometry
from tribos.continuum.gmsh_mesher import build_meshes, summarise
from tribos.continuum.mesh import EDGES, Mesh, MeshError, measure, read_msh
from tribos.continuum.models import GeometrySpec, MeshSpec
from tribos.continuum.runner import UnavailableRunner

SIZE = (0.05, 0.04, 0.006)
PATCHES = {"left": lambda f: bool(np.allclose(f[:, 0], 0)), "top": lambda f: bool(np.allclose(f[:, 2], SIZE[2]))}


def _read(tmp_path: Path, data: bytes) -> Mesh:
    (tmp_path / "m.msh").write_bytes(data)
    return read_msh(tmp_path / "m.msh")


def _second_order(mesh: Mesh) -> Mesh:
    """The same mesh with a node in the middle of every edge."""
    nodes, seen = mesh.nodes.tolist(), {}
    tets = []
    for tet in mesh.tets.tolist():
        middles = []
        for a, b in EDGES:
            key = tuple(sorted((tet[a], tet[b])))
            if key not in seen:
                seen[key] = len(nodes)
                nodes.append(((mesh.nodes[tet[a]] + mesh.nodes[tet[b]]) / 2).tolist())
            middles.append(seen[key])
        tets.append(tet + middles)
    patches = {
        name: np.array([[*f, *(seen[tuple(sorted((f[a], f[b])))] for a, b in EDGES[:3])] for f in faces.tolist()])
        for name, faces in mesh.patches.items()
    }
    return Mesh(np.array(nodes), np.array(tets), patches)


def test_a_block_is_read_and_measured(tmp_path: Path) -> None:
    mesh = _read(tmp_path, msh(*block(SIZE, (5, 4, 1)), PATCHES))
    found = measure(mesh)
    assert found["elements"] == 120 and found["nodes"] == 60 and found["inverted"] == 0
    assert found["patches"] == {"left": 8, "top": 40}
    assert found["volume_m3"] == pytest.approx(1.2e-5)
    assert 0.1 < found["min_scaled_jacobian"] < 1 and 0 < found["max_skewness"] < 0.95
    assert 0 < found["max_non_orthogonality_deg"] < 70


def test_a_regular_tetrahedron_is_perfect() -> None:
    corners = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    if np.linalg.det(corners[1:] - corners[0]) < 0:
        corners[[2, 3]] = corners[[3, 2]]
    for mesh in (Mesh(corners, np.array([[0, 1, 2, 3]])), _second_order(Mesh(corners, np.array([[0, 1, 2, 3]])))):
        found = measure(mesh)
        assert found["min_scaled_jacobian"] == pytest.approx(1) and found["max_skewness"] == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize("second", [False, True])
def test_the_weights_add_up_to_area_and_volume(second: bool, tmp_path: Path) -> None:
    mesh = _read(tmp_path, msh(*block(SIZE, (5, 4, 1)), PATCHES))
    mesh = _second_order(mesh) if second else mesh
    assert mesh.body_weights.sum() == pytest.approx(1.2e-5)
    assert mesh.body_weights @ mesh.nodes == pytest.approx(np.array(SIZE) / 2 * 1.2e-5)
    area, outward = mesh.face_weights("top")
    assert area.sum() == pytest.approx(0.05 * 0.04)
    assert outward.sum(axis=0) == pytest.approx([0, 0, 0.05 * 0.04], abs=1e-15)  # outwards, whatever the file's order
    assert mesh.face_weights("left")[1].sum(axis=0) == pytest.approx([-0.04 * 0.006, 0, 0], abs=1e-15)
    if second:  # the load of a flat second-order triangle sits on the middles of its edges
        assert area[: len(mesh.nodes) - 1].min() == pytest.approx(0, abs=1e-15)


def test_inverted_elements_are_counted(tmp_path: Path) -> None:
    nodes, tets = block(SIZE, (5, 4, 1))
    tets[7, [0, 1]] = tets[7, [1, 0]]
    assert measure(_read(tmp_path, msh(nodes, tets, {})))["inverted"] == 1
    flat = nodes.copy()
    flat[:, 2] = 0
    found = measure(Mesh(flat, tets))
    assert found["inverted"] == len(tets) and found["max_skewness"] == 1


def test_a_curved_element_can_be_inverted_though_its_corners_are_fine(tmp_path: Path) -> None:
    mesh = _second_order(_read(tmp_path, msh(*block(SIZE, (2, 2, 1)), {})))
    assert measure(mesh)["inverted"] == 0
    a, middle = mesh.tets[0, 0], mesh.tets[0, 4]
    mesh.nodes[middle] = mesh.nodes[a] - 0.2 * (mesh.nodes[middle] - mesh.nodes[a])
    assert measure(mesh)["inverted"] >= 1


def test_a_patch_inside_the_material_has_no_faces(tmp_path: Path) -> None:
    nodes, tets = block(SIZE, (4, 2, 1))
    data = msh(nodes, tets, PATCHES).decode()
    inner = next(t for t in tets[:, :3].tolist() if 0.001 < nodes[t][:, 0].mean() < 0.049
                 and len({*np.round(nodes[t][:, 1], 6)}) > 1 and len({*np.round(nodes[t][:, 2], 6)}) > 1)
    row = "\n5000 2 2 1 1 " + " ".join(str(n + 1) for n in inner)
    head, count, rest = data.partition(f"$Elements\n{len(tets) + 4 + 16}")
    assert count
    assert measure(_read(tmp_path, (head + count + row + rest).encode()))["patches"]["left"] == 4


@pytest.mark.parametrize(
    "damage",
    [
        lambda d: b"", lambda d: d[: len(d) // 2], lambda d: d.replace(b"2.2 0 8", b"4.1 0 8"),
        lambda d: d.replace(b"$Nodes\n60", b"$Nodes\n61"), lambda d: d.replace(b" 4 2 99 1 1 ", b" 4 2 99 1 999 ", 1),
        lambda d: d.replace(b" 4 2 99 1 1 ", b" 4 2 99 1 -1 ", 1), lambda d: d.replace(b" 4 2 99", b" 5 2 99"),
        lambda d: d.replace(b"\n2 0.0 ", b"\n2 nan ", 1),
    ],
)
def test_a_damaged_file_is_refused(damage: Any, tmp_path: Path) -> None:
    data = msh(*block(SIZE, (5, 4, 1)), PATCHES)
    assert damage(data) != data
    with pytest.raises(MeshError):
        _read(tmp_path, damage(data))


# =============================================================================
# The mesher's host side


def _spec(**changes: Any) -> MeshSpec:
    return MeshSpec.model_validate({
        "element_size": "10 mm", "order": 1, "patches": [{"name": "left", "where": {"kind": "extreme", "side": "<X"}}], **changes})


def _drilled() -> dict[str, Any]:
    spec = plate_spec()
    part = spec["parts"][0]
    part["features"].append({"kind": "hole", "name": "h", "diameter": "4 mm", "at": ["10 mm", "20 mm", "0"],
                             "pattern": {"kind": "grid", "count": [2, 1], "spacing": ["20 mm", "0 mm"]}})
    part.update(rotate=[{"axis": "z", "angle": "90 deg"}], translate=["1 mm", "0 mm", "0 mm"])
    return spec


def test_the_mesher_gets_faces_and_lines_not_names_of_holes(tmp_path: Path) -> None:
    geometry = build_geometry(GeometrySpec.model_validate(_drilled()), FakeRunner(plate_files()), tmp_path)
    runner = FakeRunner({})
    build_meshes(geometry, _spec(patches=[{"name": "bolts", "where": {"kind": "hole", "name": "h"}},
                                          {"name": "end", "where": {"kind": "extreme", "side": ">Y"}}]),
                 runner, tmp_path, levels=3)
    job = json.loads(runner.jobs[0].files["mesh_job.json"])  # type: ignore[arg-type]
    assert job["sizes"] == pytest.approx([0.01, 0.01 / 1.5, 0.01 / 2.25])
    bolts, end = job["patches"]
    assert end == {"name": "end", "kind": "extreme", "axis": 1, "high": True}
    assert [h["radius"] for h in bolts["holes"]] == [0.002, 0.002]
    assert bolts["holes"][0]["point"] == pytest.approx([-0.019, 0.010, 0])  # turned, then moved
    assert bolts["holes"][1]["point"] == pytest.approx([-0.019, 0.030, 0])


def test_bad_requests_are_refused_before_anything_runs(tmp_path: Path) -> None:
    geometry = build_geometry(GeometrySpec.model_validate(plate_spec()), FakeRunner(plate_files()), tmp_path)
    runner = FakeRunner({})
    with pytest.raises(ValueError, match="element_size of at least"):
        build_meshes(geometry, _spec(element_size="0.1 mm"), runner, tmp_path)
    with pytest.raises(ValueError, match="does not have"):
        build_meshes(geometry, _spec(patches=[{"name": "a", "where": {"kind": "hole", "name": "nope"}}]), runner, tmp_path)
    assert runner.jobs == []


def test_a_mesher_that_fails_or_is_missing(tmp_path: Path) -> None:
    geometry = build_geometry(GeometrySpec.model_validate(plate_spec()), FakeRunner(plate_files()), tmp_path)
    failed = build_meshes(geometry, _spec(), FakeRunner({}, "error", 1), tmp_path)
    assert failed.finest is not None and not failed.finest.sound and summarise(failed.finest) is None
    missing = build_meshes(geometry, _spec(), UnavailableRunner("no image"), tmp_path)
    assert missing.run.status == "solver_unavailable" and missing.levels == []
