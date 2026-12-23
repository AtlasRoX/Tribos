"""Stand-ins for the CAD kernel, the mesher and CalculiX that do the real arithmetic on simple blocks.

The mesher cuts a block into tetrahedra and writes MSH 2.2; the stress solver reads the deck, assembles linear
tetrahedra with numpy and writes .dat and .frd files in CalculiX's layout. So the whole study is tested offline against
numbers that somebody else's code worked out, and a test can spoil any single file.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from tests.continuum.fakes import FakeRunner, Files, cad_files
from tribos.continuum.mesh import FACES
from tribos.continuum.runner import SolverJob, SolverRun


def block(size: tuple[float, float, float], counts: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and positively oriented tetrahedra, six in every cell."""
    axes = [np.linspace(0, s, n + 1) for s, n in zip(size, counts, strict=True)]
    nodes = np.array(list(itertools.product(*axes)))
    strides = np.array([(counts[1] + 1) * (counts[2] + 1), counts[2] + 1, 1])
    tets = []
    for cell in itertools.product(*(range(n) for n in counts)):
        start = int(np.dot(cell, strides))
        for path in itertools.permutations(range(3)):
            corners = [start]
            for axis in path:
                corners.append(corners[-1] + int(strides[axis]))
            a, b, c, d = nodes[corners]
            if np.dot(b - a, np.cross(c - a, d - a)) < 0:
                corners[2], corners[3] = corners[3], corners[2]
            tets.append(corners)
    return nodes, np.array(tets)


def msh(nodes: np.ndarray, tets: np.ndarray, patches: dict[str, Callable[[np.ndarray], bool]]) -> bytes:
    """An MSH 2.2 file. A patch is a test on the three corners of a boundary face."""
    faces = [tuple(t[list(f)]) for t in tets for f in FACES]
    seen: dict[tuple[int, ...], int] = {}
    for f in faces:
        key = tuple(sorted(f))
        seen[key] = seen.get(key, 0) + 1
    names, rows = [], []
    for tag, (name, wanted) in enumerate(patches.items(), 1):
        chosen = [f for f in faces if seen[tuple(sorted(f))] == 1 and wanted(nodes[list(f)])]
        if chosen:
            names.append(f'2 {tag} "{name}"')
            rows += [f"2 2 {tag} {tag} " + " ".join(str(n + 1) for n in sorted(f)) for f in chosen]
    names.append('3 99 "volume"')
    rows += ["4 2 99 1 " + " ".join(str(n + 1) for n in t) for t in tets]
    return "\n".join([
        "$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames", str(len(names)), *names, "$EndPhysicalNames",
        "$Nodes", str(len(nodes)), *(f"{i} {x!r} {y!r} {z!r}" for i, (x, y, z) in enumerate(nodes.tolist(), 1)), "$EndNodes",
        "$Elements", str(len(rows)), *(f"{i} {r}" for i, r in enumerate(rows, 1)), "$EndElements", "",
    ]).encode()


def fake_mesher(job: SolverJob, size: tuple[float, float, float]) -> Files:
    wanted = json.loads(job.files["mesh_job.json"])  # type: ignore[arg-type]
    patches: dict[str, Callable[[np.ndarray], bool]] = {}
    for patch in wanted["patches"]:
        axis, limit = patch["axis"], size[patch["axis"]] if patch["high"] else 0.0
        patches[patch["name"]] = lambda f, a=axis, v=limit: bool(np.allclose(f[:, a], v))
    files: Files = {"mesh.json": b"{}", "mesh.log": b""}
    for level, edge in enumerate(wanted["sizes"]):
        counts = tuple(max(1, round(s / edge)) for s in size)
        files[f"mesh_{level}.msh"] = msh(*block(size, counts), patches)  # type: ignore[arg-type]
    return files


def _tables(deck: str) -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    current: list[list[str]] = []
    for line in deck.splitlines():
        if line.startswith("*"):
            current = out.setdefault(line.split(",")[0], [])
        else:
            current.append([p.strip() for p in line.split(",") if p.strip()])
    return out


def fake_ccx(job: SolverJob) -> Files:
    """Solve a deck of linear tetrahedra."""
    (name, deck), = job.files.items()
    table = _tables(deck.decode())  # type: ignore[union-attr]
    nodes = np.array([r[1:] for r in table["*NODE"]], dtype=float)
    tets = np.array([r[1:] for r in table["*ELEMENT"]], dtype=int) - 1
    young, nu = (float(v) for v in table["*ELASTIC"][0])
    lam, mu = young * nu / (1 + nu) / (1 - 2 * nu), young / 2 / (1 + nu)
    stiff = np.zeros((6, 6))
    stiff[:3, :3] = lam
    stiff[range(6), range(6)] += [2 * mu] * 3 + [mu] * 3
    jacobian = nodes[tets[:, 1:]] - nodes[tets[:, :1]]
    inverse = np.linalg.inv(jacobian)
    slopes = np.concatenate([-inverse.sum(axis=2, keepdims=True), inverse], axis=2)  # (m, xyz, node)
    b = np.zeros((len(tets), 6, 12))
    for n in range(4):
        x, y, z = slopes[:, 0, n], slopes[:, 1, n], slopes[:, 2, n]
        for row, column, value in ((0, 0, x), (1, 1, y), (2, 2, z), (3, 0, y), (3, 1, x), (4, 1, z), (4, 2, y), (5, 0, z),
                                   (5, 2, x)):
            b[:, row, 3 * n + column] = value
    volume = np.linalg.det(jacobian) / 6
    element = np.einsum("mki,kl,mlj,m->mij", b, stiff, b, volume)
    dofs = (3 * tets[:, :, None] + np.arange(3)).reshape(len(tets), 12)
    count = 3 * len(nodes)
    k = coo_matrix((element.ravel(), (np.repeat(dofs, 12, axis=1).ravel(), np.tile(dofs, 12).ravel())), (count, count)).tocsr()
    load = np.zeros(count)
    for node, axis, value in table["*CLOAD"]:
        load[3 * (int(node) - 1) + int(axis) - 1] += float(value)
    held = np.array([3 * (int(n) - 1) + int(a) - 1 for n, a, _ in table["*BOUNDARY"]])
    free = np.setdiff1d(np.arange(count), held)
    u = np.zeros(count)
    u[free] = spsolve(k[free][:, free], load[free])
    force = (k @ u).reshape(-1, 3)
    stress = np.einsum("kl,mlj,mj->mk", stiff, b, u[dofs])
    total, share = np.zeros((len(nodes), 6)), np.zeros(len(nodes))
    np.add.at(total, tets, stress[:, None, :])
    np.add.at(share, tets, 1.0)
    base = name.removesuffix(".inp")
    return {
        f"{base}.dat": dat(u.reshape(-1, 3), force), f"{base}.frd": frd(total / share[:, None]),
        f"{base}.inp": deck, f"{base}.log": b" Job finished\n",  # type: ignore[dict-item]
    }


def dat(u: np.ndarray, force: np.ndarray) -> bytes:
    lines = ["", "                        S T E P       1", ""]
    for title, values in (("displacements (vx,vy,vz)", u), ("forces (fx,fy,fz)", force)):
        lines += [f" {title} for set NALL and time  0.1000000E+01", ""]
        lines += [f"{i:10d} " + " ".join(f"{v:13.6E}" for v in row) for i, row in enumerate(values, 1)]
        lines.append("")
    return "\n".join(lines).encode()


def frd(stress: np.ndarray) -> bytes:
    lines = ["    1C", " -4  STRESS      6    1", " -5  SXX         1    4    1    1"]
    lines += [f" -1{i:10d}" + "".join(f"{v:12.5E}" for v in row) for i, row in enumerate(stress, 1)]
    return "\n".join([*lines, " -3", " 9999", ""]).encode()


def solid_runner(
    size: tuple[float, float, float], spoil: Callable[[str, Files], Any] | None = None, labels: tuple[str, ...] = ()
) -> FakeRunner:
    """All three programs for a block named "bar". `spoil` gets a step's name and its files; it changes the files, or
    returns a SolverRun that replaces the step."""

    def answer(job: SolverJob) -> Files | SolverRun:
        step = job.steps[0].name
        if step == "cad":
            files = cad_files({"bar": (size, (0, 0, 0))}, labels or ("length -5%", "length +5%"))
        elif step == "mesh":
            files = fake_mesher(job, size)
        else:
            files = fake_ccx(job)
        changed = spoil(step, files) if spoil is not None else None
        return changed if isinstance(changed, SolverRun) else files

    return FakeRunner(answer)


__all__ = ["block", "dat", "fake_ccx", "fake_mesher", "frd", "msh", "solid_runner"]
