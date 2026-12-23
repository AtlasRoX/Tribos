"""Reads a tetrahedral mesh and measures its quality, independently of the program that made it.

The mesher writes Gmsh's MSH 2.2 text format. The quality gates (L2) take their numbers from here, not from the mesher:
every element's Jacobian, its shape, the angles between neighbours, and which faces of the boundary carry a name. The
same mesh object gives the finite element weights that turn a pressure or a force into nodal loads.

Nodes are numbered from zero and an element's nodes are in CalculiX's order: four corners, then for second-order
elements the middles of the edges in EDGES.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

Array = np.ndarray[Any, np.dtype[Any]]

EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
# The faces of an element, each opposite to the corner with its index, their normals pointing outwards.
FACES = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))
VOLUME = "volume"
_TETRA, _TRIANGLE = {4: 4, 11: 10}, {2: 3, 9: 6}
_FROM_GMSH = [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]  # the last two edges change places
MAX_FILE_BYTES = 600_000_000


class MeshError(ValueError):
    """The file is not a mesh this module reads."""


# Barycentric points: where the Jacobian of a curved element is examined, and a rule exact for cubic polynomials.
_CORNERS = np.eye(4)
_CHECKED = np.vstack([_CORNERS, [(_CORNERS[a] + _CORNERS[b]) / 2 for a, b in EDGES], np.full((1, 4), 0.25)])
_RULE = [(np.full(4, 0.25), -0.8), *((np.where(np.arange(4) == i, 0.5, 1 / 6), 0.45) for i in range(4))]
# Seven points on a triangle, exact for polynomials of degree five (Dunavant, 1985).
_A, _B = 0.059715871789770, 0.797426985353087
_WA, _WB = 0.132394152788506, 0.125939180544827
_FACE_RULE = [
    (np.full(3, 1 / 3), 0.225),
    *((np.where(np.arange(3) == i, _A, (1 - _A) / 2), _WA) for i in range(3)),
    *((np.where(np.arange(3) == i, _B, (1 - _B) / 2), _WB) for i in range(3)),
]


def _shape(point: Array, count: int) -> tuple[Array, Array]:
    """An element's shape functions at a barycentric point, and their derivatives (one row per function)."""
    corners = len(point)
    if count == corners:
        return point, np.eye(corners)
    edges = EDGES if corners == 4 else EDGES[:3]
    values = [*(point * (2 * point - 1)), *(4 * point[a] * point[b] for a, b in edges)]
    slopes = np.zeros((count, corners))
    slopes[range(corners), range(corners)] = 4 * point - 1
    for row, (a, b) in enumerate(edges, corners):
        slopes[row, a], slopes[row, b] = 4 * point[b], 4 * point[a]
    return np.asarray(values), slopes


@dataclass(frozen=True)
class Mesh:
    """`tets` and each patch of `patches` hold node numbers; `patches` has only faces on the boundary, turned outwards."""

    nodes: Array
    tets: Array
    patches: dict[str, Array] = field(default_factory=dict)

    @property
    def order(self) -> int:
        return 2 if self.tets.shape[1] == 10 else 1

    @cached_property
    def _faces(self) -> tuple[Array, Array, Array]:
        """(key, element, local index) of every element face, sorted by key; a face inside the mesh is there twice."""
        count, m = len(self.nodes), len(self.tets)
        keys = np.concatenate([_keys(self.tets[:, list(face)], count) for face in FACES])
        order = np.argsort(keys, kind="stable")
        return keys[order], np.tile(np.arange(m), 4)[order], np.repeat(np.arange(4), m)[order]

    def determinants(self, point: Array) -> Array:
        """The Jacobian determinant of every element at one barycentric point."""
        _, slopes = _shape(point, self.tets.shape[1])
        along = np.einsum("mnx,nk->mkx", self.nodes[self.tets], slopes)
        jacobian = along[:, 1:] - along[:, :1]
        return np.asarray(np.einsum("mx,mx->m", jacobian[:, 0], np.cross(jacobian[:, 1], jacobian[:, 2])))

    @cached_property
    def surface(self) -> Array:
        """The corners of the faces on the outside, turned outwards. For pictures; the checks use `patches`."""
        keys, element, local = self._faces
        _, first, count = np.unique(keys, return_index=True, return_counts=True)
        outer = first[count == 1]
        return _outward(self, self.tets[element[outer][:, None], np.asarray(FACES)[local[outer]]])

    @cached_property
    def body_weights(self) -> Array:
        """The volume that belongs to each node: the integral of its shape function."""
        out = np.zeros(len(self.nodes))
        for point, weight in _RULE:
            values, _ = _shape(point, self.tets.shape[1])
            np.add.at(out, self.tets, np.outer(self.determinants(point) * weight / 6, values))
        return out

    def face_weights(self, patch: str) -> tuple[Array, Array]:
        """For each node, the area of a patch that belongs to it, and that area as a vector along the outward normal."""
        faces = self.patches[patch]
        area, vector = np.zeros(len(self.nodes)), np.zeros((len(self.nodes), 3))
        for point, weight in _FACE_RULE:
            values, slopes = _shape(point, faces.shape[1])
            along = np.einsum("fnx,nk->fkx", self.nodes[faces], slopes)
            normal = np.cross(along[:, 1] - along[:, 0], along[:, 2] - along[:, 0]) * weight / 2
            np.add.at(area, faces, np.outer(np.linalg.norm(normal, axis=1), values))
            np.add.at(vector, faces, normal[:, None, :] * values[None, :, None])
        return area, vector


def _keys(triples: Array, count: int) -> Array:
    """One number per face, the same whatever the order of its corners."""
    low, middle, high = np.sort(triples[:, :3], axis=1).T.astype(np.int64)
    return np.asarray((low * count + middle) * count + high)


def read_msh(path: Path) -> Mesh:
    """Read an MSH 2.2 text file."""
    if path.stat().st_size > MAX_FILE_BYTES:
        raise MeshError("the mesh file is too large")
    data = path.read_bytes()
    try:
        if section(data, "MeshFormat").split()[:2] != [b"2.2", b"0"]:
            raise MeshError("the mesh is not in the MSH 2.2 text format")
        names = _physical_names(section(data, "PhysicalNames"))
        count, _, rows = section(data, "Nodes").partition(b"\n")
        table = np.fromstring(rows, sep=" ").reshape(int(count), 4)
        ids = table[:, 0].astype(np.int64)
        if not np.isfinite(table).all():
            raise MeshError("a node has no finite position")
        lookup = np.full(int(ids.max()) + 1, -1)
        lookup[ids] = np.arange(len(ids))
        tets, faces = _elements(section(data, "Elements"), names, lookup)
    except MeshError:
        raise
    except (ValueError, IndexError, OverflowError) as exc:
        raise MeshError(f"the mesh file is damaged ({type(exc).__name__})") from None
    mesh = Mesh(table[:, 1:], tets)
    return Mesh(mesh.nodes, mesh.tets, {name: _outward(mesh, triangles) for name, triangles in faces.items()})


def section(data: bytes, name: str) -> bytes:
    start, end = data.find(b"$" + name.encode()), data.find(b"$End" + name.encode())
    if start < 0 or end < 0:
        raise MeshError(f"the mesh file has no {name} section")
    return data[data.index(b"\n", start) + 1:end]


def _physical_names(text: bytes) -> dict[tuple[int, int], str]:
    out = {}
    for line in text.decode("utf-8", "replace").splitlines()[1:]:
        dimension, tag, name = line.split(None, 2)
        out[int(dimension), int(tag)] = name.strip().strip('"')
    return out


def _elements(text: bytes, names: dict[tuple[int, int], str], lookup: Array) -> tuple[Array, dict[str, Array]]:
    lines = text.split(b"\n")[1:]
    by_kind: dict[bytes, list[bytes]] = {}
    for line in lines:
        start = line.split(None, 2)
        if start:
            by_kind.setdefault(start[1], []).append(line)
    tets: list[Array] = []
    faces: dict[str, list[Array]] = {}
    for kind, rows in by_kind.items():
        solid, flat = _TETRA.get(int(kind)), _TRIANGLE.get(int(kind))
        size = solid or flat
        if size is None:
            raise MeshError(f"the mesh has elements of a kind that is not read ({int(kind)})")
        # number, kind, 2, physical group, entity, nodes...
        table = np.fromstring(b" ".join(rows), sep=" ", dtype=np.int64).reshape(len(rows), 5 + size)
        nodes = lookup[table[:, 5:]]
        if (table[:, 2] != 2).any() or (table[:, 5:] < 1).any() or (nodes < 0).any():
            raise MeshError("an element names a node that does not exist")
        if solid:
            tets.append(nodes[:, _FROM_GMSH] if solid == 10 else nodes)
            continue
        for tag in np.unique(table[:, 3]):
            faces.setdefault(names[2, int(tag)], []).append(nodes[table[:, 3] == tag])
    if len(tets) != 1:
        raise MeshError("the mesh has no solid elements" if not tets else "the mesh mixes element orders")
    return tets[0], {name: np.concatenate(parts) for name, parts in faces.items()}


def _outward(mesh: Mesh, triangles: Array) -> Array:
    """The triangles that lie on the boundary, turned so that their normals point out of the material."""
    keys, element, local = mesh._faces
    wanted = _keys(triangles, len(mesh.nodes))
    first = np.searchsorted(keys, wanted)
    inside = first < len(keys)
    first = np.where(inside, first, 0)
    once = np.where(first + 1 < len(keys), keys[np.minimum(first + 1, len(keys) - 1)] != wanted, True)
    good = inside & (keys[first] == wanted) & once
    triangles, first = triangles[good], first[good]
    opposite = mesh.nodes[mesh.tets[element[first], local[first]]]
    a, b, c = (mesh.nodes[triangles[:, i]] for i in range(3))
    inwards = np.einsum("fx,fx->f", np.cross(b - a, c - a), opposite - a) > 0
    turned = triangles[:, [0, 2, 1]] if triangles.shape[1] == 3 else triangles[:, [0, 2, 1, 5, 4, 3]]
    return np.where(inwards[:, None], turned, triangles)


def measure(mesh: Mesh) -> dict[str, Any]:
    """What the L2 gate needs (tribos.verify.physical.verify_mesh).

    An element is inverted when its Jacobian determinant is zero or negative at a corner, the middle of an edge or the
    centre. The scaled Jacobian is that of its corners (1 for a regular tetrahedron), times the least over the largest
    determinant inside it when its edges are curved. Skewness compares its volume with the regular tetrahedron in the same
    sphere. Non-orthogonality is the angle between a face's normal and the line between the centres on its two sides.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        points = _CHECKED if mesh.order == 2 else _CHECKED[-1:]
        dets = np.stack([mesh.determinants(p) for p in points])
        least, most = dets.min(axis=0), dets.max(axis=0)
        a, b, c, d = (mesh.nodes[mesh.tets[:, i]] for i in range(4))
        u, v, w = b - a, c - a, d - a
        six_volumes = np.einsum("mx,mx->m", u, np.cross(v, w))
        lengths = [np.linalg.norm(x, axis=1) for x in (u, v, w, c - b, d - b, d - c)]
        ab, ac, ad, bc, bd, cd = lengths
        at_corners = np.max([ab * ac * ad, ab * bc * bd, ac * bc * cd, ad * bd * cd], axis=0)
        scaled = np.sqrt(2) * six_volumes / at_corners * (least / most if mesh.order == 2 else 1.0)
        squares = [np.einsum("mx,mx->m", x, x)[:, None] for x in (u, v, w)]
        radius = np.linalg.norm(
            squares[0] * np.cross(v, w) + squares[1] * np.cross(w, u) + squares[2] * np.cross(u, v), axis=1
        ) / (2 * np.abs(six_volumes))
        skewness = 1 - np.abs(six_volumes) / 6 / (8 * np.sqrt(3) / 27 * radius**3)
    return {
        "elements": len(mesh.tets),
        "nodes": len(mesh.nodes),
        "inverted": int(np.count_nonzero(~(least > 0))),
        "min_jacobian": float(least.min()),
        "min_scaled_jacobian": float(np.where(np.isfinite(scaled), scaled, -1.0).min()),
        "max_skewness": float(np.where(np.isfinite(skewness), skewness, 1.0).max()),
        "max_non_orthogonality_deg": _non_orthogonality(mesh),
        "patches": {name: len(faces) for name, faces in mesh.patches.items()},
        "volume_m3": float(mesh.body_weights.sum()),
    }


def _non_orthogonality(mesh: Mesh) -> float:
    keys, element, local = mesh._faces
    twice = np.flatnonzero(keys[1:] == keys[:-1])
    if not len(twice):
        return 0.0
    corners = mesh.nodes[mesh.tets[:, :4]]
    centres = corners.mean(axis=1)
    own, other = element[twice], element[twice + 1]
    face = np.asarray(FACES)[local[twice]]
    a, b, c = (corners[own, face[:, i]] for i in range(3))
    normal, line = np.cross(b - a, c - a), centres[other] - centres[own]
    with np.errstate(divide="ignore", invalid="ignore"):
        cosine = np.einsum("fx,fx->f", normal, line) / np.linalg.norm(normal, axis=1) / np.linalg.norm(line, axis=1)
    return float(np.degrees(np.arccos(np.clip(np.where(np.isfinite(cosine), cosine, -1.0), -1, 1))).max())


__all__ = ["EDGES", "Mesh", "MeshError", "VOLUME", "measure", "read_msh"]
