"""Measurements on a part's triangulated surface (its STL file), made on the host.

The CAD kernel reports that a solid is valid and closed. These functions look at the exported surface itself, so the
geometry gate rests on two independent readings: whether the surface is closed, the volume it encloses, how thin the
walls are, and whether a through hole really is open from side to side.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

MAX_TRIANGLES = 400_000
_SAMPLES = 2000
_ASCII_VERTEX_RE = re.compile(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)")


class SurfaceError(ValueError):
    """The file is not a readable triangulated surface."""


@dataclass(frozen=True)
class Surface:
    """Triangles in metres, shape (n, 3, 3), wound so that their normals point outward."""

    triangles: Array

    @cached_property
    def _cross(self) -> Array:
        a, b, c = (self.triangles[:, i] for i in range(3))
        return np.cross(b - a, c - a)

    @cached_property
    def areas(self) -> Array:
        return np.asarray(np.linalg.norm(self._cross, axis=1) / 2)

    @cached_property
    def normals(self) -> Array:
        return np.asarray(self._cross / np.maximum(2 * self.areas, 1e-300)[:, None])

    @cached_property
    def size(self) -> float:
        """The diagonal of the bounding box."""
        points = self.triangles.reshape(-1, 3)
        return float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))

    @property
    def volume(self) -> float:
        """The enclosed volume (divergence theorem); negative when the triangles are wound inside out."""
        a, b, c = (self.triangles[:, i] for i in range(3))
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)

    def open_edges(self) -> int:
        """Edges that are not shared by exactly two triangles running in opposite directions; 0 when watertight."""
        points = self.triangles.reshape(-1, 3)
        grid = np.round(points / (max(self.size, 1e-12) * 1e-6)).astype(np.int64)
        _, index = np.unique(grid, axis=0, return_inverse=True)
        corners = index.reshape(-1, 3)
        # A triangle whose corners coincide after rounding has no area and closes nothing.
        solid = (corners[:, 0] != corners[:, 1]) & (corners[:, 1] != corners[:, 2]) & (corners[:, 2] != corners[:, 0])
        corners = corners[solid]
        start = corners.reshape(-1)
        end = np.roll(corners, -1, axis=1).reshape(-1)
        count = int(index.max()) + 1 if index.size else 1
        forward, repeats = np.unique(start * count + end, return_counts=True)
        backward = np.unique(end * count + start)
        return int((repeats > 1).sum()) + int(np.setxor1d(forward, backward, assume_unique=True).size)

    def ray_hits(self, origins: Array, directions: Array) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], Array]:
        """Every crossing of the rays with the surface: (ray, triangle, distance), distances of either sign."""
        a = self.triangles[:, 0]
        e1, e2 = self.triangles[:, 1] - a, self.triangles[:, 2] - a
        rays, triangles, distances = [], [], []
        step = max(1, 4_000_000 // max(1, len(a)))
        for first in range(0, len(origins), step):
            o, d = origins[first:first + step, None], directions[first:first + step, None]
            p = np.cross(d, e2[None])
            det = np.einsum("rti,ti->rt", p, e1)
            with np.errstate(divide="ignore", invalid="ignore"):
                s = o - a[None]
                u = np.einsum("rti,rti->rt", s, p) / det
                q = np.cross(s, e1[None])
                v = np.einsum("rti,rti->rt", np.broadcast_to(d, q.shape), q) / det
                t = np.einsum("rti,ti->rt", q, e2) / det
                hit = (np.abs(det) > 1e-300) & (u >= 0) & (v >= 0) & (u + v <= 1) & np.isfinite(t)
            r, k = np.nonzero(hit)
            rays.append(r + first)
            triangles.append(k)
            distances.append(t[r, k])
        if not rays:
            return np.empty(0, np.intp), np.empty(0, np.intp), np.empty(0)
        return np.concatenate(rays), np.concatenate(triangles), np.concatenate(distances)

    def min_wall(self) -> float | None:
        """The least thickness found by looking straight into the material from points spread over the surface.

        Only a surface that faces away (within 60 degrees) ends a wall: at a sharp edge the ray leaves through the
        neighbouring face at once, which is the edge and not a thin wall. None when no opposite surface was found.
        """
        points, owners = self._sample()
        inward = -self.normals[owners]
        start = self.size * 1e-7
        ray, triangle, distance = self.ray_hits(points, inward)
        facing = np.einsum("ij,ij->i", self.normals[triangle], inward[ray])
        walls = distance[(distance > start) & (facing > 0.5)]
        return float(walls.min()) if walls.size else None

    def _sample(self) -> tuple[Array, npt.NDArray[np.intp]]:
        """Points spread over the surface in proportion to the area, the same ones every time."""
        order = np.flatnonzero(self.areas > 0)
        if len(order) > _SAMPLES:  # a fine surface: every k-th triangle is dense enough
            order = order[:: len(order) // _SAMPLES + 1]
        share = np.ceil(self.areas[order] / self.areas[order].sum() * _SAMPLES).astype(int)
        owners = np.repeat(order, share)
        number = np.concatenate([np.arange(1, n + 1) for n in share])
        u, v = (number * 0.7548776662466927) % 1, (number * 0.5698402909980532) % 1  # the R2 sequence
        over = u + v > 1
        u, v = np.where(over, 1 - u, u), np.where(over, 1 - v, v)
        first = number == 1  # one point per triangle is its centre
        u, v = np.where(first, 1 / 3, u), np.where(first, 1 / 3, v)
        a, b, c = (self.triangles[owners, i] for i in range(3))
        return a + u[:, None] * (b - a) + v[:, None] * (c - a), owners

    def blocked(self, point: Array, direction: Array) -> bool:
        """Whether the straight line through `point` meets any material."""
        ray, _, _ = self.ray_hits(point[None], direction[None])
        return bool(ray.size)


def read_stl(data: bytes, scale: float = 1e-3) -> Surface:
    """A binary or text STL file. `scale` converts its unit to metres (STL has none; ours are in millimetres)."""
    triangles: Array
    count = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else 0
    if len(data) >= 84 and len(data) == 84 + 50 * count:
        if count > MAX_TRIANGLES:
            raise SurfaceError(f"the surface has {count} triangles, more than {MAX_TRIANGLES}")
        record = np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("attribute", "<u2")])
        triangles = np.frombuffer(data, dtype=record, offset=84)["points"].astype(np.float64)
    else:
        numbers = [tuple(float(x) for x in m) for m in _ASCII_VERTEX_RE.findall(data)]
        if not numbers or len(numbers) % 3 or len(numbers) > 3 * MAX_TRIANGLES:
            raise SurfaceError("the file is not an STL surface")
        triangles = np.array(numbers, dtype=np.float64).reshape(-1, 3, 3)
    if not len(triangles) or not np.isfinite(triangles).all():
        raise SurfaceError("the surface is empty or has coordinates that are not numbers")
    return Surface(triangles * scale)


def placed(points: Any, part: dict[str, Any], *, direction: bool = False) -> Array:
    """Points (or directions) of a resolved part after its rotations and its translation."""
    out = np.atleast_2d(np.asarray(points, dtype=np.float64))
    for turn in part["rotate"]:
        c, s = math.cos(math.radians(turn["angle"])), math.sin(math.radians(turn["angle"]))
        i = "xyz".index(turn["axis"])
        j, k = (i + 1) % 3, (i + 2) % 3
        matrix = np.eye(3)
        matrix[j, j], matrix[j, k], matrix[k, j], matrix[k, k] = c, -s, s, c
        out = out @ matrix.T
    return out if direction else out + np.asarray(part["translate"], dtype=np.float64)


__all__ = ["Surface", "SurfaceError", "placed", "read_stl"]
