"""Shapes, files and runners the continuum tests share. No solver is needed."""

from __future__ import annotations

import json
import struct
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tribos.continuum.runner import SolverJob, SolverRun, Status

ALUMINIUM = {"id": "al6061_t6"}
Files = dict[str, bytes]


def box_triangles(low: Sequence[float], high: Sequence[float], *, inside_out: bool = False) -> np.ndarray:
    """The 12 triangles of a block, normals outward; inward for a cavity."""
    corner = [[(low, high)[i][0], (low, high)[j][1], (low, high)[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
             (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    triangles = np.array([[corner[i] for i in face] for face in faces], dtype=float)
    return triangles[:, ::-1] if inside_out else triangles


def stl(triangles: np.ndarray) -> bytes:
    """A binary STL in millimetres from triangles in metres."""
    out = bytearray(b"\0" * 80 + struct.pack("<I", len(triangles)))
    for triangle in triangles * 1000:
        out += struct.pack("<12fH", 0, 0, 0, *triangle.reshape(-1), 0)
    return bytes(out)


def plate_spec(**changes: Any) -> dict[str, Any]:
    """A plate of 50 x 40 x 6 mm."""
    return {
        "parameters": {"width": "50 mm"},
        "parts": [
            {"name": "plate", "material": ALUMINIUM, "features": [{"kind": "box", "size": ["width", "40 mm", "6 mm"]}]}
        ],
        **changes,
    }


def solid_facts(name: str, size: Sequence[float], at: Sequence[float] = (0, 0, 0), **changes: Any) -> dict[str, Any]:
    """What the CAD driver reports for a sound block."""
    x, y, z = size
    volume = x * y * z
    return {
        "name": name, "valid": True, "solids": 1, "closed": True, "volume_m3": volume,
        "area_m2": 2 * (x * y + y * z + z * x),
        "bbox_m": [list(at), [a + s for a, s in zip(at, size, strict=True)]],
        "centre_m": [a + s / 2 for a, s in zip(at, size, strict=True)], "faces": 6, "holes": [],
        "step": {"solids": 1, "volume_m3": volume * (1 + 1e-9), "valid": True}, **changes,
    }


def cad_files(blocks: dict[str, tuple[Sequence[float], Sequence[float]]], labels: Sequence[str], **report: Any) -> Files:
    """The CAD driver's output for blocks given as name: (size, position), with rebuilds that all succeed."""
    parts = [solid_facts(n, size, at) for n, (size, at) in blocks.items()]
    names = list(blocks)
    pairs = [{"parts": [a, b], "overlap_m3": 0.0, "distance_m": 0.0} for i, a in enumerate(names) for b in names[i + 1:]]
    facts = {"kernel": "fake", "parts": parts, "pairs": pairs,
             "rebuilds": [{"label": label, "parts": parts} for label in labels], **report}
    files = {"cad.json": json.dumps(facts).encode(), "cad.log": b""}
    for name, (size, at) in blocks.items():
        files[f"{name}.step"] = b"ISO-10303-21;"
        files[f"{name}.stl"] = stl(box_triangles(at, [a + s for a, s in zip(at, size, strict=True)]))
    return files


def plate_files(**report: Any) -> Files:
    return cad_files({"plate": ((0.05, 0.04, 0.006), (0, 0, 0))}, ["width -5%", "width +5%"], **report)


class FakeRunner:
    """Answers every job with prepared files. `answer` gets the job and returns the files, or a whole SolverRun."""

    def __init__(self, answer: Callable[[SolverJob], Files | SolverRun] | Files, status: Status = "ok", exit_code: int = 0):
        self.answer, self.status, self.exit_code = answer, status, exit_code
        self.jobs: list[SolverJob] = []

    def run(self, job: SolverJob, keep: Path) -> SolverRun:
        self.jobs.append(job)
        result = self.answer(job) if callable(self.answer) else self.answer
        if isinstance(result, SolverRun):
            return result
        run = SolverRun(self.status, steps=[{"name": s.name, "exit": self.exit_code, "seconds": 0.1} for s in job.steps],
                        environment={"backend": "fake", "isolated": True})
        for name, content in result.items():
            target = keep / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            run.files[name] = target
        return run


__all__ = ["ALUMINIUM", "FakeRunner", "box_triangles", "cad_files", "plate_files", "plate_spec", "solid_facts", "stl"]
