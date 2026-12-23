"""Independent measurements on the exported surface (tribos/continuum/surface.py)."""

from __future__ import annotations

import numpy as np
import pytest

from tests.continuum.fakes import box_triangles, stl
from tribos.continuum.surface import Surface, SurfaceError, placed, read_stl

PLATE = box_triangles((0, 0, 0), (0.05, 0.04, 0.006))


def test_a_closed_block() -> None:
    surface = read_stl(stl(PLATE))
    assert surface.open_edges() == 0
    assert surface.volume == pytest.approx(0.05 * 0.04 * 0.006, rel=1e-6)
    assert surface.min_wall() == pytest.approx(0.006, rel=1e-5)


def test_a_missing_or_flipped_triangle_is_a_leak() -> None:
    assert Surface(PLATE[:-1]).open_edges() == 3 * 2  # the three edges, in both directions
    flipped = PLATE.copy()
    flipped[0] = flipped[0][::-1]
    assert Surface(flipped).open_edges() > 0


def test_a_thin_wall_beside_a_cavity_is_found() -> None:
    hollow = np.concatenate([box_triangles((0, 0, 0), (0.1, 0.1, 0.1)),
                             box_triangles((0.002, 0.01, 0.01), (0.09, 0.09, 0.09), inside_out=True)])
    surface = Surface(hollow)
    assert surface.open_edges() == 0
    assert surface.volume == pytest.approx(0.1**3 - 0.088 * 0.08**2)
    assert surface.min_wall() == pytest.approx(0.002)


def test_a_line_through_material_is_blocked() -> None:
    surface = Surface(PLATE)
    up = np.array([0.0, 0.0, 1.0])
    assert surface.blocked(np.array([0.021, 0.013, -1.0]), up)
    assert surface.blocked(np.array([0.021, 0.013, 1.0]), up)  # behind the point too
    assert not surface.blocked(np.array([0.2, 0.013, 0.0]), up)


def test_text_files_read_too_and_broken_ones_do_not() -> None:
    lines = ["solid"]
    for triangle in PLATE * 1000:
        lines += ["facet normal 0 0 0", "outer loop", *(f"vertex {x} {y} {z}" for x, y, z in triangle), "endloop", "endfacet"]
    assert read_stl("\n".join([*lines, "endsolid"]).encode()).volume == pytest.approx(1.2e-5)
    broken = PLATE.copy()
    broken[0, 0, 0] = np.nan
    for data in (b"", b"solid\nendsolid", b"\0" * 84, stl(PLATE)[:-10], stl(broken)):
        with pytest.raises(SurfaceError):
            read_stl(data)


def test_placement_turns_before_it_moves() -> None:
    part = {"rotate": [{"axis": "z", "angle": 90.0}], "translate": [1.0, 0.0, 0.0]}
    assert placed([1.0, 0.0, 0.0], part)[0] == pytest.approx([1.0, 1.0, 0.0])
    assert placed([1.0, 0.0, 0.0], part, direction=True)[0] == pytest.approx([0.0, 1.0, 0.0])
