"""Pictures of a run (tribos/continuum/render.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.continuum.fake_solvers import block
from tests.continuum.fakes import box_triangles
from tribos.continuum.mesh import Mesh
from tribos.continuum.render import field_picture, keep_picture, shape_picture
from tribos.continuum.surface import Surface

PNG = b"\x89PNG\r\n\x1a\n"


def test_the_shape_is_drawn() -> None:
    picture = shape_picture([box_triangles((0, 0, 0), (0.1, 0.05, 0.02)), box_triangles((0, 0, 0.02), (0.02, 0.02, 0.05))])
    assert picture.startswith(PNG) and len(picture) > 10_000


def test_a_field_is_drawn_on_the_outside_of_a_mesh() -> None:
    mesh = Mesh(*block((0.1, 0.02, 0.02), (5, 2, 2)))
    faces = mesh.surface
    assert len(faces) == 2 * 2 * (5 * 2 + 5 * 2 + 2 * 2)
    assert Surface(mesh.nodes[faces]).volume == pytest.approx(0.1 * 0.02 * 0.02)  # turned outwards, and closed
    assert field_picture(mesh.nodes, faces, mesh.nodes[:, 0] * 1e3, "x [mm]").startswith(PNG)


def test_a_picture_that_fails_is_left_out(tmp_path: Path) -> None:
    keep_picture(tmp_path / "a.png", lambda: shape_picture([np.zeros((0, 3, 3))]))
    assert not (tmp_path / "a.png").exists()
