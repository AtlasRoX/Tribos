"""Pictures of a run for people: the shape from three sides and at an angle, and the stress on the surface.

Drawn on the host with Matplotlib from the files the solver wrote. They are illustrations: no gate reads them, and a
picture that cannot be drawn never changes a result.
"""

from __future__ import annotations

import io
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .surface import Array

logger = logging.getLogger(__name__)

MAX_FACES = 60_000
_VIEWS = (("Front (x, z)", (0, -1, 0), (0, 0, 1)), ("Side (y, z)", (1, 0, 0), (0, 0, 1)),
          ("Top (x, y)", (0, 0, 1), (0, 1, 0)), ("Isometric", (1, -1, 0.8), (0, 0, 1)))
_LIGHT = np.array([0.35, 0.45, 0.82])
_PART_COLOURS = ("#7c93b2", "#c9975b", "#6fa287", "#b3778b", "#8b83b8", "#a8a35e")


def _camera(towards: Sequence[float], up: Sequence[float]) -> Array:
    """Rows: right, up, and towards the viewer."""
    out = np.asarray(towards, dtype=float) / np.linalg.norm(towards)
    right = np.cross(np.asarray(up, dtype=float), out)
    right /= np.linalg.norm(right)
    return np.vstack([right, np.cross(out, right), out])


def _draw(axes: Any, triangles: Array, colours: Array, camera: Array) -> None:
    """Paint the triangles from back to front, shaded by their direction. Millimetres."""
    from matplotlib.collections import PolyCollection

    seen = triangles @ camera.T * 1e3
    normal = np.cross(seen[:, 1] - seen[:, 0], seen[:, 2] - seen[:, 0])
    length = np.linalg.norm(normal, axis=1)
    facing = normal[:, 2] > 1e-9 * np.maximum(length, 1e-300)
    seen, normal, colours = seen[facing], normal[facing] / length[facing, None], colours[facing]
    order = np.argsort(seen[:, :, 2].mean(axis=1))
    shade = (0.55 + 0.45 * np.clip(normal @ _LIGHT, 0, 1))[:, None]
    painted = np.clip(colours * shade, 0, 1)[order]
    axes.add_collection(PolyCollection(seen[order][:, :, :2], facecolors=painted, edgecolors=painted, linewidths=0.3))
    axes.set_aspect("equal")
    axes.autoscale_view()


def _figure(width: float, height: float) -> Any:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width, height), dpi=130, layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def _png(figure: Any) -> bytes:
    out = io.BytesIO()
    figure.savefig(out, format="png")
    return out.getvalue()


def shape_picture(parts: Sequence[Array]) -> bytes:
    """Three orthographic views and an isometric one of the parts' surfaces (triangles in metres)."""
    from matplotlib.colors import to_rgb

    triangles = np.concatenate(parts)
    if not 0 < len(triangles) <= MAX_FACES:
        raise ValueError(f"{len(triangles)} triangles cannot be drawn")
    colours = np.concatenate([
        np.tile(to_rgb(_PART_COLOURS[i % len(_PART_COLOURS)]), (len(p), 1)) for i, p in enumerate(parts)
    ])
    figure = _figure(9, 7)
    for axes, (name, towards, up) in zip(figure.subplots(2, 2).ravel(), _VIEWS, strict=True):
        _draw(axes, triangles, colours, _camera(towards, up))
        axes.set_title(name, fontsize=10)
        axes.tick_params(labelsize=7)
        if name == "Isometric":
            axes.set_axis_off()
        else:
            axes.set_xlabel("mm", fontsize=8)
    return _png(figure)


def field_picture(nodes: Array, faces: Array, values: Array, label: str) -> bytes:
    """A nodal field on the surface of a mesh, seen from two opposite corners."""
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    if not 0 < len(faces) <= MAX_FACES:
        raise ValueError(f"{len(faces)} faces cannot be drawn")
    scale = Normalize(0.0, float(values.max()) or 1.0)
    colours = colormaps["viridis"](scale(values[faces].mean(axis=1)))[:, :3]
    figure = _figure(10, 4.5)
    both = figure.subplots(1, 2)
    for axes, towards in zip(both, ((1, -1, 0.8), (-1, 1, -0.8)), strict=True):
        _draw(axes, nodes[faces], colours, _camera(towards, (0, 0, 1)))
        axes.set_axis_off()
    both[0].set_title("From the front, above", fontsize=9)
    both[1].set_title("From the back, below", fontsize=9)
    figure.colorbar(ScalarMappable(scale, "viridis"), ax=list(both), label=label, shrink=0.85)
    return _png(figure)


def keep_picture(path: Path, draw: Callable[[], bytes]) -> None:
    """Write a picture; one that cannot be drawn is left out."""
    try:
        path.write_bytes(draw())
    except Exception as exc:  # noqa: BLE001 - an illustration must never cost a result
        logger.info("Continuum: no picture %s: %s: %s", path.name, type(exc).__name__, exc)


__all__ = ["field_picture", "keep_picture", "shape_picture"]
