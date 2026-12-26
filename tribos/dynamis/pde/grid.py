"""Rectangular grids and boundary conditions for the PDE solvers.

A grid is a uniform lattice on a rectangular domain, one axis per dimension. A bounded axis includes both end
points; a periodic axis leaves out its right end, which is the same point as the left one, so the ring has no
duplicated node. Boundary conditions are named per edge ("x0", "x1", "y0", "y1") and are one of:

- dirichlet: the value u = g is prescribed;
- neumann: the outward normal derivative du/dn = g is prescribed (0 is an insulated or reflecting edge);
- robin: a surface cooled or heated by a fluid, -k du/dn = h (u - u_inf), given as {"h": h, "k": k, "u_inf": u_inf};
- periodic: the field wraps around (both edges of the axis must be periodic).

A prescribed g (or u_inf) is a number or an expression in x, y and t, parsed through the safe parser.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from .expressions import evaluate_points, parse_field

# The edges of a domain, in the order they are used.
EDGE_NAMES: tuple[str, ...] = ("x0", "x1", "y0", "y1")
AXIS_NAMES: tuple[str, ...] = ("x", "y")
BOUNDARY_KINDS: tuple[str, ...] = ("dirichlet", "neumann", "robin", "periodic")
_KIND_ALIASES = {"convection": "robin", "convective": "robin"}
# The names a convection edge's values may carry.
_ROBIN_KEYS = {"h": "h", "k": "k", **dict.fromkeys(("u_inf", "t_inf", "t_fluid", "u_ref"), "u_inf")}
ROBIN_FORM = '{"h": 25, "k": 0.6, "u_inf": 20}'


@dataclass(frozen=True)
class Grid:
    """A uniform rectangular grid: one coordinate array per axis, and whether each axis is periodic."""

    axes: tuple[np.ndarray, ...]
    periodic: tuple[bool, ...]
    domain: tuple[tuple[float, float], ...]

    @property
    def dimension(self) -> int:
        return len(self.axes)

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of points per axis."""
        return tuple(len(a) for a in self.axes)

    @property
    def spacing(self) -> tuple[float, ...]:
        """The grid spacing per axis."""
        return tuple(float(a[1] - a[0]) for a in self.axes)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    def mesh(self) -> list[np.ndarray]:
        """The coordinate meshes, indexed [x, y]."""
        return list(np.meshgrid(*self.axes, indexing="ij"))

    def weights(self) -> np.ndarray:
        """Quadrature weights: the trapezoidal rule on a bounded axis and the rectangle rule on a periodic one.

        These are the weights under which the discrete Laplacian with Neumann ghost points is symmetric, so the mass
        and the energy they measure are the quantities the schemes conserve exactly.
        """
        out = np.ones(self.shape)
        for axis, (coords, periodic) in enumerate(zip(self.axes, self.periodic, strict=True)):
            w = np.full(len(coords), self.spacing[axis])
            if not periodic:
                w[0] *= 0.5
                w[-1] *= 0.5
            shape = [1] * self.dimension
            shape[axis] = len(coords)
            out = out * w.reshape(shape)
        return out


def make_grid(domain: tuple[tuple[float, float], ...], num_points: int, periodic: tuple[bool, ...]) -> Grid:
    """A uniform grid on `domain` with `num_points` points per axis (a periodic axis leaves out its right end)."""
    axes: list[np.ndarray] = []
    for axis, (lo, hi) in enumerate(domain):
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            raise ValueError(f"Domain interval {axis} must be a finite, increasing range, got ({lo}, {hi}).")
        axes.append(np.linspace(float(lo), float(hi), int(num_points), endpoint=not periodic[axis]))
    return Grid(axes=tuple(axes), periodic=tuple(bool(p) for p in periodic), domain=tuple(domain))


def normalise_boundary(boundary: dict[str, Any] | str | None, dimension: int) -> dict[str, str]:
    """The boundary kind of every edge of the domain; an edge the caller left out is Dirichlet.

    A single string applies to every edge. An axis key ("x": "periodic") applies to both edges of that axis. Only
    the edges of the dimension in play are kept, so a 1D problem cannot silently carry a "y0" condition.
    """
    names = EDGE_NAMES[: 2 * dimension]
    if isinstance(boundary, str):
        raw: dict[str, Any] = dict.fromkeys(names, boundary)
    else:
        raw = {}
        for key, value in (boundary or {}).items():
            key = str(key).strip().lower()
            if key in AXIS_NAMES:
                raw.setdefault(f"{key}0", value)
                raw.setdefault(f"{key}1", value)
            else:
                raw[key] = value
    unknown = sorted(set(raw) - set(EDGE_NAMES))
    if unknown:
        raise ValueError(f"Unknown boundary edge(s) {unknown}; the edges are {', '.join(names)}.")
    extra = sorted(set(raw) - set(names))
    if extra:
        raise ValueError(f"A {dimension}D domain has no edge(s) {extra}; its edges are {', '.join(names)}.")
    out: dict[str, str] = {}
    for name in names:
        kind = str(raw.get(name, "dirichlet")).strip().lower()
        kind = _KIND_ALIASES.get(kind, kind)
        if kind not in BOUNDARY_KINDS:
            raise ValueError(
                f"Unknown boundary condition {raw.get(name)!r} on edge {name!r}; expected one of {', '.join(BOUNDARY_KINDS)}."
            )
        out[name] = kind
    for axis in AXIS_NAMES[:dimension]:
        if (out[f"{axis}0"] == "periodic") != (out[f"{axis}1"] == "periodic"):
            raise ValueError(f"Edge {axis}0 or {axis}1 is periodic but the other is not; a periodic axis must close on itself.")
    return out


def periodic_axes(boundary: dict[str, str], dimension: int) -> tuple[bool, ...]:
    return tuple(boundary[f"{axis}0"] == "periodic" for axis in AXIS_NAMES[:dimension])


def _robin_edge(edge: str, value: Any) -> tuple[float, Any]:
    """h/k and u_inf of a convection edge.

    Only the named form is read. An expression such as "25*(20 - u)" does not say whether it is the heat flux or the
    derivative du/dn, and the two differ by the factor k.
    """
    if not isinstance(value, dict):
        raise ValueError(
            f"Edge {edge!r} exchanges heat with a fluid (-k du/dn = h (u - u_inf)): give its boundary value as "
            f"{ROBIN_FORM} with the question's h, k and fluid temperature, not as {value!r}."
        )
    given: dict[str, Any] = {}
    for key, entry in value.items():
        name = _ROBIN_KEYS.get(str(key).strip().lower())
        if name is None or name in given:
            raise ValueError(f"Edge {edge!r}: {key!r} is unknown or given twice; the values are {ROBIN_FORM}.")
        given[name] = entry
    missing = [name for name in ("h", "k", "u_inf") if given.get(name) in (None, "")]
    if missing:
        raise ValueError(f"Edge {edge!r} exchanges heat with a fluid and lacks {', '.join(missing)}; give {ROBIN_FORM}.")
    try:
        h, k = float(given["h"]), float(given["k"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Edge {edge!r}: h and k must be numbers, got {given['h']!r} and {given['k']!r}.") from exc
    if not (math.isfinite(h) and h >= 0.0 and math.isfinite(k) and k > 0.0):
        raise ValueError(f"Edge {edge!r}: h must be zero or more and k positive, got h = {h:g} and k = {k:g}.")
    return h / k, given["u_inf"]


class BoundaryData:
    """The prescribed values on the edges, parsed once and evaluated at any time: g on a Dirichlet or Neumann edge,
    u_inf on a Robin edge, whose h/k is in `transfer`."""

    def __init__(self, grid: Grid, boundary: dict[str, str], values: dict[str, Any] | None, parameters: dict[str, float]):
        self.grid = grid
        self.boundary = boundary
        self._exprs: dict[str, Any] = {}
        self._numbers: dict[str, float] = {}
        self.transfer: dict[str, float] = {}
        symbols = (*AXIS_NAMES[: grid.dimension], "t")
        given = {str(edge).strip().lower(): value for edge, value in (values or {}).items()}
        for axis in AXIS_NAMES[: grid.dimension]:
            if axis in given:  # one value for both edges of an axis, as for the boundary kinds
                both = given.pop(axis)
                given.setdefault(f"{axis}0", both)
                given.setdefault(f"{axis}1", both)
        for edge, kind in boundary.items():
            if kind == "robin":
                self.transfer[edge], given[edge] = _robin_edge(edge, given.get(edge))
            elif isinstance(given.get(edge), dict):
                raise ValueError(f"Edge {edge!r} has the values of a convection edge but is {kind!r}; make it 'robin'.")
            elif kind == "neumann" and isinstance(given.get(edge), str) and re.search(r"\bu\b", given[edge]):
                _robin_edge(edge, given[edge])  # du/dn that depends on u is a convection edge: says how to write it
        for edge, value in given.items():
            if edge not in boundary:
                raise ValueError(f"A boundary value was given for {edge!r}, which is not an edge of this domain.")
            if boundary[edge] == "periodic":
                raise ValueError(f"Edge {edge!r} is periodic and takes no boundary value.")
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self._numbers[edge] = float(value)
            else:
                self._exprs[edge] = parse_field(str(value), symbols=symbols, parameters=parameters)
        self.time_dependent = any("t" in {str(s) for s in e.free_symbols} for e in self._exprs.values())
        self.exchanges = any(v > 0.0 for v in self.transfer.values())
        self.homogeneous = not self._exprs and all(v == 0.0 for v in self._numbers.values()) and not self.exchanges

    def edge_points(self, edge: str) -> dict[str, np.ndarray]:
        """The coordinates of the grid nodes on one edge."""
        axes = self.grid.axes
        if self.grid.dimension == 1:
            return {"x": np.array([axes[0][0] if edge == "x0" else axes[0][-1]])}
        x, y = axes
        if edge in ("x0", "x1"):
            return {"x": np.full(len(y), x[0] if edge == "x0" else x[-1]), "y": y}
        return {"x": x, "y": np.full(len(x), y[0] if edge == "y0" else y[-1])}

    def values(self, edge: str, t: float) -> np.ndarray:
        """g (u_inf on a Robin edge) along one edge at time t (zero when nothing was prescribed)."""
        points = self.edge_points(edge)
        length = len(next(iter(points.values())))
        if edge in self._exprs:
            symbols = (*AXIS_NAMES[: self.grid.dimension], "t")
            out = evaluate_points(self._exprs[edge], points, t=t, symbols=symbols)
            return np.broadcast_to(np.asarray(out, dtype=float), (length,)).copy()
        return np.full(length, self._numbers.get(edge, 0.0))

    def outward_derivative(self, edge: str, t: float, u_edge: Any) -> np.ndarray:
        """du/dn on a Neumann edge (prescribed) or a Robin edge ((h/k)(u_inf - u), from the value on the edge)."""
        if edge in self.transfer:
            return np.asarray(self.transfer[edge] * (self.values(edge, t) - u_edge), dtype=float)
        return self.values(edge, t)

    def inverse_h2(self) -> float:
        """The sum over the axes of 1/h^2, which bounds the discrete Laplacian (its eigenvalues are at most 4 times
        it). A Robin edge adds h_t/(2 h) to its axis, with h_t the h/k of the edge."""
        total = 0.0
        for axis, h in zip(AXIS_NAMES, self.grid.spacing, strict=False):
            total += 1.0 / h**2 + max(self.transfer.get(f"{axis}{end}", 0.0) for end in (0, 1)) / (2.0 * h)
        return total


def edge_slice(edge: str, dimension: int) -> tuple[Any, ...]:
    """The index of an edge's nodes in a field indexed [x] or [x, y]."""
    axis = AXIS_NAMES.index(edge[0])
    index: list[Any] = [slice(None)] * dimension
    if dimension == 1:
        # A slice (not an int) keeps the 1D edge an array, so its length-1 value assigns without conversion.
        index[axis] = slice(0, 1) if edge.endswith("0") else slice(-1, None)
    else:
        index[axis] = 0 if edge.endswith("0") else -1
    return tuple(index)


def dirichlet_mask(grid: Grid, boundary: dict[str, str]) -> np.ndarray:
    """True at every node on a Dirichlet edge (corners included)."""
    mask = np.zeros(grid.shape, dtype=bool)
    for edge, kind in boundary.items():
        if kind == "dirichlet":
            mask[edge_slice(edge, grid.dimension)] = True
    return mask


def dirichlet_values(data: BoundaryData, t: float, out: np.ndarray) -> np.ndarray:
    """Write the Dirichlet values at time t into `out` (a field indexed like the grid) and return it."""
    for edge, kind in data.boundary.items():
        if kind == "dirichlet":
            out[edge_slice(edge, data.grid.dimension)] = data.values(edge, t)
    return out


def neumann_forcing(data: BoundaryData, t: float) -> np.ndarray:
    """The term the edge data adds to the discrete Laplacian, 2 g / h at every node of a Neumann edge.

    With a ghost node u_ghost = u_inner + 2 h g the centred second difference at the edge is
    (2 u_inner - 2 u_edge) / h^2 + 2 g / h: the first part is in the operator, this is the second. On a Robin edge
    g = (h/k)(u_inf - u_edge): the part with u_edge is in the operator and the part with u_inf is here.
    """
    out = np.zeros(data.grid.shape)
    for edge, kind in data.boundary.items():
        if kind in ("neumann", "robin"):
            h = data.grid.spacing[AXIS_NAMES.index(edge[0])]
            out[edge_slice(edge, data.grid.dimension)] += 2.0 * data.transfer.get(edge, 1.0) * data.values(edge, t) / h
    return out


__all__ = [
    "AXIS_NAMES",
    "BOUNDARY_KINDS",
    "EDGE_NAMES",
    "BoundaryData",
    "Grid",
    "dirichlet_mask",
    "dirichlet_values",
    "edge_slice",
    "make_grid",
    "neumann_forcing",
    "normalise_boundary",
    "periodic_axes",
]
