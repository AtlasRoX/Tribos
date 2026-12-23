"""The typed contracts of the continuum package: what to build, mesh and solve, and the compact results.

The language model fills in these specs; it never writes a CAD script, a solver deck or a netlist. Tribos generates
those from the validated spec, so nothing the model writes is executed. Every physical input carries a unit and is
held in SI (see units.py). A result summary holds only numbers a reader needs; raw files stay in the run's directory.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tribos.verify.physical import Requirement

from .units import (
    Acceleration,
    Angle,
    Conductivity,
    Density,
    Dimension,
    Force,
    HeatFlux,
    KinematicViscosity,
    Length,
    PositiveLength,
    Pressure,
    SpecificHeat,
    Stiffness,
    Temperature,
    Velocity,
    Volume,
    dimension_names,
    evaluate_dimension,
)

Axis = Literal["x", "y", "z"]
Name = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,39}$")]
Point = tuple[Dimension, Dimension, Dimension]
Vector = tuple[float, float, float]

MAX_FEATURES = 60
MAX_HOLES = 200


class Spec(BaseModel):
    """Unknown fields are errors: a misspelt option must not be ignored."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# =============================================================================
# Geometry


class Box(Spec):
    """A block. `at` is its corner with the smallest coordinates."""

    kind: Literal["box"]
    op: Literal["add", "cut", "intersect"] = "add"
    size: Point
    at: Point = ("0.0 m", "0.0 m", "0.0 m")


class Cylinder(Spec):
    """A cylinder. `at` is the centre of its base; it extends in the positive direction of `axis`."""

    kind: Literal["cylinder"]
    op: Literal["add", "cut", "intersect"] = "add"
    diameter: Dimension
    height: Dimension
    axis: Axis = "z"
    at: Point = ("0.0 m", "0.0 m", "0.0 m")


class Extrusion(Spec):
    """A closed polygon pushed along `axis`. Its points are (x, y) for axis z, (y, z) for x and (z, x) for y,
    relative to `at`."""

    kind: Literal["extrusion"]
    op: Literal["add", "cut", "intersect"] = "add"
    points: list[tuple[Dimension, Dimension]] = Field(min_length=3, max_length=200)
    height: Dimension
    axis: Axis = "z"
    at: Point = ("0.0 m", "0.0 m", "0.0 m")


class BoltCircle(Spec):
    """Holes evenly spaced on a circle around the hole's own position."""

    kind: Literal["bolt_circle"]
    diameter: Dimension
    count: int = Field(ge=2, le=100)


class Grid(Spec):
    """Rows of holes from the hole's position, along the two axes across the hole (x, y for a hole along z; y, z for x;
    z, x for y)."""

    kind: Literal["grid"]
    count: tuple[Annotated[int, Field(ge=1, le=50)], Annotated[int, Field(ge=1, le=50)]]
    spacing: tuple[Dimension, Dimension]


class Hole(Spec):
    """A round hole. A through hole crosses the whole part along `axis`; a blind one starts at `at` and goes `depth` in
    `direction`."""

    kind: Literal["hole"]
    name: Name
    diameter: Dimension
    axis: Axis = "z"
    at: Point
    through: bool = True
    depth: Dimension | None = None
    direction: Literal["+", "-"] = "-"
    pattern: Annotated[BoltCircle | Grid, Field(discriminator="kind")] | None = None

    @model_validator(mode="after")
    def _depth(self) -> Hole:
        if self.through == (self.depth is not None):
            raise ValueError("a blind hole needs a depth, and a through hole has none")
        return self


EdgeSelector = Literal["all", "|X", "|Y", "|Z", ">X", "<X", ">Y", "<Y", ">Z", "<Z"]
FaceSelector = Literal[">X", "<X", ">Y", "<Y", ">Z", "<Z"]


class Fillet(Spec):
    """Rounds edges: those along an axis (|Z), those of an outermost face (>Z), or all."""

    kind: Literal["fillet"]
    radius: Dimension
    edges: EdgeSelector


class Chamfer(Spec):
    kind: Literal["chamfer"]
    length: Dimension
    edges: EdgeSelector


class Shell(Spec):
    """Hollows the solid, leaving walls of `thickness` and removing the `open` faces."""

    kind: Literal["shell"]
    thickness: Dimension
    open: list[FaceSelector] = Field(min_length=1, max_length=6)


Feature = Annotated[Box | Cylinder | Extrusion | Hole | Fillet | Chamfer | Shell, Field(discriminator="kind")]


class Material(Spec):
    """A material by its id in the engineering table (for example "s355", "al6061_t6"), or its own properties."""

    id: str | None = Field(default=None, max_length=60)
    density: Density | None = None
    youngs_modulus: Stiffness | None = None
    poisson_ratio: float | None = Field(default=None, gt=-1.0, lt=0.5)
    yield_strength: Stiffness | None = None

    @model_validator(mode="after")
    def _fill(self) -> Material:
        """Take what is not stated from the table, so a stored spec shows every value that was used."""
        if self.id is None:
            if self.density is None:
                raise ValueError("a material needs an id from the engineering table, or at least its density")
            return self
        from tribos.engcalc.materials import find_material

        self.id, found = find_material(self.id)
        for name, key in (("density", "density"), ("youngs_modulus", "E"), ("poisson_ratio", "nu"),
                          ("yield_strength", "yield_strength")):
            if getattr(self, name) is None and found.get(key) is not None:
                setattr(self, name, float(found[key]))
        return self


class Rotation(Spec):
    axis: Axis
    angle: Angle


class Part(Spec):
    """One solid: features applied in order. `rotate` (about the origin) and then `translate` place it."""

    name: Name
    features: list[Feature] = Field(min_length=1, max_length=MAX_FEATURES)
    material: Material
    rotate: list[Rotation] = Field(default_factory=list, max_length=6)
    translate: Point = ("0.0 m", "0.0 m", "0.0 m")

    @model_validator(mode="after")
    def _starts_with_a_solid(self) -> Part:
        first = self.features[0]
        if not isinstance(first, (Box, Cylinder, Extrusion)) or first.op != "add":
            raise ValueError(f"part {self.name!r} must start with a box, cylinder or extrusion that is added")
        holes = [f.name for f in self.features if isinstance(f, Hole)]
        if len(set(holes)) != len(holes):
            raise ValueError(f"part {self.name!r} has two holes with the same name")
        return self


class Clearance(Spec):
    """The least distance two parts must keep."""

    parts: tuple[Name, Name]
    minimum: PositiveLength


class DfmRules(Spec):
    """What the manufacturing process can make. The thinnest wall is always checked; the default, 0.5 mm, is about what
    machining and printing manage. The other rules are checked when they are given."""

    min_wall_thickness: PositiveLength = 5e-4
    min_hole_diameter: PositiveLength | None = None
    max_hole_depth_ratio: float | None = Field(default=None, gt=0)
    max_size: PositiveLength | None = None


class GeometrySpec(Spec):
    """A part or an assembly. Its dimensions refer to named lengths, the parameters; the rebuild check changes each of
    them by 5% up and down, so there must be at least one."""

    parameters: dict[Name, PositiveLength] = Field(min_length=1, max_length=12)
    parts: list[Part] = Field(min_length=1, max_length=20)
    clearances: list[Clearance] = Field(default_factory=list, max_length=40)
    interference_tolerance: Volume = 1e-12  # 0.001 mm^3: rounding of touching faces, not an overlap
    dfm: DfmRules = Field(default_factory=DfmRules)

    @model_validator(mode="after")
    def _consistent(self) -> GeometrySpec:
        names = [p.name for p in self.parts]
        if len(set(names)) != len(names):
            raise ValueError("two parts have the same name")
        for clearance in self.clearances:
            unknown = set(clearance.parts) - set(names)
            if unknown or clearance.parts[0] == clearance.parts[1]:
                raise ValueError(f"a clearance needs two different parts of the assembly, not {clearance.parts}")
        used: set[str] = set()
        for text in _dimensions(self.parts):
            used |= dimension_names(text)
        unknown = used - set(self.parameters)
        if unknown:
            raise ValueError(f"dimensions refer to undefined parameters: {', '.join(sorted(unknown))}")
        unused = set(self.parameters) - used
        if unused:
            # The rebuild check varies the parameters. Varying one nothing refers to would test nothing.
            raise ValueError(f"no dimension refers to these parameters: {', '.join(sorted(unused))}")
        resolve(self)  # every formula evaluates, and every size is positive
        return self


_NOT_DIMENSIONS = frozenset({"kind", "op", "axis", "name", "direction", "edges", "open", "material", "rotate", "id"})


def _dimensions(value: Any) -> list[str]:
    """Every dimension text below a model."""
    if isinstance(value, BaseModel):
        return [t for k in type(value).model_fields if k not in _NOT_DIMENSIONS for t in _dimensions(getattr(value, k))]
    if isinstance(value, (list, tuple)):
        return [t for item in value for t in _dimensions(item)]
    return [value] if isinstance(value, str) else []


# =============================================================================
# Resolved geometry: what the CAD driver reads


def _across(axis: str) -> tuple[int, int]:
    """The two coordinates across an axis, in right-handed order."""
    along = "xyz".index(axis)
    return (along + 1) % 3, (along + 2) % 3


def _expand_hole(hole: Hole, size: Any, point: Any) -> list[dict[str, Any]]:
    centre = point(hole.at)
    diameter = size(hole.diameter, "diameter")
    u, v = _across(hole.axis)
    centres = [centre]
    if isinstance(hole.pattern, BoltCircle):
        radius = size(hole.pattern.diameter, "diameter") / 2
        centres = []
        for i in range(hole.pattern.count):
            angle, at = 2 * math.pi * i / hole.pattern.count, list(centre)
            at[u] += radius * math.cos(angle)
            at[v] += radius * math.sin(angle)
            centres.append(at)
    elif isinstance(hole.pattern, Grid):
        (nu, nv), steps = hole.pattern.count, point(hole.pattern.spacing)
        centres = []
        for i in range(nu):
            for j in range(nv):
                at = list(centre)
                at[u] += i * steps[0]
                at[v] += j * steps[1]
                centres.append(at)
    depth = size(hole.depth, "depth") if hole.depth is not None else None
    return [
        {
            "kind": "hole",
            "name": hole.name if len(centres) == 1 else f"{hole.name}_{i}",
            "group": hole.name,
            "diameter": diameter,
            "axis": hole.axis,
            "at": at,
            "through": hole.through,
            "depth": depth,
            "direction": hole.direction,
        }
        for i, at in enumerate(centres, 1)
    ]


def resolve(spec: GeometrySpec, parameters: dict[str, float] | None = None) -> dict[str, Any]:
    """The geometry with every formula evaluated and every pattern expanded, in metres. `parameters` replaces the
    spec's own values (the rebuild check passes changed ones)."""
    values = dict(spec.parameters if parameters is None else parameters)

    def size(text: str, what: str) -> float:
        value = evaluate_dimension(text, values)
        if value <= 0:
            raise ValueError(f"the {what} {text!r} is not positive")
        return value

    def point(texts: Any) -> list[float]:
        return [evaluate_dimension(t, values) for t in texts]

    parts = []
    for part in spec.parts:
        features: list[dict[str, Any]] = []
        for f in part.features:
            if isinstance(f, Box):
                features.append({"kind": "box", "op": f.op, "size": [size(t, "size") for t in f.size], "at": point(f.at)})
            elif isinstance(f, Cylinder):
                features.append({"kind": "cylinder", "op": f.op, "diameter": size(f.diameter, "diameter"),
                                 "height": size(f.height, "height"), "axis": f.axis, "at": point(f.at)})
            elif isinstance(f, Extrusion):
                features.append({"kind": "extrusion", "op": f.op, "points": [point(p) for p in f.points],
                                 "height": size(f.height, "height"), "axis": f.axis, "at": point(f.at)})
            elif isinstance(f, Hole):
                features.extend(_expand_hole(f, size, point))
            elif isinstance(f, Fillet):
                features.append({"kind": "fillet", "radius": size(f.radius, "radius"), "edges": f.edges})
            elif isinstance(f, Chamfer):
                features.append({"kind": "chamfer", "length": size(f.length, "length"), "edges": f.edges})
            else:
                features.append({"kind": "shell", "thickness": size(f.thickness, "thickness"), "open": list(f.open)})
        if sum(f["kind"] == "hole" for f in features) > MAX_HOLES:
            raise ValueError(f"part {part.name!r} has more than {MAX_HOLES} holes")
        parts.append({
            "name": part.name,
            "features": features,
            "rotate": [{"axis": r.axis, "angle": r.angle} for r in part.rotate],
            "translate": point(part.translate),
        })
    return {"parts": parts}


# =============================================================================
# Mesh


class ExtremeFace(Spec):
    """The outermost flat face(s) of the part in one direction, for example ">Z" for the top."""

    kind: Literal["extreme"]
    side: FaceSelector


class HoleFace(Spec):
    """The wall of a named hole (every hole of its pattern)."""

    kind: Literal["hole"]
    name: Name


class BoxFaces(Spec):
    """Every face that lies wholly inside a box."""

    kind: Literal["box"]
    low: tuple[Length, Length, Length]
    high: tuple[Length, Length, Length]

    @model_validator(mode="after")
    def _ordered(self) -> BoxFaces:
        if any(a > b for a, b in zip(self.low, self.high, strict=True)):
            raise ValueError("`low` must not be above `high` in any direction")
        return self


class Patch(Spec):
    """A named group of faces that a boundary condition acts on."""

    name: Name
    where: Annotated[ExtremeFace | HoleFace | BoxFaces, Field(discriminator="kind")]


class MeshLimits(Spec):
    """The quality a mesh must have. The defaults are the usual ones for tetrahedra in stress analysis."""

    min_scaled_jacobian: float = Field(default=0.1, gt=0, le=1)
    max_skewness: float = Field(default=0.95, gt=0, lt=1)
    max_non_orthogonality: float = Field(default=70.0, gt=0, lt=90)  # degrees; finite-volume meshes


class MeshSpec(Spec):
    """A tetrahedral mesh. `element_size` is the target edge length on the coarsest level."""

    element_size: PositiveLength
    order: Literal[1, 2] = 2
    patches: list[Patch] = Field(min_length=1, max_length=30)
    limits: MeshLimits = Field(default_factory=MeshLimits)

    @model_validator(mode="after")
    def _distinct(self) -> MeshSpec:
        names = [p.name.lower() for p in self.patches]  # solvers ignore the case of set names
        if len(set(names)) != len(names):
            raise ValueError("two patches have the same name")
        if "volume" in names:
            raise ValueError("the patch name 'volume' is reserved")
        return self


# =============================================================================
# Structural analysis


class FixedSupport(Spec):
    """Holds the patch still in the listed directions."""

    kind: Literal["fixed"]
    patch: Name
    directions: list[Axis] = Field(default=["x", "y", "z"], min_length=1, max_length=3)


class ForceLoad(Spec):
    """A total force, spread evenly over the patch."""

    kind: Literal["force"]
    patch: Name
    force: tuple[Force, Force, Force]


class PressureLoad(Spec):
    """A pressure pushing against the patch (positive into the material)."""

    kind: Literal["pressure"]
    patch: Name
    pressure: Pressure


class GravityLoad(Spec):
    kind: Literal["gravity"]
    acceleration: tuple[Acceleration, Acceleration, Acceleration] = (0.0, 0.0, -9.80665)


StructuralCondition = Annotated[
    FixedSupport | ForceLoad | PressureLoad | GravityLoad, Field(discriminator="kind")
]
FeaQuantity = Literal["max_displacement", "max_von_mises", "max_von_mises_away_from_supports"]


class Refinement(Spec):
    """The automatic mesh study. Two levels assume the formal order; three measure it."""

    levels: Literal[1, 2, 3] = 3
    ratio: float = Field(default=1.5, ge=1.2, le=3.0)
    tolerance_pct: float = Field(default=5.0, gt=0, le=20)


class FeaSpec(Spec):
    """A linear static stress analysis of one part."""

    geometry: GeometrySpec
    mesh: MeshSpec
    conditions: list[StructuralCondition] = Field(min_length=2, max_length=40)
    refinement: Refinement = Field(default_factory=Refinement)
    quantities: list[FeaQuantity] = Field(default=["max_displacement", "max_von_mises"], min_length=1, max_length=3)
    support_distance: PositiveLength | None = None
    residual_tolerance: float = Field(default=1e-5, gt=0, le=1e-3)
    balance_tolerance: float = Field(default=1e-3, gt=0, le=1e-2)

    @model_validator(mode="after")
    def _complete(self) -> FeaSpec:
        if len(self.geometry.parts) != 1:
            raise ValueError("a stress analysis takes exactly one part")
        material = self.geometry.parts[0].material
        if material.youngs_modulus is None or material.poisson_ratio is None:
            raise ValueError("the material needs a Young's modulus and a Poisson ratio")
        patches = {p.name for p in self.mesh.patches}
        used = {c.patch for c in self.conditions if not isinstance(c, GravityLoad)}
        if used - patches:
            raise ValueError(f"conditions act on undefined patches: {', '.join(sorted(used - patches))}")
        if patches - used:
            raise ValueError(f"no condition acts on these patches: {', '.join(sorted(patches - used))}")
        supports = [c for c in self.conditions if isinstance(c, FixedSupport)]
        if {d for s in supports for d in s.directions} != {"x", "y", "z"}:
            raise ValueError("the supports must hold the part in x, y and z, or it moves freely")
        if len(supports) == len(self.conditions):
            raise ValueError("there is no load")
        if "max_von_mises_away_from_supports" in self.quantities and self.support_distance is None:
            raise ValueError("'max_von_mises_away_from_supports' needs a support_distance")
        return self


# =============================================================================
# Flow


class Fluid(Spec):
    """An incompressible fluid with constant properties. Conductivity and specific heat are needed for temperature."""

    density: Density
    kinematic_viscosity: KinematicViscosity
    conductivity: Conductivity | None = None
    specific_heat: SpecificHeat | None = None


class Inlet(Spec):
    """A uniform velocity over the patch, as a vector."""

    kind: Literal["inlet"]
    patch: Name
    velocity: tuple[Velocity, Velocity, Velocity]
    temperature: Temperature | None = None


class Outlet(Spec):
    """A fixed static pressure, relative to any reference."""

    kind: Literal["outlet"]
    patch: Name
    pressure: Pressure = 0.0


class Wall(Spec):
    """A wall that does not slip. Without a heat flux it is adiabatic; `heat_flux` is positive into the fluid. Every face
    without a condition is such an adiabatic wall."""

    kind: Literal["wall"]
    patch: Name
    heat_flux: HeatFlux = 0.0


class Symmetry(Spec):
    kind: Literal["symmetry"]
    patch: Name


FlowCondition = Annotated[Inlet | Outlet | Wall | Symmetry, Field(discriminator="kind")]


class Turbulence(Spec):
    """The k-omega SST model with wall functions, and the turbulence that comes in."""

    model: Literal["k_omega_sst"] = "k_omega_sst"
    intensity: float = Field(default=0.05, gt=0, le=0.5)
    length_scale: PositiveLength


class PressureDrop(Spec):
    """Mean static pressure on one patch less that on another."""

    kind: Literal["pressure_drop"]
    upstream: Name
    downstream: Name


class MaxVelocity(Spec):
    kind: Literal["max_velocity"]


class OutletTemperature(Spec):
    """The mean temperature of what leaves through a patch, weighted by the flow."""

    kind: Literal["outlet_temperature"]
    patch: Name


FlowQuantity = Annotated[PressureDrop | MaxVelocity | OutletTemperature, Field(discriminator="kind")]
OTHER_WALLS = "walls"


class FlowSpec(Spec):
    """Steady incompressible flow through a volume. The geometry's only part is the space the fluid fills, not the solid
    around it; its material is not used."""

    geometry: GeometrySpec
    mesh: MeshSpec
    fluid: Fluid
    conditions: list[FlowCondition] = Field(min_length=2, max_length=30)
    turbulence: Turbulence | None = None
    refinement: Refinement = Field(default_factory=Refinement)
    quantities: list[FlowQuantity] = Field(min_length=1, max_length=4)
    max_iterations: int = Field(default=2000, ge=50, le=20000)
    residual_tolerance: float = Field(default=1e-5, gt=0, le=1e-3)
    balance_tolerance: float = Field(default=1e-3, gt=0, le=1e-2)

    @property
    def thermal(self) -> bool:
        return any(isinstance(c, Inlet) and c.temperature is not None for c in self.conditions)

    @model_validator(mode="after")
    def _complete(self) -> FlowSpec:
        if len(self.geometry.parts) != 1:
            raise ValueError("a flow has exactly one part: the volume the fluid fills")
        self.mesh.order = 1  # the finite volume method has flat faces
        patches = [p.name for p in self.mesh.patches]
        if any(p.lower() in (OTHER_WALLS, "defaultfaces") for p in patches):
            raise ValueError(f"the patch name {OTHER_WALLS!r} is taken by the faces without a condition")
        acted = [c.patch for c in self.conditions]
        if len(set(acted)) != len(acted):
            raise ValueError("a patch has two conditions")
        if set(acted) != set(patches):
            raise ValueError(f"every patch needs one condition, and every condition a patch: "
                             f"{', '.join(sorted(set(acted) ^ set(patches)))}")
        inlets = [c for c in self.conditions if isinstance(c, Inlet)]
        outlets = {c.patch for c in self.conditions if isinstance(c, Outlet)}
        if not inlets or not outlets:
            raise ValueError("a flow needs an inlet and an outlet")
        if any(not any(c.velocity) for c in inlets):
            raise ValueError("the velocity of an inlet is zero")
        if self.thermal:
            if any(c.temperature is None for c in inlets):
                raise ValueError("every inlet needs a temperature, or none")
            if self.fluid.conductivity is None or self.fluid.specific_heat is None:
                raise ValueError("a temperature needs the fluid's conductivity and specific_heat")
            if self.turbulence is not None:
                raise ValueError("a temperature is solved in laminar flow only")
        elif any(isinstance(c, Wall) and c.heat_flux for c in self.conditions):
            raise ValueError("a heat flux needs the temperature of every inlet")
        for q in self.quantities:
            named = {q.upstream, q.downstream} if isinstance(q, PressureDrop) else (
                {q.patch} if isinstance(q, OutletTemperature) else set())
            if named - set(patches):
                raise ValueError(f"a quantity reads a patch that does not exist: {', '.join(sorted(named - set(patches)))}")
            if isinstance(q, OutletTemperature) and (not self.thermal or q.patch not in outlets):
                raise ValueError("an outlet temperature needs an outlet, and the temperature of every inlet")
        return self


# =============================================================================
# Results


class Artifact(Spec):
    """A file of a run, relative to the run's directory."""

    name: str
    bytes: int
    sha256: str


class GeometrySummary(Spec):
    bbox_mm: Vector
    volume_m3: float
    mass_kg: float
    surface_area_m2: float
    part_count: int
    collision_pairs: list[str] = Field(default_factory=list)
    min_wall_mm: float | None = None


class MeshSummary(Spec):
    element_count: int
    node_count: int
    min_jacobian: float
    min_scaled_jacobian: float
    max_skewness: float
    max_non_orthogonality_deg: float | None = None
    bc_patches: dict[str, int] = Field(default_factory=dict)


class SolverSummary(Spec):
    converged: bool
    iterations: int | None = None
    final_residuals: dict[str, float] = Field(default_factory=dict)
    max_von_mises_MPa: float | None = None
    max_displacement_mm: float | None = None
    min_safety_factor: float | None = None
    conservation_error_pct: float | None = None
    gci_pct: dict[str, float] = Field(default_factory=dict)
    values: dict[str, float] = Field(default_factory=dict)


class ContinuumResult(Spec):
    """What a study returns: compact, typed, and small enough for a prompt. Everything else is in `artifacts`.

    `status` is "verified" when the seal the study is after was earned, "not_verified" when a gate failed, "failed" when
    a program failed, and "solver_unavailable" when one is missing. Numbers of a result that is not verified are kept
    for the reader and labelled as such.
    """

    kind: Literal["geometry", "structural", "circuit", "flow"]
    run_id: str
    title: str = ""
    status: Literal["verified", "not_verified", "failed", "solver_unavailable"]
    message: str = ""
    wanted_seal: str
    seals: list[str] = Field(default_factory=list)
    report: dict[str, Any]
    geometry: GeometrySummary | None = None
    mesh: MeshSummary | None = None
    solver: SolverSummary | None = None
    requirements: list[Requirement] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    artifacts: list[Artifact] = Field(default_factory=list)
    environment: dict[str, Any] = Field(default_factory=dict)
