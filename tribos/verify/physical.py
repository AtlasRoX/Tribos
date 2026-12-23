"""Deterministic gates for 3D geometry, meshes, simulations and circuits.

A simulation that ran is not yet evidence: the solid may leak, the mesh may contain inverted elements, the solver may
have stopped early, and the number may change with the next finer mesh. Each of these is a level here, and a result
earns a seal only when every level up to it passes:

    geometry_valid     L0 (a sound, closed solid that survives a STEP round trip) and L1 (assembly, rebuild, making it)
    mesh_verified      L0 to L2 (no bad elements, every boundary present)
    solver_converged   L0 to L3 (finite fields, small residuals, forces, mass or current in balance)
    mesh_independent   L0 to L3 on every level of a mesh study, and a small grid convergence index (GCI)

A circuit has no geometry or mesh: only L3 applies, and solver_converged is the only seal it can earn.

Three rules keep the gates honest, as in math_claims.py:

- A check stores the measured value and its limit, never a verdict. `passed` is worked out from the two each time, also
  when a stored report is read back, so a report cannot claim a result its numbers do not show. A value that is missing
  or not a number fails.
- Every level has a list of checks it must contain. A check that was not made counts as failed.
- A visual inspection (a person or a vision model looking at a picture) can only take seals away.

The functions take measurements, not model text. They do not run anything.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, computed_field, model_validator

Level = Literal["L0", "L1", "L2", "L3", "refinement"]
Domain = Literal["solid", "flow", "circuit"]
Seal = Literal["geometry_valid", "mesh_verified", "solver_converged", "mesh_independent"]
SEALS: tuple[Seal, ...] = ("geometry_valid", "mesh_verified", "solver_converged", "mesh_independent")

STEP_DRIFT_LIMIT = 1e-4
# The surface is made of flat triangles, so its volume differs a little from the solid's.
SURFACE_VOLUME_LIMIT = 0.02
MESH_VOLUME_LIMIT = 0.02

_L0 = frozenset({"cad_exit", "one_solid", "valid_brep", "closed_shell", "watertight_surface", "positive_volume",
                 "finite_bbox", "surface_volume", "step_drift"})
_L1 = frozenset({"collisions", "clearances", "rebuilds", "through_holes", "min_wall"})
_L2 = frozenset({"mesher_exit", "inverted_elements", "scaled_jacobian", "skewness", "missing_patches", "mesh_volume"})
_L3 = frozenset({"solver_exit", "bad_values", "residuals"})
REQUIRED: dict[Domain, dict[Level, frozenset[str]]] = {
    "solid": {"L0": _L0, "L1": _L1, "L2": _L2, "L3": _L3 | {"force_balance", "moment_balance"},
              "refinement": frozenset({"levels", "levels_passed", "gci"})},
    "flow": {"L0": _L0, "L1": _L1, "L2": _L2 | {"non_orthogonality"}, "L3": _L3 | {"mass_balance"},
             "refinement": frozenset({"levels", "levels_passed", "gci"})},
    "circuit": {"L3": frozenset({"solver_exit", "bad_values", "warnings", "operating_point", "current_balance"})},
}
# What each seal needs, in order.
_LEVELS: dict[Seal, tuple[Level, ...]] = {
    "geometry_valid": ("L0", "L1"),
    "mesh_verified": ("L0", "L1", "L2"),
    "solver_converged": ("L0", "L1", "L2", "L3"),
    "mesh_independent": ("L0", "L1", "L2", "L3", "refinement"),
}
Relation = Literal["<=", ">=", ">", "=="]
# How each check compares, and the loosest limit it accepts, whatever a spec or a stored report says. A check that is not
# listed here counts faults, and passes only at zero.
RULES: dict[str, tuple[Relation, float]] = {
    "positive_volume": (">", 0.0), "surface_volume": ("<=", SURFACE_VOLUME_LIMIT), "step_drift": ("<=", STEP_DRIFT_LIMIT),
    "min_wall": (">=", 1e-6), "hole_diameter": (">=", 1e-6), "hole_depth_ratio": ("<=", 1e3), "size": ("<=", 1e3),
    "mesh_volume": ("<=", MESH_VOLUME_LIMIT), "scaled_jacobian": (">=", 0.02), "skewness": ("<=", 0.98),
    "non_orthogonality": ("<=", 80.0), "residuals": ("<=", 1e-3), "force_balance": ("<=", 1e-2),
    "moment_balance": ("<=", 1e-2), "mass_balance": ("<=", 1e-2), "energy_balance": ("<=", 2e-2),
    "current_balance": ("<=", 1e-3), "levels": (">=", 2.0), "gci": ("<=", 20.0),
}


class Check(BaseModel):
    """One measurement against its limit. `passed` is always computed; a stored verdict is ignored."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str
    level: Level
    value: float | None
    relation: Relation
    limit: float
    detail: str = ""

    @model_validator(mode="after")
    def _is_strict_enough(self) -> Check:
        relation, bound = RULES.get(self.name.partition(":")[0], ("==", 0.0))
        if self.relation != relation or not math.isfinite(self.limit):
            raise ValueError(f"{self.name!r} is checked as {relation} a number, not {self.relation} {self.limit:g}")
        if (self.limit < bound) if relation in (">=", ">") else (self.limit > bound) if relation == "<=" else self.limit != bound:
            raise ValueError(f"the limit {self.limit:g} of {self.name!r} is looser than {bound:g}")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        value = self.value
        if value is None or not math.isfinite(value):
            return False
        if self.relation == "<=":
            return value <= self.limit
        if self.relation == ">=":
            return value >= self.limit
        if self.relation == ">":
            return value > self.limit
        return value == self.limit


class PhysicalReport(BaseModel):
    """The checks of one result. Seals are worked out from them."""

    model_config = ConfigDict(extra="ignore")

    domain: Domain
    checks: list[Check] = Field(default_factory=list)
    status: Literal["ran", "solver_unavailable"] = "ran"
    reason: str = ""
    visual_objection: str | None = None

    def level(self, level: Level) -> list[Check]:
        return [c for c in self.checks if c.level == level]

    def level_problems(self, level: Level) -> list[str]:
        """Why a level does not pass; empty when it does."""
        required = REQUIRED[self.domain].get(level)
        if required is None:
            return [f"{level} does not apply to a {self.domain} result"]
        made = {c.name.partition(":")[0] for c in self.level(level)}
        return [f"{name} was not checked" for name in sorted(required - made)] + [
            f"{c.name}: {c.detail or _shown(c)}" for c in self.level(level) if not c.passed
        ]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def seals(self) -> list[Seal]:
        if self.status != "ran" or self.visual_objection:
            return []
        if self.domain == "circuit":
            return ["solver_converged"] if not self.level_problems("L3") else []
        earned: list[Seal] = []
        for seal in SEALS:
            if any(self.level_problems(level) for level in _LEVELS[seal]):
                break
            earned.append(seal)
        return earned

    def why_not(self, seal: Seal) -> str:
        """The first reason a seal is missing, or "" when it was earned."""
        if seal in self.seals:
            return ""
        if self.status == "solver_unavailable":
            return self.reason or "the solver is not available"
        if self.visual_objection:
            return f"a visual inspection objected: {self.visual_objection}"
        levels: tuple[Level, ...] = _LEVELS[seal]
        if self.domain == "circuit":
            if seal != "solver_converged":
                return f"{seal} does not apply to a circuit"
            levels = ("L3",)
        return next((f"{level}: {problems[0]}" for level in levels if (problems := self.level_problems(level))), "")


def _shown(check: Check) -> str:
    value = "no value" if check.value is None else f"{check.value:.4g}"
    return f"{value}, required {check.relation} {check.limit:g}"


def unavailable(domain: Domain, reason: str) -> PhysicalReport:
    """The report of a run whose solver is missing: no checks, no seal, no substitute value."""
    return PhysicalReport(domain=domain, status="solver_unavailable", reason=reason)


def read_report(record: Any) -> PhysicalReport | None:
    """A stored report with everything worked out again, or None when it is not one."""
    try:
        return PhysicalReport.model_validate(record)
    except ValidationError:
        return None


def meets_seal(record: Any, required: str) -> tuple[bool, str]:
    """Whether a stored report has earned a seal, and why not."""
    report = record if isinstance(record, PhysicalReport) else read_report(record)
    if report is None:
        return False, "there is no physical verification report"
    seal = next((s for s in SEALS if s == required), None)
    if seal is None:
        return False, f"{required!r} is not a seal"
    reason = report.why_not(seal)
    return not reason, reason


def with_visual_review(report: PhysicalReport, *, acceptable: bool, note: str = "") -> PhysicalReport:
    """The report after somebody looked at a picture of the result. An objection removes the seals; approval changes
    nothing, and it does not remove an earlier objection."""
    if acceptable:
        return report
    return report.model_copy(update={"visual_objection": note.strip()[:400] or "the picture looks wrong"})


# =============================================================================
# Helpers


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _relative(a: float | None, b: float | None) -> float | None:
    """|a - b| relative to b."""
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b) or b == 0:
        return None
    return abs(a - b) / abs(b)


def _worst(values: Iterable[float | None], *, largest: bool = True) -> float | None:
    """The worst of several measurements. One that is missing or not a number makes the whole missing."""
    found = list(values)
    if not found or any(v is None or not math.isfinite(v) for v in found):
        return None
    numbers = [v for v in found if v is not None]
    return max(numbers) if largest else min(numbers)


def _names(items: Sequence[str]) -> str:
    return ", ".join(items[:5]) + (f" and {len(items) - 5} more" if len(items) > 5 else "")


# =============================================================================
# L0 and L1: geometry


def _solid_problems(part: Mapping[str, Any]) -> list[str]:
    """Why one built part is not a sound solid (used for the design's rebuilds, which have no surface file)."""
    volume, again = _number(part.get("volume_m3")), part.get("step") or {}
    drift = _relative(_number(again.get("volume_m3")), volume)
    corners = [_number(x) for corner in part.get("bbox_m") or [] for x in corner]
    problems = []
    if part.get("solids") != 1:
        problems.append(f"{part.get('solids')} solids")
    if part.get("valid") is not True:
        problems.append("invalid boundary")
    if part.get("closed") is not True:
        problems.append("open shell")
    if volume is None or not math.isfinite(volume) or volume <= 0:
        problems.append("no volume")
    if len(corners) != 6 or any(c is None or not math.isfinite(c) for c in corners):
        problems.append("no finite bounding box")
    if drift is None or not drift < STEP_DRIFT_LIMIT or again.get("solids") != 1 or again.get("valid") is not True:
        problems.append("the STEP file does not give the same solid")
    return problems


def verify_geometry(
    cad: Mapping[str, Any], surfaces: Mapping[str, Mapping[str, Any]], *, parts: Sequence[str], exit_code: int | None
) -> list[Check]:
    """L0. `cad` is what the CAD kernel measured; `surfaces` is what the host measured on each exported surface
    ({"open_edges": ..., "volume_m3": ...}); `parts` are the names that must be there."""
    by_name = {str(p.get("name")): p for p in cad.get("parts") or [] if isinstance(p, Mapping)}
    built = [by_name.get(name, {}) for name in parts]
    seen = [surfaces.get(name, {}) for name in parts]
    volumes = [_number(p.get("volume_m3")) for p in built]

    def bad(test: Any) -> list[str]:
        return [name for name, part in zip(parts, built, strict=True) if not test(part)]

    def finite_box(part: Mapping[str, Any]) -> bool:
        corners = [_number(x) for corner in part.get("bbox_m") or [] for x in corner]
        return len(corners) == 6 and all(c is not None and math.isfinite(c) for c in corners)

    def count(name: str, failing: list[str], what: str) -> Check:
        return Check(name=name, level="L0", value=float(len(failing)), relation="==", limit=0,
                     detail=f"{what}: {_names(failing)}" if failing else "")

    leaking = [n for n, s in zip(parts, seen, strict=True) if s.get("open_edges") != 0]
    drift = _worst(_relative(_number((p.get("step") or {}).get("volume_m3")), v) for p, v in zip(built, volumes, strict=True))
    lost = [n for n, p in zip(parts, built, strict=True)
            if (p.get("step") or {}).get("solids") != 1 or (p.get("step") or {}).get("valid") is not True]
    surface = _worst(_relative(_number(s.get("volume_m3")), v) for s, v in zip(seen, volumes, strict=True))
    return [
        Check(name="cad_exit", level="L0", value=None if exit_code is None else float(exit_code), relation="==", limit=0,
              detail="" if exit_code == 0 else f"the CAD program did not finish (exit code {exit_code})"),
        count("one_solid", bad(lambda p: p.get("solids") == 1), "not exactly one solid"),
        count("valid_brep", bad(lambda p: p.get("valid") is True), "the kernel finds the boundary invalid"),
        count("closed_shell", bad(lambda p: p.get("closed") is True), "the shell is open"),
        count("watertight_surface", leaking, "the exported surface has open edges"),
        Check(name="positive_volume", level="L0", value=_worst(volumes, largest=False), relation=">", limit=0),
        count("finite_bbox", bad(finite_box), "no finite bounding box"),
        Check(name="surface_volume", level="L0", value=surface, relation="<=", limit=SURFACE_VOLUME_LIMIT,
              detail="" if surface is not None and surface <= SURFACE_VOLUME_LIMIT
              else "the exported surface encloses a different volume than the kernel reports"),
        # A solid that was lost or damaged on the way counts as complete drift.
        Check(name="step_drift", level="L0", value=1.0 if lost and drift is not None else drift, relation="<=",
              limit=STEP_DRIFT_LIMIT, detail=f"the STEP file does not give the solid back: {_names(lost)}" if lost else ""),
    ]


def verify_assembly(
    cad: Mapping[str, Any],
    surfaces: Mapping[str, Mapping[str, Any]],
    *,
    parts: Sequence[str],
    clearances: Sequence[tuple[str, str, float]],
    interference_tolerance_m3: float,
    rebuilds: Sequence[str],
    through_holes: Mapping[str, bool | None],
    min_wall_m: float,
    min_hole_diameter: tuple[float, float] | None = None,
    max_hole_depth_ratio: tuple[float, float] | None = None,
    max_size: tuple[float, float] | None = None,
) -> list[Check]:
    """L1. `rebuilds` are the labels of the changed designs that must build; `through_holes` says for each through hole
    whether it is open from side to side. The optional rules are (measured, limit)."""
    measured = {frozenset(map(str, p.get("parts") or [])): p for p in cad.get("pairs") or [] if isinstance(p, Mapping)}
    colliding, unmeasured = [], 0
    for i, a in enumerate(parts):
        for b in parts[i + 1:]:
            overlap = _number(measured.get(frozenset((a, b)), {}).get("overlap_m3"))
            if overlap is None or not math.isfinite(overlap):
                unmeasured += 1
            elif overlap > interference_tolerance_m3:
                colliding.append(f"{a} and {b} ({overlap * 1e9:.3g} mm^3)")
    tight = []
    for a, b, minimum in clearances:
        distance = _number(measured.get(frozenset((a, b)), {}).get("distance_m"))
        if distance is None or not distance >= minimum:
            shown = "not measured" if distance is None else f"{distance * 1e3:.4g} mm"
            tight.append(f"{a} to {b}: {shown}, required {minimum * 1e3:.4g} mm")
    built = {str(r.get("label")): r for r in cad.get("rebuilds") or [] if isinstance(r, Mapping)}
    failed = []
    for label in rebuilds:
        variant = built.get(label)
        if variant is None or variant.get("error"):
            failed.append(f"{label} ({(variant or {}).get('error') or 'not built'})")
            continue
        made = {str(p.get("name")): p for p in variant.get("parts") or []}
        problems = [f"{n}: {q}" for n in parts for q in (_solid_problems(made[n]) if n in made else ["missing"])]
        if problems:
            failed.append(f"{label} ({problems[0]})")
    blocked = [name for name, is_open in through_holes.items() if is_open is not True]
    wall = _worst((_number(surfaces.get(n, {}).get("min_wall_m")) for n in parts), largest=False)
    checks = [
        Check(name="collisions", level="L1", value=None if unmeasured else float(len(colliding)), relation="==", limit=0,
              detail=f"parts overlap: {_names(colliding)}" if colliding
              else (f"{unmeasured} pairs were not measured" if unmeasured else "")),
        Check(name="clearances", level="L1", value=float(len(tight)), relation="==", limit=0, detail=_names(tight)),
        # With nothing to vary the check would be empty, so at least one rebuild is needed.
        Check(name="rebuilds", level="L1", value=float(len(failed)) if rebuilds else None, relation="==", limit=0,
              detail=f"a 5% change breaks the design: {_names(failed)}" if failed
              else ("" if rebuilds else "no changed design was built")),
        Check(name="through_holes", level="L1", value=float(len(blocked)), relation="==", limit=0,
              detail=f"not open from side to side: {_names(blocked)}" if blocked else ""),
        Check(name="min_wall", level="L1", value=wall, relation=">=", limit=min_wall_m,
              detail="" if wall is not None and wall >= min_wall_m else
              ("no wall thickness was found" if wall is None
               else f"the thinnest wall is {wall * 1e3:.3g} mm, required {min_wall_m * 1e3:.3g} mm")),
    ]
    if min_hole_diameter is not None:
        checks.append(Check(name="hole_diameter", level="L1", value=min_hole_diameter[0], relation=">=",
                            limit=min_hole_diameter[1]))
    if max_hole_depth_ratio is not None:
        checks.append(Check(name="hole_depth_ratio", level="L1", value=max_hole_depth_ratio[0], relation="<=",
                            limit=max_hole_depth_ratio[1]))
    if max_size is not None:
        checks.append(Check(name="size", level="L1", value=max_size[0], relation="<=", limit=max_size[1]))
    return checks


# =============================================================================
# L2: meshes


def verify_mesh(
    mesh: Mapping[str, Any],
    *,
    exit_code: int | None,
    patches: Sequence[str],
    solid_volume_m3: float | None,
    min_scaled_jacobian: float,
    max_skewness: float,
    max_non_orthogonality: float | None = None,
) -> list[Check]:
    """L2. `mesh` is what the host measured on the mesh file itself (tribos.continuum.mesh.measure); `patches` are the
    face groups the boundary conditions need."""
    counts = mesh.get("patches") or {}
    empty = [name for name in patches if not isinstance(counts.get(name), int) or counts[name] <= 0]
    checks = [
        Check(name="mesher_exit", level="L2", value=None if exit_code is None else float(exit_code), relation="==",
              limit=0, detail="" if exit_code == 0 else f"the mesher did not finish (exit code {exit_code})"),
        # A mesh without elements has none that are inverted, so their number is measured only when there are some.
        Check(name="inverted_elements", level="L2",
              value=_number(mesh.get("inverted")) if (mesh.get("elements") or 0) > 0 else None, relation="==", limit=0),
        Check(name="scaled_jacobian", level="L2", value=_number(mesh.get("min_scaled_jacobian")), relation=">=",
              limit=min_scaled_jacobian),
        Check(name="skewness", level="L2", value=_number(mesh.get("max_skewness")), relation="<=", limit=max_skewness),
        Check(name="missing_patches", level="L2", value=float(len(empty)), relation="==", limit=0,
              detail=f"no faces in: {_names(empty)}" if empty else ""),
        Check(name="mesh_volume", level="L2", value=_relative(_number(mesh.get("volume_m3")), solid_volume_m3),
              relation="<=", limit=MESH_VOLUME_LIMIT),
    ]
    if max_non_orthogonality is not None:
        checks.append(Check(name="non_orthogonality", level="L2", value=_number(mesh.get("max_non_orthogonality_deg")),
                            relation="<=", limit=max_non_orthogonality))
    return checks


# =============================================================================
# L3: solvers


def _solver_checks(exit_code: int | None, values: Iterable[float], residuals: Mapping[str, float], tolerance: float) -> list[Check]:
    """What every field solver must show: it ended normally, its fields are finite, its residuals are small."""
    seen = list(values)
    bad = sum(not math.isfinite(v) for v in seen)
    worst = _worst(residuals.values())
    large = [f"{k} {v:.3g}" for k, v in residuals.items() if not v <= tolerance]
    return [
        Check(name="solver_exit", level="L3", value=None if exit_code is None else float(exit_code), relation="==",
              limit=0, detail="" if exit_code == 0 else f"the solver did not finish (exit code {exit_code})"),
        Check(name="bad_values", level="L3", value=float(bad) if seen else None, relation="==", limit=0,
              detail=f"{bad} values are NaN or infinite" if bad else ("" if seen else "there are no results")),
        Check(name="residuals", level="L3", value=worst, relation="<=", limit=tolerance,
              detail=f"above {tolerance:g}: {_names(large)}" if large else ("" if residuals else "no residual was reported")),
    ]


def verify_structural(
    *,
    exit_code: int | None,
    values: Iterable[float],
    residuals: Mapping[str, float],
    force_error: float | None,
    moment_error: float | None,
    residual_tolerance: float,
    balance_tolerance: float,
) -> list[Check]:
    """L3 of a stress analysis. The errors compare the applied loads with the support reactions."""
    return [
        *_solver_checks(exit_code, values, residuals, residual_tolerance),
        Check(name="force_balance", level="L3", value=force_error, relation="<=", limit=balance_tolerance),
        Check(name="moment_balance", level="L3", value=moment_error, relation="<=", limit=balance_tolerance),
    ]


def verify_flow(
    *,
    exit_code: int | None,
    values: Iterable[float],
    residuals: Mapping[str, float],
    mass_error: float | None,
    energy_error: float | None,
    thermal: bool,
    residual_tolerance: float,
    balance_tolerance: float,
) -> list[Check]:
    """L3 of a flow. `residuals` are the first ones of the last iteration, before its linear solves; the errors compare
    what enters with what leaves, relative to what enters."""
    checks = [
        *_solver_checks(exit_code, values, residuals, residual_tolerance),
        Check(name="mass_balance", level="L3", value=mass_error, relation="<=", limit=balance_tolerance),
    ]
    if thermal:
        checks.append(Check(name="energy_balance", level="L3", value=energy_error, relation="<=",
                            limit=RULES["energy_balance"][1]))
    return checks


class Requirement(BaseModel):
    """What a design must do: a measured value between two bounds. `passed` is always computed; no value fails."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str
    value: float | None
    minimum: float | None = None
    maximum: float | None = None
    unit: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        if self.value is None or not math.isfinite(self.value) or (self.minimum is None and self.maximum is None):
            return False
        return (self.minimum is None or self.value >= self.minimum) and (self.maximum is None or self.value <= self.maximum)

    @property
    def shown(self) -> str:
        value = "no value" if self.value is None else f"{self.value:.4g} {self.unit}".strip()
        bounds = [f"at least {self.minimum:g}" if self.minimum is not None else "",
                  f"at most {self.maximum:g}" if self.maximum is not None else ""]
        return f"{self.name}: {value}, required {' and '.join(b for b in bounds if b)} {self.unit}".strip()


def verify_circuit(
    *,
    exit_codes: Iterable[int | None],
    errors: Sequence[str],
    warnings: Sequence[str],
    values: Iterable[float],
    operating_point: bool,
    current_error: float | None,
    balance_tolerance: float,
) -> list[Check]:
    """L3 of a circuit. ngspice ends with exit code 0 also after a singular matrix, so its log is read (`errors`,
    `warnings`), and the currents at every node are added up here (`current_error`)."""
    codes, seen = list(exit_codes), list(values)
    failed = sum(c != 0 for c in codes) + len(errors)
    bad = sum(not math.isfinite(v) for v in seen)
    return [
        Check(name="solver_exit", level="L3", value=float(failed) if codes else None, relation="==", limit=0,
              detail=f"the simulator stopped: {_names(list(errors)) or codes}" if failed else ""),
        Check(name="bad_values", level="L3", value=float(bad) if seen else None, relation="==", limit=0,
              detail=f"{bad} values are NaN or infinite" if bad else ("" if seen else "there are no results")),
        Check(name="warnings", level="L3", value=float(len(warnings)), relation="==", limit=0, detail=_names(list(warnings))),
        Check(name="operating_point", level="L3", value=0.0 if operating_point else 1.0, relation="==", limit=0,
              detail="" if operating_point else "no operating point was found"),
        Check(name="current_balance", level="L3", value=current_error, relation="<=", limit=balance_tolerance),
    ]


def circuit_passes(report: PhysicalReport, requirements: Sequence[Requirement]) -> tuple[bool, str]:
    """The hard conjunction of AnalogAgent: PASS(c) if and only if e = 0 (no error), s = 0 (no simulation failure) and
    every requirement phi_k(z) holds. There is no score and no partial pass. Returns the first reason against it."""
    reason = report.why_not("solver_converged")
    if reason:
        return False, reason
    if not requirements:
        return False, "no requirement was stated"
    failed = [r.shown for r in requirements if not r.passed]
    return not failed, _names(failed)


# =============================================================================
# Mesh independence


def grid_convergence(
    sizes: Sequence[float], values: Sequence[float], *, formal_order: float
) -> tuple[float | None, float | None, str]:
    """The grid convergence index of the finest of two or three meshes: (GCI in percent, observed order, a note).

    `sizes` are representative cell sizes, finest first, and `values` one result on each. Following Roache (1994) and
    Celik et al. (2008): with three meshes the order is measured and the safety factor is 1.25; with two it has to be
    assumed, and the factor is 3. An order above the formal one is not believed. When the values go up and down, no
    order exists, and three times the largest change is used (Eca and Hoekstra, 2014). When the changes do not shrink,
    the slowest order that is believed, 0.5, and the factor 3 are used, which makes the index about 15 times the last
    change: a result that keeps moving fails, and one that only trembles in its fourth digit does not.
    """
    if len(sizes) != len(values) or len(sizes) not in (2, 3):
        return None, None, "two or three meshes are needed"
    if any(not math.isfinite(x) for x in (*sizes, *values)) or not all(s > 0 for s in sizes):
        return None, None, "a value is not a number"
    ratios = [b / a for a, b in zip(sizes, sizes[1:], strict=False)]
    if min(ratios) < 1.1:
        return None, None, "the meshes are too similar to compare"
    fine = values[0]
    if fine == 0:
        return (0.0, None, "zero on every mesh") if not any(values) else (None, None, "the finest value is zero")
    e21 = values[1] - fine
    if len(values) == 2:
        return 300 * abs(e21 / fine) / (ratios[0] ** formal_order - 1), None, "order assumed from two meshes"
    e32 = values[2] - values[1]
    change = max(abs(e21), abs(e32)) / abs(fine)
    if change < 1e-6:
        return 300 * change, None, "no change beyond rounding"
    if e21 == 0 or e32 == 0 or e21 * e32 < 0:
        return 300 * change, None, "not monotone: three times the largest change"
    order = _observed_order(ratios[0], ratios[1], e32 / e21)
    if order is None:
        # Outside the searched range: the changes grow very fast, or vanish at once.
        order = -math.inf if abs(e21) > abs(e32) else math.inf
    used = min(max(order, 0.5), formal_order)
    factor = 1.25 if 0.5 <= order <= formal_order + 1 else 3.0
    note = f"measured order {order:.2f}" if order > 0 else "the changes do not shrink with refinement"
    return 100 * factor * abs(e21 / fine) / (ratios[0] ** used - 1), order if math.isfinite(order) else None, note


def _observed_order(r21: float, r32: float, change_ratio: float) -> float | None:
    """The order p for which (r32^p - 1) r21^p / (r21^p - 1) equals the ratio of the changes (Celik et al., 2008)."""

    def excess(p: float) -> float:
        if abs(p) < 1e-9:
            return math.log(r32) / math.log(r21) - change_ratio
        return float(r21**p * (r32**p - 1) / (r21**p - 1)) - change_ratio

    low, high = -20.0, 20.0
    if excess(low) > 0 or excess(high) < 0:
        return None
    for _ in range(80):
        middle = (low + high) / 2
        low, high = (middle, high) if excess(middle) < 0 else (low, middle)
    return (low + high) / 2


def verify_independence(
    domain: Domain,
    levels: Sequence[Sequence[Check]],
    sizes: Sequence[float],
    quantities: Mapping[str, Sequence[float]],
    *,
    formal_order: Mapping[str, float],
    tolerance_pct: float,
) -> list[Check]:
    """The mesh study. `levels` are the L2 and L3 checks on every mesh, finest first: a level that fails its own gates
    says nothing about convergence. Every quantity needs a small index."""
    required = REQUIRED[domain]["L2"] | REQUIRED[domain]["L3"]
    failing = [
        i for i, checks in enumerate(levels, 1)
        if required - {c.name for c in checks} or not all(c.passed for c in checks)
    ]
    out = [
        Check(name="levels", level="refinement", value=float(len(levels)), relation=">=", limit=2),
        Check(name="levels_passed", level="refinement", value=float(len(failing)), relation="==", limit=0,
              detail=f"mesh {_names([str(i) for i in failing])} (1 is the finest) fails its own checks" if failing else ""),
    ]
    for name, values in quantities.items():
        gci, _, note = grid_convergence(sizes, values, formal_order=formal_order[name])
        out.append(Check(name=f"gci:{name}", level="refinement", value=gci, relation="<=", limit=tolerance_pct,
                         detail=(f"GCI {gci:.3g}% ({note}), required {tolerance_pct:g}%" if gci is not None else note)))
    return out


__all__ = [
    "Check", "Domain", "Level", "PhysicalReport", "REQUIRED", "RULES", "Requirement", "SEALS", "Seal",
    "circuit_passes",
    "grid_convergence", "meets_seal", "read_report", "unavailable", "verify_assembly", "verify_circuit",
    "verify_flow", "verify_geometry",
    "verify_independence", "verify_mesh", "verify_structural", "with_visual_review",
]
