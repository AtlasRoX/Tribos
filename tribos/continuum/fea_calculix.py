"""Linear static stress analysis with CalculiX: geometry, meshes, one solve per level, and the gates (L0 to L3).

This side writes the solver deck from the typed spec, in SI units. The model supplies no deck and no code. CalculiX runs
isolated, and its answer is checked against quantities worked out here:

- every load is turned into nodal forces with the finite element shape functions (mesh.py), so what was applied is known
  exactly;
- the residual is not the solver's own word: at every free node the internal force CalculiX reports is compared with the
  force that was applied there;
- the support reactions must balance the loads, in force and in moment;
- the same case is solved on two or three meshes, and the grid convergence index says how far the result still moves.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tribos.verify.physical import (
    Check,
    PhysicalReport,
    unavailable,
    verify_independence,
    verify_structural,
)

from . import cad, gmsh_mesher, render, store
from .gmsh_mesher import MeshLevel
from .mesh import Array, Mesh
from .models import (
    ContinuumResult,
    FeaSpec,
    FixedSupport,
    ForceLoad,
    GravityLoad,
    Material,
    PressureLoad,
    SolverSummary,
)
from .runner import SolverJob, SolverRun, SolverRunner, Step, default_runner
from .study import conclude

logger = logging.getLogger(__name__)

_AXES = "xyz"
# How fast each quantity converges on a smooth problem, by element order. Peak stress is a derivative, so one less.
_FORMAL_ORDER = {
    1: {"max_displacement": 2.0, "max_von_mises": 1.0, "max_von_mises_away_from_supports": 1.0},
    2: {"max_displacement": 3.0, "max_von_mises": 2.0, "max_von_mises_away_from_supports": 2.0},
}
_LINES = 8  # node numbers per line of a set
# CalculiX reads at most 20 characters of a value.
_VALUE = "%.12e"


class ResultError(ValueError):
    """The solver's output is not what a finished run leaves."""


@dataclass
class Case:
    """One load case on one mesh: the nodal forces, and which nodes are held in which directions."""

    forces: Array  # (nodes, 3), newtons
    held: Array  # (nodes, 3), True where a displacement is prescribed as zero


@dataclass
class Solution:
    """What came back for one mesh."""

    level: MeshLevel
    run: SolverRun
    displacement: Array | None = None
    von_mises: Array | None = None
    residual: float | None = None
    force_error: float | None = None
    moment_error: float | None = None
    quantities: dict[str, float] = field(default_factory=dict)
    checks: list[Check] = field(default_factory=list)

    @property
    def sound(self) -> bool:
        return bool(self.checks) and all(c.passed for c in (*self.level.checks, *self.checks))


# =============================================================================
# The deck


def load_case(spec: FeaSpec, mesh: Mesh) -> Case:
    """The conditions as nodal forces and held directions."""
    forces = np.zeros((len(mesh.nodes), 3))
    held = np.zeros((len(mesh.nodes), 3), dtype=bool)
    density = spec.geometry.parts[0].material.density or 0.0
    for condition in spec.conditions:
        if isinstance(condition, FixedSupport):
            nodes = np.unique(mesh.patches[condition.patch])
            for direction in condition.directions:
                held[nodes, _AXES.index(direction)] = True
        elif isinstance(condition, GravityLoad):
            forces += np.outer(mesh.body_weights * density, condition.acceleration)
        elif isinstance(condition, ForceLoad):
            area, _ = mesh.face_weights(condition.patch)
            forces += np.outer(area / area.sum(), condition.force)
        elif isinstance(condition, PressureLoad):
            _, outward = mesh.face_weights(condition.patch)
            forces -= condition.pressure * outward
    return Case(forces, held)


def write_deck(mesh: Mesh, material: Material, case: Case) -> bytes:
    """The CalculiX input. Names and numbers only; nothing of the model's text is in it."""
    out = io.StringIO()
    ids = np.arange(1, len(mesh.nodes) + 1)
    out.write("*HEADING\nTribos linear static analysis, SI units\n*NODE, NSET=NALL\n")
    np.savetxt(out, np.column_stack([ids, mesh.nodes]), fmt=f"%d, {_VALUE}, {_VALUE}, {_VALUE}")
    out.write(f"*ELEMENT, TYPE={'C3D10' if mesh.order == 2 else 'C3D4'}, ELSET=EALL\n")
    elements = np.column_stack([np.arange(1, len(mesh.tets) + 1), mesh.tets + 1])
    np.savetxt(out, elements, fmt="%d", delimiter=", ")
    for name, faces in mesh.patches.items():  # not used by the solve; for whoever opens the deck
        out.write(f"*NSET, NSET=N_{name.upper()}\n")
        nodes = np.unique(faces) + 1
        out.writelines(", ".join(map(str, nodes[i:i + _LINES])) + ",\n" for i in range(0, len(nodes), _LINES))
    out.write(f"*MATERIAL, NAME=MATERIAL\n*ELASTIC\n{_VALUE % material.youngs_modulus}, {_VALUE % material.poisson_ratio}\n")
    out.write("*SOLID SECTION, ELSET=EALL, MATERIAL=MATERIAL\n*STEP\n*STATIC\n*BOUNDARY\n")
    for axis in range(3):
        nodes = ids[case.held[:, axis]]
        np.savetxt(out, np.column_stack([nodes, np.full((len(nodes), 2), axis + 1)]), fmt="%d, %d, %d")
    out.write("*CLOAD\n")
    where, axes = np.nonzero(case.forces)
    np.savetxt(out, np.column_stack([where + 1, axes + 1, case.forces[where, axes]]), fmt=f"%d, %d, {_VALUE}")
    out.write("*NODE PRINT, NSET=NALL\nU, RF\n*NODE FILE\nU\n*EL FILE\nS\n*END STEP\n")
    return out.getvalue().encode()


# =============================================================================
# The answer


def read_dat(text: str, count: int) -> tuple[Array, Array]:
    """The displacement and the internal force at every node, from the .dat file."""
    tables: dict[str, Array] = {}
    for block, name in ((" displacements (vx,vy,vz)", "u"), (" forces (fx,fy,fz)", "f")):
        start = text.find(block)
        if start < 0:
            raise ResultError(f"the result has no table of{block}")
        rows = []
        for line in text[text.index("\n", start):].lstrip().splitlines():
            parts = line.split()
            if len(parts) != 4:
                break
            rows.append(parts)
        table = _numbers(rows, 4)
        ids = table[:, 0].astype(int)
        if len(ids) != count or not np.array_equal(np.sort(ids), np.arange(1, count + 1)):
            raise ResultError("the result does not have every node")
        tables[name] = table[np.argsort(ids), 1:]
    return tables["u"], tables["f"]


def read_stress(path: Path, count: int) -> Array:
    """The stress tensor (xx, yy, zz, xy, yz, zx) at every node, from the .frd file."""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    start = data.find(b"\n -4  STRESS")
    if start < 0:
        raise ResultError("the result has no stresses")
    body = data[start + 1:data.index(b"\n -3", start)]
    lines = [line for line in body.split(b"\n") if line.startswith(b" -1")]
    if len(lines) != count:
        raise ResultError("the result does not have the stress at every node")
    # Fixed columns without spaces between them: 3 for the key, 10 for the node, 6 times 12 for the values.
    table = _numbers([[line[3:13], *(line[13 + 12 * i:25 + 12 * i] for i in range(6))] for line in lines], 7)
    ids = table[:, 0].astype(int)
    if not np.array_equal(np.sort(ids), np.arange(1, count + 1)):
        raise ResultError("the result does not have the stress at every node")
    return table[np.argsort(ids), 1:]


def _numbers(rows: Any, columns: int) -> Array:
    """A table of numbers. NaN and Infinity stay what they are; anything else is an error."""
    try:
        return np.array(rows, dtype="S25").astype(float).reshape(len(rows), columns)
    except ValueError:
        raise ResultError("a table of the result is damaged") from None


def von_mises(stress: Array) -> Array:
    xx, yy, zz, xy, yz, zx = stress.T
    return np.asarray(
        np.sqrt(((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2) / 2 + 3 * (xy**2 + yz**2 + zx**2))
    )


def _balance(solution: Solution, mesh: Mesh, case: Case, internal: Array) -> None:
    """The residual at the free nodes, and the balance of the loads with the reactions."""
    free = ~case.held
    scale = np.abs(internal).max()
    solution.residual = float(np.abs((internal - case.forces)[free]).max() / scale) if free.any() and scale > 0 else None
    # What a held node pushes back with is its internal force less the load applied right there.
    reactions = np.where(case.held, internal - case.forces, 0.0)
    arms = mesh.nodes - mesh.nodes.mean(axis=0)
    solution.force_error = _imbalance(case.forces, reactions)
    solution.moment_error = _imbalance(np.cross(arms, case.forces), np.cross(arms, reactions))


def _imbalance(applied: Array, reactions: Array) -> float | None:
    """|sum of everything| relative to the sum of the magnitudes on the larger side."""
    total = float(np.linalg.norm(applied.sum(axis=0) + reactions.sum(axis=0)))
    size = float(max(np.linalg.norm(applied, axis=1).sum(), np.linalg.norm(reactions, axis=1).sum()))
    return total / size if np.isfinite(total) and size > 0 else None


def solve(spec: FeaSpec, level: MeshLevel, runner: SolverRunner, keep: Path) -> Solution:
    """Solve the case on one mesh and check the answer (L3)."""
    mesh = level.mesh
    if mesh is None:
        raise ValueError("there is no mesh to solve on")
    name = f"fea_{level.index}"
    case = load_case(spec, mesh)
    job = SolverJob(
        program="The stress solver (CalculiX)",
        steps=(Step(name, ("ccx", "-i", name)),),
        files={f"{name}.inp": write_deck(mesh, spec.geometry.parts[0].material, case)},
        outputs=(f"{name}.inp", f"{name}.dat", f"{name}.frd", f"{name}.sta", f"{name}.cvg"),
    )
    solution = Solution(level, runner.run(job, keep))
    if solution.run.status == "solver_unavailable":
        return solution
    values: list[float] = []
    if solution.run.ok:
        try:
            solution.displacement, internal = read_dat(solution.run.text(f"{name}.dat", 400_000_000), len(mesh.nodes))
            frd = solution.run.files.get(f"{name}.frd")
            if frd is None:
                raise ResultError("there is no result file")
            solution.von_mises = von_mises(read_stress(frd, len(mesh.nodes)))
            _balance(solution, mesh, case, internal)
            solution.quantities = _quantities(spec, mesh, case, solution.displacement, solution.von_mises)
            values = [*np.abs(solution.displacement).max(axis=0), *np.abs(internal).max(axis=0), solution.von_mises.max()]
        except (ResultError, OSError) as exc:
            logger.info("Continuum: %s: %s", name, exc)
    solution.checks = verify_structural(
        exit_code=solution.run.exit_code(name),
        values=[float(v) for v in values],
        residuals={"nodal force": solution.residual} if solution.residual is not None else {},
        force_error=solution.force_error,
        moment_error=solution.moment_error,
        residual_tolerance=spec.residual_tolerance,
        balance_tolerance=spec.balance_tolerance,
    )
    return solution


def _quantities(spec: FeaSpec, mesh: Mesh, case: Case, displacement: Array, stress: Array) -> dict[str, float]:
    out = {
        "max_displacement": float(np.linalg.norm(displacement, axis=1).max()),
        "max_von_mises": float(stress.max()),
    }
    if spec.support_distance is not None:
        from scipy.spatial import cKDTree

        held = mesh.nodes[case.held.any(axis=1)]
        away = cKDTree(held).query(mesh.nodes)[0] >= spec.support_distance
        out["max_von_mises_away_from_supports"] = float(stress[away].max()) if away.any() else float("nan")
    return out


# =============================================================================
# The study


def run_fea(spec: FeaSpec, runner: SolverRunner | None = None, *, title: str = "") -> ContinuumResult:
    """Build, mesh, solve and check. The result carries the seals it earned and says why the wanted one is missing."""
    runner = runner if runner is not None else default_runner()
    run_id, keep = store.new_run()
    (keep / "spec.json").write_text(spec.model_dump_json(indent=1), encoding="utf-8")
    wanted = "mesh_independent" if spec.refinement.levels > 1 else "solver_converged"
    base: dict[str, Any] = {"kind": "structural", "run_id": run_id, "title": title, "wanted_seal": wanted}

    def finish(report: PhysicalReport, run: SolverRun, message: str = "", **found: Any) -> ContinuumResult:
        return conclude(base, report, run, keep, message, **found)

    geometry = cad.build_geometry(spec.geometry, runner, keep)
    if geometry.run.status == "solver_unavailable":
        return finish(unavailable("solid", geometry.run.error or ""), geometry.run)
    report = PhysicalReport(domain="solid", checks=list(geometry.checks))
    found: dict[str, Any] = {"geometry": cad.summarise(geometry)}
    if not geometry.run.ok or not report.seals:
        return finish(report, geometry.run, **found)
    try:
        meshes = gmsh_mesher.build_meshes(
            geometry, spec.mesh, runner, keep, levels=spec.refinement.levels, ratio=spec.refinement.ratio
        )
    except ValueError as exc:
        return finish(report, geometry.run, f"no mesh was made: {exc}", **found)
    if meshes.run.status == "solver_unavailable":
        return finish(unavailable("solid", meshes.run.error or ""), meshes.run, **found)
    finest = meshes.levels[-1]
    report.checks += finest.checks
    found["mesh"] = gmsh_mesher.summarise(finest)
    # Without sound elements and boundaries on every level there is nothing worth solving.
    broken = next((m for m in meshes.levels if not m.sound), None)
    if not meshes.run.ok or broken is not None:
        if broken is not None and broken is not finest:
            report.checks += _study_checks(spec, [Solution(m, meshes.run) for m in meshes.levels])
        return finish(report, meshes.run, **found)
    solutions: list[Solution] = []
    for level in meshes.levels:
        solution = solve(spec, level, runner, keep)
        solutions.append(solution)
        if solution.run.status == "solver_unavailable":
            return finish(unavailable("solid", solution.run.error or ""), solution.run, **found)
        if not solution.sound:
            break
    last = solutions[-1]
    report.checks += last.checks
    if spec.refinement.levels > 1:
        report.checks += _study_checks(spec, solutions)
    mesh, stress = last.level.mesh, last.von_mises
    if mesh is not None and stress is not None:
        render.keep_picture(keep / "stress.png", lambda: render.field_picture(
            mesh.nodes, mesh.surface, stress / 1e6, "von Mises stress [MPa]"))
    found["solver"] = _summarise(spec, solutions, report)
    found["notes"] = _notes(spec, solutions, report)
    return finish(report, last.run, **found)


def _study_checks(spec: FeaSpec, solutions: list[Solution]) -> list[Check]:
    """The mesh study, finest first. A level that was not solved has no value, so its index fails."""
    finest_first = solutions[::-1]
    quantities: dict[str, list[float]] = {
        name: [s.quantities.get(name, float("nan")) for s in finest_first] for name in spec.quantities
    }
    return verify_independence(
        "solid", [[*s.level.checks, *s.checks] for s in finest_first], [s.level.size for s in finest_first], quantities,
        formal_order=_FORMAL_ORDER[spec.mesh.order], tolerance_pct=spec.refinement.tolerance_pct,
    )


def _summarise(spec: FeaSpec, solutions: list[Solution], report: PhysicalReport) -> SolverSummary:
    last = solutions[-1]
    q = last.quantities
    strength = spec.geometry.parts[0].material.yield_strength
    peak = q.get("max_von_mises_away_from_supports" if "max_von_mises_away_from_supports" in spec.quantities
                 else "max_von_mises")
    gci = {c.name.partition(":")[2]: c.value for c in report.level("refinement") if c.name.startswith("gci:")}
    errors = [e for e in (last.force_error, last.moment_error) if e is not None]
    return SolverSummary(
        converged="solver_converged" in report.seals,
        iterations=1,  # a linear system, solved directly
        final_residuals={"nodal_force": last.residual} if last.residual is not None else {},
        max_von_mises_MPa=_finite(q.get("max_von_mises"), 1e-6),
        max_displacement_mm=_finite(q.get("max_displacement"), 1e3),
        min_safety_factor=_finite(strength / peak) if strength and peak else None,
        conservation_error_pct=_finite(max(errors), 100) if errors else None,
        gci_pct={k: v for k, v in gci.items() if v is not None and np.isfinite(v)},
        values={f"{name}[{'m' if name == 'max_displacement' else 'Pa'}] mesh {i}": s.quantities[name]
                for name in spec.quantities for i, s in enumerate(solutions, 1)
                if np.isfinite(s.quantities.get(name, float("nan")))},
    )


def _finite(value: float | None, factor: float = 1.0) -> float | None:
    return value * factor if value is not None and np.isfinite(value) else None


def _notes(spec: FeaSpec, solutions: list[Solution], report: PhysicalReport) -> list[str]:
    """What a reader of the numbers has to know."""
    notes = ["Linear static analysis: small displacements, linear elastic material, no contact and no buckling."]
    strength = spec.geometry.parts[0].material.yield_strength
    last = solutions[-1]
    if strength and last.quantities.get("max_von_mises", 0.0) > strength:
        notes.append("The peak stress is above the yield strength, where a linear elastic model no longer holds.")
    mesh = last.level.mesh
    if "max_von_mises" not in spec.quantities or mesh is None or last.von_mises is None:
        return notes
    at = mesh.nodes[int(np.argmax(last.von_mises))]
    held = mesh.nodes[load_case(spec, mesh).held.any(axis=1)]
    if float(np.linalg.norm(held - at, axis=1).min()) < 2 * last.level.size:
        notes.append(
            "The stress peak sits at a fixed support. The edge of an ideally rigid support is a singularity, so the peak "
            "belongs to the model and not to the part. Ask for 'max_von_mises_away_from_supports' with a "
            "support_distance."
        )
    elif any(c.name == "gci:max_von_mises" and not c.passed for c in report.level("refinement")):
        notes.append(
            "The stress peak still changes with the mesh. At a sharp inner corner it never settles; a fillet there, or "
            "a smaller element_size, does."
        )
    return notes


__all__ = ["Case", "ResultError", "Solution", "load_case", "read_dat", "read_stress", "run_fea",
           "solve", "von_mises", "write_deck"]
