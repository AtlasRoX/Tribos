"""Steady incompressible flow with OpenFOAM: geometry, meshes, one solve per level, and the gates (L0 to L3).

The case files come from the typed spec; the model writes none of them. (An OpenFOAM dictionary can hold code that is
compiled and run, so this matters.) The programs run isolated, in the container only on most computers, because OpenFOAM
is a Linux program.

The checks do not use OpenFOAM's own summaries where the numbers can be worked out here: the mass and heat that pass each
patch are added up from the face fluxes it wrote, on face areas computed from its mesh files, and every value of every
field is looked at for NaN. The residuals are the first ones of the last iteration, taken from the solver's log.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tribos.verify.physical import (
    Check,
    PhysicalReport,
    unavailable,
    verify_flow,
    verify_independence,
)

from . import cad, gmsh_mesher, store
from .gmsh_mesher import MeshLevel
from .mesh import Array
from .models import (
    OTHER_WALLS,
    ContinuumResult,
    FlowSpec,
    Inlet,
    MaxVelocity,
    Outlet,
    PressureDrop,
    SolverSummary,
    Symmetry,
    Wall,
)
from .runner import SolverJob, SolverRun, SolverRunner, Step, default_runner
from .study import conclude

logger = logging.getLogger(__name__)

_FORMAL_ORDER = 2.0  # linear-upwind convection and linear diffusion
_BETA_STAR = 0.09
_NUMBER = r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|nan|inf)"


class FoamError(ValueError):
    """A file is not what a finished OpenFOAM run leaves."""


@dataclass
class FlowSolution:
    """What came back for one mesh."""

    level: MeshLevel
    run: SolverRun
    mesh_checks: list[Check] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    residuals: dict[str, float] = field(default_factory=dict)
    iterations: int | None = None
    mass_error: float | None = None
    energy_error: float | None = None
    quantities: dict[str, float] = field(default_factory=dict)

    @property
    def sound(self) -> bool:
        return bool(self.checks) and all(c.passed for c in (*self.level.checks, *self.mesh_checks, *self.checks))


# =============================================================================
# The case


def _dictionary(kind: str, name: str, body: str) -> bytes:
    return (f"FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {kind};\n    object {name};\n}}\n\n{body}\n"
            ).encode()


def _vector(v: Any) -> str:
    return "(" + " ".join(repr(float(x)) for x in v) + ")"


def _field(name: str, kind: str, dimensions: str, inside: str, patches: dict[str, str]) -> bytes:
    rows = "\n".join(f"    {patch}\n    {{\n        {text}\n    }}" for patch, text in patches.items())
    return _dictionary(kind, name, f"dimensions [{dimensions}];\n\ninternalField uniform {inside};\n\n"
                                   f"boundaryField\n{{\n{rows}\n}}")


def case_files(spec: FlowSpec) -> dict[str, bytes]:
    """The OpenFOAM case without its mesh. Pressures are divided by the density, as incompressible solvers have them."""
    nu, rho = spec.fluid.kinematic_viscosity, spec.fluid.density
    names = {c.patch: c for c in spec.conditions}
    inlets = [c for c in spec.conditions if isinstance(c, Inlet)]
    fields: dict[str, dict[str, str]] = {"U": {}, "p": {}}
    for patch in (*names, OTHER_WALLS):
        condition = names.get(patch)
        if isinstance(condition, Inlet):
            fields["U"][patch] = f"type fixedValue; value uniform {_vector(condition.velocity)};"
            fields["p"][patch] = "type zeroGradient;"
        elif isinstance(condition, Outlet):
            fields["U"][patch] = "type inletOutlet; inletValue uniform (0 0 0); value uniform (0 0 0);"
            fields["p"][patch] = f"type fixedValue; value uniform {condition.pressure / rho!r};"
        elif isinstance(condition, Symmetry):
            fields["U"][patch] = fields["p"][patch] = "type symmetry;"
        else:
            fields["U"][patch] = "type noSlip;"
            fields["p"][patch] = "type zeroGradient;"
    solved = ["U"]
    files = {
        "0/U": _field("U", "volVectorField", "0 1 -1 0 0 0 0", _vector(inlets[0].velocity), fields["U"]),
        "0/p": _field("p", "volScalarField", "0 2 -2 0 0 0 0", "0", fields["p"]),
        "constant/transportProperties": _dictionary(
            "dictionary", "transportProperties", f"transportModel Newtonian;\nnu {nu!r};"),
    }
    functions = ""
    if spec.turbulence is not None:
        solved += ["k", "omega"]
        speed = max(float(np.linalg.norm(c.velocity)) for c in inlets)
        k = 1.5 * (speed * spec.turbulence.intensity) ** 2
        omega = math.sqrt(k) / (_BETA_STAR**0.25 * spec.turbulence.length_scale)
        for name, dimensions, value, wall in (
            ("k", "0 2 -2 0 0 0 0", k, "kqRWallFunction"), ("omega", "0 0 -1 0 0 0 0", omega, "omegaWallFunction"),
            ("nut", "0 2 -1 0 0 0 0", k / omega, "nutkWallFunction"),
        ):
            files[f"0/{name}"] = _field(name, "volScalarField", dimensions, repr(value), {
                patch: _turbulent(names.get(patch), name, value, wall) for patch in (*names, OTHER_WALLS)})
        files["constant/turbulenceProperties"] = _dictionary(
            "dictionary", "turbulenceProperties",
            "simulationType RAS;\nRAS\n{\n    RASModel kOmegaSST;\n    turbulence on;\n    printCoeffs off;\n}")
    else:
        files["constant/turbulenceProperties"] = _dictionary(
            "dictionary", "turbulenceProperties", "simulationType laminar;")
    if spec.thermal:
        solved.append("T")
        conductivity, heat = spec.fluid.conductivity or 0.0, spec.fluid.specific_heat or 1.0
        rows = {}
        for patch in (*names, OTHER_WALLS):
            condition = names.get(patch)
            if isinstance(condition, Inlet):
                rows[patch] = f"type fixedValue; value uniform {condition.temperature!r};"
            elif isinstance(condition, Symmetry):
                rows[patch] = "type symmetry;"
            elif isinstance(condition, Wall) and condition.heat_flux:
                rows[patch] = f"type fixedGradient; gradient uniform {condition.heat_flux / conductivity!r};"
            else:
                rows[patch] = "type zeroGradient;"
        files["0/T"] = _field("T", "volScalarField", "0 0 0 1 0 0 0", repr(inlets[0].temperature), rows)
        functions = (
            "    temperature\n    {\n        type scalarTransport;\n        libs (\"libsolverFunctionObjects.so\");\n"
            f"        field T;\n        D {conductivity / (rho * heat)!r};\n        nCorr 0;\n        bounded01 false;\n"
            "        resetOnStartUp false;\n    }\n"
        )
    files["system/controlDict"] = _dictionary("dictionary", "controlDict", (
        "application simpleFoam;\nstartFrom startTime;\nstartTime 0;\nstopAt endTime;\n"
        f"endTime {spec.max_iterations};\ndeltaT 1;\nwriteControl timeStep;\nwriteInterval {spec.max_iterations};\n"
        "purgeWrite 1;\nwriteFormat ascii;\nwritePrecision 12;\nwriteCompression off;\ntimeFormat general;\n"
        f"runTimeModifiable false;\nfunctions\n{{\n{functions}}}"))
    convection = "\n".join(f"    div(phi,{f}) bounded Gauss linearUpwind grad({f});" for f in solved)
    files["system/fvSchemes"] = _dictionary("dictionary", "fvSchemes", (
        "ddtSchemes { default steadyState; }\ngradSchemes { default cellLimited leastSquares 1; }\n"
        f"divSchemes\n{{\n    default none;\n{convection}\n"
        "    div((nuEff*dev2(T(grad(U))))) Gauss linear;\n}\n"
        "laplacianSchemes { default Gauss linear limited 0.5; }\ninterpolationSchemes { default linear; }\n"
        "snGradSchemes { default limited 0.5; }\nwallDist { method meshWave; }"))
    others = "|".join(solved)
    limit = spec.residual_tolerance / 2  # so that the run goes on a little past what the gate asks
    files["system/fvSolution"] = _dictionary("dictionary", "fvSolution", (
        "solvers\n{\n    p\n    {\n        solver GAMG;\n        smoother GaussSeidel;\n        tolerance 1e-10;\n"
        f"        relTol 0.02;\n    }}\n    \"({others})\"\n    {{\n        solver smoothSolver;\n"
        "        smoother symGaussSeidel;\n        tolerance 1e-12;\n        relTol 0.05;\n    }\n}\n"
        "SIMPLE\n{\n    nNonOrthogonalCorrectors 1;\n    consistent no;\n    residualControl\n    {\n"
        f"        p {limit!r};\n        \"({others})\" {limit!r};\n    }}\n}}\n"
        f"relaxationFactors\n{{\n    fields {{ p 0.3; }}\n    equations {{ \"({others})\" 0.7; }}\n}}"))
    types = {OTHER_WALLS: "wall"}
    types |= {c.patch: "wall" for c in spec.conditions if isinstance(c, Wall)}
    types |= {c.patch: "symmetry" for c in spec.conditions if isinstance(c, Symmetry)}
    files["types.json"] = json.dumps(types).encode()
    return files


def _turbulent(condition: Any, name: str, value: float, wall: str) -> str:
    if isinstance(condition, Symmetry):
        return "type symmetry;"
    if isinstance(condition, (Inlet, Outlet)) and name == "nut":
        return "type calculated; value uniform 0;"
    if isinstance(condition, Inlet):
        return f"type fixedValue; value uniform {value!r};"
    if isinstance(condition, Outlet):
        return f"type inletOutlet; inletValue uniform {value!r}; value uniform {value!r};"
    return f"type {wall}; value uniform {value!r};"


# =============================================================================
# The logs


def read_check_mesh(text: str) -> tuple[int | None, dict[str, float]]:
    """(the number of failed mesh checks, some measures) from checkMesh's log. None when it did not finish."""
    measures = {}
    for name, pattern in (("cells", r"^\s*cells:\s+(\d+)"), ("max_non_orthogonality_deg", rf"non-orthogonality Max:\s*({_NUMBER})"),
                          ("max_skewness", rf"Max skewness = ({_NUMBER})"), ("volume_m3", rf"Total volume = ({_NUMBER})")):
        found = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
        if found:
            measures[name] = float(found.group(1).rstrip("."))
    failed = re.search(r"Failed (\d+) mesh checks", text)
    faults = len(re.findall(r"^\s*\*\*\*", text, re.MULTILINE))
    if failed:
        return max(int(failed.group(1)), faults), measures
    return (faults, measures) if re.search(r"^Mesh OK\.", text, re.MULTILINE) else (None, measures)


def read_solver_log(text: str) -> tuple[dict[str, float], int | None, bool]:
    """(the first residual of each field in the last iteration, the iterations, whether the solver ended normally)."""
    parts = re.split(r"^Time = (\S+)\s*$", text, flags=re.MULTILINE)
    residuals: dict[str, float] = {}
    iterations = None
    solved = [(time, found) for time, block in zip(parts[1::2], parts[2::2], strict=False)
              if (found := re.findall(rf"Solving for (\w+), Initial residual = ({_NUMBER})", block, re.IGNORECASE))]
    # The temperature is solved after the flow, which can put its last line in the block before.
    for time, found in solved[:-3:-1]:
        iterations = int(float(time)) if iterations is None else iterations
        first: dict[str, float] = {}
        for name, value in found:
            first.setdefault(name, float(value))  # later ones of the same iteration belong to the correctors
        residuals = {**first, **residuals}
    ended = bool(re.search(r"^End\s*$", text, re.MULTILINE)) and "FOAM FATAL" not in text
    return residuals, iterations, ended


# =============================================================================
# The fields


def _strip(text: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL))


def _values(text: str, width: int) -> Array:
    """The numbers of "uniform x" (one row) or "nonuniform List<...> n (...)"."""
    text = text.strip()
    if text.startswith("uniform"):
        numbers = re.findall(_NUMBER, text[len("uniform"):], re.IGNORECASE)
        count = 1
    else:
        found = re.match(r"nonuniform\s+List<\w+>\s*(\d+)\s*(?:\((.*)\))?", text, re.DOTALL)
        if found is None:
            raise FoamError("a field has values of an unknown form")
        count = int(found.group(1))
        numbers = (found.group(2) or "").replace("(", " ").replace(")", " ").split()
    try:
        return np.array(numbers, dtype=float).reshape(count, width)
    except ValueError:
        raise FoamError("a field is damaged") from None


@dataclass(frozen=True)
class Field:
    """A field at the last iteration: inside, and on each patch that states values."""

    inside: Array
    patches: dict[str, Array]


def read_field(text: str, width: int, cells: dict[str, Array]) -> Field:
    """Read a field file. `cells` are the cells behind the faces of each patch. A uniform value becomes one per face, and
    a patch with a zero gradient, for which OpenFOAM writes no values, has those of its cells: that is its definition."""
    text = _strip(text)
    head, found, tail = text.partition("boundaryField")
    inside = re.search(r"internalField\s+(.*?);\s*$", head, re.DOTALL)
    if not found or inside is None:
        raise FoamError("a field file is damaged")
    patches = {}
    values = _values(inside.group(1), width)
    for name, behind in cells.items():
        count = len(behind)
        block = re.search(r"^\s*" + re.escape(name) + r"\s*\{(.*?)\}", tail, re.MULTILINE | re.DOTALL)
        if block is None:
            raise FoamError(f"a field has nothing on the patch {name}")
        value = re.search(r"\bvalue\s+((?:non)?uniform.*?);", block.group(1), re.DOTALL)
        if value is None:
            if re.search(r"\btype\s+zeroGradient\s*;", block.group(1)):
                patches[name] = np.repeat(values, count, axis=0) if len(values) == 1 else values[behind]
            continue
        rows = _values(value.group(1), width)
        patches[name] = np.repeat(rows, count, axis=0) if value.group(1).startswith("uniform") else rows
        if len(patches[name]) != count:
            raise FoamError(f"a field does not have every face of the patch {name}")
    return Field(values, patches)


def read_boundary(points: str, faces: str, boundary: str, owner: str) -> tuple[dict[str, Array], dict[str, Array]]:
    """For every patch with faces: their outward area vectors, and the cells behind them, from the mesh files."""
    def table(text: str) -> tuple[int, str]:
        found = re.search(r"^\s*(\d+)\s*\((.*)\)", _strip(text).partition("}")[2], re.MULTILINE | re.DOTALL)
        if found is None:
            raise FoamError("a mesh file is damaged")
        return int(found.group(1)), found.group(2)

    try:
        count, rows = table(points)
        where = np.array(rows.replace("(", " ").replace(")", " ").split(), dtype=float).reshape(count, 3)
        total, rows = table(faces)
        corners = [[int(i) for i in f.split()] for f in re.findall(r"\d+\(([^)]*)\)", rows)]
        if len(corners) != total:
            raise FoamError("the mesh does not have every face")
        total, rows = table(owner)
        cells = np.array(rows.split(), dtype=np.int64)
        if len(cells) != total:
            raise FoamError("the mesh does not have every face")
        out, behind = {}, {}
        for name, body in re.findall(r"(\w+)\s*\{(.*?)\}", table(boundary)[1], re.DOTALL):
            n, start = (int(re.search(rf"{key}\s+(\d+)", body).group(1)) for key in ("nFaces", "startFace"))  # type: ignore[union-attr]
            if n == 0:
                continue
            areas = np.zeros((n, 3))
            for i, face in enumerate(corners[start:start + n]):
                p = where[face]
                areas[i] = np.cross(p[1:-1] - p[0], p[2:] - p[0]).sum(axis=0) / 2
            out[name], behind[name] = areas, cells[start:start + n]
        return out, behind
    except (ValueError, IndexError, AttributeError) as exc:
        raise FoamError(f"a mesh file is damaged ({type(exc).__name__})") from None


def _files(run: SolverRun) -> tuple[str, dict[str, str]]:
    """The directory of the last iteration, and the field files in it."""
    times = {name.split("/")[1] for name in run.files if re.match(r"^case/[1-9]\d*/\w+$", name)}
    if not times:
        raise FoamError("the solver wrote no result")
    last = f"case/{max(times, key=int)}"
    return last, {name.rsplit("/", 1)[1]: name for name in run.files if name.rsplit("/", 1)[0] == last}


def _evaluate(spec: FlowSpec, solution: FlowSolution) -> list[float]:
    """Balances and quantities from the written fields. Returns a value per field for the NaN check."""
    run = solution.run
    _, names = _files(run)
    texts = {n: run.text(f"case/constant/polyMesh/{n}", 400_000_000) for n in ("points", "faces", "boundary", "owner")}
    areas, cells = read_boundary(**texts)
    expected = {c.patch for c in spec.conditions}
    if not expected <= set(areas):
        raise FoamError(f"the mesh has no faces in {', '.join(sorted(expected - set(areas)))}")
    widths = {"U": 3, "p": 1, "phi": 1, **({"T": 1} if spec.thermal else {}),
              **({"k": 1, "omega": 1, "nut": 1} if spec.turbulence else {})}
    fields = {}
    for name, width in widths.items():
        if name not in names:
            raise FoamError(f"the solver wrote no field {name}")
        fields[name] = read_field(run.text(names[name], 400_000_000), width, cells)
    looked_at = [float(np.abs(x).max()) for f in fields.values() for x in (f.inside, *f.patches.values()) if x.size]

    flux = {name: fields["phi"].patches.get(name, np.zeros((len(areas[name]), 1)))[:, 0] for name in areas}  # m^3/s, outwards
    entering = -sum(float(f[f < 0].sum()) for f in flux.values())
    solution.mass_error = abs(sum(float(f.sum()) for f in flux.values())) / entering if entering > 0 else None
    # The solver must have used the velocities that were asked for.
    wanted = -sum(float((areas[c.patch] @ np.asarray(c.velocity)).sum()) for c in spec.conditions if isinstance(c, Inlet))
    if solution.mass_error is not None and wanted > 0:
        solution.mass_error = max(solution.mass_error, abs(entering - wanted) / wanted)
    else:
        solution.mass_error = None

    size = {name: np.linalg.norm(a, axis=1) for name, a in areas.items()}
    if spec.thermal:
        solution.energy_error = _energy_error(spec, fields["T"], flux, size)
    for q in spec.quantities:
        if isinstance(q, PressureDrop):
            mean = [_patch_mean(fields["p"], size, patch) for patch in (q.upstream, q.downstream)]
            solution.quantities[label(q)] = spec.fluid.density * (mean[0] - mean[1])
        elif isinstance(q, MaxVelocity):
            solution.quantities[label(q)] = float(np.linalg.norm(fields["U"].inside, axis=1).max())
        else:
            out = np.maximum(flux[q.patch], 0)
            solution.quantities[label(q)] = float(out @ _on_patch(fields["T"], q.patch) / out.sum())
    return looked_at


def _on_patch(values: Field, patch: str) -> Array:
    """A scalar on a patch."""
    if patch not in values.patches:
        raise FoamError(f"a field has no values on the patch {patch}")
    return np.asarray(values.patches[patch][:, 0])


def _patch_mean(values: Field, size: dict[str, Array], patch: str) -> float:
    return float(_on_patch(values, patch) @ size[patch] / size[patch].sum())


def _energy_error(spec: FlowSpec, temperature: Field, flux: dict[str, Array], size: dict[str, Array]) -> float | None:
    """The heat that enters through walls less what the flow carries off, relative to the larger. Heat conducted through
    inlets is not counted, which only matters in very slow flow."""
    capacity = spec.fluid.density * (spec.fluid.specific_heat or 0.0)
    inlets = [c for c in spec.conditions if isinstance(c, Inlet)]
    reference = inlets[0].temperature or 0.0
    carried, scale = 0.0, 0.0
    for c in spec.conditions:
        if isinstance(c, (Inlet, Outlet)):
            heat = capacity * float(flux[c.patch] @ (_on_patch(temperature, c.patch) - reference))
            carried, scale = carried + heat, scale + abs(heat)
    walls = sum(c.heat_flux * float(size[c.patch].sum()) for c in spec.conditions if isinstance(c, Wall))
    scale = max(scale, sum(abs(c.heat_flux) * float(size[c.patch].sum()) for c in spec.conditions if isinstance(c, Wall)))
    if scale == 0:  # one temperature everywhere: the sums must be zero too
        return 0.0 if carried == walls == 0 else None
    return abs(carried - walls) / scale


def label(quantity: Any) -> str:
    if isinstance(quantity, PressureDrop):
        return f"pressure_drop_{quantity.upstream}_{quantity.downstream}"
    return "max_velocity" if isinstance(quantity, MaxVelocity) else f"outlet_temperature_{quantity.patch}"


def _unit(quantity: Any) -> str:
    return "Pa" if isinstance(quantity, PressureDrop) else "m/s" if isinstance(quantity, MaxVelocity) else "K"


# =============================================================================
# The study


def solve(spec: FlowSpec, level: MeshLevel, mesh_file: Path, runner: SolverRunner, keep: Path) -> FlowSolution:
    """Solve the flow on one mesh and check it."""
    name = f"flow_{level.index}"
    steps = (
        Step(f"{name}_convert", ("gmshToFoam", "mesh.msh"), cwd="case"),
        Step(f"{name}_types", ("{python}", "{in}/foam_boundary.py", "constant/polyMesh/boundary", "types.json"), cwd="case"),
        Step(f"{name}_check", ("checkMesh", "-allGeometry"), cwd="case", may_fail=True),
        Step(f"{name}_solve", ("simpleFoam",), cwd="case"),
    )
    job = SolverJob(
        program="The flow solver (OpenFOAM)",
        steps=steps,
        files={"case/mesh.msh": mesh_file, **{f"case/{k}": v for k, v in case_files(spec).items()}},
        outputs=("case/0/*", "case/[1-9]*/*", "case/system/*", "case/constant/*Properties", "case/constant/polyMesh/points",
                 "case/constant/polyMesh/faces", "case/constant/polyMesh/boundary", "case/constant/polyMesh/owner"),
    )
    kept = keep / name
    kept.mkdir(exist_ok=True)
    solution = FlowSolution(level, runner.run(job, kept))
    run = solution.run
    if run.status == "solver_unavailable":
        return solution
    faults, _ = read_check_mesh(run.text(f"{name}_check.log"))
    solution.mesh_checks = [Check(
        name="foam_mesh", level="L2", value=None if faults is None else float(faults), relation="==", limit=0,
        detail="" if faults == 0 else ("checkMesh did not finish" if faults is None else f"checkMesh finds {faults} faults"),
    )]
    solution.residuals, solution.iterations, ended = read_solver_log(run.text(f"{name}_solve.log", 60_000_000))
    code = run.exit_code(f"{name}_solve")
    values: list[float] = []
    if run.ok:
        try:
            values = _evaluate(spec, solution)
        except (FoamError, OSError) as exc:
            logger.info("Continuum: %s: %s", name, exc)
    solution.checks = verify_flow(
        exit_code=code if ended or code != 0 else 1, values=values, residuals=solution.residuals if _complete(spec, solution)
        else {}, mass_error=solution.mass_error, energy_error=solution.energy_error, thermal=spec.thermal,
        residual_tolerance=spec.residual_tolerance, balance_tolerance=spec.balance_tolerance,
    )
    return solution


def _complete(spec: FlowSpec, solution: FlowSolution) -> bool:
    """Whether the log has a residual for every field that was to be solved. A direction without flow may be missing."""
    needed = {"p", *(("k", "omega") if spec.turbulence else ()), *(("T",) if spec.thermal else ())}
    return needed <= set(solution.residuals) and bool({"Ux", "Uy", "Uz"} & set(solution.residuals))


def run_flow(spec: FlowSpec, runner: SolverRunner | None = None, *, title: str = "") -> ContinuumResult:
    """Build, mesh, solve and check a flow."""
    runner = runner if runner is not None else default_runner()
    run_id, keep = store.new_run()
    (keep / "spec.json").write_text(spec.model_dump_json(indent=1), encoding="utf-8")
    wanted = "mesh_independent" if spec.refinement.levels > 1 else "solver_converged"
    base: dict[str, Any] = {"kind": "flow", "run_id": run_id, "title": title, "wanted_seal": wanted}

    geometry = cad.build_geometry(spec.geometry, runner, keep)
    if geometry.run.status == "solver_unavailable":
        return conclude(base, unavailable("flow", geometry.run.error or ""), geometry.run, keep)
    report = PhysicalReport(domain="flow", checks=list(geometry.checks))
    found: dict[str, Any] = {"geometry": cad.summarise(geometry)}
    if not geometry.run.ok or not report.seals:
        return conclude(base, report, geometry.run, keep, **found)
    try:
        meshes = gmsh_mesher.build_meshes(
            geometry, spec.mesh, runner, keep, levels=spec.refinement.levels, ratio=spec.refinement.ratio,
            non_orthogonality=True, other_faces=OTHER_WALLS,
        )
    except ValueError as exc:
        return conclude(base, report, geometry.run, keep, f"no mesh was made: {exc}", **found)
    if meshes.run.status == "solver_unavailable":
        return conclude(base, unavailable("flow", meshes.run.error or ""), meshes.run, keep, **found)
    finest = meshes.levels[-1]
    report.checks += finest.checks
    found["mesh"] = gmsh_mesher.summarise(finest)
    if not meshes.run.ok or not all(m.sound for m in meshes.levels):
        if finest.sound:
            report.checks += _study_checks(spec, [FlowSolution(m, meshes.run) for m in meshes.levels])
        return conclude(base, report, meshes.run, keep, **found)
    solutions: list[FlowSolution] = []
    for level in meshes.levels:
        solutions.append(solve(spec, level, meshes.run.files[level.file], runner, keep))
        last = solutions[-1]
        if last.run.status == "solver_unavailable":
            return conclude(base, unavailable("flow", last.run.error or ""), last.run, keep, **found)
        if not last.sound:
            break
    last = solutions[-1]
    report.checks += [*last.mesh_checks, *last.checks]
    if spec.refinement.levels > 1:
        report.checks += _study_checks(spec, solutions)
    found["solver"] = SolverSummary(
        converged="solver_converged" in report.seals, iterations=last.iterations,
        final_residuals={k: v for k, v in last.residuals.items() if math.isfinite(v)},
        conservation_error_pct=last.mass_error * 100 if last.mass_error is not None else None,
        gci_pct={c.name.partition(":")[2]: c.value for c in report.level("refinement")
                 if c.name.startswith("gci:") and c.value is not None and math.isfinite(c.value)},
        values={f"{label(q)}[{_unit(q)}] mesh {i}": s.quantities[label(q)] for q in spec.quantities
                for i, s in enumerate(solutions, 1) if math.isfinite(s.quantities.get(label(q), math.nan))},
    )
    found["notes"] = _notes(spec)
    return conclude(base, report, last.run, keep, **found)


def _study_checks(spec: FlowSpec, solutions: list[FlowSolution]) -> list[Check]:
    finest_first = solutions[::-1]
    names = [label(q) for q in spec.quantities]
    return verify_independence(
        "flow", [[*s.level.checks, *s.mesh_checks, *s.checks] for s in finest_first], [s.level.size for s in finest_first],
        {n: [s.quantities.get(n, math.nan) for s in finest_first] for n in names},
        formal_order=dict.fromkeys(names, _FORMAL_ORDER), tolerance_pct=spec.refinement.tolerance_pct,
    )


def _notes(spec: FlowSpec) -> list[str]:
    notes = ["Steady incompressible flow with constant properties."]
    if spec.turbulence is None:
        notes.append("Laminar: the spec states no turbulence model. The Reynolds number has to justify that.")
    else:
        notes.append("Turbulence is modelled (k-omega SST with wall functions), and the spacing of the first cells at the "
                     "walls was not checked. Mesh independence says nothing about the error of the model.")
    return notes


__all__ = ["FlowSolution", "FoamError", "case_files", "label", "read_boundary", "read_check_mesh", "read_field",
           "read_solver_log", "run_flow", "solve"]
