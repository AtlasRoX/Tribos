"""A whole flow study offline (tribos/continuum/openfoam.py).

The stand-in for OpenFOAM reads the mesh the real way round, writes polyMesh files, and answers with a flow that is known
exactly: a plug of 2 m/s through a duct, with a pressure that falls along x and a term that shrinks with the cells.
"""

from __future__ import annotations

import json
import re
import runpy
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from tests.continuum.fake_solvers import fake_mesher
from tests.continuum.fakes import ALUMINIUM, FakeRunner, Files, cad_files
from tribos.continuum.mesh import FACES, read_msh
from tribos.continuum.models import FlowSpec
from tribos.continuum.openfoam import case_files, read_check_mesh, read_solver_log, run_flow
from tribos.continuum.runner import DRIVERS, SolverJob, SolverRun
from tribos.verify.physical import PhysicalReport

SIZE = (0.1, 0.02, 0.02)
SPEED, DENSITY, SLOPE = 2.0, 1000.0, -30.0  # m/s, kg/m^3, (m^2/s^2)/m
HEAT = 5e4  # W/m^2 on the bottom


@pytest.fixture(autouse=True)
def _store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path / "runs"))
    yield


def _face(name: str, side: str) -> dict[str, Any]:
    return {"name": name, "where": {"kind": "extreme", "side": side}}


def _spec(thermal: bool = False, **changes: Any) -> FlowSpec:
    inlet = {"kind": "inlet", "patch": "inflow", "velocity": ["2 m/s", "0 m/s", "0 m/s"]}
    conditions: list[dict[str, Any]] = [inlet, {"kind": "outlet", "patch": "outflow"}]
    patches = [_face("inflow", "<X"), _face("outflow", ">X")]
    fluid = {"density": "1000 kg/m^3", "kinematic_viscosity": "1e-6 m^2/s"}
    quantities: list[dict[str, Any]] = [{"kind": "pressure_drop", "upstream": "inflow", "downstream": "outflow"}]
    if thermal:
        inlet["temperature"] = "300 K"
        fluid |= {"conductivity": "0.6 W/(m*K)", "specific_heat": "4180 J/(kg*K)"}
        conditions.append({"kind": "wall", "patch": "heated", "heat_flux": "50 kW/m^2"})
        patches.append(_face("heated", "<Z"))
        quantities.append({"kind": "outlet_temperature", "patch": "outflow"})
    return FlowSpec.model_validate({
        "geometry": {"parameters": {"length": "100 mm"}, "parts": [
            {"name": "duct", "material": ALUMINIUM, "features": [{"kind": "box", "size": ["length", "20 mm", "20 mm"]}]}]},
        "mesh": {"element_size": "20 mm", "patches": patches}, "fluid": fluid, "conditions": conditions,
        "quantities": quantities, "refinement": {"levels": 3, "ratio": 2}, **changes})


HEADER = "/*--- OpenFOAM ---*/\nFoamFile\n{\n    version 2.0;\n    class x;\n}\n// * * * //\n\n"


def _list(rows: Any) -> str:
    return f"{len(rows)}\n(\n" + "\n".join(rows) + "\n)\n"


def _triple(v: Any) -> str:
    return "(" + " ".join(f"{x:.12g}" for x in v) + ")"


def fake_foam(job: SolverJob, tmp: Path) -> Files:
    name = job.steps[0].name.removesuffix("_convert")
    (tmp / "m.msh").write_bytes(job.files["case/mesh.msh"].read_bytes())  # type: ignore[union-attr]
    mesh = read_msh(tmp / "m.msh")
    corner = mesh.nodes[mesh.tets]
    centre = corner.mean(axis=1)
    owner = {tuple(sorted(t[list(f)])): i for i, t in enumerate(mesh.tets.tolist()) for f in FACES
             for t in [np.array(t)]}
    faces, cells, blocks = [], [], []
    for patch, triangles in mesh.patches.items():
        blocks.append(f"    {patch}\n    {{\n        type patch;\n        nFaces {len(triangles)};\n"
                      f"        startFace {len(faces)};\n    }}")
        faces += triangles.tolist()
        cells += [owner[tuple(sorted(f))] for f in triangles.tolist()]
    h = (np.prod(SIZE) / len(mesh.tets)) ** (1 / 3)
    slope = SLOPE * (1 + 20 * h**2)
    flow = SPEED * SIZE[1] * SIZE[2]
    warm = 300 + HEAT / (DENSITY * 4180 * SPEED * SIZE[2]) * centre[:, 0]
    pressure = slope * (centre[:, 0] - SIZE[0])
    phi, temperature, p, u = [], [], [], []
    start = 0
    for patch, triangles in mesh.patches.items():
        a, b, c = (mesh.nodes[triangles[:, i]] for i in range(3))
        through = (np.cross(b - a, c - a) / 2)[:, 0] * SPEED
        n, start = len(triangles), start + len(triangles)
        phi.append(f"    {patch}\n    {{\n        type calculated;\n        value nonuniform List<scalar> "
                   + _list([f"{x:.12e}" for x in through]) + ";\n    }")
        fixed = {"outflow": "type fixedValue; value uniform 0;"}.get(patch, "type zeroGradient;")
        p.append(f"    {patch}\n    {{\n        {fixed}\n    }}")
        u.append(f"    {patch}\n    {{\n        type noSlip;\n    }}")
        out = 300 + HEAT * SIZE[0] * SIZE[1] / (DENSITY * 4180 * flow)
        kind = {"inflow": "type fixedValue; value uniform 300;", "heated": "type fixedGradient; gradient uniform 1; value uniform 300;",
                "outflow": f"type inletOutlet; value nonuniform List<scalar> {n}({' '.join([f'{out:.12g}'] * n)});"}
        temperature.append(f"    {patch}\n    {{\n        {kind.get(patch, 'type zeroGradient;')}\n    }}")

    def written(inside: str, rows: list[str]) -> bytes:
        return (HEADER + f"dimensions [0 0 0 0 0 0 0];\n\ninternalField {inside};\n\nboundaryField\n{{\n"
                + "\n".join(rows) + "\n}\n").encode()

    where = "case/constant/polyMesh/"
    residual = "\n".join(f"smoothSolver:  Solving for {f}, Initial residual = 1.5e-06, Final residual = 1e-09, No Iterations 3\n"
                         f"smoothSolver:  Solving for {f}, Initial residual = 0.5, Final residual = 1e-09, No Iterations 3"
                         for f in ("Ux", "p", "T"))
    return {
        k: v if isinstance(v, bytes) else v.encode() for k, v in {
            where + "points": HEADER + _list([_triple(x) for x in mesh.nodes]),
            where + "faces": HEADER + _list([f"3({' '.join(map(str, f))})" for f in faces]),
            where + "owner": HEADER + _list([str(c) for c in cells]),
            where + "boundary": HEADER + _list(blocks),
            "case/250/U": written(f"uniform ({SPEED} 0 0)", u),
            "case/250/p": written("nonuniform List<scalar> " + _list([f"{x:.12e}" for x in pressure]), p),
            "case/250/phi": written("nonuniform List<scalar> 0()", phi),
            "case/250/T": written("nonuniform List<scalar> " + _list([f"{x:.12e}" for x in warm]), temperature),
            f"{name}_check.log": "    cells:            900\n    Mesh non-orthogonality Max: 44.1 average: 12\n\nMesh OK.\n\nEnd\n",
            f"{name}_solve.log": f"Time = 249\n\n{residual}\nTime = 250\n\n{residual}\n\nSIMPLE solution converged\n\nEnd\n",
        }.items()
    }


@pytest.fixture
def flow_runner(tmp_path: Path) -> Callable[..., FakeRunner]:
    def make(spoil: Callable[[str, Files], Any] | None = None) -> FakeRunner:
        def answer(job: SolverJob) -> Files | SolverRun:
            step = job.steps[0].name
            if step == "cad":
                files = cad_files({"duct": (SIZE, (0, 0, 0))}, ["length -5%", "length +5%"])
            elif step == "mesh":
                files = _with_walls(fake_mesher(job, SIZE), job)
            else:
                files = fake_foam(job, tmp_path)
            changed = spoil(step, files) if spoil is not None else None
            return changed if isinstance(changed, SolverRun) else files

        return FakeRunner(answer)

    return make


def _with_walls(files: Files, job: SolverJob) -> Files:
    """Put the faces no patch has into the group the job asks for."""
    from tests.continuum.fake_solvers import block, msh

    wanted = json.loads(job.files["mesh_job.json"])  # type: ignore[arg-type]
    assert wanted["other_faces"] == "walls" and wanted["order"] == 1
    tests: dict[str, Callable[[np.ndarray], bool]] = {}
    for patch in wanted["patches"]:
        limit = SIZE[patch["axis"]] if patch["high"] else 0.0
        tests[patch["name"]] = lambda f, a=patch["axis"], v=limit: bool(np.allclose(f[:, a], v))
    named = list(tests.values())
    tests["walls"] = lambda f: not any(t(f) for t in named)
    for level, edge in enumerate(wanted["sizes"]):
        counts = tuple(max(1, round(s / edge)) for s in SIZE)
        files[f"mesh_{level}.msh"] = msh(*block(SIZE, counts), tests)  # type: ignore[arg-type]
    return files


def test_a_duct_is_verified(flow_runner: Callable[..., FakeRunner]) -> None:
    runner = flow_runner()
    result = run_flow(_spec(), runner)
    assert result.status == "verified", result.message
    assert result.seals == ["geometry_valid", "mesh_verified", "solver_converged", "mesh_independent"]
    solver = result.solver
    assert solver is not None and solver.iterations == 250 and solver.final_residuals["p"] == 1.5e-6
    assert (solver.conservation_error_pct or 0) < 1e-6
    # The mean over the inlet is taken from the cells behind it, so a little less than the whole length.
    drops = [solver.values[f"pressure_drop_inflow_outflow[Pa] mesh {i}"] for i in (1, 2, 3)]
    assert drops == sorted(drops) and 0.9 * 3000 < drops[-1] < 3000
    assert [s.name for s in runner.jobs[2].steps] == ["flow_0_convert", "flow_0_types", "flow_0_check", "flow_0_solve"]


def test_heat_from_a_wall_is_balanced(flow_runner: Callable[..., FakeRunner]) -> None:
    result = run_flow(_spec(thermal=True), flow_runner())
    assert result.status == "verified", result.message
    exact = 300 + HEAT * SIZE[0] * SIZE[1] / (DENSITY * 4180 * SPEED * SIZE[1] * SIZE[2])
    assert result.solver is not None
    assert result.solver.values["outlet_temperature_outflow[K] mesh 3"] == pytest.approx(exact)
    report = PhysicalReport.model_validate(result.report)
    assert next(c for c in report.checks if c.name == "energy_balance").passed


# =============================================================================
# Failures


def _edit(pattern: str, change: Callable[[str], str]) -> Callable[[str, Files], None]:
    def spoil(step: str, files: Files) -> None:
        for name in files:
            if re.search(pattern, name):
                files[name] = change(files[name].decode()).encode()

    return spoil


def _scale_outflow(text: str) -> str:
    head, name, tail = text.partition("    outflow\n")
    body, end, rest = tail.partition("}")
    return head + name + re.sub(r"(\d\.\d+e[-+]\d+)", lambda m: f"{float(m.group(1)) * 1.01:.12e}", body) + end + rest


@pytest.mark.parametrize(
    ("spoil", "check", "seal"),
    [
        (_edit(r"_solve\.log", lambda t: t.replace("1.5e-06", "2e-03")), "residuals", "mesh_verified"),
        (_edit(r"_solve\.log", lambda t: t.replace("1.5e-06", "nan")), "residuals", "mesh_verified"),
        (_edit(r"_solve\.log", lambda t: t.replace("Solving for p", "Solving for q")), "residuals", "mesh_verified"),
        (_edit(r"_solve\.log", lambda t: t.replace("\nEnd\n", "\n")), "solver_exit", "mesh_verified"),
        (_edit(r"_solve\.log", lambda t: t + "--> FOAM FATAL ERROR:\n"), "solver_exit", "mesh_verified"),
        (_edit(r"250/p$", lambda t: re.sub(r"\n\d\.\d+e[+-]\d+\n", "\nnan\n", t, count=1)), "bad_values", "mesh_verified"),
        (_edit(r"250/U$", lambda t: t[: len(t) // 2]), "bad_values", "mesh_verified"),
        (_edit(r"250/phi$", _scale_outflow), "mass_balance", "mesh_verified"),
        (_edit(r"250/phi$", lambda t: re.sub(r"(\d\.\d+)e", lambda m: f"{float(m.group(1)) / 2:.12f}e", t)), "mass_balance",
         "mesh_verified"),
        (_edit(r"_check\.log", lambda t: t.replace("Mesh OK.", " ***Max skewness = 9, 4 highly skew faces\nFailed 1 mesh checks.")),
         "foam_mesh", "geometry_valid"),
        (_edit(r"_check\.log", lambda t: ""), "foam_mesh", "geometry_valid"),
    ],
)
def test_each_fault_of_a_flow_is_caught(
    spoil: Any, check: str, seal: str, flow_runner: Callable[..., FakeRunner]
) -> None:
    result = run_flow(_spec(), flow_runner(spoil))
    report = PhysicalReport.model_validate(result.report)
    assert check in [c.name for c in report.checks if not c.passed]
    assert result.status == "not_verified" and result.seals[-1] == seal


def test_heat_that_gets_lost_is_caught(flow_runner: Callable[..., FakeRunner]) -> None:
    result = run_flow(_spec(thermal=True), flow_runner(_edit(r"250/T$", lambda t: re.sub(r"(\d+)\(3\d\d\.\d+", r"\1(300.1", t))))
    assert "energy_balance" in result.message


@pytest.mark.parametrize("missing", ["cad", "mesh", "flow_0_convert", "flow_1_convert"])
def test_a_missing_program_is_solver_unavailable(missing: str, flow_runner: Callable[..., FakeRunner]) -> None:
    def spoil(step: str, files: Files) -> SolverRun | None:
        return SolverRun("solver_unavailable", f"{step}: not installed") if step == missing else None

    result = run_flow(_spec(), flow_runner(spoil))
    assert result.status == "solver_unavailable" and result.seals == [] and result.solver is None


def test_a_solver_that_diverges_fails(flow_runner: Callable[..., FakeRunner]) -> None:
    def spoil(step: str, files: Files) -> SolverRun | None:
        if not step.startswith("flow"):
            return None
        return SolverRun("error", "flow_0_solve failed (exit code 136): sigFpe", steps=[{"name": "flow_0_solve", "exit": 136}])

    result = run_flow(_spec(), flow_runner(spoil))
    assert result.status == "failed" and "sigFpe" in result.message and "solver_converged" not in result.seals


# =============================================================================
# The case and the logs


def test_the_case_states_the_conditions() -> None:
    files = {k: v.decode() for k, v in case_files(_spec(thermal=True)).items()}
    assert "inflow\n    {\n        type fixedValue; value uniform (2.0 0.0 0.0);" in files["0/U"]
    assert "walls\n    {\n        type noSlip;" in files["0/U"]
    assert f"gradient uniform {50e3 / 0.6!r};" in files["0/T"]
    diffusivity = re.search(r"\bD (\S+);", files["system/controlDict"])
    assert diffusivity is not None and float(diffusivity.group(1)) == pytest.approx(0.6 / (1000 * 4180))
    assert json.loads(files["types.json"]) == {"walls": "wall", "heated": "wall"}
    assert "simulationType laminar" in files["constant/turbulenceProperties"]
    turbulent = {k: v.decode() for k, v in case_files(_spec(turbulence={"length_scale": "1 mm"})).items()}
    assert "kOmegaSST" in turbulent["constant/turbulenceProperties"] and {"0/k", "0/omega", "0/nut"} <= set(turbulent)
    assert "div(phi,omega)" in turbulent["system/fvSchemes"]
    for text in [*files.values(), *turbulent.values()]:
        assert "#calc" not in text and "codeStream" not in text and text.count("{") == text.count("}")


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"conditions": [{"kind": "outlet", "patch": "outflow"}, {"kind": "wall", "patch": "inflow"}]}, "an inlet and an outlet"),
        ({"conditions": [{"kind": "outlet", "patch": "outflow"},
                         {"kind": "inlet", "patch": "inflow", "velocity": ["0 m/s"] * 3}]}, "is zero"),
        ({"conditions": [{"kind": "outlet", "patch": "outflow"}, {"kind": "outlet", "patch": "outflow"}]}, "two conditions"),
        ({"quantities": [{"kind": "outlet_temperature", "patch": "outflow"}]}, "temperature of every inlet"),
        ({"quantities": [{"kind": "pressure_drop", "upstream": "a", "downstream": "outflow"}]}, "does not exist"),
        ({"mesh": {"element_size": "20 mm", "patches": [_face("inflow", "<X"), _face("walls", ">X")]}}, "is taken"),
    ],
)
def test_an_incomplete_flow_is_refused(changes: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        _spec(**changes)
    with pytest.raises(ValidationError, match="laminar flow only"):
        _spec(thermal=True, turbulence={"length_scale": "1 mm"})


def test_logs() -> None:
    assert read_check_mesh("Mesh OK.\n")[0] == 0 and read_check_mesh("")[0] is None
    assert read_check_mesh(" ***Zero or negative cell volume detected.\n ***High skew\nFailed 1 mesh checks.\n")[0] == 2
    # The temperature's last line stands in the block before the last one.
    log = ("Time = 1\n\nGAMG:  Solving for p, Initial residual = 1, Final\nsmoothSolver:  Solving for T, Initial residual = 2e-7, x\n"
           "Time = 2\n\nGAMG:  Solving for p, Initial residual = 3e-6, Final\nGAMG:  Solving for p, Initial residual = 0.1, Final\n"
           "End\n")
    assert read_solver_log(log) == ({"p": 3e-6, "T": 2e-7}, 2, True)
    assert read_solver_log("") == ({}, None, False)


def test_the_patches_get_their_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boundary, types = tmp_path / "boundary", tmp_path / "types.json"
    text = "3\n(\n    a\n    {\n        type patch;\n        physicalType patch;\n    }\n    ab\n    {\n        type patch;\n    }\n)\n"
    boundary.write_text(text)
    types.write_text('{"ab": "wall"}')
    monkeypatch.setattr(sys, "argv", ["x", str(boundary), str(types)])
    runpy.run_path(str(DRIVERS / "foam_boundary.py"), run_name="__main__")
    assert boundary.read_text() == text.replace("ab\n    {\n        type patch", "ab\n    {\n        type wall")
    types.write_text('{"nope": "wall"}')
    with pytest.raises(SystemExit, match="no patch nope"):
        runpy.run_path(str(DRIVERS / "foam_boundary.py"), run_name="__main__")
