"""A whole stress study offline (tribos/continuum/fea_calculix.py): what earns each seal, and every way to lose it."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.continuum.fake_solvers import dat, fake_ccx, solid_runner
from tests.continuum.fakes import ALUMINIUM, FakeRunner, Files
from tribos.continuum import store
from tribos.continuum.fea_calculix import ResultError, load_case, read_dat, read_stress, run_fea, von_mises
from tribos.continuum.mesh import read_msh
from tribos.continuum.models import ContinuumResult, FeaSpec
from tribos.continuum.runner import SolverRun, UnavailableRunner
from tribos.verify.physical import meets_seal

SIZE = (0.1, 0.02, 0.02)
YOUNG = 68.9e9


@pytest.fixture(autouse=True)
def _store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path / "runs"))
    yield


def _face(name: str, side: str) -> dict[str, Any]:
    return {"name": name, "where": {"kind": "extreme", "side": side}}


def _spec(**changes: Any) -> FeaSpec:
    """A bar on rollers, pulled along x with 4 kN: 10 MPa everywhere, whatever the mesh."""
    return FeaSpec.model_validate({
        "geometry": {"parameters": {"length": "100 mm"}, "parts": [
            {"name": "bar", "material": ALUMINIUM, "features": [{"kind": "box", "size": ["length", "20 mm", "20 mm"]}]}]},
        "mesh": {"element_size": "20 mm", "order": 1, "patches": [
            _face("left", "<X"), _face("right", ">X"), _face("side", "<Y"), _face("bottom", "<Z")]},
        "conditions": [
            {"kind": "fixed", "patch": "left", "directions": ["x"]}, {"kind": "fixed", "patch": "side", "directions": ["y"]},
            {"kind": "fixed", "patch": "bottom", "directions": ["z"]},
            {"kind": "force", "patch": "right", "force": ["4 kN", "0 N", "0 N"]}],
        "refinement": {"levels": 3, "ratio": 2}, **changes,
    })


def _bending(**changes: Any) -> FeaSpec:
    return _spec(**{
        "mesh": {"element_size": "20 mm", "order": 1, "patches": [_face("left", "<X"), _face("right", ">X")]},
        "conditions": [{"kind": "fixed", "patch": "left"},
                       {"kind": "force", "patch": "right", "force": ["0 N", "0 N", "-100 N"]}], **changes})


def test_a_bar_in_tension_is_solved_and_sealed() -> None:
    result = run_fea(_spec(), solid_runner(SIZE), title="bar")
    assert result.status == "verified", result.message
    assert result.seals == ["geometry_valid", "mesh_verified", "solver_converged", "mesh_independent"]
    solver = result.solver
    assert solver is not None and solver.converged
    assert solver.max_von_mises_MPa == pytest.approx(10, rel=1e-5)
    assert solver.max_displacement_mm == pytest.approx(10e6 / YOUNG * np.hypot(100, 0.33 * np.hypot(20, 20)), rel=1e-5)
    assert solver.min_safety_factor == pytest.approx(27.6, rel=1e-3)
    assert solver.final_residuals["nodal_force"] < 1e-5 and (solver.conservation_error_pct or 0) < 1e-3
    assert solver.gci_pct["max_displacement"] < 0.1
    assert result.mesh is not None and result.mesh.bc_patches["left"] == 2 * 4 * 4
    # The answer is stored, with its files; the files themselves are not in it.
    stored = store.load(result.run_id)
    assert stored == result and len(result.model_dump_json()) < 12_000
    names = {a.name for a in result.artifacts}
    assert {"spec.json", "bar.step", "bar.stl", "mesh_2.msh", "fea_2.inp", "fea_2.frd", "fea_2.dat"} <= names
    assert store.artifact_path(result.run_id, "fea_2.frd") is not None


def test_gravity_and_pressure_become_the_right_forces() -> None:
    spec = _bending(conditions=[{"kind": "fixed", "patch": "left"}, {"kind": "gravity"},
                                {"kind": "pressure", "patch": "right", "pressure": "2 MPa"}])
    runner = solid_runner(SIZE)
    result = run_fea(spec, runner)
    assert "solver_converged" in result.seals
    directory = store.run_dir(result.run_id)
    assert directory is not None
    case = load_case(spec, read_msh(directory / "mesh_1.msh"))
    weight = 2700 * 0.1 * 0.02 * 0.02 * 9.80665
    assert case.forces.sum(axis=0) == pytest.approx([-2e6 * 0.02 * 0.02, 0, -weight])  # pressure pushes into the part


def test_a_coarse_bending_study_is_refused_the_last_seal() -> None:
    """Linear tetrahedra are far too stiff in bending: the answer still moves with every mesh."""
    result = run_fea(_bending(quantities=["max_displacement"]), solid_runner(SIZE))
    assert result.status == "not_verified" and result.seals[-1] == "solver_converged"
    assert result.message.startswith("refinement: gci:max_displacement")
    assert result.solver is not None and result.solver.gci_pct["max_displacement"] > 5


def test_one_level_can_only_earn_solver_converged() -> None:
    result = run_fea(_bending(refinement={"levels": 1}), solid_runner(SIZE))
    assert result.status == "verified" and result.wanted_seal == "solver_converged"
    assert "mesh_independent" not in result.seals and not meets_seal(result.report, "mesh_independent")[0]


def test_the_stress_at_a_rigid_support_is_named_as_such() -> None:
    result = run_fea(_bending(), solid_runner(SIZE))
    assert any("singularity" in n for n in result.notes)
    away = run_fea(_bending(quantities=["max_von_mises_away_from_supports"], support_distance="30 mm"), solid_runner(SIZE))
    assert away.solver is not None and not any("singularity" in n for n in away.notes)
    assert "max_von_mises_away_from_supports[Pa] mesh 3" in away.solver.values


# =============================================================================
# Missing programs


@pytest.mark.parametrize("missing", ["cad", "mesh", "fea_0", "fea_2"])
def test_a_missing_program_is_solver_unavailable_and_never_a_guess(missing: str) -> None:
    def spoil(step: str, files: Files) -> SolverRun | None:
        return SolverRun("solver_unavailable", f"{step} is not installed") if step == missing else None

    result = run_fea(_spec(), solid_runner(SIZE, spoil))
    assert result.status == "solver_unavailable" and result.message == f"{missing} is not installed"
    assert result.seals == [] and result.solver is None
    assert meets_seal(result.report, "geometry_valid") == (False, f"{missing} is not installed")


def test_without_an_engine_nothing_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_BACKEND", "off")
    result = run_fea(_spec())
    assert result.status == "solver_unavailable" and "TRIBOS_CONTINUUM_BACKEND=off" in result.message
    assert (result.geometry, result.mesh, result.solver) == (None, None, None)
    assert run_fea(_spec(), UnavailableRunner("x")).status == "solver_unavailable"


# =============================================================================
# Failures


def _change_file(suffix: str, change: Callable[[bytes], bytes], only: str = "fea_") -> Callable[[str, Files], None]:
    def spoil(step: str, files: Files) -> None:
        for name in files:
            if step.startswith(only) and name.endswith(suffix):
                files[name] = change(files[name])

    return spoil


def _nan_stress(data: bytes) -> bytes:
    lines = data.split(b"\n")
    lines[5] = lines[5][:13] + b"         NaN" + lines[5][25:]
    return b"\n".join(lines)


def _shift_force(factor: float, row: int) -> Callable[[bytes], bytes]:
    """Change the force at one node of the .dat file."""

    def change(data: bytes) -> bytes:
        text = data.decode()
        head, title, tail = text.partition(" forces (fx,fy,fz) for set NALL and time  0.1000000E+01\n\n")
        lines = tail.split("\n")
        node, x, y, z = lines[row].split()
        lines[row] = f"{node} {float(x) + factor} {y} {z}"
        return (head + title + "\n".join(lines)).encode()

    return change


@pytest.mark.parametrize(
    ("spoil", "check"),
    [
        (_change_file(".frd", _nan_stress), "bad_values"),
        (_change_file(".frd", lambda d: b""), "bad_values"),
        (_change_file(".dat", lambda d: d[: len(d) // 3]), "bad_values"),
        (_change_file(".dat", lambda d: d.replace(b"E+00", b"E-00x", 1)), "bad_values"),
        (_change_file(".dat", _shift_force(200.0, 6)), "residuals"),
    ],
)
def test_a_spoilt_answer_loses_the_solver_seal(spoil: Callable[[str, Files], None], check: str) -> None:
    result = run_fea(_spec(), solid_runner(SIZE, spoil))
    assert result.status == "not_verified" and result.seals == ["geometry_valid", "mesh_verified"]
    assert f"L3: {check}" in result.message
    assert result.solver is not None and not result.solver.converged


def test_a_reaction_that_does_not_balance_the_load() -> None:
    """Node 1 is held, so only the balance can notice."""
    result = run_fea(_spec(refinement={"levels": 1}), solid_runner(SIZE, _change_file(".dat", _shift_force(200.0, 0))))
    assert result.seals == ["geometry_valid", "mesh_verified"] and "force_balance" in result.message


@pytest.mark.parametrize(("status", "code"), [("error", 201), ("timeout", 124), ("over_budget", 137)])
def test_a_solver_that_stops_early(status: Any, code: int) -> None:
    def spoil(step: str, files: Files) -> SolverRun | None:
        if step != "fea_1":
            return None
        return SolverRun(status, f"{step}: {status}", steps=[{"name": step, "exit": code, "seconds": 1}])

    result = run_fea(_spec(), solid_runner(SIZE, spoil))
    assert result.status == "failed" and result.message == f"fea_1: {status}"
    assert result.seals == ["geometry_valid", "mesh_verified"]


def test_an_inverted_element_on_a_coarse_mesh_stops_the_study() -> None:
    def spoil(step: str, files: Files) -> None:
        if step == "mesh":
            lines = files["mesh_0.msh"].decode().split("\n")
            row = next(i for i, line in enumerate(lines) if " 4 2 99 1 " in line)
            *head, a, b, c, d = lines[row].split()
            lines[row] = " ".join([*head, b, a, c, d])
            files["mesh_0.msh"] = "\n".join(lines).encode()

    runner = solid_runner(SIZE, spoil)
    result = run_fea(_spec(), runner)
    assert result.status == "not_verified" and "mesh_independent" not in result.seals
    assert "solver_converged" not in result.seals
    assert [j.steps[0].name for j in runner.jobs] == ["cad", "mesh"]  # nothing is solved on a bad mesh


def test_a_boundary_without_faces_stops_the_study() -> None:
    result = run_fea(_spec(), solid_runner(SIZE, _change_file(
        "mesh_2.msh", lambda d: d.replace(b'"right"', b'"wrong"'), only="mesh")))
    assert result.seals == ["geometry_valid"] and "no faces in: right" in result.message


def test_a_geometry_that_fails_its_gates_is_not_meshed() -> None:
    def spoil(step: str, files: Files) -> None:
        if step == "cad":
            cad = json.loads(files["cad.json"])
            cad["parts"][0]["valid"] = False
            files["cad.json"] = json.dumps(cad).encode()

    runner = solid_runner(SIZE, spoil)
    result = run_fea(_spec(), runner)
    assert result.seals == [] and result.message.startswith("L0: valid_brep") and len(runner.jobs) == 1


def test_a_mesh_that_would_be_too_large_says_what_to_use() -> None:
    spec = _spec(mesh={**_spec().mesh.model_dump(), "element_size": "1 mm"})
    result = run_fea(spec, solid_runner(SIZE))
    assert result.status == "not_verified" and "Use an element_size of at least" in result.message


# =============================================================================
# Reading


def test_windows_line_ends_and_columns_that_touch(tmp_path: Path) -> None:
    values = np.array([[-1.25e-5, 2.0, -3.0], [0, 0, 0]])
    u, f = read_dat(dat(values, values * 2).replace(b"\n", b"\r\n").decode(), 2)
    assert u == pytest.approx(values) and f == pytest.approx(values * 2)
    (tmp_path / "a.frd").write_bytes(
        b" -4  STRESS      6    1\r\n -5  SXX\r\n -1         1-1.00000E+00-2.00000E+00-3.00000E+00-4.00000E+00"
        b"-5.00000E+00-6.00000E+00\r\n -3\r\n".replace(b" -4", b"x\r\n -4", 1))
    assert read_stress(tmp_path / "a.frd", 1)[0] == pytest.approx([-1, -2, -3, -4, -5, -6])
    with pytest.raises(ResultError):
        read_stress(tmp_path / "a.frd", 2)
    with pytest.raises(ResultError):
        read_dat(dat(values, values).decode(), 3)


def test_von_mises() -> None:
    assert von_mises(np.array([[7.0, 0, 0, 0, 0, 0], [5, 5, 5, 0, 0, 0], [0, 0, 0, 0, 0, 2]])) == pytest.approx(
        [7, 0, 2 * 3**0.5])


def test_the_fake_solver_is_not_the_code_under_test() -> None:
    """It finds the loads in the deck only: a deck without loads gives no displacement."""
    result = run_fea(_spec(refinement={"levels": 1}), runner := solid_runner(SIZE))
    assert isinstance(result, ContinuumResult) and isinstance(runner, FakeRunner)
    job = runner.jobs[-1]
    deck = job.files["fea_0.inp"].decode()  # type: ignore[union-attr]
    head, _, tail = deck.partition("*CLOAD\n")
    empty = head + "*CLOAD\n" + tail[tail.index("*NODE PRINT"):]
    files = fake_ccx(type(job)(job.program, job.steps, {"fea_0.inp": empty.encode()}, job.outputs))
    assert float(np.abs(read_dat(files["fea_0.dat"].decode(), deck.count("\n") * 0 + 24)[0]).max()) == 0.0


def test_each_value_fits_the_columns_calculix_reads() -> None:
    runner = solid_runner(SIZE)
    run_fea(_spec(), runner)
    deck = runner.jobs[-1].files["fea_2.inp"].decode()  # type: ignore[union-attr]
    assert max(len(part.strip()) for line in deck.splitlines() if not line.startswith(("*", "Tribos")) for part in
               line.split(",")) <= 20
