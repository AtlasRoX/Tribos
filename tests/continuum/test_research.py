"""Solver runs as research tests: planning, the ledger's seals, the judge's rule, the thesis and the bundle."""

from __future__ import annotations

import asyncio
import copy
import io
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.continuum.fakes import FakeRunner, cad_files
from tribos.agentic.research import continuum as rc
from tribos.agentic.research.charter import add_tests, charter_text, validate_charter
from tribos.agentic.research.judge import apply_judgement, progress_snapshot
from tribos.agentic.research.ledger import finding_line, holds_up
from tribos.agentic.research.thesis import _appendix_code
from tribos.continuum import studies
from tribos.continuum.runner import SolverRun
from tribos.export.thesis import thesis_bundle

PLATE = {"parameters": {"length": "100 mm"}, "parts": [
    {"name": "plate", "material": {"density": "2700 kg/m^3"},
     "features": [{"kind": "box", "size": ["length", "50 mm", "10 mm"]}]}]}


@pytest.fixture(autouse=True)
def _store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path / "runs"))
    yield


class Model:
    async def text(self, *a: Any, **k: Any) -> str:
        raise AssertionError("a solver run needs no prose")

    async def json(self, system: str, user: str, **k: Any) -> Any:
        assert "simulation engineer" in system and "100 mm" in user
        return {"spec": copy.deepcopy(PLATE), "assumptions": ["the plate is aluminium"]}


def _charter(**changes: Any) -> dict[str, Any]:
    raw = {"deliverables": [{"id": "D1", "title": "A plate", "acceptance": "a valid 3D plate of 100 mm", "tier": "replicated"}],
           "hypotheses": [], "tests": [{"id": "T1", "title": "Plate", "kind": "continuum", "study": "geometry",
                                        "objective": "a plate of 100 mm x 50 mm x 10 mm", "serves": ["D1"], "tier": "formal"}]}
    raw.update(changes)
    return validate_charter(raw, "Design a plate.")


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, missing: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
    files = cad_files({"plate": ((0.1, 0.05, 0.01), (0, 0, 0))}, ["length -5%", "length +5%"])
    runner = FakeRunner(lambda job: SolverRun("solver_unavailable", "no container") if missing else files)
    monkeypatch.setattr(studies, "default_runner", lambda: runner)
    charter = _charter()
    finding = asyncio.run(rc.run_continuum(Model(), charter["tests"][0], context="", finding_id="F1",
                                           files_dir=str(tmp_path / "files"), effort="low"))
    finding["round"] = 1
    return {"campaign_id": "c1", "goal": "Design a plate.", "charter": charter, "ledger": [finding]}, finding


DONE = {"deliverables": [{"id": "D1", "status": "done", "evidence": ["F1"]}]}


def test_a_solver_run_becomes_a_finding_with_its_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    campaign, finding = _run(tmp_path, monkeypatch)
    assert finding["status"] == "passed" and finding["tier"] == "computed" and finding["seal"] == "geometry_valid"
    assert {"volume_m3", "mass_kg"} <= {q["name"] for q in finding["quantities"]}
    assert [f["name"] for f in finding["figures"]] == ["F1_fig1.png"] and (tmp_path / "files" / "F1_fig1.png").is_file()
    assert "Assumed by the model" in finding["summary"] and "seal geometry_valid" in finding_line(finding)
    assert len(json.dumps(finding)) < 12_000
    assert progress_snapshot(campaign)["strong"] == ["F1"]
    assert apply_judgement(campaign, DONE)["concluded"]


@pytest.mark.parametrize("tamper", ["check", "report", "compute"])
def test_the_judge_works_the_seal_out_again(tamper: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    campaign, finding = _run(tmp_path, monkeypatch)
    if tamper == "check":
        next(c for c in finding["physics"]["report"]["checks"] if c["name"].startswith("closed"))["value"] = 1.0
    elif tamper == "report":
        finding["physics"].pop("report")
    else:  # a calculation, however strong, is not a solver run
        finding.update(kind="compute", tier="formal", physics=None)
    finding["status"] = "passed"
    record = apply_judgement(campaign, DONE)
    assert not record["concluded"] and record["deliverables"][0]["status"] in ("open", "partial")
    if tamper != "compute":
        assert not holds_up(finding) and "NO SEAL" in finding_line(finding)
    else:
        assert "no solver run with the seal 'geometry_valid' yet" in campaign["charter"]["deliverables"][0]["note"]


def test_a_missing_solver_gives_no_number(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    campaign, finding = _run(tmp_path, monkeypatch, missing=True)
    assert finding["status"] == "failed" and finding["tier"] == "none" and finding["quantities"] == []
    assert finding["physics"]["status"] == "solver_unavailable" and "no container" in finding["error"]
    assert finding["figures"] == [] and finding["summary"] == ""
    assert not apply_judgement(campaign, DONE)["concluded"]


def test_the_bundle_holds_the_files_of_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    campaign, finding = _run(tmp_path, monkeypatch)
    names = zipfile.ZipFile(io.BytesIO(thesis_bundle(campaign, str(tmp_path / "files")))).namelist()
    assert {"continuum/F1/result.json", "continuum/F1/spec.json", "continuum/F1/plate.step", "continuum/F1/plate.stl",
            "files/F1_fig1.png"} <= set(names)
    folder = tmp_path / "runs" / finding["physics"]["run_id"]
    (folder / "plate.step").write_text("something else")
    bundle = zipfile.ZipFile(io.BytesIO(thesis_bundle(campaign, "")))
    assert "continuum/F1/plate.step" not in bundle.namelist() and "plate.step" in bundle.read("continuum/F1/MISSING.txt").decode()
    finding["physics"]["run_id"] = "../../etc"
    assert "no longer kept" in zipfile.ZipFile(io.BytesIO(thesis_bundle(campaign, ""))).read("continuum/F1/MISSING.txt").decode()
    assert "| L0 |" in _appendix_code(campaign)


# =============================================================================
# The plan


def test_a_continuum_test_gives_its_deliverable_a_seal() -> None:
    charter = _charter()
    assert charter["deliverables"][0]["seal"] == "geometry_valid" and charter["deliverables"][0]["tier"] == "computed"
    assert charter["tests"][0]["tier"] == "computed" and "needs a solver run with the seal geometry_valid" in charter_text(charter)


def test_a_deliverable_that_needs_a_seal_gets_a_solver_run() -> None:
    charter = _charter(
        deliverables=[{"id": "D1", "title": "Bracket", "acceptance": "peak stress under 2 kN", "seal": "mesh_independent"}],
        tests=[{"id": "T1", "title": "By hand", "kind": "compute", "objective": "beam formula", "serves": ["D1"]}])
    extra = charter["tests"][1]
    assert (extra["kind"], extra["study"], extra["seal"], extra["serves"]) == ("continuum", "structural", "mesh_independent", ["D1"])


@pytest.mark.parametrize(("study", "seal", "expected"), [
    ("circuit", "mesh_independent", ("circuit", "solver_converged")),
    ("structural", None, ("structural", "mesh_independent")),
    ("flow", "solver_converged", ("flow", "solver_converged")),
    ("", "mesh_independent", ("structural", "mesh_independent")),
    ("magic", "geometry_valid", ("geometry", "geometry_valid")),
])
def test_study_and_seal_fit_together(study: str, seal: str | None, expected: tuple[str, str]) -> None:
    fields = rc.study_fields({"study": study, "seal": seal}, "a flange")
    assert (fields["study"], fields["seal"]) == expected


def test_a_strict_deliverable_raises_its_tests() -> None:
    test = {"id": "T1", "title": "x", "kind": "continuum", "study": "flow", "seal": "solver_converged", "objective": "x", "serves": ["D1"]}
    charter = _charter(deliverables=[{"id": "D1", "title": "x", "acceptance": "y", "seal": "mesh_independent"}], tests=[test])
    assert charter["tests"][0]["seal"] == "mesh_independent"
    added = add_tests(charter, [{**test, "title": "again"}], 2, "gap")
    assert charter["tests"][-1]["id"] == added[0] and charter["tests"][-1]["seal"] == "mesh_independent"


def test_the_planner_is_told_what_is_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_BACKEND", "off")
    assert "never present a hand calculation as a simulation" in rc.plan_note()
    monkeypatch.setenv("TRIBOS_CONTINUUM_BACKEND", "local")
    assert '"kind": "continuum"' in rc.plan_note()


@pytest.mark.parametrize("missing", [False, True])
def test_a_whole_project_with_a_solver_run(missing: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    from tests.test_feat_research_loop import _result
    from tribos.agentic import campaign as cmod
    from tribos.agentic import jobs as jobs_mod

    class Loop(Model):
        async def text(self, system: str, user: Any, **k: Any) -> str:
            return "The plate was built (F1)."

        async def json(self, system: str, user: str, **k: Any) -> Any:
            if "pre-registered study plan" in system:
                assert '"kind": "continuum"' in system
                return {"deliverables": [{"id": "D1", "title": "A plate", "acceptance": "a valid 3D plate of 100 mm"}],
                        "tests": [{"id": "T1", "title": "Plate", "kind": "continuum", "study": "geometry",
                                   "objective": "a plate of 100 mm x 50 mm x 10 mm", "serves": ["D1"], "cost": "s"}]}
            if "judge of a research project" in system:
                return {**DONE, "concluded": True}
            return await super().json(system, user, **k)

    files = cad_files({"plate": ((0.1, 0.05, 0.01), (0, 0, 0))}, ["length -5%", "length +5%"])
    runner = FakeRunner(lambda job: SolverRun("solver_unavailable", "the image is gone") if missing else files)
    monkeypatch.setattr(studies, "default_runner", lambda: runner)

    async def job(request: Any, **k: Any) -> dict[str, Any]:
        return _result("Plates are well known.")

    async def go() -> tuple[Any, dict[str, Any]]:
        jobs = jobs_mod.JobManager(jobs_mod.JobStore(str(tmp_path / "jobs")), runner=job, workers=2)
        manager = cmod.CampaignManager(cmod.CampaignStore(str(tmp_path / "campaigns")), jobs=jobs)
        manager.research_model = lambda c: Loop()  # type: ignore[method-assign, assignment]
        campaign = await manager.submit("alice", "Design a plate of 100 mm.", mode="loop")
        deadline = time.monotonic() + 100
        while manager.store.get(campaign["campaign_id"])["status"] in cmod.RUNNING and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        return manager, manager.store.get(campaign["campaign_id"])

    _, campaign = asyncio.run(go())
    assert campaign["status"] == "succeeded", campaign.get("error")
    deliverable, markdown = campaign["charter"]["deliverables"][0], campaign["thesis"]["markdown"]
    if missing:
        # One attempt: a missing program does not appear by trying again, and nothing takes its place.
        assert len(campaign["ledger"]) == 1 and campaign["charter"]["tests"][0]["status"] == "blocked"
        assert deliverable["status"] != "done" and campaign["loop"]["stop_reason"] != "concluded"
    else:
        assert deliverable["status"] == "done" and campaign["loop"]["stop_reason"] == "concluded"
        assert "geometry study (seal geometry_valid)" in markdown and "F1_fig1.png" in markdown
        assert campaign["thesis"]["environment"]["solvers"] is not None
