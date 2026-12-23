"""A solver study the project has already run does not start the solver again, whatever the test that asks for it is called."""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path
from typing import Any

import pytest

from tests.continuum.fakes import FakeRunner, cad_files
from tests.continuum.test_research import PLATE, _charter
from tribos.agentic.research import continuum as rc
from tribos.agentic.research.param_registry import ParamRegistry, RunClaims
from tribos.continuum import studies
from tribos.continuum.runner import SolverRun


class Model:
    def __init__(self, *specs: Any) -> None:
        self.specs = list(specs)

    async def text(self, *a: Any, **k: Any) -> str:
        raise AssertionError("no prose")

    async def json(self, *a: Any, **k: Any) -> Any:
        return {"spec": copy.deepcopy(self.specs.pop(0)), "assumptions": []}


def _plate(length: str) -> dict[str, Any]:
    return {**copy.deepcopy(PLATE), "parameters": {"length": length}}


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path / "runs"))
    files = cad_files({"plate": ((0.1, 0.05, 0.01), (0, 0, 0))}, ["length -5%", "length +5%"])
    state: dict[str, Any] = {"answer": files, "jobs": 0}

    def answer(job: Any) -> Any:
        state["jobs"] += 1
        return state["answer"]

    monkeypatch.setattr(studies, "default_runner", lambda: FakeRunner(answer))
    charter = _charter()
    charter["tests"].append({**copy.deepcopy(charter["tests"][0]), "id": "T2", "title": "the same plate under another name"})
    campaign: dict[str, Any] = {"campaign_id": "c", "goal": "g", "charter": charter, "ledger": []}
    claims = RunClaims(lambda: ParamRegistry.from_campaign(campaign))

    def run(test: int, *specs: Any) -> dict[str, Any]:
        t = charter["tests"][test]
        finding = asyncio.run(rc.run_continuum(Model(*specs), t, context="", finding_id=f"F{len(campaign['ledger']) + 1}",
                                               files_dir=str(tmp_path / "files"), effort="low", claims=claims))
        claims.release(t["id"])
        t["status"] = "passed" if finding["status"] == "passed" else "blocked"
        campaign["ledger"].append(finding)
        return finding

    state["run"], state["charter"] = run, charter
    return state


def test_the_same_shape_in_other_units_is_not_built_again(lab: Any) -> None:
    first = lab["run"](0, _plate("100 mm"))
    assert first["status"] == "passed" and first["studies"][0]["status"] == "passed"
    jobs = lab["jobs"]
    second = lab["run"](1, _plate("0.1 m"))
    assert (second["status"], second["duplicate_of"], second["tier"]) == ("duplicate", "F1", "none")
    assert second["quantities"] == [] and "same configuration as F1" in second["error"] and lab["jobs"] == jobs


def test_another_shape_is_built(lab: Any) -> None:
    lab["run"](0, _plate("100 mm"))
    jobs = lab["jobs"]
    lab["run"](1, _plate("120 mm"))
    assert lab["jobs"] > jobs


def test_a_failed_study_is_remembered_and_a_missing_solver_is_not(lab: Any) -> None:
    good = lab["answer"]
    lab["answer"] = SolverRun("solver_unavailable", "no container")
    assert lab["run"](0, _plate("100 mm"))["studies"] == []
    lab["answer"] = {}  # the program ran and left nothing behind
    failed = lab["run"](0, _plate("100 mm"), _plate("100 mm"))
    assert failed["status"] == "failed" and [s["status"] for s in failed["studies"]] == ["failed"]
    lab["answer"], jobs = good, lab["jobs"]
    again = lab["run"](1, _plate("100.2 mm"))
    assert again["status"] == "duplicate" and again["duplicate_of"] == "F2" and lab["jobs"] == jobs
