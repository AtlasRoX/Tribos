"""The solver studies as tools: running, evidence, result card and the check of an answer's claims."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.continuum.fakes import FakeRunner, cad_files
from tests.continuum.test_research import PLATE
from tribos.agentic.plan_graph import is_expensive_tool
from tribos.agents.stem_evidence import render_tool_result
from tribos.continuum import author, runner, studies
from tribos.continuum.studies import compact, run_study
from tribos.extensions import continuum as ext
from tribos.extensions.hooks import VerificationContext, apply_serialization_filters
from tribos.provenance.rerun import tool_replay_refusal
from tribos.tools.registry import ToolRegistry, ToolResult


@pytest.fixture(autouse=True)
def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("TRIBOS_CONTINUUM_BACKEND", "local")
    monkeypatch.setattr(studies, "default_runner", lambda: _plate_runner())
    yield


def _plate_runner(**damage: Any) -> FakeRunner:
    files = cad_files({"plate": ((0.1, 0.05, 0.01), (0, 0, 0))}, ["length -5%", "length +5%"])
    measured = json.loads(files["cad.json"])
    measured["parts"][0].update(damage)
    return FakeRunner({**files, "cad.json": json.dumps(measured).encode()})


def _result(kind: str = "geometry", **damage: Any) -> ToolResult:
    record = compact(run_study("geometry", PLATE, _plate_runner(**damage), title="Plate"))
    return ToolResult(success=True, tool_name="continuum_build_geometry", data={**record, "kind": kind})


def _tool(**arguments: Any) -> ToolResult:
    registry = ToolRegistry()
    ext.register_tools(registry)
    return asyncio.run(registry.execute("continuum_build_geometry", task="a plate of 100 x 50 x 10 mm", **arguments))


def test_a_tool_runs_a_given_spec() -> None:
    result = _tool(spec=PLATE, title="Plate")
    assert result.success, result.error
    assert result.metadata["seals"] == ["geometry_valid"] and result.data["title"] == "Plate"
    assert "not valid" in str(_tool(spec={"parts": []}).error)


def test_a_tool_has_its_spec_written(monkeypatch: pytest.MonkeyPatch) -> None:
    class Live:
        async def json(self, *a: Any, **k: Any) -> Any:
            return {"spec": PLATE, "assumptions": ["aluminium"]}

    monkeypatch.setattr("tribos.agentic.research.model.LiveModel", Live)
    result = _tool()
    assert result.success and result.data["assumptions"] == ["aluminium"] and len(result.data["attempts"]) == 1


def test_missing_solvers_are_an_error_without_a_number(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_BACKEND", "off")

    async def never(*a: Any, **k: Any) -> Any:
        raise AssertionError("no model is asked when nothing can run")

    monkeypatch.setattr(author, "settle", never)
    monkeypatch.setattr(studies, "default_runner", runner.default_runner)
    result = _tool()
    assert not result.success and result.data is None
    assert str(result.error).startswith("solver_unavailable") and result.metadata["status"] == "solver_unavailable"


def test_the_tools_need_approval_and_are_never_replayed() -> None:
    registry = ToolRegistry()
    ext.register_tools(registry)
    for name in ext.TOOLS:
        entry = registry.get_entry(name)
        assert is_expensive_tool(name, entry) and tool_replay_refusal(name, entry)


# =============================================================================
# Evidence


def test_evidence_has_the_numbers_only_with_the_seal() -> None:
    good = "\n".join(render_tool_result(_result()) or [])
    assert 'verified="true" seal="geometry_valid"' in good and "mass_kg" in good and len(good) < 3000
    bad_result = _result(closed=False)
    bad_result.data["status"], bad_result.data["seals"] = "verified", ["geometry_valid"]  # a verdict nobody trusts
    bad = "\n".join(render_tool_result(bad_result) or [])
    assert 'verified="false" seal="none"' in bad and "mass_kg" not in bad and "<failed_check" in bad


def test_numbers_of_a_failed_study_are_no_evidence() -> None:
    data = {**_result(closed=False).data, "solution": {"max_von_mises_MPa": 123.4}}
    assert "123.4" not in json.dumps(apply_serialization_filters("continuum_run_fea", data))
    assert data["solution"]  # the stored result is untouched
    good = {**_result().data, "solution": {"max_von_mises_MPa": 123.4}}
    assert "123.4" in json.dumps(apply_serialization_filters("continuum_run_fea", good))


def test_the_result_card() -> None:
    card = ext._artifact({"a": _result(), "same": _result(closed=False)}, None)["continuum"]
    assert [c["verified"] for c in card] == [True, False]
    assert card[0]["picture"].startswith("data:image/png;base64,") and "plate.step" in card[0]["files"]
    assert card[1]["quantities"] == [] and card[1]["reason"]
    assert ext._artifact({}, None) == {}


# =============================================================================
# The answer against the seals


def _claims(sentence: str, *results: ToolResult) -> list[str]:
    ctx = VerificationContext(
        query="", response=sentence, sentences=[sentence], table_rows=[], tool_results=dict(enumerate(results)),  # type: ignore[arg-type]
        evidence_documents=[], evidence_keys=[], observed={}, cited={}, historical={}, context_identifiers={}, vetoed={})
    return [d["severity"] for d in ext.seal_claims_check(ctx)]


@pytest.mark.parametrize(("sentence", "severities"), [
    ("The solid is watertight.", []),
    ("The stress is mesh-independent.", ["MAJOR"]),
    ("The FEA result converged.", ["MAJOR"]),
    ("The stress is not yet mesh-independent.", []),
    ("A finer grid is needed before calling it grid independent.", []),
])
def test_an_answer_may_only_claim_what_was_earned(sentence: str, severities: list[str]) -> None:
    assert _claims(sentence, _result("structural")) == severities


def test_other_claims() -> None:
    broken = _result(closed=False)
    assert _claims("The part is a valid solid with no collisions.", broken) == ["MAJOR"]
    assert _claims("The part is a valid solid.", broken, _result()) == ["MINOR"]
    assert _claims("We ran a finite element analysis and found 120 MPa.") == ["CRITICAL"]
    assert _claims("We could not run OpenFOAM here.") == []
    assert _claims("Finite element results are mesh independent when refinement changes nothing.") == []


def test_the_verifier_uses_the_check() -> None:
    from tribos.verify.verifier import TribosVerifier

    report = TribosVerifier().verify_response(
        query="Is the plate valid?", response_markdown="The plate is a watertight solid.",
        tool_results={"continuum_build_geometry": _result(closed=False)})
    assert "PHYSICS_SEAL" in {d.category for d in report.defects}
