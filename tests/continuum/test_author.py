"""From a task in words to a verified study (tribos/continuum/author.py, studies.py), with a scripted model."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tests.continuum.fakes import FakeRunner, Files, cad_files
from tribos.continuum import studies
from tribos.continuum.author import settle, study_of
from tribos.continuum.runner import SolverJob, SolverRun
from tribos.continuum.studies import (
    SPECS, changes, compact, holds, moved_goalposts, outline, parse_spec, quantities, run_study, solvers_missing,
    spec_card, spec_problems,
)

SIZE = (0.1, 0.05, 0.01)


@pytest.fixture(autouse=True)
def _store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TRIBOS_CONTINUUM_DIR", str(tmp_path / "runs"))
    yield


def _plate(**changed: Any) -> dict[str, Any]:
    return {"parameters": {"length": "100 mm"}, "parts": [
        {"name": "plate", "material": {"density": "2700 kg/m^3"},
         "features": [{"kind": "box", "size": ["length", "50 mm", "10 mm"]}]}], **changed}


class Model:
    """Replies in turn, and keeps what it was asked."""

    def __init__(self, *replies: Any) -> None:
        self.replies, self.asked = list(replies), []  # type: ignore[var-annotated]

    async def json(self, system: str, user: str, *, effort: str = "medium", max_tokens: int = 32000) -> Any:
        self.asked.append((system, user))
        return copy.deepcopy(self.replies.pop(0))


def _runner(*outcomes: str) -> FakeRunner:
    """Builds the plate; "open" gives a solid that is not closed, "missing" no CAD program."""
    left = list(outcomes)

    def answer(job: SolverJob) -> Files | SolverRun:
        what = left.pop(0)
        if what == "missing":
            return SolverRun("solver_unavailable", "the CAD kernel is not installed")
        files = cad_files({"plate": (SIZE, (0, 0, 0))}, ["length -5%", "length +5%"])
        if what == "open":
            measured = json.loads(files["cad.json"])
            measured["parts"][0]["closed"] = False
            files["cad.json"] = json.dumps(measured).encode()
        return files

    return FakeRunner(answer)


def _settle(model: Model, runner: FakeRunner, **more: Any) -> Any:
    return asyncio.run(settle(model, "geometry", "A plate of 100 x 50 x 10 mm.", runner=runner, **more))


def test_a_good_spec_settles_at_once() -> None:
    model = Model({"spec": _plate(), "assumptions": ["aluminium"]})
    done = _settle(model, _runner("good"))
    assert done.passed and done.error == "" and done.assumptions == ["aluminium"]
    assert done.record["seals"] == ["geometry_valid"] and len(done.attempts) == 1
    system, _ = model.asked[0]
    assert "Box {" in system


def test_a_spec_that_does_not_validate_is_explained_and_not_run() -> None:
    model = Model({"spec": _plate(parameters={"length": "100 kg"})}, {"spec": _plate()})
    runner = _runner("good")
    done = _settle(model, runner)
    assert done.passed and len(runner.jobs) == 1
    assert [a["status"] for a in done.attempts] == ["refused", "verified"]
    assert "parameters.length" in model.asked[1][1] and "cannot be converted" in model.asked[1][1]


def test_a_failed_study_is_corrected_and_the_change_recorded() -> None:
    thicker = _plate()
    thicker["parts"][0]["features"][0]["size"][2] = "12 mm"
    model = Model({"spec": _plate()}, {"spec": thicker})
    done = _settle(model, _runner("open", "good"))
    assert done.passed and [a["status"] for a in done.attempts] == ["not_verified", "verified"]
    assert len(done.attempts[1]["changes"]) == 1 and done.attempts[1]["changes"][0].startswith("parts.0.features.0.size.2")
    assert "It ran, and this came out" in model.asked[1][1] and "fixed now" in model.asked[1][1]


def test_an_easier_problem_is_refused() -> None:
    easier = _plate(dfm={"min_wall_thickness": "0.1 mm"})
    lighter = _plate()
    lighter["parts"][0]["material"] = {"density": "1 kg/m^3"}
    model = Model({"spec": _plate(dfm={"min_wall_thickness": "20 mm"})}, {"spec": easier}, {"spec": lighter},
                  {"cannot": "the plate is thinner than the rule allows"})
    runner = _runner("good")
    done = _settle(model, runner)
    assert not done.passed and len(runner.jobs) == 1 and "cannot represent" in done.error
    assert [a["status"] for a in done.attempts] == ["not_verified", "refused", "refused"]
    assert "changes what the problem states: dfm" in done.attempts[1]["reason"]
    assert "parts.*.material" in done.attempts[2]["reason"]


def test_the_shape_of_a_stress_study_is_fixed_once_it_is_valid() -> None:
    from tribos.continuum.author import _read

    before = parse_spec("structural", _fea())
    after = _fea()
    after["geometry"]["parameters"]["length"] = "80 mm"
    record = {"seals": ["geometry_valid"]}
    assert "different question" in _read("structural", {"spec": after}, before, record)[1][0]
    assert _read("structural", {"spec": after}, before, {"seals": []})[0] is not None
    finer = _fea()
    finer["mesh"]["element_size"] = "2 mm"
    spec, faults = _read("structural", {"spec": finer}, before, record)
    assert spec is not None and faults == [] and changes(before, spec) == ["mesh.element_size: 0.005 m -> 0.002 m"]


def test_the_loop_ends() -> None:
    same = _settle(Model(*[{"spec": _plate()}] * 3), _runner("open", "open", "open"))
    assert same.error == "the corrected spec is the same as the one that failed" and len(same.attempts) == 1
    nonsense = _settle(Model(*[{"spec": {}}, None, "text"] * 3), _runner())
    assert nonsense.record is None and "no usable spec" in nonsense.error
    missing = _settle(Model({"spec": _plate()}), _runner("missing"))
    assert missing.unavailable and not missing.passed and "not installed" in missing.error and len(missing.attempts) == 1


def test_a_weaker_study_does_not_give_the_seal_asked_for() -> None:
    done = _settle(Model({"spec": _plate()}, {"cannot": "no"}), _runner("good"), seal="mesh_independent")
    assert not done.passed


# =============================================================================
# The compact form


def _fea() -> dict[str, Any]:
    plate = _plate()
    plate["parts"][0]["material"] = {"id": "al6061_t6"}
    face = lambda name, side: {"name": name, "where": {"kind": "extreme", "side": side}}  # noqa: E731
    return {"geometry": plate, "mesh": {"element_size": "5 mm", "patches": [face("root", "<X"), face("tip", ">X")]},
            "conditions": [{"kind": "fixed", "patch": "root"}, {"kind": "force", "patch": "tip", "force": ["1 kN", "0 N", "0 N"]}]}


def test_a_compact_result_is_small_and_keeps_its_proof() -> None:
    result = run_study("geometry", _plate(), _runner("good"), title="plate")
    record = compact(result)
    assert len(json.dumps(record)) < 6000 and "solver" not in record
    assert holds(json.loads(json.dumps(record))) == (True, "")
    assert {q["name"] for q in quantities(record)} >= {"bbox_mm", "volume_m3", "mass_kg", "part_count"}
    assert "seal geometry_valid" in outline(record) and "mass_kg = 0.135" in outline(record)
    assert studies.picture(result.run_id) is not None and studies.picture("cnt_x") is None


@pytest.mark.parametrize("damage", [
    lambda r: r["report"]["checks"].clear(),
    lambda r: r["report"]["checks"][0].update(value=5.0, passed=True),
    lambda r: r["report"].update(status="solver_unavailable"),
    lambda r: r["report"].update(visual_objection="the hole is missing"),
    lambda r: r.pop("report"),
    lambda r: r.update(wanted_seal="verified"),
])
def test_a_record_cannot_talk_itself_into_a_seal(damage: Callable[[dict[str, Any]], Any]) -> None:
    record = compact(run_study("geometry", _plate(), _runner("good")))
    damage(record)
    record.update(status="verified", seals=["geometry_valid"])
    earned, reason = holds(record)
    assert not earned and reason and "is missing" in outline(record)


def test_the_grammar_covers_every_field() -> None:
    for kind, model in SPECS.items():
        card = spec_card(kind)
        schema = model.model_json_schema()
        for name, body in [(model.__name__, schema), *schema.get("$defs", {}).items()]:
            line = next(x for x in card.splitlines() if x.startswith(f"{name} {{"))
            assert all(f"{field}: " in line or f"{field}?: " in line for field in body.get("properties", {}))
        assert len(card) < 7000


def test_faults_are_named_by_place() -> None:
    with pytest.raises(ValidationError) as caught:
        parse_spec("structural", {**_fea(), "conditions": [{"kind": "fixed", "patch": "nowhere"}] * 2, "speed": 3})
    assert any(p.startswith("speed") for p in spec_problems(caught.value))


def test_goalposts() -> None:
    before = parse_spec("structural", _fea())
    weaker = _fea()
    weaker["conditions"][1]["force"][0] = "0.5 kN"
    weaker["refinement"] = {"tolerance_pct": 19}
    assert moved_goalposts("structural", before, parse_spec("structural", weaker)) == ["conditions", "refinement.tolerance_pct"]


@pytest.mark.parametrize(("text", "kind"), [
    ("RC low-pass filter with a 1 kHz cut-off", "circuit"), ("pressure drop in a duct", "flow"),
    ("deflection of a bracket", "structural"), ("a flange with six bolt holes", "geometry"),
])
def test_the_study_is_recognised(text: str, kind: str) -> None:
    assert study_of(text) == kind


def test_missing_solvers_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_BACKEND", "off")
    assert "switched off" in str(solvers_missing())
    monkeypatch.setenv("TRIBOS_CONTINUUM_BACKEND", "local")
    assert solvers_missing() is None
