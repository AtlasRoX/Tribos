"""The loop between rounds: bounded prompts, no run twice, artifacts on request, and resuming from a snapshot."""

from __future__ import annotations

import asyncio
import copy
import json
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.research.fakes import GOAL, RAW_CHARTER, design, failure
from tribos.agentic.research import loop as lp
from tribos.agentic.research.charter import InputNeeded
from tribos.agentic.research.state import SnapshotStore, count_tokens


class Crash(RuntimeError):
    pass


class Manager:
    """The part of the campaign manager the loop uses; `saved` is what a restart would find."""

    def __init__(self, directory: Path) -> None:
        self.store = SimpleNamespace(storage_dir=str(directory), all_ids=lambda: [])
        self.saved: dict[str, Any] = {}

    def _beat(self, campaign: dict[str, Any]) -> None:
        self.saved = copy.deepcopy(campaign)

    def _cancelled_elsewhere(self, campaign: dict[str, Any]) -> bool:
        return False


class Scientist:
    """A model that answers from `propose(round)` and remembers every prompt it was given."""

    def __init__(self, propose: Callable[[int], list[dict[str, Any]]], raw: dict[str, Any] | None = None) -> None:
        self.propose, self.raw = propose, raw or RAW_CHARTER
        self.prompts: list[tuple[str, int, str]] = []
        self.inspect: list[Any] = []
        self.verdicts: dict[int, dict[str, Any]] = {}
        self.round = 0

    def of(self, kind: str) -> list[str]:
        return [text for k, _, text in self.prompts if k == kind]

    async def text(self, system: str, user: Any, **k: Any) -> str:
        assert isinstance(user, str), "a message history was passed on"
        if "critical analyst" not in system:
            return "The study is described (F1)."
        self.round += 1
        self.prompts.append(("analysis", self.round, system + user))
        return f"analysis-marker-{self.round} " + "It is worth looking at the spacing again. " * 60

    async def json(self, system: str, user: str, **k: Any) -> Any:
        assert isinstance(user, str), "a message history was passed on"
        if "pre-registered study plan" in system:
            self.prompts.append(("charter", 0, system + user))
            return copy.deepcopy(self.raw)
        self.prompts.append(("judge", self.round, system + user))
        if self.inspect:
            return self.inspect.pop(0)
        return {"deliverables": [{"id": "D1", "status": "partial", "evidence": []}], "hypotheses": [], "headline": f"round {self.round}",
                "new_tests": self.propose(self.round), **self.verdicts.get(self.round, {})}


def point(spacing: Any, title: str = "", **run: Any) -> dict[str, Any]:
    return {"title": title or f"spacing {spacing}", "kind": "compute", "objective": f"evaluate {spacing}", "serves": ["D1"], "hypotheses": ["H1"],
            "quantities": ["heat_rejection_w", "pressure_drop_pa"], "tier": "replicated",
            "run": {"solver": "correlation", "params": {"spacing": spacing}, **run}}


class Lab:
    """Stands in for the sandbox and counts what is launched."""

    def __init__(self, solve: Callable[[float, int], dict[str, Any]] | None = None) -> None:
        self.launched: list[tuple[str, dict[str, Any]]] = []
        self.solve = solve or (lambda mm, n: design(n, heat=10 * mm, drop=12 * mm))

    async def __call__(self, model: Any, test: dict[str, Any], *, finding_id: str, **k: Any) -> dict[str, Any]:
        self.launched.append((test["id"], copy.deepcopy(test.get("run") or {})))
        await asyncio.sleep(0)
        value = str((test.get("run") or {}).get("params", {}).get("spacing", "0 mm"))
        number = float(value.split()[0]) * (1000 if value.endswith(" m") else 1)
        return {**self.solve(number, int(finding_id[1:])), "test_id": test["id"], "seconds": 1.0}


@pytest.fixture(autouse=True)
def _limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_RESEARCH_TEST_RETRIES", "0")
    monkeypatch.setattr(lp, "plan_note", lambda: "")


def project() -> dict[str, Any]:
    c: dict[str, Any] = {"campaign_id": "cmp_00000000000000aa", "user_id": "u", "goal": GOAL, "title": "t", "thread_id": "th", "status": "running",
                         "created_at": 0.0, "review": {"status": "succeeded", "response": "Known.", "citations": {}, "error": None}}
    lp.init_loop_state(c)
    return c


def start(tmp_path: Path, model: Scientist, lab: Lab, monkeypatch: pytest.MonkeyPatch, c: dict[str, Any] | None = None) -> lp.ResearchLoop:
    monkeypatch.setattr(lp, "run_compute", lab)
    return lp.ResearchLoop(Manager(tmp_path), c or project(), model)


# =============================================================================
# Bounded context


def _stress(n: int, trade: bool) -> dict[str, Any]:
    """Better designs, or ever more designs none of which beats another, with long texts and tables. Every fourth run
    fails in one of three ways."""
    if n % 4 == 0:
        return failure(n, f"RuntimeError: {('momentum', 'energy', 'turbulence')[n // 4 % 3]} diverged " + "in the cell next to the wall " * 60)
    f = design(n, heat=20 + 9 * n, drop=10 + 5 * n if trade else 149 - 3 * n, summary=f"finding-marker-{n} " + "The design was evaluated with care. " * 80)
    f["quantities"] += [{"name": f"table_{i}", "value": [[j, j * 1.5] for j in range(60)]} for i in range(6)]
    f["cells"] = [{"code": "x = 1\n" * 500, "stdout": "9" * 4000, "status": "ok"}]
    return f


@pytest.mark.parametrize("trade", [False, True])
def test_the_prompts_of_25_rounds_do_not_grow(trade: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_RESEARCH_MAX_ROUNDS", "25")
    monkeypatch.setenv("TRIBOS_RESEARCH_STAGNATION_ROUNDS", "6")
    model = Scientist(lambda r: [point(f"{1.5 + 0.3 * r:.2f} mm", f"design {r}")])
    model.verdicts[3] = {"hypotheses": [{"id": "H2", "verdict": "refuted", "evidence": ["F3"], "note": "a wider spacing rejects less"}]}
    model.raw = {**RAW_CHARTER, "tests": [{**RAW_CHARTER["tests"][0]}]}
    lab = Lab(lambda mm, n: _stress(n, trade))
    loop = start(tmp_path, model, lab, monkeypatch)
    propose = model.propose
    model.propose = lambda r: [{**t, "hypotheses": ["H1", "H2"]} for t in propose(r)]
    asyncio.run(loop.run())
    c = loop.c
    assert len(c["rounds"]) == 25 and c["loop"]["stop_reason"] == "round ceiling" and len(lab.launched) == 25

    # The hard ceiling: the anchor (constant), the state (6000), and for the judge the clipped analysis.
    anchor = count_tokens(lp.judge_context(c, loop.state_after(1))) - loop.state_after(1).tokens()
    for kind, rest in (("analysis", 1500), ("judge", 6500)):
        sizes = [count_tokens(p) for p in model.of(kind)]
        assert len(sizes) == 25 and max(sizes) <= anchor + 6000 * 1.15 + rest
        # And in practice it is flat: the last ten rounds are no longer than the ten before them.
        assert max(sizes[15:]) <= 1.05 * max(sizes[5:15]), sizes
    assert all(r["state_tokens"] <= 6000 for r in c["rounds"])

    # No transcript travels: the analysis of a round is seen by its own judge only.
    for i in range(1, 26):
        assert [r for kind, r, text in model.prompts if f"analysis-marker-{i} " in text] == [i]
    assert len(loop.state_after(25).pareto_frontier) == (10 if trade else 1)
    # What must not be lost is in the last prompt: the refuted hypothesis, both criteria, every finding.
    last = model.of("judge")[-1]
    assert '"id":"H2","status":"refuted"' in last and all(h["falsification"] in last for h in RAW_CHARTER["hypotheses"])
    state = loop.state_after(25)
    assert state is not None and state.findings_by_seal == {
        "failed": "F4, F8, F12, F16, F20, F24", "replicated": "F1-F3, F5-F7, F9-F11, F13-F15, F17-F19, F21-F23, F25"}
    assert SnapshotStore(loop.artifacts).rounds() == list(range(1, 26)) and SnapshotStore(loop.artifacts).broken_links() == []


# =============================================================================
# No run twice


def test_equal_and_neighbouring_runs_start_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plans = {1: [point("0.0015 m", "again in metres")], 2: [point("6 mm", "diverges")], 3: [point("6.02 mm", "next to it")],
             4: [point("6 mm", "claims a change", method_changed=True), point("6 mm", "another scheme", solver="implicit", method_changed=True)]}
    lab = Lab(lambda mm, n: failure(n, "RuntimeError: diverged, residual 0.4") if mm == 6 and n < 3 else design(n, heat=10 * mm, drop=9 * mm))
    monkeypatch.setenv("TRIBOS_RESEARCH_STAGNATION_ROUNDS", "6")
    model = Scientist(lambda r: plans.get(r, []))
    loop = start(tmp_path, model, lab, monkeypatch)
    asyncio.run(loop.run())
    tests = {t["title"]: t for t in loop.c["charter"]["tests"]}
    assert [i for i, _ in lab.launched] == ["T1", tests["diverges"]["id"], tests["another scheme"]["id"]]
    assert loop.c["loop"]["test_runs"] == 3 and len(loop.c["ledger"]) == 3  # a repeat uses up no run
    assert tests["again in metres"]["status"] == "passed" and tests["again in metres"]["duplicate_of"] == "F1"
    assert tests["next to it"]["status"] == "blocked" and "residual 0.4" in tests["next to it"]["last_error"]
    assert tests["claims a change"]["duplicate_of"] == "F2" and tests["another scheme"]["status"] == "passed"
    # The planner is told in the next prompt, with the reference of the earlier result.
    after = model.of("judge")[3]
    assert "T4 was not run: within" in after and "artifact://r03/F2/summary.json" in after
    row = loop.c["rounds"][3]["duplicates"][0]
    assert (row["test"], row["finding"], row["status"], row["exact"]) == ("T4", "F2", "failed", False)


def test_two_equal_tests_of_one_round_run_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = {**RAW_CHARTER, "tests": [point("3 mm", "a"), point("0.3 cm", "b"), point("3000 um", "c")]}
    monkeypatch.setenv("TRIBOS_RESEARCH_PARALLEL_TESTS", "3")
    lab = Lab()
    loop = start(tmp_path, Scientist(lambda r: [], raw), lab, monkeypatch)
    asyncio.run(loop.run())
    assert len(lab.launched) == 1 and len(loop.c["ledger"]) == 1
    assert sorted(t.get("duplicate_of") or "" for t in loop.c["charter"]["tests"]) == ["", "F1", "F1"]
    assert {t["status"] for t in loop.c["charter"]["tests"]} == {"passed"}


def test_an_answered_test_settles_the_deliverable_it_was_planned_for() -> None:
    from tests.research.fakes import campaign
    from tribos.agentic.research.judge import apply_judgement

    c = campaign([design(1, heat=1, drop=1, tier="formal")])
    c["charter"]["tests"][0]["serves"] = []
    ask = {"deliverables": [{"id": "D1", "status": "done", "evidence": ["F1"]}]}
    assert not apply_judgement(c, ask)["concluded"]
    c["charter"]["tests"].append({**c["charter"]["tests"][0], "id": "T2", "serves": ["D1"], "duplicate_of": "F1", "finding_ids": ["F1"]})
    assert apply_judgement(c, ask)["concluded"]


# =============================================================================
# Stopping


@pytest.mark.parametrize(("heat", "rounds"), [(lambda n: 50.0, 3), (lambda n: 50.0 + 0.001 * n, 3), (lambda n: 20.0 * n, 6)])
def test_a_sweep_that_no_longer_improves_the_frontier_stops(heat: Any, rounds: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every round adds a verified design. Only the last campaign gets better, and it runs to the ceiling."""
    monkeypatch.setenv("TRIBOS_RESEARCH_MAX_ROUNDS", "6")
    loop = start(tmp_path, Scientist(lambda r: [point(f"{1.5 + r} mm")]), Lab(lambda mm, n: design(n, heat=heat(n), drop=100)), monkeypatch)
    asyncio.run(loop.run())
    assert len(loop.c["rounds"]) == rounds
    assert loop.c["loop"]["stop_reason"] == ("stagnated" if rounds == 3 else "round ceiling")
    assert [r["progress"] for r in loop.c["rounds"]][:3] == [True, rounds == 6, rounds == 6]


def test_a_changed_verdict_and_a_new_verified_finding_are_progress() -> None:
    from tests.research.fakes import campaign
    from tribos.agentic.research.judge import made_progress, progress_snapshot

    c = campaign([design(1, heat=1, drop=1)])
    c["charter"]["hypotheses"][0]["verdict"] = "supported"
    before = progress_snapshot(c)
    assert not made_progress(c, before, before, 2)
    c["charter"]["hypotheses"][0]["verdict"] = "refuted"
    assert made_progress(c, before, progress_snapshot(c), 2)
    c = campaign([design(1, heat=1, drop=1), design(2, heat=1, drop=1, round_no=2, quantities=[{"name": "mass", "value": 2}])])
    snapshot = progress_snapshot(c)
    assert made_progress(c, snapshot, snapshot, 2)  # it is no design point, so the frontier says nothing about it


# =============================================================================
# Artifacts on request


def test_the_judge_may_look_into_artifacts_and_only_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = Scientist(lambda r: [])
    model.inspect = [{"inspect": [{"ref": "artifact://r01/F1/summary.json", "section": "quantities[0]"}, {"ref": "artifact://../../x.json"},
                                  "artifact://r01/F1/output.txt", {"ref": "artifact://r01/F1/code.py"}]},
                     {"inspect": [{"ref": "artifact://r01/F1/output.txt", "section": "tail 1"}]}]
    lab = Lab(lambda mm, n: {**design(n, heat=15, drop=18), "cells": [{"code": "secret_code", "stdout": "a\nlast line", "status": "ok"}]})
    loop = start(tmp_path, model, lab, monkeypatch)
    asyncio.run(loop.run())
    first, second, third = model.of("judge")
    assert "Artifacts you asked to see" not in first
    assert '<untrusted_data source="artifact://r01/F1/summary.json quantities[0]">' in second and "cannot be shown: not a valid reference" in second
    assert "secret_code" not in second  # three at a time
    assert "last line" in third and "There are no more artifacts" in third and third.startswith(first[:2000])
    assert loop.c["rounds"][0]["headline"] == "round 1"


def test_a_judge_that_only_wants_to_look_is_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = Scientist(lambda r: [])
    model.inspect = [{"inspect": [{"ref": "artifact://r01/F1/summary.json"}]}] * 50
    loop = start(tmp_path, model, Lab(), monkeypatch)
    asyncio.run(loop.run())
    assert len(model.of("judge")) == 3 and loop.c["charter"]["deliverables"][0]["status"] == "open"


# =============================================================================
# Crash and resume


def _strip(state: Any) -> dict[str, Any]:
    data = json.loads(state.to_json())
    data["budget_remaining"].pop("wall_clock_sec"), data.pop("prev_sha256")
    return data


@pytest.mark.parametrize("lost", ["nothing", "last snapshot", "all snapshots", "damaged snapshot"])
def test_a_resumed_project_goes_on_exactly_as_an_uninterrupted_one(lost: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_RESEARCH_MAX_ROUNDS", "5")

    def plan(r: int) -> list[dict[str, Any]]:
        return [point(f"{1.5 + r} mm", f"p{r}"), point("1.5 mm", f"repeat {r}")]

    lab = Lab(lambda mm, n: design(n, heat=11 * mm, drop=140 - mm))
    whole = start(tmp_path / "a", Scientist(plan), lab, monkeypatch)
    asyncio.run(whole.run())

    class Dies(Lab):
        async def __call__(self, model: Any, test: dict[str, Any], **k: Any) -> dict[str, Any]:
            if test["title"] == "p3":
                raise asyncio.CancelledError
            return await super().__call__(model, test, **k)

    broken = start(tmp_path / "b", Scientist(plan), Dies(lab.solve), monkeypatch)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(broken.run())
    folder = broken.artifacts / "state"
    names = sorted(p.name for p in folder.glob("state_*"))
    assert names == ["state_r001.json", "state_r002.json", "state_r003.json"]
    for name in {"nothing": [], "last snapshot": names[-1:], "all snapshots": names, "damaged snapshot": []}[lost]:
        (folder / name).unlink()
    if lost == "damaged snapshot":
        (folder / names[-1]).write_text("{", encoding="utf-8")

    model, rest = Scientist(plan), Lab(lab.solve)
    model.round = 3
    resumed = start(tmp_path / "b", model, rest, monkeypatch, copy.deepcopy(broken.m.saved))
    asyncio.run(resumed.run())
    assert [t for t, _ in rest.launched] == ["T6", "T8"]  # rounds 1 to 3 are not run again
    assert len(resumed.c["rounds"]) == 5 and resumed.c["loop"]["stop_reason"] == whole.c["loop"]["stop_reason"]
    ends = [loop.state_after(5) for loop in (whole, resumed)]
    a, b = (_strip(s) for s in ends)
    # The interrupted run left the id F5 behind, so the later findings have a higher number.
    assert a["round"] == b["round"] == 5 and a["hypotheses"] == b["hypotheses"] and a["tests_by_status"] == b["tests_by_status"]
    assert [p["objectives"] for p in a["pareto_frontier"]] == [p["objectives"] for p in b["pareto_frontier"]]
    if lost == "nothing":
        assert _strip(SnapshotStore(whole.artifacts).load(3)) == _strip(SnapshotStore(resumed.artifacts).load(3))
        assert SnapshotStore(resumed.artifacts).broken_links() == []


def test_the_state_from_a_snapshot_gives_the_same_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIBOS_RESEARCH_MAX_ROUNDS", "3")
    loop = start(tmp_path, Scientist(lambda r: [point(f"{1.5 + r} mm")]), Lab(), monkeypatch)
    asyncio.run(loop.run())
    again = start(tmp_path, Scientist(lambda r: []), Lab(), monkeypatch, copy.deepcopy(loop.m.saved))
    monkeypatch.setattr(lp, "active_seconds", lambda *a: 0.0)
    assert lp.judge_context(loop.c, loop.state_now()) == lp.judge_context(again.c, again.state_now())


def test_the_bundle_holds_the_state_of_every_round(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import zipfile

    from tribos.export.thesis import thesis_bundle

    monkeypatch.setenv("TRIBOS_RESEARCH_MAX_ROUNDS", "2")
    loop = start(tmp_path, Scientist(lambda r: [point(f"{1.5 + r} mm")]), Lab(), monkeypatch)
    asyncio.run(loop.run())
    names = zipfile.ZipFile(io.BytesIO(thesis_bundle(loop.c, loop.files_dir))).namelist()
    assert {n for n in names if n.startswith("state/")} == {f"state/{k}_r00{i}.json" for k in ("state", "record") for i in (1, 2)}


def test_a_project_from_before_snapshots_gets_its_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.research.fakes import campaign

    c = {**project(), **campaign([design(1, heat=1, drop=1), {**failure(2, "x", round_no=2), "status": "interrupted"}], rounds=2)}
    c["rounds"][0]["progress"] = True
    loop = start(tmp_path, Scientist(lambda r: []), Lab(), monkeypatch, c)
    loop.catch_up()
    assert (loop.artifacts / "r01" / "F1" / "summary.json").is_file() and not (loop.artifacts / "r02").exists()
    state = SnapshotStore(loop.artifacts).load(2)
    assert state is not None and state.rounds_without_progress == 1


# =============================================================================
# Inputs nobody stated


MISSING = {**RAW_CHARTER, "missing_inputs": [{"input": "inlet temperature", "question": "What is the inlet temperature?", "tests": ["T1"]},
                                             {"input": "colour", "question": "Which colour?", "tests": ["T9"]}]}


def test_a_simulation_without_a_needed_input_asks_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, lab = Scientist(lambda r: [], MISSING), Lab()
    loop = start(tmp_path, model, lab, monkeypatch)
    with pytest.raises(InputNeeded, match=r"\(1\) What is the inlet temperature\?") as error:
        asyncio.run(loop.run())
    assert "colour" not in str(error.value) and lab.launched == [] and loop.c["loop"]["phase"] == "inputs"
    asyncio.run(start(tmp_path, model, lab, monkeypatch, loop.c).run())  # Resume: go on with assumptions
    assert lab.launched and "Inputs the goal leaves open (state the value assumed): What is the inlet temperature?" in model.of("judge")[0]


def test_the_answer_goes_into_a_new_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tribos.agentic import campaign as cmod

    model = Scientist(lambda r: [], MISSING)
    monkeypatch.setattr(lp, "run_compute", Lab())

    async def go() -> dict[str, Any]:
        manager = cmod.CampaignManager(cmod.CampaignStore(str(tmp_path)))
        manager.research_model = lambda c: model  # type: ignore[method-assign, assignment]

        async def settled() -> dict[str, Any]:
            for _ in range(600):
                c = manager.store.get(cid)
                if c["status"] not in cmod.RUNNING:
                    return c
                await asyncio.sleep(0.05)
            raise AssertionError("still running")

        c = manager.create("u", GOAL, mode="loop")
        c["review"] = {"status": "succeeded", "response": "Known.", "citations": {}, "error": None}
        manager.store.save(c)
        cid = c["campaign_id"]
        manager.start(cid)
        c = await settled()
        assert c["status"] == "failed" and c["error"].startswith("The simulation needs more information")
        await manager.continue_(cid, "u", "The air enters at 25 degC.")
        return await settled()

    done = asyncio.run(go())
    assert done["status"] == "succeeded" and len(done["charter"]["deliverables"]) == 1  # the answer is no new deliverable
    assert "enters at 25 degC" in model.of("charter")[1] and "enters at 25 degC" in model.of("judge")[0]
    assert not re.search(r"25 degC", model.of("charter")[0])
