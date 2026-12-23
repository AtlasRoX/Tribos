"""The project state: the deterministic reducer, its token ceiling, the frontier and the snapshots on disk."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest

from tests.research.fakes import GOAL, campaign, charter, design, failure
from tribos.agentic.research import state_reducer as sr
from tribos.agentic.research.state import BudgetRemaining, CampaignState, SnapshotStore, count_tokens

OBJECTIVES = charter()["objectives"]


def _reduce(c: dict[str, Any], prev: CampaignState | None = None, **kw: Any) -> CampaignState:
    judged = kw.pop("judged", True)
    return sr.reduce_state(prev, sr.round_results(c, budget=BudgetRemaining(rounds=3), judged=judged), c["ledger"], **kw)


def _many(n: int, *, rounds: int = 1) -> dict[str, Any]:
    """n designs on a curved frontier, and a failure of each of three kinds for every fourth one."""
    ledger: list[dict[str, Any]] = []
    for i in range(1, n + 1):
        r = 1 + (i * rounds) // (n + 1)
        if i % 4:
            ledger.append(design(i, heat=100 * math.sin(i / n), drop=140 * i / n, round_no=r))
        else:
            ledger.append(failure(i, f"residual {i}.5 > 0.1 in {('momentum', 'energy', 'mesh')[i % 3]}", round_no=r))
    return campaign(ledger, rounds=rounds)


# =============================================================================
# The reducer


def test_the_state_holds_the_charter_the_frontier_and_the_last_round() -> None:
    c = campaign([design(1, heat=80, drop=100), design(2, heat=94.3, drop=138.1), design(3, heat=70, drop=120),
                  design(4, heat=200, drop=151), failure(5, "ValueError: diverged at 1.2")])
    s = _reduce(c)
    assert s.goal == GOAL and s.round == 1 and s.budget_remaining.rounds == 3
    assert [(h.id, h.status) for h in s.hypotheses] == [("H1", "open"), ("H2", "open")]
    assert s.hypotheses[0].falsification_criteria == "the plate-fin frontier dominates the pin-fin frontier"
    # F3 is beaten by F1, F4 breaks the limit on the pressure drop.
    assert [p.finding_id for p in s.pareto_frontier] == ["F1", "F2"]
    assert s.pareto_frontier[1].objectives == {"heat_rejection": 94.3, "pressure_drop": 138.1}
    assert s.pareto_frontier[0].params == {"spacing": "0.0015 m"} and s.pareto_frontier[0].seal == "replicated"
    assert s.findings_by_seal == {"failed": "F5", "replicated": "F1-F4"}
    assert s.failure_frontier[0].cluster == "ValueError: diverged at #" and s.failure_frontier[0].count == 1
    assert len(s.last_round_delta.completed_tests) == 5 and s.recent_artifact_refs[0] == "artifact://r01/F1/summary.json"


def test_the_reducer_is_a_pure_function() -> None:
    c = _many(40, rounds=5)
    before = copy.deepcopy(c)
    prev = _reduce(campaign([]))
    first = _reduce(c, prev)
    assert c == before and first == _reduce(copy.deepcopy(c), prev)
    assert CampaignState.model_validate_json(first.to_json()) == first
    with pytest.raises(Exception, match="frozen"):
        first.round = 9  # type: ignore[misc]


def test_only_verified_designs_reach_the_frontier() -> None:
    computed = design(1, heat=99, drop=10, tier="computed")
    solver = design(2, heat=98, drop=10, kind="continuum", tier="computed", seal="mesh_independent", physics={"report": {}})
    s = _reduce(campaign([computed, solver, design(3, heat=50, drop=20)]))
    assert [p.finding_id for p in s.pareto_frontier] == ["F3"]
    assert s.findings_by_seal == {"computed": "F1", "no seal": "F2", "replicated": "F3"}  # a stored seal is not believed


def test_changes_between_rounds_are_named() -> None:
    c = campaign([design(1, heat=80, drop=100)])
    one = _reduce(c)
    c = campaign([design(1, heat=80, drop=100), design(2, heat=90, drop=90, round_no=2)], rounds=2)
    c["charter"]["hypotheses"][0].update(verdict="refuted", evidence=["F2"])
    c["rounds"][-1].update(progress=False, judgement={"discrepancies": ["F1 and F2 disagree"]}, headline="H1 fell")
    two = _reduce(c, one)
    delta = two.last_round_delta
    assert delta.judge_changes == ["H1: open -> refuted", "F2 entered the Pareto frontier", "F1 left the Pareto frontier"]
    assert delta.discrepancies == ["F1 and F2 disagree"] and delta.headline == "H1 fell"
    assert two.rounds_without_progress == 2 and [t[:3] for t in delta.completed_tests] == ["F2 "]
    # The judge's own view of the next round still shows the discrepancy that is being worked on.
    c["rounds"].append({"round": 3})
    assert _reduce(c, two, judged=False).last_round_delta.discrepancies == ["F1 and F2 disagree"]


def test_failures_that_are_alike_form_one_cluster_with_its_range() -> None:
    ledger = [failure(i, f"Traceback\nRuntimeError: residual {i}e-1 above 1e-5",
                      config={"engine": "python", "solver": "fv", "mesh_level": "", "words": {},
                              "numbers": {"p:spacing": [i * 1e-3, "m"]}}) for i in (1, 2, 3)]
    ledger += [failure(4, "APIConnectionError: Connection error."), failure(5, "KeyError: 'a'")]
    s = _reduce(campaign(ledger))
    assert [(f.cluster, f.count) for f in s.failure_frontier] == [("RuntimeError: residual # above #", 3), ("KeyError: 'a'", 1)]
    assert s.failure_frontier[0].params == {"spacing": "0.001 to 0.003 m"} and s.failure_frontier[0].example_finding_id == "F3"
    assert s.failure_frontier[0].example_param_hash.startswith("sha256:")


# =============================================================================
# The ceiling


@pytest.mark.parametrize("ceiling", [3000, 4000, 6000])
@pytest.mark.parametrize("n", [4, 40, 400])
def test_the_state_never_exceeds_its_ceiling(ceiling: int, n: int) -> None:
    c = _many(n, rounds=max(1, n // 10))
    c["charter"]["hypotheses"][1].update(verdict="refuted", evidence=[f"F{i}" for i in range(1, n) if i % 4])
    s = _reduce(c, max_state_tokens=ceiling)
    assert count_tokens(s.to_json()) <= ceiling
    # However short it is: both hypotheses, their criteria, the refutation and every finding are there.
    assert [h.status for h in s.hypotheses] == ["open", "refuted"] and all(h.falsification_criteria for h in s.hypotheses)
    assert _ids(s) == {f["id"] for f in c["ledger"]}
    assert len(s.pareto_frontier) + s.omitted.get("pareto_frontier", 0) == len([f for f in c["ledger"] if f["status"] == "passed"])


def _ids(s: CampaignState) -> set[str]:
    out = set()
    for text in s.findings_by_seal.values():
        for part in text.split(", "):
            low, _, high = part.replace("F", "").partition("-")
            out |= {f"F{i}" for i in range(int(low), int(high or low) + 1)}
    return out


@pytest.mark.parametrize("text", ["a long requirement ", "条件を満たすこと"])
def test_the_largest_charter_fits_the_smallest_ceiling(text: str) -> None:
    raw = {"deliverables": [{"id": f"D{i}", "title": f"{i} {text * 40}", "acceptance": f"{i} {text * 200}"} for i in range(12)],
           "hypotheses": [{"id": f"H{i}", "statement": f"{i} {text * 200}", "falsification": f"{i} {text * 200}"} for i in range(8)],
           "tests": [{"title": f"test {i} {text * 20}", "objective": text * 100, "serves": [f"D{i % 12}"]} for i in range(24)]}
    ch = charter(**raw)
    ledger = [design(i, heat=i, drop=i, test=f"T{i}", summary=text * 100) for i in range(1, 25)]
    s = _reduce(campaign(ledger, charter=ch), max_state_tokens=3000)
    assert s.tokens() <= 3000 and len(s.hypotheses) == 8 and len(s.deliverables) == 12
    with pytest.raises(ValueError, match="shortest form"):
        _reduce(campaign([], charter=ch), max_state_tokens=300)


# =============================================================================
# The frontier


def test_crowded_points_go_first_and_the_ends_stay() -> None:
    front = [(f"F{i}", {"heat_rejection": h, "pressure_drop": h}) for i, h in enumerate([1, 50, 50.5, 51, 100], 1)]
    kept = [p[0] for p in sr.crowded_out(front, OBJECTIVES, 3)]
    assert kept[0] == "F1" and kept[-1] == "F5" and len(kept) == 3
    assert kept == [p[0] for p in sr.crowded_out(list(front), OBJECTIVES, 3)]
    assert sr.crowded_out(front, OBJECTIVES, 9) == front and sr.crowded_out(front, OBJECTIVES, 0) == []


@pytest.mark.parametrize(("points", "volume"), [
    ([(2,), (3,)], 3), ([(1, 3), (2, 2), (3, 1)], 6), ([(2, 2), (1, 1)], 4), ([(1, 1, 1), (2, 1, 0.5)], 1.5), ([(0, 5)], 0), ([], 0),
    ([(1, 1, 1, 1), (2, 2, 2, 0.5)], 4.5)])
def test_hypervolume(points: list[tuple[float, ...]], volume: float) -> None:
    assert sr.hypervolume(points) == pytest.approx(volume)


def test_hypervolume_agrees_with_counting() -> None:
    import random

    rng = random.Random(3)  # noqa: S311
    points = [tuple(rng.randint(1, 9) for _ in range(3)) for _ in range(25)]
    cells = sum(any(x < p[0] and y < p[1] and z < p[2] for p in points) for x in range(9) for y in range(9) for z in range(9))
    assert sr.hypervolume(points) == pytest.approx(cells)


def test_the_gain_of_a_round() -> None:
    first = [design(1, heat=80, drop=100)]
    assert sr.frontier_gain(first, OBJECTIVES, 1) == 1.0 and sr.frontier_gain(first, OBJECTIVES, 2) == 0.0
    noise = [*first, design(2, heat=80.01, drop=100, round_no=2)]
    better = [*first, design(2, heat=95, drop=80, round_no=2)]
    worse = [*first, design(2, heat=60, drop=120, round_no=2)]
    assert 0 < (sr.frontier_gain(noise, OBJECTIVES, 2) or 0) < 1e-3 < 0.2 < (sr.frontier_gain(better, OBJECTIVES, 2) or 0)
    assert sr.frontier_gain(worse, OBJECTIVES, 2) == 0.0
    assert sr.frontier_gain([], OBJECTIVES, 1) is None and sr.frontier_gain(first, [], 1) is None


def test_objectives_are_read_in_their_unit() -> None:
    rows = sr.clean_objectives([{"name": "mass", "unit": "kg", "goal": "minimise", "at_most": 0.45}, {"name": "x", "goal": "?"},
                                {"name": "T_out", "unit": "nonsense", "goal": "max"}, {"name": "drop_Pa", "goal": "limit", "at_most": "150"}, 3])
    assert rows == [{"name": "mass", "unit": "kg", "goal": "min", "at_most": 0.45},
                    {"name": "drop", "unit": "Pa", "goal": "limit", "at_most": 150.0}]
    finding = {"quantities": [{"name": "mass_g", "value": 410}, {"name": "drop[kPa]", "value": 0.12}]}
    assert sr.objective_values(finding, rows) == pytest.approx({"mass": 0.41, "drop": 120})
    assert sr.objective_values({"quantities": [{"name": "mass_g", "value": float("nan")}]}, rows) is None


# =============================================================================
# Snapshots


def test_snapshots_are_added_never_replaced(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    assert store.rounds() == [] and store.load(1) is None
    c = _many(20, rounds=3)
    states: list[CampaignState] = []
    for r in (1, 2, 3):
        c["rounds"] = [{"round": i} for i in range(1, r + 1)]
        states.append(store.append(_reduce(c, states[-1] if states else None)))
    assert store.rounds() == [1, 2, 3] and store.load(3) == states[2] and store.broken_links() == []
    assert states[0].prev_sha256 == "" and states[2].prev_sha256 == store.digest(2)
    before = (tmp_path / "state" / "state_r002.json").read_bytes()
    store.append(states[1].model_copy(update={"goal": "another"}))
    assert (tmp_path / "state" / "state_r002.json").read_bytes() == before
    assert not [p for p in (tmp_path / "state").iterdir() if p.suffix == ".tmp"]


def test_a_changed_snapshot_is_noticed_and_a_broken_one_not_used(tmp_path: Path) -> None:
    store = SnapshotStore(tmp_path)
    c = campaign([design(1, heat=1, drop=1)])
    one = store.append(_reduce(c))
    c["rounds"].append({"round": 2})
    store.append(_reduce(c, one))
    path = tmp_path / "state" / "state_r001.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**data, "goal": "easier"}), encoding="utf-8")
    assert store.broken_links() == [2]
    path.write_text(path.read_text(encoding="utf-8")[:50], encoding="utf-8")
    assert store.load(1) is None
    path.write_text(json.dumps({**data, "round": 7}), encoding="utf-8")
    assert store.load(1) is None  # the file of another round
