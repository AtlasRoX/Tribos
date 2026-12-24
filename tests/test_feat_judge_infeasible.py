"""A deliverable is settled as infeasible only by a cited finding of its own tests, never by the judge's word alone."""

from __future__ import annotations

import pytest

from tribos.agentic.research.judge import STOP_TEXT, apply_judgement, stop_reason

NOTE = "This is a well-known open problem, beyond any feasible computation."


def _campaign(*findings: dict) -> dict:
    return {"charter": {"deliverables": [{"id": "D1", "title": "proof", "tier": "formal", "status": "open"}],
                        "hypotheses": [],
                        "tests": [{"id": "T1", "serves": ["D1"]}, {"id": "T2", "serves": ["D9"]}]},
            "ledger": list(findings)}


def _judge(campaign: dict, *evidence: str, note: str = NOTE) -> tuple[dict, dict]:
    record = apply_judgement(campaign, {"concluded": True, "deliverables": [
        {"id": "D1", "status": "infeasible", "evidence": list(evidence), "note": note}]})
    return campaign["charter"]["deliverables"][0], record


def test_a_reason_without_a_finding_leaves_the_deliverable_open():
    d, record = _judge(_campaign())
    assert d["status"] == "open" and not record["concluded"]
    assert NOTE in d["note"] and "no finding of its own tests shows it" in d["note"]


@pytest.mark.parametrize("finding", [
    {"id": "F1", "test_id": "T2", "status": "passed", "tier": "certified"},  # another deliverable's test
    {"id": "F1", "test_id": "T1", "status": "passed", "tier": "reasoned"},  # a model-written argument
    {"id": "F1", "test_id": "T1", "status": "failed", "tier": "none"},  # a test that did not work shows nothing
    {"id": "F1", "test_id": "T1", "status": "disputed", "tier": "computed"},
])
def test_a_finding_that_shows_nothing_does_not_settle_it(finding):
    d, record = _judge(_campaign(finding), "F1")
    assert d["status"] == "partial" and not record["concluded"]


def test_an_invented_finding_id_does_not_settle_it():
    assert _judge(_campaign(), "F7")[0]["status"] == "open"


@pytest.mark.parametrize("finding", [
    {"id": "F1", "test_id": "T1", "status": "passed", "tier": "sourced"},  # a source that says the problem is open
    {"id": "F1", "test_id": "T1", "status": "refuted", "tier": "none"},  # the claim itself is false
])
def test_a_finding_of_its_own_tests_settles_it(finding):
    d, record = _judge(_campaign(finding), "F1")
    assert d["status"] == "infeasible" and d["evidence"] == ["F1"] and d["note"] == NOTE
    assert record["concluded"]


def test_a_finding_still_needs_a_reason():
    finding = {"id": "F1", "test_id": "T1", "status": "passed", "tier": "sourced"}
    assert _judge(_campaign(finding), "F1", note="no")[0]["status"] == "partial"


def test_an_earlier_unsupported_verdict_is_reopened():
    campaign = _campaign()
    campaign["charter"]["deliverables"][0].update(status="infeasible", note=NOTE, evidence=[])
    assert not apply_judgement(campaign, {})["concluded"]
    assert campaign["charter"]["deliverables"][0]["status"] == "open"


def test_the_project_stops_for_the_honest_reason():
    campaign = {**_campaign(), "loop": {"active_s": 1.0}, "rounds": []}
    _, record = _judge(campaign)
    campaign["rounds"] = [{"concluded": record["concluded"], "progress": True}]
    why = stop_reason(campaign, max_rounds=9, max_hours=9, max_test_runs=9, stagnation=3, ready_tests=0)
    assert why == "nothing left to run" and "infeasible" not in STOP_TEXT[why]
