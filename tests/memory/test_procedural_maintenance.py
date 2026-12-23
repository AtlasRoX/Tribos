"""Maintenance and review: failing skills are quarantined with their history, and only the right people decide."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from tribos.memory.procedural import admission, maintenance
from tribos.memory.procedural.admission import AdmissionGate
from tribos.memory.procedural.models import project_scope, user_scope
from tribos.memory.procedural.store import SkillStore, SkillStoreError, get_skill_store

from .procedural_fakes import (
    STIFF_TEMPLATE,
    FakeSandbox,
    draft,
    replicated_finding,
    simulation_finding,
)

ME = user_scope("alice")
ID = "dynamis.stiff_ode_radau_conservation"
WEEK = maintenance.RETEST_DAYS * 86400


class Sandbox(FakeSandbox):
    """Answers with the queued reports first, then passes."""

    def __init__(self, *reports):
        super().__init__()
        self.queue = list(reports)

    def __call__(self, code, timeout_s):
        if self.queue:
            self.calls.append((code, timeout_s))
            return self.queue.pop(0)
        return super().__call__(code, timeout_s)


@pytest.fixture
def gate(tmp_path):
    gate = AdmissionGate(SkillStore(tmp_path), sandbox=Sandbox())
    assert gate.admit(draft(), replicated_finding(), scope=ME).decision == "verified"
    return gate


def runs(store, *outcomes):
    out = []
    for i, outcome in enumerate(outcomes):
        store.record_retrieval(f"r{i}", [store.require(ME, ID)])
        out += maintenance.record_outcome(store, f"r{i}", outcome)
    return out


# -- outcomes ----------------------------------------------------------------------------------------------------------------


def test_a_skill_that_keeps_failing_is_quarantined_and_kept(gate):
    (out,) = runs(gate.store, "verified_pass", "failed", "failed", "failed")
    assert out.status == "quarantined" and "1 of 4" in out.status_reason
    kept = gate.store.require(ME, ID)
    assert kept.provenance.source_finding_id == "F3" and kept.stats.failed_runs == 3
    assert gate.store.events(ME, ID)[-1]["actor"] == "maintenance"


@pytest.mark.parametrize("outcomes", [["failed"] * 3, ["verified_pass", "failed"] * 3, ["verified_pass"] * 5])
def test_too_little_or_good_evidence_changes_nothing(gate, outcomes):
    assert runs(gate.store, *outcomes) == [] and gate.store.require(ME, ID).status == "verified"


def test_a_skill_with_bad_outcomes_does_not_return_by_a_smoke_test(gate):
    runs(gate.store, *["failed"] * 4)
    with pytest.raises(SkillStoreError, match="new version"):
        maintenance.recheck(gate, ME, ID, 1, "alice")


# -- smoke tests -------------------------------------------------------------------------------------------------------------


def test_a_fresh_skill_is_not_tested_again(gate):
    assert maintenance.run_smoke_tests(gate)["tested"] == 0


def test_an_upgrade_that_breaks_a_skill_quarantines_it(gate, monkeypatch):
    monkeypatch.setattr(maintenance, "environment", lambda: "scipy 99.0")
    gate._sandbox = Sandbox({"status": "error", "error": "TypeError: solve_ivp() got an unexpected keyword"})
    assert maintenance.run_smoke_tests(gate) == {"tested": 1, "quarantined": 1, "unavailable": 0}
    skill = gate.store.require(ME, ID)
    assert skill.status == "quarantined" and "TypeError" in skill.status_reason
    assert maintenance.recheck(gate, ME, ID, 1, "alice").decision == "verified"


def test_skills_are_tested_again_after_a_week(gate):
    assert maintenance.run_smoke_tests(gate, now=time.time() + WEEK + 60) == {
        "tested": 1,
        "quarantined": 0,
        "unavailable": 0,
    }


def test_one_timeout_is_repeated_and_a_second_one_counts(gate):
    slow = {"status": "timeout", "error": "exceeded the 5 s limit"}
    later = time.time() + WEEK + 60
    gate._sandbox = Sandbox(slow)
    assert maintenance.run_smoke_tests(gate, now=later)["quarantined"] == 0
    gate._sandbox = Sandbox(slow, slow)
    assert maintenance.run_smoke_tests(gate, now=later + WEEK)["quarantined"] == 1


def test_an_unavailable_sandbox_quarantines_nothing(gate):
    gate._sandbox = FakeSandbox({"status": "busy"})
    assert maintenance.run_smoke_tests(gate, now=time.time() + WEEK + 60) == {
        "tested": 0,
        "quarantined": 0,
        "unavailable": 1,
    }
    assert gate.store.require(ME, ID).status == "verified"


def test_a_candidate_whose_test_could_not_run_gets_it_later(tmp_path):
    gate = AdmissionGate(SkillStore(tmp_path), sandbox=Sandbox({"status": "disabled"}))
    assert gate.admit(draft(), replicated_finding(), scope=ME).decision == "smoke_test_unavailable"
    maintenance.run_smoke_tests(gate)
    assert gate.store.require(ME, ID).status == "verified"


def test_an_old_version_does_not_return_beside_a_newer_one(gate):
    gate.store.set_status(ME, ID, 1, "quarantined", f"{admission.SMOKE_FAILED}: x")
    variant = draft(executable_template=STIFF_TEMPLATE.replace("rtol=1e-8", "rtol=1e-9"))
    assert gate.admit(variant, replicated_finding(id="F9"), scope=ME).skill.version == 2
    with pytest.raises(SkillStoreError, match="newer version"):
        maintenance.recheck(gate, ME, ID, 1, "alice")


def test_the_periodic_sweep_runs_the_smoke_tests_only_when_the_feature_is_on(monkeypatch, tmp_path):
    from tribos.utils.maintenance import run_maintenance

    monkeypatch.setenv("TRIBOS_PROJECTS_DIR", str(tmp_path))
    monkeypatch.setenv("TRIBOS_PROCEDURAL_MEMORY_ENABLED", "0")
    assert "skills" not in run_maintenance(force=True)
    monkeypatch.setenv("TRIBOS_PROCEDURAL_MEMORY_ENABLED", "1")
    assert run_maintenance(force=True)["skills"] == {"tested": 0, "quarantined": 0, "unavailable": 0}


# -- review ------------------------------------------------------------------------------------------------------------------

ALICE, BOB, CAROL, DAVE = ({"Authorization": f"Bearer {n}-token"} for n in ("alice", "bob", "carol", "dave"))


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("TRIBOS_PROJECTS_DIR", str(tmp_path))
    monkeypatch.delenv("TRIBOS_AUTH_MODE", raising=False)
    monkeypatch.delenv("TRIBOS_JWT_SECRET", raising=False)
    monkeypatch.setenv("TRIBOS_API_TOKENS", "alice-token:alice,bob-token:bob,carol-token:carol,dave-token:dave")
    monkeypatch.setattr(
        AdmissionGate.__init__, "__kwdefaults__", {"sandbox": Sandbox(), "lean": lambda code, timeout: {}}
    )
    from app.backend.main import app

    with TestClient(app, base_url="http://localhost") as client:
        yield client


@pytest.fixture
def shared(api):
    """Alice's project with Bob as editor and Carol as viewer, holding one skill that waits for review."""
    pid = api.post("/api/projects", json={"name": "Kinetics"}, headers=ALICE).json()["id"]
    for user, role in (("bob", "editor"), ("carol", "viewer")):
        assert (
            api.post(f"/api/projects/{pid}/members", json={"user_id": user, "role": role}, headers=ALICE).status_code
            < 300
        )
    out = AdmissionGate(get_skill_store()).admit(draft(), replicated_finding(), scope=project_scope(pid))
    assert out.decision == "pending_review"
    return f"/api/projects/{pid}/skills"


def decide(api, base, who, decision="approve", version=1):
    return api.post(
        f"{base}/{ID}/review", json={"version": version, "decision": decision, "note": "read it"}, headers=who
    )


@pytest.mark.parametrize("who", [ALICE, BOB])
def test_owner_and_editor_can_approve(api, shared, who):
    assert [
        s["skill_id"] for s in api.get(shared, params={"review_status": "pending"}, headers=who).json()["skills"]
    ] == [ID]
    res = decide(api, shared, who)
    assert res.status_code == 200 and res.json()["skill"]["status"] == "verified"
    assert decide(api, shared, who).status_code == 409
    events = api.get(f"{shared}/{ID}/history", headers=who).json()["events"]
    assert "review.approved" in [e["event"] for e in events]


def test_a_viewer_reads_and_an_outsider_learns_nothing(api, shared):
    assert api.get(shared, headers=CAROL).status_code == 200
    assert decide(api, shared, CAROL).status_code == 403
    for res in (
        api.get(shared, headers=DAVE),
        decide(api, shared, DAVE),
        api.get(f"{shared}/{ID}/history", headers=DAVE),
    ):
        assert res.status_code == 404
    assert get_skill_store().list_skills(statuses=["verified"]) == []


def test_a_rejected_skill_stays_out_and_stays_on_record(api, shared):
    assert decide(api, shared, BOB, "reject").json()["skill"]["status"] == "deprecated"
    assert decide(api, shared, BOB).status_code == 409
    scope = project_scope(shared.split("/")[3])
    assert (
        AdmissionGate(get_skill_store()).admit(draft(), replicated_finding(id="F9"), scope=scope).decision == "rejected"
    )
    assert len(get_skill_store().list_skills([scope])) == 1


def test_an_approval_does_not_replace_the_smoke_test(api, shared, monkeypatch):
    broken = Sandbox({"status": "error", "error": "AssertionError"})
    monkeypatch.setattr(AdmissionGate.__init__, "__kwdefaults__", {"sandbox": broken, "lean": lambda code, timeout: {}})
    out = decide(api, shared, ALICE).json()
    assert out["decision"] == "rejected" and out["skill"]["status"] == "quarantined"


def test_there_is_no_route_that_writes_a_skill(api, shared):
    for method in ("put", "patch"):
        assert getattr(api, method)(f"{shared}/{ID}", json=draft(), headers=ALICE).status_code in (404, 405)
    assert api.post(shared, json=draft(), headers=ALICE).status_code == 405
    assert api.post("/api/skills", json=draft(), headers=ALICE).status_code == 405


def test_people_see_and_retire_only_their_own_skills(api):
    AdmissionGate(get_skill_store()).admit(draft(), replicated_finding(), scope=ME)
    assert len(api.get("/api/skills", headers=ALICE).json()["skills"]) == 1
    assert api.get("/api/skills", headers=BOB).json()["skills"] == []
    assert api.post(f"/api/skills/{ID}/retire", json={"version": 1}, headers=BOB).status_code == 404
    assert api.post(f"/api/skills/{ID}/retire", json={"version": 1}, headers=ALICE).json()["status"] == "deprecated"


def test_deleting_a_project_or_all_memory_erases_the_skills_with_it(api, shared):
    finding = simulation_finding()
    code = admission.simulation_code(finding["tool"], finding["arguments"])
    AdmissionGate(get_skill_store()).admit(
        draft(executable_template=code, smoke_test="assert arguments['n'] == 41"), finding, scope=ME
    )
    assert api.delete(shared.rsplit("/", 1)[0], headers=ALICE).status_code == 200
    assert [s.scope for s in get_skill_store().list_skills()] == [ME]
    assert api.delete("/api/memory/clear", headers=ALICE).status_code == 200
    assert get_skill_store().list_skills() == []
