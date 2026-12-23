"""The skill store: versions are kept, status changes follow the rules, and one run counts once."""

from __future__ import annotations

import time

import pytest

from tribos.memory.procedural.models import Provenance, SkillDraft, project_scope, user_scope
from tribos.memory.procedural.store import SkillStore, SkillStoreError

from .procedural_fakes import draft

ME = user_scope("u1")
ID = "dynamis.stiff_ode_radau_conservation"


def _source():
    return Provenance(source_finding_id="F1", verification_seal="replicated", created_at=time.time())


@pytest.fixture
def store(tmp_path):
    return SkillStore(tmp_path)


def _add(store, scope=ME, review="not_required", **changes):
    return store.add_candidate(scope, SkillDraft(**draft(**changes)), _source(), review_status=review)


def test_a_new_skill_is_a_candidate_and_survives_reopening(store, tmp_path):
    skill = _add(store)
    assert (skill.version, skill.status) == (1, "candidate")
    assert SkillStore(tmp_path).get(ME, ID) == skill


def test_verifying_a_version_deprecates_the_one_before_and_keeps_it(store):
    _add(store)
    store.set_status(ME, ID, 1, "verified", "passed")
    _add(store, summary="Solve a stiff problem with Radau, second edition")
    store.set_status(ME, ID, 2, "verified", "passed")
    assert [(s.version, s.status) for s in store.list_skills([ME])] == [(2, "verified"), (1, "deprecated")]
    assert store.get(ME, ID, 1).provenance.source_finding_id == "F1"


@pytest.mark.parametrize(
    ("path", "refused"),
    [
        ([], "deprecated_then_verified"),
        (["quarantined"], "verified"),
        (["deprecated"], "candidate"),
        (["verified"], "candidate"),
    ],
)
def test_forbidden_status_changes(store, path, refused):
    _add(store)
    if refused == "deprecated_then_verified":
        path, refused = ["deprecated"], "verified"
    for status in path:
        store.set_status(ME, ID, 1, status, "test")
    with pytest.raises(SkillStoreError):
        store.set_status(ME, ID, 1, refused, "test")


@pytest.mark.parametrize("review", ["pending", "rejected"])
def test_an_unapproved_project_skill_cannot_be_verified(store, review):
    scope = project_scope("p1")
    _add(store, scope, review)
    with pytest.raises(SkillStoreError):
        store.set_status(scope, ID, 1, "verified", "passed")


def test_quarantine_keeps_provenance_and_history(store):
    _add(store)
    store.set_status(ME, ID, 1, "verified", "passed")
    out = store.set_status(ME, ID, 1, "quarantined", "pass rate 20%", "maintenance")
    assert out.status_reason == "pass rate 20%" and out.provenance.source_finding_id == "F1"
    assert [e["event"] for e in store.events(ME, ID)] == ["candidate", "verified", "quarantined"]


def test_a_run_counts_once(store):
    skill = _add(store)
    for _ in range(2):
        store.record_retrieval("r1", [skill])
        store.record_outcome("r1", "verified_pass")
    store.record_outcome("r1", "failed")
    store.record_retrieval("r2", [skill])
    store.record_outcome("r2", "failed")
    store.record_retrieval("r3", [skill])
    stats = store.get(ME, ID).stats
    assert (stats.retrievals, stats.verified_passes, stats.failed_runs) == (3, 1, 1)


def test_scopes_do_not_mix_and_erasing_one_leaves_the_others(store):
    _add(store)
    _add(store, project_scope("p1"))
    assert [s.scope for s in store.list_skills([ME])] == [ME]
    assert store.list_skills([]) == []
    assert store.erase_scope(project_scope("p1")) == 1
    assert [s.scope for s in store.list_skills()] == [ME]
