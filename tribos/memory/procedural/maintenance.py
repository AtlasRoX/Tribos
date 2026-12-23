"""
Keeping procedural memory healthy.

- Outcomes: a skill whose runs keep failing verification is quarantined (`record_outcome`).
- Smoke tests run again when a library they depend on changed version, and every RETEST_DAYS (`run_smoke_tests`, called
  by the periodic sweep in tribos/utils/maintenance.py).

A quarantined skill is no longer recalled; its content, provenance and history stay. It returns only through `recheck`
(it was quarantined by its smoke test and now passes) or as a new version admitted from a new sealed finding.
"""

from __future__ import annotations

import logging
import time

from .admission import SMOKE_FAILED, AdmissionGate, AdmissionResult, environment
from .models import Skill
from .store import Outcome, SkillStore, SkillStoreError

logger = logging.getLogger(__name__)

MIN_OUTCOMES = 4  # fewer runs than this say too little
MIN_PASS_RATE = 0.5
RETEST_DAYS = 7.0
MAX_TESTS_PER_SWEEP = 20


def degraded(skill: Skill) -> bool:
    ran = skill.stats.verified_passes + skill.stats.failed_runs
    return ran >= MIN_OUTCOMES and skill.stats.verified_passes / ran < MIN_PASS_RATE


def record_outcome(store: SkillStore, run_id: str, outcome: Outcome, detail: str = "") -> list[Skill]:
    """Count a run for the skills it recalled; returns those this quarantines."""
    out = []
    for scope, skill_id, version in store.record_outcome(run_id, outcome, detail):
        skill = store.require(scope, skill_id, version)
        if skill.status == "verified" and degraded(skill):
            ran = skill.stats.verified_passes + skill.stats.failed_runs
            logger.info(
                "procedural memory: %s quarantined, %s of %s runs verified", skill.ref, skill.stats.verified_passes, ran
            )
            out.append(
                store.set_status(
                    scope,
                    skill_id,
                    version,
                    "quarantined",
                    f"only {skill.stats.verified_passes} of {ran} runs that used it were verified",
                    "maintenance",
                )
            )
    return out


def _due(store: SkillStore, skill: Skill, now: float) -> float | None:
    """How long ago the skill was last tested, when a test is due: another library version, or RETEST_DAYS passed."""
    tests = [
        e
        for e in store.events(skill.scope, skill.skill_id)
        if e["version"] == skill.version and e["event"] in ("smoke_test.passed", "smoke_test.failed")
    ]
    if not tests:
        return now
    age = now - float(tests[-1]["at"])
    changed = not str(tests[-1]["detail"]).endswith(f"[{environment()}]")
    return age if changed or age >= RETEST_DAYS * 86400 else None


def run_smoke_tests(
    gate: AdmissionGate, *, limit: int = MAX_TESTS_PER_SWEEP, now: float | None = None
) -> dict[str, int]:
    """Test the skills that are due, longest untested first. Candidates whose first test could not run get it now."""
    store, moment = gate.store, time.time() if now is None else now
    waiting = [
        (age, s)
        for s in store.list_skills(statuses=["verified", "candidate"])
        if (age := _due(store, s, moment)) is not None
    ]
    waiting.sort(key=lambda item: (-item[0], item[1].ref))
    counts = {"tested": 0, "quarantined": 0, "unavailable": 0}
    for _, skill in waiting[:limit]:
        status = _retest(gate, skill)
        if status == "unavailable":
            counts["unavailable"] += 1
            break  # the sandbox runs nothing now: the rest waits for the next sweep
        counts["tested"] += 1
        counts["quarantined"] += status == "failed"
    return counts


def _retest(gate: AdmissionGate, skill: Skill) -> str:
    if skill.status == "candidate":
        result = gate.promote(skill, "maintenance")
        return {"rejected": "failed", "smoke_test_unavailable": "unavailable"}.get(result.decision, "passed")
    smoke = gate.smoke_test(skill)
    if smoke.status == "failed" and smoke.detail.startswith("timeout"):
        smoke = gate.smoke_test(
            skill
        )  # a busy machine can cause one timeout; a skill that worked before gets a second run
    key = (skill.scope, skill.skill_id, skill.version)
    gate.store.log_event(*key, f"smoke_test.{smoke.status}", f"{smoke.detail} [{environment()}]", "maintenance")
    if smoke.status == "failed":
        gate.store.set_status(*key, "quarantined", f"{SMOKE_FAILED}: {smoke.detail}", "maintenance")
    return smoke.status


def recheck(gate: AdmissionGate, scope: str, skill_id: str, version: int, actor: str) -> AdmissionResult:
    """Bring back a skill that its smoke test had quarantined, if it passes now."""
    skill = gate.store.require(scope, skill_id, version)
    if skill.status != "quarantined":
        raise SkillStoreError(f"{skill.ref} is {skill.status}, not quarantined.")
    if not skill.status_reason.startswith(SMOKE_FAILED):
        raise SkillStoreError(
            f"{skill.ref} was quarantined because {skill.status_reason}. It needs a new version from a new "
            "verified finding."
        )
    return gate.promote(
        gate.store.set_status(scope, skill_id, version, "candidate", "smoke test requested again", actor), actor
    )


__all__ = [
    "MAX_TESTS_PER_SWEEP",
    "MIN_OUTCOMES",
    "MIN_PASS_RATE",
    "RETEST_DAYS",
    "degraded",
    "recheck",
    "record_outcome",
    "run_smoke_tests",
]
