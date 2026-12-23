"""Research tests that need a solver: CAD, finite elements, circuits and flow (tribos.continuum).

A test of kind "continuum" names its study and the seal its deliverable needs. It passes only when the run earned that
seal, worked out again from its checks. When the solvers are missing the test fails as `solver_unavailable`, with no
number at all: a hand calculation in its place would look like a simulation.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tribos.verify.physical import SEALS

from .model import ResearchModel

if TYPE_CHECKING:
    from tribos.continuum.models import Spec

    from .param_registry import CanonicalRun, Duplicate, RunClaims

STUDIES = ("geometry", "structural", "circuit", "flow")
_SEALS_OF = {"geometry": ("geometry_valid",), "circuit": ("solver_converged",),
             "structural": ("mesh_independent", "solver_converged"), "flow": ("mesh_independent", "solver_converged")}

PLAN_NOTE = """

Solvers are installed for this project. Besides the kinds above a test may have "kind": "continuum", with two more fields:
"study": "geometry" (3D parametric CAD of a part or assembly: valid solid, collisions, clearances, manufacturability) | "structural" (3D linear static finite elements of one part) | "circuit" (analog circuit in ngspice, against stated requirements) | "flow" (steady incompressible 3D flow, laminar or k-omega SST, with temperature in laminar flow), and
"seal": "geometry_valid" for geometry, "solver_converged" for circuit, "mesh_independent" for structural and flow (or "solver_converged" when one mesh is enough).
Use it when the goal asks for a 3D shape, a field solution or a circuit simulation. Give the deliverable the same "seal": then only a finding with that seal settles it. State in the objective every dimension, material, load, boundary condition and requirement with its unit: the study is built from that text alone. A closed-form calculation of the same quantity is a good second test, of kind "compute"."""

MISSING_NOTE = """

No solver for 3D CAD, finite elements, circuits or flow is installed ({reason}). Do not plan tests that need one, and never present a hand calculation as a simulation. When a deliverable asks for a simulation, give it "seal": "mesh_independent" (or "geometry_valid" for a 3D shape, "solver_converged" for a circuit): it stays open, and the report says why. A closed-form estimate may be planned as a test of its own when it helps the goal."""


def plan_note() -> str:
    """What the planner is told about the solvers on this computer."""
    from ...continuum.studies import solvers_missing

    reason = solvers_missing()
    return PLAN_NOTE if reason is None else MISSING_NOTE.format(reason=reason)


def valid_seal(value: Any) -> str | None:
    return next((s for s in SEALS if s == str(value or "").strip().lower()), None)


def reaches(study: str, seal: str) -> bool:
    """Whether a study of this kind can earn the seal."""
    return seal == "solver_converged" if study == "circuit" else SEALS.index(valid_seal(seal) or "mesh_independent") <= (
        0 if study == "geometry" else len(SEALS))


def study_fields(raw: dict[str, Any], text: str) -> dict[str, str]:
    """The study and seal of a continuum test, corrected to a pair that exists."""
    from ...continuum.author import study_of

    study = str(raw.get("study") or "").strip().lower()
    seal = valid_seal(raw.get("seal"))
    if study not in STUDIES:
        study = study_of(text)
        if seal is not None and not reaches(study, seal):
            study = next(s for s in ("geometry", "circuit", "structural") if reaches(s, seal))
    return {"study": study, "seal": seal if seal in _SEALS_OF[study] else _SEALS_OF[study][0]}


def seal_problem(finding: dict[str, Any], seal: str | None = None) -> str:
    """Why a finding does not hold a seal, or "". By default the seal its test asked for; a finding that is no solver
    result needs none. The report is evaluated again, so an edited status or seal list does not count."""
    physics = finding.get("physics")
    if finding.get("kind") != "continuum" and seal is None:
        return ""
    if not isinstance(physics, dict):
        return "it is not a solver result"
    from ...continuum.studies import holds

    asked = str(finding.get("seal") or physics.get("wanted_seal") or "")
    return next((why for wanted in dict.fromkeys(s for s in (asked, seal) if s)
                 for ok, why in [holds(physics, wanted)] if not ok), "" if asked or seal else "no seal was asked for")


async def run_continuum(
    model: ResearchModel,
    test: dict[str, Any],
    *,
    context: str,
    finding_id: str,
    files_dir: str,
    effort: str,
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    claims: RunClaims | None = None,
) -> dict[str, Any]:
    """`claims` stops a study whose spec the project has already run. The finding then has the status `duplicate`, names
    the earlier one in `duplicate_of`, and holds no result of its own."""
    from ...continuum.author import settle
    from ...continuum.studies import outline, quantities
    from .param_registry import run_of_spec

    started = time.time()
    task = "\n".join(
        f"{label}: {text}" for label, text in (
            ("Task", test["objective"]), ("Method", test.get("method")), ("Settled by", test.get("acceptance")),
            ("Report", ", ".join(test.get("quantities") or [])), ("Earlier findings", context[:3000]),
            ("The last attempt failed", test.get("last_error")),
        ) if text
    )

    async def progress(message: str) -> None:
        if on_progress is not None:
            await on_progress(f"{test['id']}: {message}")

    launched: list[CanonicalRun] = []
    earlier: list[Duplicate] = []

    async def guard(spec: Spec) -> str | None:
        run = run_of_spec(test["study"], spec.model_dump(mode="json"), test["seal"])
        hit = await claims.claim(test, run) if claims is not None else None
        if hit is not None:
            earlier.append(hit)
            return f"not run: {hit.message}"
        launched.append(run)
        return None

    done = await settle(model, test["study"], task, seal=test["seal"], effort=effort, title=test["title"], on_progress=progress,
                        guard=guard)
    finding: dict[str, Any] = {
        "id": finding_id, "test_id": test["id"], "kind": "continuum", "status": "passed" if done.passed else "failed",
        "tier": "computed" if done.passed else "none", "seal": test["seal"], "summary": "", "quantities": [], "series": [],
        "cells": [], "figures": [], "checks": [], "error": None if done.passed else (done.error or "the study failed")[:1200],
        "physics": None, "seconds": 0.0,
    }
    ran = [a for a in done.attempts if a["run_id"] is not None]
    finding["studies"] = [
        {"config": run.to_json(), "run_id": a["run_id"], "reason": a["reason"][:240],
         "status": "passed" if done.passed and a is ran[-1] else "failed"}
        for run, a in zip(launched, ran, strict=False) if a["status"] != "solver_unavailable"]
    if done.already_run and not ran:
        return {**finding, "status": "duplicate", "duplicate_of": earlier[-1].record.finding_id,
                "seconds": round(time.time() - started, 1)}
    record = done.record
    if record is not None:
        finding["physics"] = {**record, "attempts": done.attempts, "assumptions": done.assumptions}
        finding["checks"] = [{
            "name": f"seal {test['seal']}", "passed": done.passed,
            "detail": "every required check holds" if done.passed else done.error[:300],
        }] + [{"name": f"{c['level']} {c['name']}", "passed": bool(c.get("passed")), "detail": _limit(c)}
              for c in record["report"]["checks"]]
        if not done.unavailable:
            # Numbers of a failed study stay out of the ledger's quantities, where a chapter could quote them.
            finding["quantities"] = quantities(record) if done.passed else []
            finding["summary"] = _summary(outline(record), done.assumptions, done.attempts)
            finding["figures"] = _pictures(record, finding_id, files_dir)
    finding["seconds"] = round(time.time() - started, 1)
    return finding


def _limit(check: dict[str, Any]) -> str:
    value = check.get("value")
    shown = "no value" if value is None else f"{value:.4g}"
    return str(check.get("detail") or f"{shown} {check['relation']} {check['limit']:g}")[:300]


def _summary(text: str, assumptions: list[str], attempts: list[dict[str, Any]]) -> str:
    changed = [c for a in attempts for c in a["changes"]]
    parts = [text]
    if assumptions:
        parts.append("Assumed by the model, not stated by the task: " + "; ".join(assumptions[:8]))
    if changed:
        parts.append("Changed after a failed run: " + "; ".join(changed[:8]))
    return "\n".join(parts)[:3000]


def _pictures(record: dict[str, Any], finding_id: str, files_dir: str) -> list[dict[str, Any]]:
    """Copy the run's pictures beside the campaign, where the thesis finds its figures."""
    from ...continuum.store import artifact_path

    out = []
    for i, (name, title) in enumerate((("views.png", "Geometry"), ("stress.png", "Von Mises stress on the surface")), 1):
        source = artifact_path(str(record["run_id"]), name)
        if source is None:
            continue
        Path(files_dir).mkdir(parents=True, exist_ok=True)
        target = f"{finding_id}_fig{i}.png"
        shutil.copyfile(source, Path(files_dir) / target)
        out.append({"name": target, "title": title, "xlabel": "", "ylabel": ""})
    return out


__all__ = ["STUDIES", "plan_note", "reaches", "run_continuum", "seal_problem", "study_fields", "valid_seal"]
