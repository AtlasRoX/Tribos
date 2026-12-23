"""How every study ends: its status, its message, and the stored result."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from tribos.verify.physical import PhysicalReport, circuit_passes, meets_seal

from . import store
from .models import ContinuumResult
from .runner import SolverRun


def conclude(
    base: dict[str, Any], report: PhysicalReport, run: SolverRun, keep: Path, message: str = "", **found: Any
) -> ContinuumResult:
    """The result of a study. `base` has kind, run_id, title and wanted_seal; `run` is the last program that ran, or
    the one that failed."""
    earned, reason = meets_seal(report, base["wanted_seal"])
    if earned and report.domain == "circuit":
        earned, reason = circuit_passes(report, found.get("requirements") or [])
    status: Literal["verified", "not_verified", "failed", "solver_unavailable"]
    if report.status == "solver_unavailable":
        status = "solver_unavailable"
    elif earned:
        status, reason = "verified", ""
    elif not run.ok:
        status, reason = "failed", run.error or reason
    else:
        status = "not_verified"
    result = ContinuumResult(
        **base,
        status=status,
        message=(message or reason)[:1200],
        seals=list(report.seals),
        report=report.model_dump(mode="json"),
        environment=run.environment,
        **found,
    )
    return store.save(result, keep)


__all__ = ["conclude"]
