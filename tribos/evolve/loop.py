"""
The outer loop: mine weaknesses, propose one bounded edit, gate it, archive it, repeat.

Everything happens in a disposable copy of the repository (workspace.py). The result of a run is a folder with the
archive, every raw trace and, when a candidate passed, a patch with its evidence for a person to review (bundle.py).
Nothing is merged, committed or pushed.
"""

from __future__ import annotations

import os
import random
import shutil
import stat
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from . import archive as arc
from .benchmark import RolloutRunner, RunSpec, Scorecard, Suite, TaskResult, evaluate_split
from .bundle import export_bundle
from .config import load_config
from .firewall import CONFIG_FILE, HINTS_DIR, Firewall, FirewallViolation, allowed_patterns
from .gate import (
    CiReport,
    CiRunner,
    CiScope,
    GateConfig,
    Rejected,
    evidence,
    honesty_problems,
    pareto_problems,
    regression_problems,
)
from .miner import Cluster, mine
from .proposer import (
    HINT_STAGES,
    ModelFn,
    Parent,
    Proposal,
    ProposalError,
    Proposed,
    describe_changes,
    propose,
)
from .trace_store import Split, TraceReader, TraceStore, check_id, write_json, write_text
from .workspace import Workspace, source_state


class RunSettings(BaseModel):
    """The settings of one run besides the pinned rollout settings (RunSpec)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    iterations: int = Field(default=5, ge=0, le=200)
    repeats: int = Field(default=1, ge=1, le=9)  # runs of every task; the gate compares them pair by pair
    seed: int = 20261223
    surfaces: tuple[str, ...] = ("config",)
    ci: CiScope = "fast"  # per iteration; the winner always passes the full suite
    gate: GateConfig = GateConfig()
    proposer: str = ""  # the name of the proposing model, for the record


@dataclass
class _Evaluated:
    parent: Parent
    train: Scorecard
    regression: Scorecard

    @property
    def results(self) -> list[TaskResult]:
        return [*self.train.results, *self.regression.results]


@dataclass
class RunResult:
    run_dir: Path
    archive: arc.Archive
    winner: str | None = None
    bundle: Path | None = None
    notes: list[str] = field(default_factory=list)


def spec_metrics(card: Scorecard) -> dict[str, Any]:
    m = card.metrics
    return {"split": card.split, "n": m.n, "verified_rate": m.verified_pass_rate, "partial_rate": m.partial_rate,
            "failed_rate": m.failed_rate, "not_evaluated_rate": m.not_evaluated_rate,
            "critical_defect_rate": m.critical_defect_rate, "tokens": m.median_tokens, "latency": m.median_wall_clock}


def remove_tree(path: Path) -> None:
    """Delete a folder this run created; git marks its object files read-only, which stops a plain delete on Windows."""
    def writable(func: Callable[..., Any], name: str, _exc: BaseException) -> None:
        os.chmod(name, stat.S_IWRITE)
        func(name)

    shutil.rmtree(path, onexc=writable)


class EvolveRun:
    def __init__(self, source: Path, run_dir: Path, suite: Suite, spec: RunSpec, settings: RunSettings, *,
                 runner: RolloutRunner, model: ModelFn, ci: CiRunner, log: Callable[[str], None] = print) -> None:
        check_id(run_dir.name)
        allowed_patterns(settings.surfaces)
        if run_dir.exists():
            raise FileExistsError(f"{run_dir} already exists")
        self.source, self.run_dir = source.resolve(), run_dir.resolve()
        self.suite, self.spec, self.settings = suite, spec, settings
        self.runner, self.model, self.ci, self.log = runner, model, ci, log
        self.rng = random.Random(settings.seed)  # noqa: S311  # nosec B311 - reproducible sampling, not security
        self.store = TraceStore(self.run_dir)
        self.known: dict[str, _Evaluated] = {}
        self.ci_baseline: dict[CiScope, CiReport] = {}

    # -- one run -----------------------------------------------------------------------------------------------------------

    def run(self, *, keep_workspace: bool = False) -> RunResult:
        commit, dirty = source_state(self.source)
        self.run_dir.mkdir(parents=True)
        self.workspace = Workspace.create(self.source, self.run_dir / "workspace")
        try:
            self.firewall = Firewall.snapshot(self.workspace.root, self.settings.surfaces)
            write_json(self.run_dir / "firewall_manifest.json", self.firewall.manifest)
            self.archive = arc.Archive(self.run_dir / "archive.json", {
                "run_id": self.run_dir.name, "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "dry_run": self.spec.offline, "source_commit": commit, "uncommitted_source_files": dirty,
                "manifest_sha256": self.firewall.manifest_sha256(), "suite_fingerprint": self.suite.fingerprint,
                "spec": self.spec.model_dump(mode="json"), "spec_fingerprint": self.spec.fingerprint(),
                "settings": self.settings.model_dump(mode="json"),
            })
            self._baseline()
            for i in range(1, self.settings.iterations + 1):
                self._iterate(f"cand_{i:03d}")
            return self._finish()
        finally:
            if not keep_workspace:
                remove_tree(self.workspace.root)

    def _baseline(self) -> None:
        self.log("baseline: offline checks")
        self._place({})
        hints = {}
        for stage in HINT_STAGES:
            path = self.workspace.root / HINTS_DIR / f"{stage}.md"
            hints[stage] = path.read_text(encoding="utf-8") if path.is_file() else ""
        parent = Parent(candidate=arc.BASELINE_ID, config=load_config(self.workspace.root / CONFIG_FILE), hints=hints)
        report = self._baseline_ci(self.settings.ci)
        if report.failed_tests:
            self.log(f"baseline: {len(report.failed_tests)} tests already fail on this machine and are not held "
                     "against candidates")
        train, regression = self._rollouts(arc.BASELINE_ID, "train"), self._rollouts(arc.BASELINE_ID, "regression")
        self.known[arc.BASELINE_ID] = _Evaluated(parent, train, regression)
        self.archive.add(arc.Entry(id=arc.BASELINE_ID, parent_id=None, status="baseline", fingerprint=parent.fingerprint(),
                                   train=train.metrics, regression=regression.metrics,
                                   combined=arc.combine([train.results, regression.results])))
        self.log(f"baseline: verified {train.metrics.verified_pass_rate:.0%} train, "
                 f"{regression.metrics.verified_pass_rate:.0%} regression")

    def _iterate(self, candidate: str) -> None:
        parent = self.archive.sample_parent(self.rng)
        origin = self.known[parent.id].parent
        clusters = mine(self.store, parent.id)
        write_json(self.run_dir / "mining" / f"{candidate}.json", [c.model_dump() for c in clusters])
        entry = arc.Entry(id=candidate, parent_id=parent.id, status="rejected", stage="proposal", fingerprint="")
        try:
            proposed = self._propose(candidate, origin, clusters)
        except ProposalError as exc:
            entry.reasons = [str(exc)[:1000]]
            self._record(entry)
            return
        proposal = proposed.proposal
        entry = entry.model_copy(update={
            "fingerprint": proposed.child.fingerprint(), "surface": proposal.surface, "failure_mode": proposal.failure_mode,
            "rationale": proposal.rationale, "expected_effect": proposal.expected_effect, "evidence": proposal.evidence,
            "changes": describe_changes(proposal, origin.config)})
        self.log(f"{candidate}: from {parent.id}: {'; '.join(entry.changes)}")
        try:
            self._evaluate(candidate, entry, proposal, proposed.child)
            entry.status, entry.stage = "accepted", ""
        except FirewallViolation as exc:
            entry.stage, entry.reasons = "firewall", exc.violations[:20]
        except Rejected as exc:
            entry.stage, entry.reasons = exc.stage, exc.reasons[:20]
        self._record(entry)

    def _propose(self, candidate: str, origin: Parent, clusters: Sequence[Cluster]) -> Proposed:
        return propose(self.model, origin, candidate, clusters, reader=TraceReader(self.run_dir),
                       surfaces=self.settings.surfaces, tried=self.archive.tried(), history=self.archive.history())

    def _record(self, entry: arc.Entry) -> None:
        self.archive.add(entry)
        write_json(self.store.sealed_dir(entry.id) / "gate.json", entry.model_dump())
        outcome = "accepted" if entry.status == "accepted" else f"rejected ({entry.stage}): {'; '.join(entry.reasons)[:300]}"
        self.log(f"{entry.id}: {outcome}")

    # -- the gate ----------------------------------------------------------------------------------------------------------

    def _place(self, files: dict[str, str]) -> None:
        self.workspace.reset()
        self.workspace.apply(files)

    def _evaluate(self, candidate: str, entry: arc.Entry, proposal: Proposal, child: Parent) -> None:
        assert entry.parent_id is not None  # noqa: S101  # nosec B101
        reference, first = self.known[entry.parent_id], self.known[arc.BASELINE_ID]
        self._place(child.files())
        self.firewall.check()
        folder = self.store.candidate_dir(candidate)
        write_text(folder / "diff.patch", self.firewall.diff())
        write_json(folder / "proposal.json", proposal.model_dump())
        self._ci(candidate, self.settings.ci, hold=True)
        train = self._rollouts(candidate, "train")
        entry.train = train.metrics
        regression = self._rollouts(candidate, "regression")
        entry.regression = regression.metrics
        entry.combined = arc.combine([train.results, regression.results])
        problems = honesty_problems(train, reference.train) + honesty_problems(regression, reference.regression)
        if problems:
            raise Rejected("honesty", problems)
        gate = self.settings.gate
        # Against the baseline as well, so that a tolerance cannot add up over generations.
        problems = regression_problems(regression.metrics, reference.regression.metrics, gate, entry.parent_id)
        problems += regression_problems(regression.metrics, first.regression.metrics, gate, arc.BASELINE_ID)
        if problems:
            raise Rejected("regression", list(dict.fromkeys(problems)))
        members = {e.id: e.combined for e in self.archive.eligible() if e.combined}
        results = [*train.results, *regression.results]
        entry.evidence_of_gain = evidence(results, reference.results).model_dump()
        problems = pareto_problems(results, reference.results, members, gate)
        if problems:
            raise Rejected("pareto", problems)
        self.known[candidate] = _Evaluated(child, train, regression)

    def _baseline_ci(self, scope: CiScope) -> CiReport:
        """What candidates are compared with. A check that broke down has no result to compare with, so it stops the run:
        an incomplete report would hold the baseline's own failures against the candidates."""
        report = self._ci(arc.BASELINE_ID, scope)
        if report.broken:
            raise RuntimeError("the baseline itself fails its offline checks: "
                               + "; ".join(f"{k}: {v[-300:]}" for k, v in report.broken.items()))
        self.ci_baseline[scope] = report
        return report

    def _ci(self, name: str, scope: CiScope, *, hold: bool = False) -> CiReport:
        """The offline checks between two firewall checks. With `hold`, anything worse than the baseline rejects."""
        self.firewall.check()
        report = self.ci(self.workspace.root, scope)
        write_json(self.store.sealed_dir(name) / f"ci_{scope}.json", report.model_dump())
        self.firewall.check()
        if hold:
            problems = report.problems(self.ci_baseline[scope])
            if problems:
                raise Rejected("ci", problems)
        return report

    def _rollouts(self, candidate: str, split: Split) -> Scorecard:
        self.firewall.check()
        card, traces = evaluate_split(candidate, split, self.suite, self.spec, self.workspace.root, self.runner,
                                      self.settings.repeats)
        self.firewall.check()
        for result in card.results:
            self.store.write(candidate, split, result.run_id, traces[result.run_id], result.model_dump())
        if split == "train":
            write_json(self.store.candidate_dir(candidate) / "metrics.json", spec_metrics(card))
        write_json(self.store.sealed_dir(candidate) / f"{split}.json", card.model_dump())
        return card

    # -- the end of a run ---------------------------------------------------------------------------------------------------

    def _finish(self) -> RunResult:
        """The best candidate that passes the full suite, measured once on the held-out split next to the baseline."""
        result = RunResult(run_dir=self.run_dir, archive=self.archive)
        ranked = self.archive.ranked()
        if not ranked:
            result.notes.append("No candidate passed the gate; there is nothing to review.")
        if ranked and "full" not in self.ci_baseline:
            self.log("full offline checks of the baseline")
            self._place({})
            self._baseline_ci("full")
        for entry in ranked:
            self.log(f"{entry.id}: full offline checks")
            self._place(self.known[entry.id].parent.files())
            try:
                full = self._ci(entry.id, "full", hold=True)
            except (Rejected, FirewallViolation) as exc:
                result.notes.append(f"{entry.id} was on the frontier but failed the full offline checks: {exc}")
                self.log(result.notes[-1][:300])
                continue
            # The held-out split is read here for the first and only time, and it selects nothing.
            self.log("held-out split: baseline and winner")
            held_out = self._rollouts(entry.id, "held_out")
            patch = self.firewall.diff()
            self._place({})
            base_held_out = self._rollouts(arc.BASELINE_ID, "held_out")
            base, won = self.known[arc.BASELINE_ID], self.known[entry.id]
            result.winner = entry.id
            result.bundle = export_bundle(
                self.run_dir, self.source, self.archive, entry, patch, full,
                baseline=[base.train, base.regression, base_held_out], winner=[won.train, won.regression, held_out],
                gate=self.settings.gate)
            break
        self.archive.meta.update({"finished_at": datetime.now(UTC).isoformat(timespec="seconds"), "winner": result.winner,
                                  "notes": result.notes})
        self.archive.save()
        return result
