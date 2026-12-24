"""
The hand-over of a run: a patch, the scorecards of all three splits and a pull request text with trace citations.

A person reads it, applies the patch on a branch and opens the pull request. This module never applies a patch and
never commits, pushes or merges.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

from ..eval.ablation.stats import Decision
from .archive import Archive, Entry
from .benchmark import Metrics, Scorecard
from .gate import CiReport, GateConfig, evidence, honesty_problems, regression_problems
from .trace_store import write_json, write_text

DRY_RUN_WARNING = (
    "**Dry run.** The language model was a scripted stand-in and the proposals came from a fixed list. The numbers show "
    "that the loop, the tools and the verifier work together. They are not evidence that this change improves Tribos, "
    "so do not merge it on their account.")


def patch_applies(source: Path, patch: Path) -> str | None:
    """Why the patch does not apply to the source tree as it is now, or None. Changes nothing."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    done = subprocess.run(["git", "-C", str(source), "apply", "--check", str(patch)], capture_output=True, text=True,
                          env=env, timeout=60, check=False)
    return done.stderr.strip()[:500] or "git apply --check failed" if done.returncode else None


def held_out_problems(winner: Scorecard, baseline: Scorecard) -> list[str]:
    out = honesty_problems(winner, baseline)
    out += [p.replace("regression split", "held-out split")
            for p in regression_problems(winner.metrics, baseline.metrics, GateConfig(), "the baseline")]
    return out


def paired_decisions(baseline: Sequence[Scorecard], winner: Sequence[Scorecard]) -> dict[str, Decision]:
    """The winner against the baseline on the splits it was chosen by, and on the held-out split by itself. The last
    one is the evidence that no choice has touched; with few tasks it is often undecided."""
    chosen = [[r for c in cards[:-1] for r in c.results] for cards in (winner, baseline)]
    return {"train and regression": evidence(*chosen).verified,
            "held-out": evidence(winner[-1].results, baseline[-1].results).verified}


def _row(name: str, a: Metrics, b: Metrics) -> str:
    def number(value: float | None, unit: str = "") -> str:
        return "not reported" if value is None else f"{value:,.4g}{unit}" if value < 1000 else f"{value:,.0f}{unit}"

    cells = [
        f"{a.verified_pass_rate:.0%} → {b.verified_pass_rate:.0%}", f"{a.partial_rate:.0%} → {b.partial_rate:.0%}",
        f"{a.failed_rate:.0%} → {b.failed_rate:.0%}", f"{a.not_evaluated_rate:.0%} → {b.not_evaluated_rate:.0%}",
        f"{a.critical_defects} → {b.critical_defects}", f"{number(a.median_tokens)} → {number(b.median_tokens)}",
        f"{number(a.median_wall_clock, ' s')} → {number(b.median_wall_clock, ' s')}"]
    return f"| {name} ({b.n}) | " + " | ".join(cells) + " |"


def pull_request_text(archive: Archive, entry: Entry, ci: CiReport, baseline: Sequence[Scorecard],
                      winner: Sequence[Scorecard], held_out: Sequence[str], apply_error: str | None) -> str:
    meta = archive.meta
    chain = [archive.entries[c] for c in archive.lineage(entry.id)[1:]]
    lines = [f"# Harness change {entry.id} from run {meta.get('run_id')}", ""]
    if meta.get("dry_run"):
        lines += [DRY_RUN_WARNING, ""]
    if held_out:
        lines += ["**The held-out split does not confirm this change:** " + "; ".join(held_out) + ".", ""]
    if apply_error:
        lines += [f"**The patch does not apply to the source tree as it is now:** {apply_error}", ""]
    lines += ["## Changes", ""]
    for step in chain:
        lines += [f"### {step.id} (from {step.parent_id})", "", *(f"- `{c}`" for c in step.changes), "",
                  f"Failure mode: {step.failure_mode}", "", step.rationale, "", f"Expected effect: {step.expected_effect}", "",
                  "Train traces it is based on, relative to the run folder:", "", *(f"- `{e}`" for e in step.evidence), ""]
    lines += ["## Scorecards (baseline → candidate)", "",
              "| Split (tasks) | Verified | Partial | Failed | Not evaluated | Critical defects | Median tokens | Median time |",
              "|---|---|---|---|---|---|---|---|"]
    lines += [_row(b.split.replace("_", "-"), a.metrics, b.metrics) for a, b in zip(baseline, winner, strict=True)]
    lines += ["", "Verified answers, paired by task (exact McNemar test and 95% bootstrap interval):", ""]
    lines += [f"- {name}: {d.verdict}, {d.text}" for name, d in paired_decisions(baseline, winner).items()]
    lines += ["", "An answer that the verifier did not evaluate never counts as verified. The proposer saw the train traces "
              "only; the held-out split was measured once, after the candidate had been chosen.", "",
              "## Checks", "",
              f"- Firewall: every file outside the allowlist is identical to the baseline (manifest SHA-256 `{meta.get('manifest_sha256')}`).",
              f"- Full offline checks (ruff, mypy, bandit, settings reference, pytest): {ci.passed} tests passed, "
              "nothing worse than on the baseline."]
    if ci.failed_tests:
        lines += [f"- {len(ci.failed_tests)} tests fail on the untouched baseline too on the machine of this run, so they "
                  "say nothing here; the repository's CI has to pass them:", *(f"  - `{t}`" for t in ci.failed_tests)]
    if ci.recovered_tests:
        lines += [f"- {len(ci.recovered_tests)} tests failed in the parallel run and passed when run again alone:",
                  *(f"  - `{t}`" for t in ci.recovered_tests)]
    if ci.recovered_parts:
        lines += [f"- {len(ci.recovered_parts)} pytest processes broke down in the parallel run and finished when run again "
                  "alone."]
    spec = meta.get("spec") or {}
    lines += ["", "## Pinned settings", "",
              f"- Model `{spec.get('model')}`, reasoning effort {spec.get('reasoning_effort')}, temperature "
              f"{spec.get('temperature')}, seed {spec.get('seed')}",
              f"- Budget per task: {spec.get('max_tokens')} tokens, {spec.get('max_llm_calls')} model calls, "
              f"{spec.get('max_tool_calls')} tool calls, {spec.get('max_seconds')} s",
              f"- Memory: off. Source commit `{meta.get('source_commit')}`"
              + (f" plus {len(meta['uncommitted_source_files'])} uncommitted files"
                 if meta.get("uncommitted_source_files") else ""),
              "", "## Review", "",
              "Nothing was merged. Read the patch and the cited traces, then apply it on a branch:", "",
              "```bash", "git switch -c harness-" + str(meta.get("run_id")),
              f"git apply .evolve_runs/{meta.get('run_id')}/bundle/{entry.id}.patch", "uv run pytest -q", "```", ""]
    return "\n".join(lines)


def export_bundle(run_dir: Path, source: Path, archive: Archive, entry: Entry, patch: str, ci: CiReport, *,
                  baseline: Sequence[Scorecard], winner: Sequence[Scorecard], gate: GateConfig) -> Path:
    folder = run_dir / "bundle"
    path = folder / f"{entry.id}.patch"
    write_text(path, patch)
    held_out = held_out_problems(winner[-1], baseline[-1])
    error = patch_applies(source, path)
    write_json(folder / "scorecards.json", {
        "dry_run": bool(archive.meta.get("dry_run")), "candidate": entry.id, "lineage": archive.lineage(entry.id),
        "held_out_confirms": not held_out, "held_out_problems": held_out, "patch_applies": error is None,
        "paired": {k: d.model_dump() for k, d in paired_decisions(baseline, winner).items()},
        "gate": gate.model_dump(), "baseline": {c.split: c.model_dump() for c in baseline},
        "winner": {c.split: c.model_dump() for c in winner}})
    write_text(folder / "PULL_REQUEST.md", pull_request_text(archive, entry, ci, baseline, winner, held_out, error))
    return folder
