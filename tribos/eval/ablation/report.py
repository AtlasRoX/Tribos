"""
The scorecard of one or more experiments: as data (`scorecard`) and as Markdown (`markdown`).

Runs are put together or compared only when they used the same tasks (the same SHA-256). An override exists; the report
then says so. What else differs between two compared runs is listed, because each such thing is another explanation.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .config import CORE, LayerToggleConfig, RunManifest, difference
from .runner import Experiment, RunRecord
from .stats import (
    ALPHA,
    MIN_DISCORDANT,
    Comparison,
    ConfigSummary,
    Interval,
    Transfer,
    compare,
    holm,
    pareto,
    summarise,
    transfer,
)

# What one comparison across experiments may be about. Anything else that differs is a confounder.
HARNESS_FIELDS = frozenset({"git_commit", "git_dirty", "harness_sha256", "tribos_version"})


class Scorecard(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    benchmark: str
    offline: bool
    notes: list[str]
    summaries: list[ConfigSummary]
    pareto: dict[str, list[str]]
    comparisons: list[Comparison]
    transfer: list[Transfer]
    manifests: list[RunManifest]


def same_tasks(manifests: Sequence[RunManifest], *, override: bool = False) -> list[str]:
    """Refuse manifests of different tasks. Two versions, or two splits of one, are never compared: they are different
    questions. A changed file of the same version can be compared with the override, which leaves a note in the report."""
    sets = sorted({f"{m.benchmark_version} {m.benchmark_split}" for m in manifests})
    if len(sets) > 1:
        raise ValueError(f"these runs answered different benchmarks ({', '.join(sets)}), which nothing makes comparable")
    versions = {m.benchmark_sha256: m.benchmark_version for m in manifests}
    if len(versions) > 1:
        shown = " and ".join(f"{v} ({h[:12]})" for h, v in sorted(versions.items()))
        if not override:
            raise ValueError(
                f"these runs used different task files: {shown}. Their results are not comparable "
                "(--allow-benchmark-mismatch overrides this)"
            )
        return [
            f"The runs used different task files, {shown}. Tasks were matched by their id only: the numbers may "
            "compare different questions."
        ]
    return []


def planned(configs: Sequence[LayerToggleConfig]) -> list[tuple[LayerToggleConfig, LayerToggleConfig]]:
    """(baseline, candidate): every configuration against core, and every pair in which one layer was added."""
    present = list(dict.fromkeys(configs))
    pairs = [(CORE, c) for c in present if c != CORE and CORE in present]
    for c in present:
        for layer in c.enabled_layers:
            without = c.model_copy(update={layer: False})
            if without in present:
                pairs.append((without, c))
    return list(dict.fromkeys(pairs))


def _runs(records: Sequence[RunRecord], model: str, config: str) -> list[RunRecord]:
    return [r for r in records if r.model == model and r.config == config]


def scorecard(experiments: Sequence[Experiment], *, override: bool = False) -> Scorecard:
    """One scorecard of one or more experiments, such as one per model."""
    manifests = [m for e in experiments for m in e.manifests]
    notes = same_tasks(manifests, override=override)
    if len({m.offline for m in manifests}) > 1:
        raise ValueError("a rehearsal with the stand-in model cannot be put together with live runs")
    if len({(m.tier.name, m.config.name) for m in manifests}) < len(manifests):
        raise ValueError("two experiments hold the same model and configuration: use `compare` for them")
    shared = {f for m in manifests for f in m.changed(manifests[0])}
    other = sorted(shared - {"model_id", "reasoning_effort", "enabled_layers", "orchestration_mode", "skills_sha256"})
    if other:
        notes.append(
            f"The runs differ in more than model and configuration ({', '.join(other)}): differences between them "
            "may come from that."
        )
    if any(m.git_dirty for m in manifests):
        notes.append(
            "The code had changes that were not committed. The commit alone does not identify what ran; "
            "`harness_sha256` does."
        )
    if not all(m.lean for m in manifests):
        notes.append(
            "Lean was not installed: every formal task is `not_evaluated` in every configuration, and none of them "
            "can tell two configurations apart."
        )
    records = [r for e in experiments for r in e.records]
    models = list(dict.fromkeys(m.tier.name for m in manifests))
    configs = {m.config.name: m.config for m in manifests}
    summaries = [
        summarise(_runs(records, m.tier.name, m.config.name), model=m.tier.name, config=m.config.name)
        for m in manifests
    ]
    missing = sum(e.plan.runs - len(e.done()) for e in experiments)
    if missing:
        notes.append(f"{missing} of {sum(e.plan.runs for e in experiments)} planned runs have no scored result yet.")

    comparisons: list[Comparison] = []
    transfers: list[Transfer] = []
    for base, cand in planned(list(configs.values())):
        per_model: dict[str, tuple[list[RunRecord], list[RunRecord]]] = {}
        results: dict[str, Comparison] = {}
        for model in models:
            a, b = _runs(records, model, base.name), _runs(records, model, cand.name)
            if a and b:
                per_model[model] = (a, b)
                results[model] = compare(
                    a, b, model=model, names=(base.name, cand.name), factors=difference(base, cand)
                )
        comparisons += results.values()
        if len(results) > 1:
            transfers.append(transfer(per_model, results))
    for s in summaries:
        idle = [layer for layer in configs[s.config].enabled_layers if s.runs and not s.worked.get(layer)]
        if idle:
            notes.append(
                f"{s.config} on {s.model}: {', '.join(idle)} was on and never ran. This comparison says "
                "nothing about it."
            )
    return Scorecard(
        benchmark=f"{manifests[0].benchmark_version} {manifests[0].benchmark_split} ({manifests[0].benchmark_sha256[:12]})",
        offline=manifests[0].offline,
        notes=notes,
        summaries=summaries,
        pareto={m: sorted(pareto([s for s in summaries if s.model == m])) for m in models},
        comparisons=holm(comparisons),
        transfer=transfers,
        manifests=manifests,
    )


class VersionComparison(BaseModel):
    """The same configurations in two experiments, such as before and after a change of the harness."""

    notes: list[str]
    comparisons: list[Comparison]


def compare_experiments(before: Experiment, after: Experiment, *, override: bool = False) -> VersionComparison:
    """`after` against `before`, for each configuration and model that both hold. When the two hold different models, a
    configuration is compared across them and the model is named as what differs."""
    old, new = before.manifests, after.manifests
    notes = same_tasks([*old, *new], override=override)
    if old[0].offline != new[0].offline:
        raise ValueError("a rehearsal with the stand-in model cannot be compared with live runs")
    pairs = [(a, b) for a in old for b in new if a.config == b.config and a.tier == b.tier]
    if not pairs:
        pairs = [(a, b) for a in old for b in new if a.config == b.config]
    if not pairs:
        raise ValueError("the two experiments have no configuration in common")
    out = []
    for a, b in pairs:
        fields = [f for f in b.changed(a) if f != "benchmark_sha256"]
        factors = [f for f in fields if f not in HARNESS_FIELDS] + (["harness"] if HARNESS_FIELDS & set(fields) else [])
        out.append(
            compare(
                _runs(before.records, a.tier.name, a.config.name),
                _runs(after.records, b.tier.name, b.config.name),
                model=b.tier.name if a.tier == b.tier else f"{a.tier.name} / {b.tier.name}",
                names=(f"{before.folder.name}/{a.config.name}", f"{after.folder.name}/{b.config.name}"),
                factors=factors,
            )
        )
    if any(len(c.factors) > 1 for c in out):
        notes.append("More than one thing differs between some of the compared runs; no single one can be credited.")
    return VersionComparison(notes=notes, comparisons=holm(out))


# -- Markdown ----------------------------------------------------------------------------------------------------------


def _pct(value: float) -> str:
    return f"{100 * value:.0f}%"


def _points(value: float, interval: Interval | None) -> str:
    text = f"{100 * value:+.0f}"
    return f"{text} [{100 * interval.low:+.0f}, {100 * interval.high:+.0f}]" if interval else text


def _signed(value: float, interval: Interval | None, digits: int = 0) -> str:
    text = f"{value:+,.{digits}f}"
    return f"{text} [{interval.low:+,.{digits}f}, {interval.high:+,.{digits}f}]" if interval else text


def _p(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}" if value >= 0.001 else "<0.001"


def _ratio(value: float | None) -> str:
    return "-" if value is None else f"{value:.3g}"


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    return [*lines, *("| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in rows), ""]


def _comparison_rows(comparisons: Sequence[Comparison]) -> list[str]:
    rows = []
    for c in comparisons:
        flags = [
            text
            for on, text in (
                (c.dominated, "dominated"),
                (c.cost_without_gain, "costs more, no gain shown"),
                (len(c.factors) > 1, f"{len(c.factors)} changes at once"),
            )
            if on
        ]
        rows.append(
            [
                c.model,
                f"{c.candidate} vs {c.baseline}",
                f"**{c.verdict}**",
                _points(c.difference, c.interval),
                f"{c.only_candidate} / {c.only_baseline}",
                _p(c.mcnemar_p),
                _p(c.holm_p),
                _signed(c.extra_tokens, c.extra_tokens_interval),
                _signed(c.extra_seconds, c.extra_seconds_interval, 1),
                f"{c.critical_defect_change:+d}",
                f"{c.pairs} ({c.incomplete_pairs} incomplete)",
                "; ".join(flags) or "-",
            ]
        )
    return _table(
        [
            "Model",
            "Comparison",
            "Verdict",
            "Verified pass rate, points [95%]",
            "Tasks won / lost",
            "McNemar p",
            "Holm p",
            "Tokens per run [95%]",
            "Seconds per run [95%]",
            "Critical defects",
            "Pairs",
            "Flags",
        ],
        rows,
    )


READING = (
    f"`win` and `lose` need a bootstrap interval without 0 and an exact McNemar p below {ALPHA}. Everything else is "
    f"`undecided`, which means that this experiment cannot tell, not that the layer does nothing. "
    f"At least {MIN_DISCORDANT} "
    "tasks have to change, all in one direction, before a verdict is possible.",
    "The verdicts look at one comparison at a time. With several comparisons one of them can win by luck: "
    "trust a `win` "
    f"only when `Holm p` is below {ALPHA} too, or when a second experiment repeats it.",
    "Only `verified_pass` counts: the answer agrees with the reference and the verifier could check every claim. "
    "`not_evaluated` and `partially_verified` are not passes and stay in the denominator.",
)


def markdown(card: Scorecard) -> str:
    lines = ["# Ablation scorecard", ""]
    if card.offline:
        lines += [
            "**Rehearsal with a stand-in model. These numbers are not evidence about any real model or layer.**",
            "",
        ]
    lines += [f"Tasks: {card.benchmark}. Memory: off. Verification: on.", "", *(f"- {n}" for n in card.notes)]
    lines += [""] if card.notes else []
    lines += ["## Verdicts", ""]
    lines += _comparison_rows(card.comparisons) if card.comparisons else ["Nothing to compare yet.", ""]
    turn_off = [
        c
        for c in card.comparisons
        if len(c.factors) == 1 and c.factors != ["orchestration_mode"] and c.cost_without_gain
    ]
    if turn_off:
        lines += ["Candidates to turn off by default for that model (they cost more, and no gain was shown):", ""]
        lines += [f"- `{c.factors[0]}` on {c.model} ({c.candidate} vs {c.baseline}: {c.verdict})" for c in turn_off] + [
            ""
        ]
    if card.transfer:
        lines += ["## Transfer across models", ""]
        lines += _table(
            ["Change", "Difference by model, points", "Verdicts", "Sign flip"],
            [
                [
                    f"{t.candidate} vs {t.baseline}",
                    "; ".join(f"{m}: {100 * d:+.0f}" for m, d in t.differences.items()),
                    "; ".join(f"{m}: {v}" for m, v in t.verdicts.items()),
                    t.sign_flip if t.sign_flip == "none" else f"**{t.sign_flip}**",
                ]
                for t in card.transfer
            ],
        )
        lines += [
            "`observed`: the measured signs differ, which noise can cause. `confirmed`: the interval of the difference "
            "between the models excludes 0 as well.",
            "",
        ]
    lines += ["## Configurations", ""]
    lines += _table(
        [
            "Model",
            "Configuration",
            "Verified pass rate",
            "Outcomes",
            "Agrees with reference",
            "Critical defects",
            "Tokens (prompt + completion)",
            "Calls (model / tool)",
            "Seconds",
            "Per 10k tokens",
            "Per second",
            "Pareto",
            "Layers that ran",
            "Runs",
        ],
        [
            [
                s.model,
                s.config,
                _pct(s.verified_accuracy)
                + (
                    f" [{_pct(s.verified_accuracy_ci95.low)}, {_pct(s.verified_accuracy_ci95.high)}]"
                    if s.verified_accuracy_ci95
                    else ""
                ),
                ", ".join(f"{k} {v}" for k, v in sorted(s.outcomes.items())) or "-",
                _pct(s.reference_agreement),
                str(s.critical_defect_count),
                f"{s.mean_tokens:,.0f} ({s.mean_prompt_tokens:,.0f} + {s.mean_completion_tokens:,.0f})"
                + (f", {s.tokens_estimated_runs} estimated" if s.tokens_estimated_runs else ""),
                f"{s.mean_model_calls:.1f} / {s.mean_tool_calls:.1f}",
                f"{s.mean_seconds:.1f}",
                _ratio(s.verified_accuracy_per_10k_tokens),
                _ratio(s.verified_accuracy_per_sec),
                "yes" if s.config in card.pareto.get(s.model, []) else "no",
                ", ".join(f"{layer} {n}/{s.runs}" for layer, n in s.worked.items()) or "-",
                f"{s.runs}" + (f" ({s.infrastructure_failures} cut off)" if s.infrastructure_failures else ""),
            ]
            for s in card.summaries
        ],
    )
    lines += ["## How to read this", "", *(f"- {text}" for text in READING), "", "## Manifests", ""]
    lines += _table(
        ["Model", "Mode", "Layers", "Commit", "Harness", "Budget per run", "Made"],
        [
            [
                m.tier.name,
                m.orchestration_mode,
                ", ".join(m.enabled_layers) or "none",
                m.git_commit[:10] + ("*" if m.git_dirty else ""),
                m.harness_sha256[:12],
                f"{m.max_tokens_budget:,} tokens, {m.max_llm_calls} calls, {m.max_seconds:.0f} s",
                m.timestamp,
            ]
            for m in card.manifests
        ],
    )
    return "\n".join(lines).rstrip() + "\n"


def comparison_markdown(result: VersionComparison) -> str:
    lines = ["# Comparison of two experiments", "", *(f"- {n}" for n in result.notes), ""]
    lines += _comparison_rows(result.comparisons)
    lines += [
        "What differs: "
        + "; ".join(dict.fromkeys(", ".join(c.factors) or "nothing" for c in result.comparisons))
        + ".",
        "",
        *(f"- {text}" for text in READING),
    ]
    return "\n".join(lines).rstrip() + "\n"


def write(card: Scorecard, folder: Path) -> tuple[Path, Path]:
    """scorecard.md and scorecard.json in `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    md, js = folder / "scorecard.md", folder / "scorecard.json"
    md.write_text(markdown(card), encoding="utf-8", newline="\n")
    js.write_text(
        json.dumps(card.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    return md, js


__all__ = [
    "Scorecard",
    "VersionComparison",
    "compare_experiments",
    "comparison_markdown",
    "markdown",
    "planned",
    "same_tasks",
    "scorecard",
    "write",
]
