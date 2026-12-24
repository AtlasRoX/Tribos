"""
Paired statistics for a few dozen tasks.

Two configurations are compared on the same tasks and the same repeats. Nothing here uses a normal approximation: with
36 tasks its intervals are too narrow.

- `difference`: the mean over tasks of (pass rate with B - pass rate with A). Every task weighs the same.
- `interval`: a 95% percentile bootstrap interval. Tasks are drawn again with replacement; with more than one repeat the
  repeats are drawn again within each drawn task, always the same repeats for A and for B.
- `mcnemar_p`: the exact two-sided McNemar test (binomial). It needs one pair per task, because repeats of a task are
  not independent. With repeats a task counts as passed when more than half of its repeats passed; a tie is not a pass.
- verdict: `win` or `lose` only when the interval excludes 0 *and* McNemar gives p < 0.05, in the same direction;
  otherwise `undecided`. Of two readings of "significant" this is the stricter. The bootstrap alone is too sure of
  itself when only a few tasks differ. At least 6 tasks must change, all in one direction, for any verdict.
- `holm_p`: the McNemar p-value adjusted for the number of comparisons made for one model (Holm). The verdict is about
  one comparison by itself; with several, a `win` whose `holm_p` is not below 0.05 may be the luck of many tries.

A pair is complete when both sides have a scored run of the same task and repeat. Incomplete pairs are left out of the
numbers and are counted in the result.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from ...evals.benchmark_stats import mcnemar_exact, wilson
from .runner import RunRecord

Verdict = Literal["win", "lose", "undecided"]
ALPHA = 0.05
RESAMPLES = 10_000
SEED = 20261223
MIN_DISCORDANT = 6  # 2 * 0.5**6 = 0.03, 2 * 0.5**5 = 0.06


class Interval(BaseModel):
    low: float
    high: float

    @property
    def sign(self) -> int:
        """1 above zero, -1 below zero, 0 when zero is inside or on the edge."""
        return 1 if self.low > 0 else -1 if self.high < 0 else 0


class ConfigSummary(BaseModel):
    """One configuration by itself. Runs that were not evaluated stay in the denominator."""

    model_config = ConfigDict(protected_namespaces=())

    model: str
    config: str
    runs: int
    tasks: int
    verified_accuracy: float  # mean over tasks
    verified_accuracy_ci95: Interval | None  # Wilson, one run per task only
    outcomes: dict[str, int]
    reference_agreement: float  # answers that agree with the reference, verified or not; not a pass rate
    critical_defect_count: int
    infrastructure_failures: int
    mean_tokens: float
    mean_prompt_tokens: float
    mean_completion_tokens: float
    mean_model_calls: float
    mean_tool_calls: float
    mean_seconds: float
    verified_accuracy_per_10k_tokens: float | None
    verified_accuracy_per_sec: float | None
    limits_reached: int
    tokens_estimated_runs: int
    worked: dict[str, int]  # layer -> runs in which its main phase ran; that phase may still have found nothing to do


class Comparison(BaseModel):
    """B against A, for one model."""

    model_config = ConfigDict(protected_namespaces=())

    model: str
    baseline: str
    candidate: str
    factors: list[str]  # what differs; more than one means that no single layer can be credited
    tasks: int
    pairs: int
    incomplete_pairs: int
    unmatched_tasks: list[str]
    baseline_accuracy: float
    candidate_accuracy: float
    difference: float
    interval: Interval | None
    only_candidate: int  # tasks passed by the candidate alone
    only_baseline: int
    mcnemar_p: float | None
    holm_p: float | None = None
    verdict: Verdict
    critical_defect_change: int
    extra_tokens: float
    extra_tokens_interval: Interval | None
    extra_seconds: float
    extra_seconds_interval: Interval | None
    dominated: bool  # no better in accuracy, tokens and time, and worse in at least one
    cost_without_gain: bool  # costs measurably more and is not shown to pass more


class Transfer(BaseModel):
    """The same change on two models."""

    baseline: str
    candidate: str
    factors: list[str]
    differences: dict[str, float]
    verdicts: dict[str, Verdict]
    sign_flip: Literal["none", "observed", "confirmed"]
    interaction: dict[str, Interval]  # "model A - model B": 95% interval of the difference of the two differences


def pass_grid(records: Iterable[RunRecord]) -> dict[str, dict[int, RunRecord]]:
    """The scored runs by task and repeat."""
    grid: dict[str, dict[int, RunRecord]] = {}
    for r in records:
        if r.scored:
            row = grid.setdefault(r.task_id, {})
            if r.repeat in row:
                raise ValueError(f"{r.model} {r.config} {r.task_id} #{r.repeat} was scored twice")
            row[r.repeat] = r
    return grid


@dataclass
class Paired:
    """The complete pairs of two configurations. Arrays by task: one column per matched repeat."""

    tasks: list[str]
    a: list[list[RunRecord]]
    b: list[list[RunRecord]]
    incomplete: int
    unmatched: list[str]

    @classmethod
    def of(cls, baseline: Iterable[RunRecord], candidate: Iterable[RunRecord]) -> Paired:
        base, cand = list(baseline), list(candidate)
        # Every (task, repeat) that either side attempted, also those the model service cut off.
        attempted = {(r.task_id, r.repeat) for r in (*base, *cand)}
        a, b = pass_grid(base), pass_grid(cand)
        tasks, left, right = [], [], []
        complete = 0
        for task in sorted({t for t, _ in attempted}):
            repeats = sorted(set(a.get(task, {})) & set(b.get(task, {})))
            if repeats:
                tasks.append(task)
                left.append([a[task][i] for i in repeats])
                right.append([b[task][i] for i in repeats])
                complete += len(repeats)
        return cls(tasks, left, right, len(attempted) - complete, sorted({t for t, _ in attempted} - set(tasks)))

    def deltas(self, what: Literal["passed", "total_tokens", "wall_clock_sec"]) -> list[np.ndarray]:
        return [
            np.array([float(getattr(y, what)) - float(getattr(x, what)) for x, y in zip(xs, ys, strict=True)])
            for xs, ys in zip(self.a, self.b, strict=True)
        ]


def _resample(deltas: Sequence[np.ndarray], rng: np.random.Generator, resamples: int) -> np.ndarray:
    """Bootstrap means over tasks, and over the repeats within each drawn task."""
    n = len(deltas)
    if all(len(d) == 1 for d in deltas):
        values = np.array([d[0] for d in deltas])
        out: np.ndarray = values[rng.integers(0, n, size=(resamples, n))].mean(axis=1)
        return out
    width = max(len(d) for d in deltas)
    counts = np.array([len(d) for d in deltas])
    table = np.zeros((n, width))
    for i, d in enumerate(deltas):
        table[i, : len(d)] = d
    means = np.empty(resamples)
    for start in range(0, resamples, 1000):  # in blocks, to keep the memory small
        size = min(1000, resamples - start)
        drawn = rng.integers(0, n, size=(size, n))
        c = counts[drawn]
        column = (rng.random((size, n, width)) * c[..., None]).astype(int)
        values = np.take_along_axis(table[drawn], column, axis=2)
        used = np.arange(width) < c[..., None]
        means[start : start + size] = ((values * used).sum(axis=2) / c).mean(axis=1)
    return means


def _quantiles(means: np.ndarray) -> Interval:
    low, high = np.quantile(means, [ALPHA / 2, 1 - ALPHA / 2])
    # Resampled means of equal numbers differ in their last digits; an interval must not exclude 0 because of that.
    return Interval(low=round(float(low), 12), high=round(float(high), 12))


def bootstrap_interval(
    deltas: Sequence[np.ndarray], *, resamples: int = RESAMPLES, seed: int = SEED
) -> Interval | None:
    """95% interval of the mean task difference; None for fewer than two tasks, where there is nothing to resample."""
    return _quantiles(_resample(deltas, np.random.default_rng(seed), resamples)) if len(deltas) > 1 else None


def majority(passes: Sequence[bool]) -> bool:
    return 2 * sum(passes) > len(passes)


def verdict(interval: Interval | None, only_candidate: int, only_baseline: int, p: float | None) -> Verdict:
    if interval is None or p is None or p >= ALPHA:
        return "undecided"
    direction = (only_candidate > only_baseline) - (only_candidate < only_baseline)
    if interval.sign == 0 or interval.sign != direction:
        return "undecided"
    return "win" if direction > 0 else "lose"


class Decision(BaseModel):
    """Whether the passes of B differ from the passes of A on the same tasks, by both tests."""

    tasks: int
    difference: float
    interval: Interval | None
    only_candidate: int  # tasks passed by the candidate alone
    only_baseline: int
    mcnemar_p: float | None
    verdict: Verdict

    @property
    def text(self) -> str:
        span = "no interval" if self.interval is None else f"95% interval {self.interval.low:+.3f} to {self.interval.high:+.3f}"
        p = "no p-value" if self.mcnemar_p is None else f"McNemar p = {self.mcnemar_p:.3g}"
        return (
            f"{self.difference:+.3f} over {self.tasks} tasks ({self.only_candidate} gained, {self.only_baseline} lost; "
            f"{span}; {p})"
        )


def decide(
    pairs: Sequence[tuple[Sequence[bool], Sequence[bool]]], *, resamples: int = RESAMPLES, seed: int = SEED
) -> Decision:
    """The paired verdict on passes. One entry per task: the passes of A and of B in the same repeats, in order."""
    deltas = [np.array([float(y) - float(x) for x, y in zip(a, b, strict=True)]) for a, b in pairs]
    votes = [(majority(a), majority(b)) for a, b in pairs]
    only_a, only_b = sum(x and not y for x, y in votes), sum(y and not x for x, y in votes)
    p = mcnemar_exact(only_a, only_b) if votes else None
    interval = bootstrap_interval(deltas, resamples=resamples, seed=seed)
    return Decision(
        tasks=len(pairs),
        difference=_mean([float(d.mean()) for d in deltas]),
        interval=interval,
        only_candidate=only_b,
        only_baseline=only_a,
        mcnemar_p=p,
        verdict=verdict(interval, only_b, only_a, p),
    )


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if len(values) else 0.0


def compare(
    baseline: Sequence[RunRecord],
    candidate: Sequence[RunRecord],
    *,
    model: str,
    names: tuple[str, str],
    factors: Sequence[str],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> Comparison:
    """The candidate against the baseline on their complete pairs."""
    pairs = Paired.of(baseline, candidate)
    tokens, seconds = pairs.deltas("total_tokens"), pairs.deltas("wall_clock_sec")
    passes = [([r.passed for r in x], [r.passed for r in y]) for x, y in zip(pairs.a, pairs.b, strict=True)]
    decided = decide(passes, resamples=resamples, seed=seed)
    more_tokens = bootstrap_interval(tokens, resamples=resamples, seed=seed)
    more_seconds = bootstrap_interval(seconds, resamples=resamples, seed=seed)
    d, dt, ds = decided.difference, *(_mean([float(x.mean()) for x in xs]) for xs in (tokens, seconds))
    costs = any(i is not None and i.sign > 0 for i in (more_tokens, more_seconds))
    return Comparison(
        model=model,
        baseline=names[0],
        candidate=names[1],
        factors=list(factors),
        tasks=len(pairs.tasks),
        pairs=sum(len(x) for x in pairs.a),
        incomplete_pairs=pairs.incomplete,
        unmatched_tasks=pairs.unmatched,
        baseline_accuracy=_mean([_mean([r.passed for r in x]) for x in pairs.a]),
        candidate_accuracy=_mean([_mean([r.passed for r in y]) for y in pairs.b]),
        difference=d,
        interval=decided.interval,
        only_candidate=decided.only_candidate,
        only_baseline=decided.only_baseline,
        mcnemar_p=decided.mcnemar_p,
        verdict=decided.verdict,
        critical_defect_change=sum(r.critical_defect_count for y in pairs.b for r in y)
        - sum(r.critical_defect_count for x in pairs.a for r in x),
        extra_tokens=dt,
        extra_tokens_interval=more_tokens,
        extra_seconds=ds,
        extra_seconds_interval=more_seconds,
        dominated=bool(pairs.tasks) and d <= 0 and dt >= 0 and ds >= 0 and (d < 0 or dt > 0 or ds > 0),
        cost_without_gain=bool(pairs.tasks) and costs and decided.verdict != "win",
    )


def holm(comparisons: Sequence[Comparison]) -> list[Comparison]:
    """The comparisons with Holm's step-down adjusted p-values: one family is every comparison made for one model."""
    out = list(comparisons)
    for model in dict.fromkeys(c.model for c in out):
        family = sorted(
            (i for i, c in enumerate(out) if c.model == model and c.mcnemar_p is not None),
            key=lambda i: out[i].mcnemar_p or 0.0,
        )
        worst = 0.0
        for rank, i in enumerate(family):
            worst = max(worst, min(1.0, (len(family) - rank) * (out[i].mcnemar_p or 0.0)))
            out[i] = out[i].model_copy(update={"holm_p": worst})
    return out


def summarise(records: Sequence[RunRecord], *, model: str, config: str) -> ConfigSummary:
    grid = pass_grid(records)
    runs = [r for row in grid.values() for r in row.values()]
    accuracy = _mean([_mean([r.passed for r in row.values()]) for row in grid.values()])
    single = bool(runs) and all(len(row) == 1 for row in grid.values())
    ci = wilson(sum(r.passed for r in runs), len(runs)) if single else None
    tokens, seconds = _mean([r.total_tokens for r in runs]), _mean([r.wall_clock_sec for r in runs])
    outcomes: dict[str, int] = {}
    worked: dict[str, int] = {}
    for r in runs:
        outcomes[r.outcome] = outcomes.get(r.outcome, 0) + 1
        for layer in r.layers_that_worked:
            worked[layer] = worked.get(layer, 0) + 1
    return ConfigSummary(
        model=model,
        config=config,
        runs=len(runs),
        tasks=len(grid),
        verified_accuracy=accuracy,
        verified_accuracy_ci95=Interval(low=ci[0], high=ci[1]) if ci else None,
        outcomes=outcomes,
        reference_agreement=_mean([r.agrees_with_reference is True for r in runs]),
        critical_defect_count=sum(r.critical_defect_count for r in runs),
        infrastructure_failures=sum(not r.scored for r in records),
        mean_tokens=tokens,
        mean_prompt_tokens=_mean([r.prompt_tokens for r in runs]),
        mean_completion_tokens=_mean([r.completion_tokens for r in runs]),
        mean_model_calls=_mean([r.model_calls for r in runs]),
        mean_tool_calls=_mean([r.tool_calls for r in runs]),
        mean_seconds=seconds,
        verified_accuracy_per_10k_tokens=accuracy / (tokens / 10_000) if tokens else None,
        verified_accuracy_per_sec=accuracy / seconds if seconds else None,
        limits_reached=sum(bool(r.limit_reached) for r in runs),
        tokens_estimated_runs=sum(r.tokens_estimated for r in runs),
        worked=worked,
    )


def pareto(summaries: Sequence[ConfigSummary]) -> set[str]:
    """The configurations of one model that no other beats in accuracy, tokens and time together."""

    def point(s: ConfigSummary) -> tuple[float, float, float]:
        return (s.verified_accuracy, -s.mean_tokens, -s.mean_seconds)

    return {
        s.config
        for s in summaries
        if s.runs
        and not any(
            o.runs and point(o) != point(s) and all(x >= y for x, y in zip(point(o), point(s), strict=True))
            for o in summaries
        )
    }


def transfer(
    by_model: Mapping[str, tuple[Sequence[RunRecord], Sequence[RunRecord]]],
    comparisons: dict[str, Comparison],
    *,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> Transfer:
    """Whether a change helps one model and hurts another. `observed`: the measured differences have opposite signs,
    which noise alone does easily; `confirmed`: the interval of the difference between the two differences excludes 0 as
    well. The same tasks are drawn for both models; repeats enter as their mean."""
    first = next(iter(comparisons.values()))
    models = list(by_model)
    flip: Literal["none", "observed", "confirmed"] = "none"
    interaction: dict[str, Interval] = {}
    deltas = {}
    for model, (a, b) in by_model.items():
        paired = Paired.of(a, b)
        deltas[model] = dict(zip(paired.tasks, paired.deltas("passed"), strict=True))
    for i, m1 in enumerate(models):
        for m2 in models[i + 1 :]:
            shared = sorted(set(deltas[m1]) & set(deltas[m2]))
            if len(shared) < 2:
                continue
            means = np.array([deltas[m1][t].mean() - deltas[m2][t].mean() for t in shared])
            between = bootstrap_interval([np.array([x]) for x in means], resamples=resamples, seed=seed)
            assert between is not None
            interaction[f"{m1} - {m2}"] = between
            if comparisons[m1].difference * comparisons[m2].difference < 0:
                flip = "confirmed" if between.sign or flip == "confirmed" else "observed"
    return Transfer(
        baseline=first.baseline,
        candidate=first.candidate,
        factors=first.factors,
        differences={m: c.difference for m, c in comparisons.items()},
        verdicts={m: c.verdict for m, c in comparisons.items()},
        sign_flip=flip,
        interaction=interaction,
    )


__all__ = [
    "ALPHA",
    "MIN_DISCORDANT",
    "Comparison",
    "ConfigSummary",
    "Interval",
    "Paired",
    "Transfer",
    "Verdict",
    "bootstrap_interval",
    "compare",
    "holm",
    "pareto",
    "summarise",
    "transfer",
    "verdict",
]
