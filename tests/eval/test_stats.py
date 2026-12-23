"""The paired statistics: exact values, fixed seeds, and verdicts that need two tests to agree."""

from __future__ import annotations

from math import comb

import numpy as np
import pytest
from scipy.stats import binomtest

from tribos.eval.ablation.stats import (
    MIN_DISCORDANT,
    Interval,
    Paired,
    bootstrap_interval,
    compare,
    holm,
    pareto,
    summarise,
    transfer,
    verdict,
)
from tribos.evals.benchmark_stats import mcnemar_exact

from .fakes import record


def runs(
    passes: str, config: str = "core", *, model: str = "a", repeat: int = 0, tokens: int = 1000, seconds: float = 1.0
):
    """One run per character: 1 passed, 0 failed, x cut off by the service, - never made."""
    return [
        record(
            f"t{i:02}",
            ch == "1",
            config=config,
            model=model,
            repeat=repeat,
            tokens=tokens,
            seconds=seconds,
            **({"outcome": "infrastructure"} if ch == "x" else {}),
        )
        for i, ch in enumerate(passes)
        if ch != "-"
    ]


def against(a: str, b: str, **kw):
    return compare(runs(a), runs(b, "core+gaps", **kw), model="a", names=("core", "core+gaps"), factors=["gaps"])


@pytest.mark.parametrize("b,c", [(0, 0), (0, 5), (0, 6), (3, 11), (7, 7), (12, 2)])
def test_mcnemar_is_the_exact_binomial_test(b, c):
    expected = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    assert mcnemar_exact(b, c) == pytest.approx(expected)
    if b + c and b != c:
        assert expected == pytest.approx(2 * sum(comb(b + c, k) for k in range(min(b, c) + 1)) / 2 ** (b + c))


def test_the_bootstrap_repeats_itself_and_covers_the_mean():
    deltas = [np.array([d]) for d in np.random.default_rng(5).normal(0.3, 1, 10)]
    first = bootstrap_interval(deltas)
    assert first == bootstrap_interval(deltas) != bootstrap_interval(deltas, seed=1)
    assert first.low < np.mean(deltas) < first.high
    assert bootstrap_interval(deltas[:1]) is None


def test_the_bootstrap_of_a_mean_is_close_to_the_known_spread():
    values = np.random.default_rng(3).normal(5, 2, 400)
    got = bootstrap_interval([np.array([v]) for v in values])
    half = 1.96 * values.std() / 20
    assert got.low == pytest.approx(values.mean() - half, abs=0.05) and got.high == pytest.approx(
        values.mean() + half, abs=0.05
    )


def test_repeats_that_disagree_widen_the_interval():
    """Repeats are drawn within a task: equal task means with noisy repeats are less certain than with steady ones."""
    steady = bootstrap_interval([np.full(4, 0.5) for _ in range(12)])
    noisy = bootstrap_interval([np.array([0.0, 0, 1, 1]) for _ in range(12)])
    assert (steady.low, steady.high) == (0.5, 0.5)
    assert noisy.low < 0.45 and noisy.high > 0.55


def test_tasks_with_different_numbers_of_repeats_weigh_the_same():
    result = compare(
        [*runs("0"), *runs("-0"), *runs("-0", repeat=1), *runs("-0", repeat=2)],
        [*runs("1", "b"), *runs("-0", "b"), *runs("-0", "b", repeat=1), *runs("-0", "b", repeat=2)],
        model="a",
        names=("core", "b"),
        factors=["gaps"],
    )
    assert result.difference == 0.5 and result.pairs == 4 and result.tasks == 2


# -- verdicts ----------------------------------------------------------------------------------------------------------


def test_a_verdict_needs_the_interval_and_the_exact_test():
    above, across = Interval(low=0.1, high=0.4), Interval(low=-0.1, high=0.4)
    assert verdict(above, 8, 0, 0.01) == "win"
    assert verdict(Interval(low=-0.4, high=-0.1), 0, 8, 0.01) == "lose"
    assert (
        verdict(across, 8, 0, 0.01)
        == verdict(above, 8, 0, 0.06)
        == verdict(None, 8, 0, 0.01)
        == verdict(above, 0, 8, 0.01)
        == "undecided"
    )


def test_six_tasks_have_to_change():
    assert MIN_DISCORDANT == 6
    five, six = against("0" * 36, "1" * 5 + "0" * 31), against("0" * 36, "1" * 6 + "0" * 30)
    assert (
        five.interval.low > 0 and five.mcnemar_p > 0.05 and five.verdict == "undecided"
    )  # the bootstrap alone is too sure
    assert six.mcnemar_p == pytest.approx(0.03125) and six.verdict == "win"
    assert against("1" * 6 + "0" * 30, "0" * 36).verdict == "lose"


def test_no_change_is_undecided_and_not_a_loss():
    same = against("10" * 10, "10" * 10)
    assert (same.verdict, same.difference, same.mcnemar_p) == ("undecided", 0, 1.0)


def test_a_layer_that_costs_more_without_a_gain_is_named():
    result = against("10" * 10, "10" * 10, tokens=1500)
    assert result.extra_tokens == 500 and result.dominated and result.cost_without_gain
    assert not against("0" * 10, "1" * 10, tokens=1500).cost_without_gain
    assert not against("10" * 10, "10" * 10).dominated  # equal in everything


def test_incomplete_pairs_are_left_out_and_counted():
    result = against("111x1-", "0001x1")
    assert (result.pairs, result.incomplete_pairs, result.unmatched_tasks) == (3, 3, ["t03", "t04", "t05"])
    assert result.difference == -1.0


def test_a_run_scored_twice_is_an_error():
    with pytest.raises(ValueError, match="scored twice"):
        Paired.of([*runs("1"), *runs("1")], runs("1", "b"))


def test_nothing_in_common_is_no_verdict():
    result = against("1-", "-1")
    assert (result.tasks, result.interval, result.mcnemar_p, result.verdict) == (0, None, None, "undecided")


def test_a_tie_between_repeats_is_not_a_pass():
    result = compare(
        [*runs("0"), *runs("0", repeat=1)],
        [*runs("1", "b"), *runs("0", "b", repeat=1)],
        model="a",
        names=("core", "b"),
        factors=[],
    )
    assert (result.only_candidate, result.difference) == (0, 0.5)


def test_holm_takes_the_number_of_comparisons_into_account():
    one = against("0" * 36, "1" * 6 + "0" * 30)
    none = against("0" * 36, "0" * 36)
    adjusted = holm([none, one, one.model_copy(update={"model": "another"})])
    assert adjusted[1].mcnemar_p == pytest.approx(0.03125) and adjusted[1].holm_p == pytest.approx(0.0625)
    assert adjusted[1].verdict == "win"  # the verdict is about the one comparison; the report shows both
    assert adjusted[0].holm_p == 1.0 and adjusted[2].holm_p == pytest.approx(0.03125)  # another model, another family


# -- one configuration -------------------------------------------------------------------------------------------------


def test_everything_that_did_not_pass_stays_in_the_denominator():
    rows = [
        record("a"),
        record("b", outcome="not_evaluated"),
        record("c", outcome="partially_verified", agrees_with_reference=True),
        record("d", False),
        record("e", outcome="infrastructure"),
    ]
    s = summarise(rows, model="a", config="core")
    assert (s.verified_accuracy, s.runs, s.infrastructure_failures) == (0.25, 4, 1)
    assert s.verified_accuracy_per_10k_tokens == pytest.approx(2.5) and s.verified_accuracy_per_sec == pytest.approx(
        0.25
    )
    assert s.reference_agreement == 0.25 and s.verified_accuracy_ci95.low < 0.25 < s.verified_accuracy_ci95.high


def test_repeats_get_no_interval_that_treats_them_as_independent():
    assert summarise([*runs("10"), *runs("10", repeat=1)], model="a", config="core").verified_accuracy_ci95 is None


def test_no_runs_give_no_ratio():
    s = summarise([], model="a", config="core")
    assert (s.runs, s.verified_accuracy_per_10k_tokens, s.verified_accuracy_per_sec) == (0, None, None)


def test_the_pareto_set():
    def point(config, passes, tokens, seconds):
        return summarise(runs(passes, config, tokens=tokens, seconds=seconds), model="a", config=config)

    rows = [
        point("cheap", "1000", 100, 1),
        point("good", "1110", 900, 5),
        point("waste", "1100", 950, 6),
        point("twin", "1110", 900, 5),
        summarise([], model="a", config="empty"),
    ]
    assert pareto(rows) == {"cheap", "good", "twin"}


# -- two models --------------------------------------------------------------------------------------------------------


def _transfer(a: tuple[str, str], b: tuple[str, str]):
    sides = {m: (runs(x, model=m), runs(y, "core+gaps", model=m)) for m, (x, y) in {"a": a, "b": b}.items()}
    results = {m: compare(x, y, model=m, names=("core", "core+gaps"), factors=["gaps"]) for m, (x, y) in sides.items()}
    return transfer(sides, results)


def test_a_layer_that_helps_one_model_and_hurts_the_other():
    flip = _transfer(("0" * 20, "1" * 10 + "0" * 10), ("1" * 20, "0" * 10 + "1" * 10))
    assert (
        flip.sign_flip == "confirmed"
        and flip.differences == {"a": 0.5, "b": -0.5}
        and flip.verdicts == {"a": "win", "b": "lose"}
    )
    assert flip.interaction["a - b"].low > 0


def test_a_flip_of_one_task_each_is_only_observed():
    assert _transfer(("0" * 20, "1" + "0" * 19), ("1" * 20, "1" * 19 + "0")).sign_flip == "observed"


def test_the_same_direction_is_no_flip():
    assert _transfer(("0" * 20, "1" * 10 + "0" * 10), ("0" * 20, "1" * 2 + "0" * 18)).sign_flip == "none"
