"""The gate: what passes, what is refused, and that noise or unevaluated answers never look like progress."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest

from tribos.evolve import gate as g
from tribos.evolve.benchmark import Metrics, Scorecard, TaskResult

CONFIG = g.GateConfig()
REPO = Path(__file__).resolve().parents[2]


def result(task: str, outcome: str = "verified", **over: Any) -> TaskResult:
    base: dict[str, Any] = {
        "task_id": task, "engine": "symbolic", "outcome": outcome, "tokens": 1000, "wall_s": 5.0,
        "truth": {"verified": True, "partial": True, "failed": False}.get(outcome),
        "verifier_status": {"verified": "verified", "partial": "checked"}.get(outcome, "not_evaluated")}
    return TaskResult.model_validate({**base, **over})


def card(outcomes: list[str], *, spec: str = "s", **over: Any) -> Scorecard:
    results = [result(f"t{i}", o, **over) for i, o in enumerate(outcomes)]
    return Scorecard(candidate="c", split="regression", spec_fingerprint=spec, suite_fingerprint="x", results=results,
                     metrics=Metrics.of(results))


def metrics(verified: int = 5, *, tokens: int = 1000, wall: float = 5.0, critical: int = 0) -> Metrics:
    outcomes = ["verified"] * verified + ["failed"] * (10 - verified)
    results = [result(f"t{i}", o, tokens=tokens, wall_s=wall) for i, o in enumerate(outcomes)]
    for r in results[10 - critical:]:
        r.critical_defects = 1
    return Metrics.of(results)


# -- honesty -----------------------------------------------------------------------------------------------------------------

def test_a_failure_that_turns_into_an_unevaluated_answer_is_refused() -> None:
    before = card(["verified", "failed", "failed"])
    assert g.honesty_problems(card(["verified", "verified", "failed"]), before) == []
    assert "new: t1" in g.honesty_problems(card(["verified", "not_evaluated", "failed"]), before)[0]


def test_a_pass_without_a_verified_report_is_refused() -> None:
    before = card(["failed", "failed"])
    for forged in ({"verifier_status": "not_evaluated"}, {"truth": None}, {"critical_defects": 1}):
        after = card(["verified", "failed"])
        after.results[0] = result("t0", "verified", **forged)
        after.metrics = Metrics.of(after.results)
        assert any("t0 counts as verified" in p for p in g.honesty_problems(after, before)), forged


def test_forged_metrics_and_other_settings_are_refused() -> None:
    before, after = card(["failed", "failed"]), card(["failed", "failed"])
    after.metrics = metrics(10)
    assert "do not follow" in g.honesty_problems(after, before)[0]
    assert "pinned settings" in g.honesty_problems(card(["verified", "verified"], spec="other"), before)[0]


# -- regression ----------------------------------------------------------------------------------------------------------------

def test_the_verified_rate_may_not_fall_and_critical_defects_may_not_grow() -> None:
    assert g.regression_problems(metrics(5), metrics(5), CONFIG, "p") == []
    assert "verified pass rate" in g.regression_problems(metrics(4), metrics(5), CONFIG, "p")[0]
    assert "critical defects" in g.regression_problems(metrics(6, critical=1), metrics(5), CONFIG, "p")[0]
    tolerant = g.GateConfig(regression_tolerance=0.1)
    assert g.regression_problems(metrics(4), metrics(5), tolerant, "p") == []
    assert g.regression_problems(metrics(3), metrics(5), tolerant, "p")


# -- pareto ----------------------------------------------------------------------------------------------------------------------

def runs(verified: int = 5, *, n: int = 20, tokens: Any = 1000, wall: float = 5.0, critical: int = 0,
         repeats: int = 1) -> list[TaskResult]:
    """`verified` of `n` tasks pass, always the first ones; the last `critical` ones have a critical defect."""
    return [result(f"t{i:02}", "verified" if i < verified else "failed", repeat=r, wall_s=wall,
                   tokens=tokens(i) if callable(tokens) else tokens, critical_defects=int(i >= n - critical))
            for i in range(n) for r in range(repeats)]


def problems(candidate: list[TaskResult], parent: list[TaskResult], **others: list[TaskResult]) -> list[str]:
    members = {"parent": Metrics.of(parent), **{k: Metrics.of(v) for k, v in others.items()}}
    return g.pareto_problems(candidate, parent, members, CONFIG)


@pytest.mark.parametrize(("candidate", "accepted"), [
    (runs(11), True),  # six tasks more, none lost: the least that can be told from chance
    (runs(10), False),
    (runs(6), False),  # one task more
    (runs(11, tokens=2000, wall=50), True),  # more verified answers are worth their price
    (runs(11, critical=1), False),
    (runs(5, tokens=800), True),
    (runs(6, tokens=800), True),  # the tokens are decided, and nothing is worse
    (runs(5, tokens=990), False),  # noise
    (runs(5, tokens=lambda i: 800 if i < 11 else 2500), False),  # the median fell, the mean difference is open
    (runs(5, tokens=800, wall=9), False),
    (runs(5, wall=1), False),  # a faster run alone proves nothing
    (runs(4, tokens=100), False),
    (runs(5), False),
])
def test_what_counts_as_an_improvement(candidate: list[TaskResult], accepted: bool) -> None:
    assert (problems(candidate, runs(5)) == []) is accepted


def test_one_task_more_is_refused_as_undecided() -> None:
    (reason,) = problems(runs(6), runs(5))
    assert reason.startswith("undecided: the gain on verified_pass_rate is within chance")
    assert "1 gained, 0 lost" in reason and "McNemar p = 1" in reason


def test_a_gain_that_loses_other_tasks_is_judged_by_both() -> None:
    """Nine tasks gained and three lost: +6 of 20, the same sum as six gained and none lost, and yet undecided."""
    parent = runs(8)
    swapped = [r.model_copy(update={"outcome": "verified" if 3 <= int(r.task_id[1:]) < 17 else "failed"}) for r in parent]
    assert Metrics.of(swapped).verified_pass_rate == pytest.approx(Metrics.of(parent).verified_pass_rate + 0.3)
    (reason,) = problems(swapped, parent)
    assert "9 gained, 3 lost" in reason


def test_repeats_of_one_task_are_not_counted_as_more_tasks() -> None:
    """Two tasks gained in all of nine repeats are 18 better runs, but still two tasks."""
    assert "2 gained, 0 lost" in problems(runs(7, repeats=9), runs(5, repeats=9))[0]
    assert problems(runs(11, repeats=9), runs(5, repeats=9)) == []


def test_fewer_critical_defects_have_to_be_decided_as_well() -> None:
    assert "critical_defect_rate is within chance" in problems(runs(5, critical=1), runs(5, critical=3))[0]
    assert problems(runs(5), runs(5, critical=6)) == []


def test_only_the_same_tasks_and_repeats_can_be_compared() -> None:
    with pytest.raises(ValueError, match="same tasks and repeats"):
        g.evidence(runs(5), runs(5, repeats=2))


def test_a_candidate_that_another_member_beats_throughout_is_refused() -> None:
    best = runs(13, tokens=900)
    assert problems(runs(11), runs(5), best=best) == ["best is better throughout"]
    assert problems(runs(11, tokens=500), runs(5), best=best) == []


def test_unreported_tokens_never_look_cheap() -> None:
    unknown = metrics(5).model_copy(update={"median_tokens": None})
    assert g.compare(unknown, metrics(5), CONFIG)["median_tokens"] == -1
    assert g.compare(unknown, unknown, CONFIG)["median_tokens"] == 0
    assert g.evidence(runs(5, tokens=None), runs(5)).tokens is None


# -- offline CI ------------------------------------------------------------------------------------------------------------------

def test_only_what_is_worse_than_the_baseline_counts() -> None:
    base = g.CiReport(scope="fast", failed_tests=["a::x"], passed=10)
    assert g.CiReport(scope="fast", failed_tests=["a::x"], passed=10).problems(base) == []
    assert g.CiReport(scope="fast", failed_tests=["a::x", "b::y"], passed=9).problems(base) == ["b::y failed"]
    assert "only 8 tests" in g.CiReport(scope="fast", failed_tests=["a::x"], passed=8).problems(base)[0]
    assert "mypy failed" in g.CiReport(scope="fast", broken={"mypy": "boom"}, passed=10).problems(base)[0]
    assert g.CiReport(scope="fast", failed_tests=["a::x"]).problems(None) == ["a::x failed"]


def test_pytest_output_is_read_and_a_crash_is_not_a_pass() -> None:
    out = "..F\nFAILED tests/a.py::t[x y] - assert 1\nERROR tests/b.py::u\n1 failed, 2 passed, 1 error in 0.10s"
    assert g.parse_pytest(1, out) == (["tests/a.py::t[x y]", "tests/b.py::u"], 2, None)
    assert g.parse_pytest(0, "12 passed, 1 skipped in 3s") == ([], 12, None)
    late = "===== 12 passed, 1 warning in 200.11s (0:03:20) =====\nException ignored in: 3 failed to close"
    assert g.parse_pytest(0, late) == ([], 12, None)
    for code, text in ((3, "INTERNALERROR"), (1, ""), (0, ""), (3221225477, "...."), (5, "no tests ran"), (124, "no result within 1 s")):
        assert g.parse_pytest(code, text)[2], code


def test_ci_gets_no_keys_and_no_operator_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("META_API_KEY", "GITHUB_TOKEN", "TRIBOS_LLM_MODEL", "PYTEST_ADDOPTS", "GIT_DIR"):
        monkeypatch.setenv(name, "x")
    env = g.ci_env(tmp_path)
    assert not {"META_API_KEY", "GITHUB_TOKEN", "TRIBOS_LLM_MODEL", "PYTEST_ADDOPTS", "GIT_DIR"} & set(env)
    assert env["PYTHONPATH"] == str(tmp_path)


def test_the_static_checks_are_those_of_the_workflow(tmp_path: Path) -> None:
    checks = g.static_checks(REPO, tmp_path)
    assert set(checks) == {"ruff", "mypy", "bandit", "settings reference"}
    assert "tribos/evolve" in checks["mypy"] and "tribos/verify/formal/runner.py" in checks["mypy"]
    assert all((REPO / f).is_file() for f in g.FAST_TESTS)


def test_offline_ci_reruns_a_failure_alone_and_reports_what_fails_twice(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "tests").mkdir()
    for name in "abc":
        (tmp_path / "tests" / f"test_{name}.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(g, "static_checks", lambda *_: {"ruff": ["ruff"], "mypy": ["mypy"]})
    calls: list[list[str]] = []

    def fake(cmd: list[str], **_: Any) -> Any:
        calls.append(cmd)
        done = lambda code, out: subprocess.CompletedProcess(cmd, code, out, "")  # noqa: E731
        if cmd == ["mypy"]:
            return done(1, "error: bad type")
        if "pytest" not in cmd:
            return done(0, "")
        if "flaky" in " ".join(cmd):  # the second run, by test id
            return done(1, "FAILED tests/test_a.py::broken\n1 failed, 1 passed in 1s")
        if "tests/test_a.py" in cmd:
            return done(1, "FAILED tests/test_a.py::broken\nFAILED tests/test_a.py::flaky\n2 failed, 3 passed in 1s")
        return done(0, "4 passed in 1s")

    monkeypatch.setattr(g.subprocess, "run", fake)
    report = g.offline_ci(tmp_path, "full", workers=2)
    assert report.failed_tests == ["tests/test_a.py::broken"] and report.recovered_tests == ["tests/test_a.py::flaky"]
    assert report.passed == 8 and list(report.broken) == ["mypy"]
    assert all("no:cacheprovider" in c for c in calls if "pytest" in c)


def test_a_pytest_process_that_dies_is_run_again_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(g, "static_checks", lambda *_: {})
    for answers, broken in (([(3221225477, "..."), (0, "4 passed in 1s")], False),
                            ([(3221225477, "..."), (3221225477, "...")], True)):
        queue = list(answers)
        monkeypatch.setattr(g, "_pytest", lambda *_, queue=queue: queue.pop(0))
        report = g.offline_ci(tmp_path, "full", workers=1)
        assert bool(report.broken) is broken and bool(report.recovered_parts) is not broken
        assert report.passed == (0 if broken else 4)
