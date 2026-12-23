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

@pytest.mark.parametrize(("candidate", "accepted"), [
    (metrics(6), True),
    (metrics(6, tokens=2000, wall=50), True),  # more verified answers are worth their price
    (metrics(6, critical=1), False),
    (metrics(5, tokens=800), True),
    (metrics(5, tokens=990), False),  # noise
    (metrics(5, tokens=800, wall=9), False),
    (metrics(5, wall=1), False),  # a faster run alone proves nothing
    (metrics(4, tokens=100), False),
    (metrics(5), False),
])
def test_what_counts_as_an_improvement(candidate: Metrics, accepted: bool) -> None:
    parent = metrics(5)
    assert (g.pareto_problems(candidate, parent, {"p": parent}, CONFIG) == []) is accepted


def test_a_candidate_that_another_member_beats_throughout_is_refused() -> None:
    parent, best = metrics(5), metrics(7, tokens=900)
    assert g.pareto_problems(metrics(6), parent, {"p": parent, "best": best}, CONFIG) == ["best is better throughout"]
    assert g.pareto_problems(metrics(6, tokens=500), parent, {"p": parent, "best": best}, CONFIG) == []


def test_unreported_tokens_never_look_cheap() -> None:
    unknown = metrics(5).model_copy(update={"median_tokens": None})
    assert g.compare(unknown, metrics(5), CONFIG)["median_tokens"] == -1
    assert g.compare(unknown, unknown, CONFIG)["median_tokens"] == 0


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
