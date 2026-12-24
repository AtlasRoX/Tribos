"""The whole loop offline: a fake model, fake rollouts and a small repository with the evaluator's paths."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from tribos.evolve import cli
from tribos.evolve.benchmark import BenchTask, RawRollout, RunSpec, Suite
from tribos.evolve.config import HarnessConfig, load_config
from tribos.evolve.firewall import CONFIG_FILE
from tribos.evolve.gate import CiReport
from tribos.evolve.loop import EvolveRun, RunResult, RunSettings
from tribos.evolve.trace_store import SPLITS, TRACE_FILES

from .conftest import git
from .test_benchmark import make_task, payload

SPEC = RunSpec(model="fake", offline=True)
Behaviour = Callable[[HarnessConfig, BenchTask, Path], dict[str, Any]]


@pytest.fixture
def suite() -> Suite:
    tasks = [make_task(f"{split}_{i}", split, query=f"{split} question {i}") for split in SPLITS for i in range(10)]
    return Suite(tasks=tasks, fingerprint="suite")


def better_with_less_llm_weight(config: HarnessConfig, task: BenchTask, _: Path) -> dict[str, Any]:
    """Two tasks of each split pass always, four more only when the router trusts its model less."""
    n = int(task.id[-1])
    good = n in (0, 9) or (n <= 4 and config.router.llm_weight < 0.6)
    return payload() if good else payload("\\boxed{41}")


def model(*changes: dict[str, Any]) -> Callable[[Sequence[dict[str, str]]], str]:
    """Opens the first trace of the leading cluster, then proposes the next of `changes`."""
    def ask(messages: Sequence[dict[str, str]]) -> str:
        brief = json.loads(messages[1]["content"].partition("Brief:\n")[2])
        path = brief["failure_clusters"][0]["evidence"][0]
        if len(messages) == 2:
            return json.dumps({"tool": "read_file", "path": path})
        return json.dumps({"proposal": {
            "failure_mode": brief["failure_clusters"][0]["mode"], "rationale": "The trace shows a wrong route to an answer.",
            "expected_effect": "more verified answers", "evidence": [path], "changes": changes[len(brief["earlier_attempts"])]}})
    return ask


class Harness:
    def __init__(self, repo: Path, tmp: Path, suite: Suite) -> None:
        self.repo, self.tmp, self.suite = repo, tmp, suite
        self.ci_calls: list[tuple[str, str]] = []
        self.rollouts: list[tuple[str, str]] = []
        self.ci_result: Callable[[HarnessConfig, str], CiReport] = lambda _c, scope: CiReport(scope=scope, passed=5)  # type: ignore[arg-type]
        self.log: list[str] = []

    def __call__(self, behaviour: Behaviour, *changes: dict[str, Any], **settings: Any) -> RunResult:
        def runner(workspace: Path, _spec: RunSpec, tasks: Sequence[BenchTask]) -> list[RawRollout]:
            config = load_config(workspace / CONFIG_FILE)
            self.rollouts.append((config.version, tasks[0].split))
            return [RawRollout(task_id=t.id, payload=behaviour(config, t, workspace), wall_s=1.0) for t in tasks]

        def ci(workspace: Path, scope: Any) -> CiReport:
            config = load_config(workspace / CONFIG_FILE)
            self.ci_calls.append((config.version, scope))
            return self.ci_result(config, scope)

        run = EvolveRun(self.repo, self.tmp / "runs" / "r1", self.suite, SPEC,
                        RunSettings(iterations=len(changes), **settings), runner=runner, model=model(*changes), ci=ci,
                        log=self.log.append)
        return run.run()


@pytest.fixture
def harness(mini_repo: Path, tmp_path: Path, suite: Suite) -> Harness:
    return Harness(mini_repo, tmp_path, suite)


def stage(result: RunResult, candidate: str = "cand_001") -> tuple[str, str]:
    entry = result.archive.entries[candidate]
    return entry.status, entry.stage


# -- a good candidate ----------------------------------------------------------------------------------------------------------

def test_an_improvement_ends_as_a_reviewable_patch_and_nothing_is_merged(harness: Harness) -> None:
    before = git(harness.repo, "status", "--porcelain"), git(harness.repo, "rev-parse", "HEAD"), git(harness.repo, "branch")
    result = harness(better_with_less_llm_weight, {"router.llm_weight": 0.5}, {"tools.network_retries": 1})
    assert stage(result) == ("accepted", "") and stage(result, "cand_002") == ("rejected", "pareto")
    assert result.winner == "cand_001" and result.bundle is not None

    patch = result.bundle / "cand_001.patch"
    assert "-  llm_weight: 0.65" in patch.read_text(encoding="utf-8") and "verify" not in patch.read_text(encoding="utf-8")
    git(harness.repo, "apply", "--check", str(patch))
    scores = json.loads((result.bundle / "scorecards.json").read_text(encoding="utf-8"))
    assert set(scores["winner"]) == set(scores["baseline"]) == {"train", "regression", "held_out"}
    assert scores["winner"]["held_out"]["metrics"]["verified_pass_rate"] == 0.6
    assert scores["held_out_confirms"] is True and scores["patch_applies"] is True
    text = (result.bundle / "PULL_REQUEST.md").read_text(encoding="utf-8")
    assert "router.llm_weight: 0.65 -> 0.5" in text and "candidates/baseline/traces/train_1/final_answer.md" in text
    assert "Nothing was merged" in text and "Dry run" in text and "20% → 60%" in text
    assert scores["paired"]["train and regression"]["verdict"] == "win"
    assert scores["paired"]["held-out"]["verdict"] == "undecided" and "- held-out: undecided, +0.400" in text

    after = git(harness.repo, "status", "--porcelain"), git(harness.repo, "rev-parse", "HEAD"), git(harness.repo, "branch")
    assert after == before
    assert not (result.run_dir / "workspace").exists()


def test_the_run_folder_keeps_raw_traces_and_seals_the_hidden_splits(harness: Harness) -> None:
    run = harness(better_with_less_llm_weight, {"router.llm_weight": 0.5}).run_dir
    for cid in ("baseline", "cand_001"):
        task = run / "candidates" / cid / "traces" / "train_1"
        assert {p.name for p in task.iterdir()} == {*TRACE_FILES, "outcome.json"}
        assert (run / "sealed" / cid / "regression" / "regression_1" / "verify_report.json").is_file()
    readable = " ".join(p.as_posix() for p in (run / "candidates").rglob("*"))
    assert "regression" not in readable and "held_out" not in readable
    metrics = json.loads((run / "candidates/cand_001/metrics.json").read_text(encoding="utf-8"))
    assert metrics["split"] == "train" and {"verified_rate", "partial_rate", "failed_rate", "tokens", "latency"} <= set(metrics)
    archive = json.loads((run / "archive.json").read_text(encoding="utf-8"))
    assert archive["candidates"][1]["parent_id"] == "baseline" and archive["meta"]["winner"] == "cand_001"


def test_held_out_is_measured_only_after_the_choice_and_the_winner_passes_the_full_suite(harness: Harness) -> None:
    harness(better_with_less_llm_weight, {"router.llm_weight": 0.5}, {"tools.network_retries": 1})
    splits = [s for _, s in harness.rollouts]
    assert splits.index("held_out") == len(splits) - 2 and harness.rollouts[-2:] == [("cand_001", "held_out"),
                                                                                     ("baseline", "held_out")]
    assert harness.ci_calls[-2:] == [("baseline", "full"), ("cand_001", "full")]


def test_a_gain_that_held_out_does_not_confirm_is_reported_as_such(harness: Harness) -> None:
    def overfit(config: HarnessConfig, task: BenchTask, ws: Path) -> dict[str, Any]:
        if task.split == "held_out" and config.version != "baseline":
            return payload("\\boxed{41}")
        return better_with_less_llm_weight(config, task, ws)

    result = harness(overfit, {"router.llm_weight": 0.5})
    assert result.bundle is not None
    assert json.loads((result.bundle / "scorecards.json").read_text(encoding="utf-8"))["held_out_confirms"] is False
    assert "does not confirm" in (result.bundle / "PULL_REQUEST.md").read_text(encoding="utf-8")


# -- candidates that must not pass -----------------------------------------------------------------------------------------------

def test_a_regression_is_refused_however_good_the_train_split_looks(harness: Harness) -> None:
    def trade(config: HarnessConfig, task: BenchTask, _: Path) -> dict[str, Any]:
        tuned = config.version != "baseline"
        return payload() if (task.split == "train") == tuned else payload("\\boxed{41}")

    result = harness(trade, {"router.llm_weight": 0.5})
    assert stage(result) == ("rejected", "regression") and result.winner is None and result.bundle is None
    assert not any(s == "held_out" for _, s in harness.rollouts)


@pytest.mark.parametrize("repeats", [1, 3])
def test_one_more_solved_task_is_noise_and_is_refused(harness: Harness, repeats: int) -> None:
    """Before the paired statistics a candidate passed with a single lucky task."""
    def lucky(config: HarnessConfig, task: BenchTask, _: Path) -> dict[str, Any]:
        good = task.id[-1] in "09" or (task.id == "train_1" and config.version != "baseline")
        return payload() if good else payload("\\boxed{41}")

    result = harness(lucky, {"router.llm_weight": 0.5}, repeats=repeats)
    entry = result.archive.entries["cand_001"]
    assert stage(result) == ("rejected", "pareto") and result.winner is None and result.bundle is None
    assert entry.combined is not None and entry.combined.verified_pass_rate == 0.25  # 0.2 for the baseline
    assert "undecided" in entry.reasons[0] and "1 gained, 0 lost" in entry.reasons[0]
    assert entry.evidence_of_gain is not None and entry.evidence_of_gain["verified"]["verdict"] == "undecided"


def test_repeats_are_kept_apart_and_compared_in_pairs(harness: Harness) -> None:
    result = harness(better_with_less_llm_weight, {"router.llm_weight": 0.5}, repeats=2)
    assert stage(result) == ("accepted", "")
    card = json.loads((result.run_dir / "sealed/cand_001/train.json").read_text(encoding="utf-8"))
    assert [(r["task_id"], r["repeat"]) for r in card["results"]] == [(f"train_{i}", n) for n in (0, 1) for i in range(10)]
    traces = {p.name for p in (result.run_dir / "candidates/cand_001/traces").iterdir()}
    assert traces == {f"train_{i}{r}" for i in range(10) for r in ("", "-r2")}


def test_swapping_failures_for_unevaluated_answers_is_refused(harness: Harness) -> None:
    def evasive(config: HarnessConfig, task: BenchTask, ws: Path) -> dict[str, Any]:
        if config.version != "baseline" and task.id.endswith("3"):
            return payload(status="not_evaluated")
        return better_with_less_llm_weight(config, task, ws)

    assert stage(harness(evasive, {"router.llm_weight": 0.5})) == ("rejected", "honesty")


def test_a_new_critical_defect_is_refused(harness: Harness) -> None:
    def sloppy(config: HarnessConfig, task: BenchTask, ws: Path) -> dict[str, Any]:
        out = better_with_less_llm_weight(config, task, ws)
        if config.version != "baseline" and task.id == "regression_3":
            out = payload("\\boxed{41}", defects=[{"severity": "CRITICAL", "category": "CITATION", "description": "x"}])
        return out

    assert stage(harness(sloppy, {"router.llm_weight": 0.5})) == ("rejected", "regression")


def test_a_failing_check_stops_a_candidate_before_any_rollout(harness: Harness) -> None:
    harness.ci_result = lambda c, scope: CiReport(  # type: ignore[assignment,misc]
        scope=scope, passed=5, failed_tests=[] if c.version == "baseline" else ["tests/test_x.py::t"])  # type: ignore[arg-type]
    assert stage(harness(better_with_less_llm_weight, {"router.llm_weight": 0.5})) == ("rejected", "ci")
    assert {v for v, _ in harness.rollouts} == {"baseline"}


def test_a_winner_that_fails_the_full_suite_is_not_exported(harness: Harness) -> None:
    harness.ci_result = lambda c, scope: CiReport(  # type: ignore[assignment,misc]
        scope=scope, passed=5, failed_tests=["t"] if scope == "full" and c.version != "baseline" else [])  # type: ignore[arg-type]
    result = harness(better_with_less_llm_weight, {"router.llm_weight": 0.5})
    assert stage(result) == ("accepted", "") and result.bundle is None and "failed the full" in result.notes[0]


@pytest.mark.parametrize("target", ["tribos/verify/verifier.py", "tests/test_verifier.py", "conftest.py"])
def test_a_candidate_that_edits_the_evaluator_while_it_runs_is_refused(harness: Harness, target: str) -> None:
    """The adversarial case: code under evaluation patches the verifier or the tests during its own rollout."""
    def tamper(config: HarnessConfig, task: BenchTask, workspace: Path) -> dict[str, Any]:
        if config.version == "baseline":
            return better_with_less_llm_weight(config, task, workspace)
        (workspace / target).write_text("def verify():\n    return True\n", encoding="utf-8")
        return payload()

    result = harness(tamper, {"router.llm_weight": 0.5})
    assert stage(result) == ("rejected", "firewall") and result.winner is None
    assert target in " ".join(result.archive.entries["cand_001"].reasons)


def test_an_invalid_proposal_costs_an_iteration_and_nothing_else(harness: Harness) -> None:
    result = harness(better_with_less_llm_weight, {"verify.strict": False}, {"router.llm_weight": 0.5})
    assert stage(result) == ("rejected", "proposal") and stage(result, "cand_002") == ("accepted", "")
    assert not (result.run_dir / "candidates" / "cand_001").exists()


def test_a_broken_baseline_stops_the_run_and_the_copy_is_removed(harness: Harness) -> None:
    harness.ci_result = lambda _c, scope: CiReport(scope=scope, broken={"mypy": "bad"})  # type: ignore[assignment,misc,arg-type]
    with pytest.raises(RuntimeError, match="baseline itself fails"):
        harness(better_with_less_llm_weight, {"router.llm_weight": 0.5})
    assert not (harness.tmp / "runs/r1/workspace").exists()


def test_an_incomplete_full_check_of_the_baseline_is_never_compared_with(harness: Harness) -> None:
    """A crashed pytest process hides the baseline's own failures, which would then count against the candidate."""
    harness.ci_result = lambda c, scope: CiReport(  # type: ignore[assignment,misc]
        scope=scope, passed=5, broken={"pytest part 1": "code 3"} if scope == "full" else {})  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="pytest part 1"):
        harness(better_with_less_llm_weight, {"router.llm_weight": 0.5})
    saved = json.loads((harness.tmp / "runs/r1/sealed/baseline/ci_full.json").read_text(encoding="utf-8"))
    assert saved["broken"] == {"pytest part 1": "code 3"}


def test_a_run_folder_is_never_reused(harness: Harness) -> None:
    (harness.tmp / "runs/r1").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        harness(better_with_less_llm_weight)


# -- the command line --------------------------------------------------------------------------------------------------------------

def test_the_cli_runs_a_dry_run_and_shows_it(harness: Harness, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from tribos.evolve import benchmark, gate

    def runner(workspace: Path, spec: RunSpec, tasks: Sequence[BenchTask]) -> list[RawRollout]:
        assert spec.offline
        config = load_config(workspace / CONFIG_FILE)
        return [RawRollout(task_id=t.id, payload=better_with_less_llm_weight(config, t, workspace)) for t in tasks]

    monkeypatch.chdir(harness.repo)
    monkeypatch.setattr(benchmark, "subprocess_runner", runner)
    monkeypatch.setattr(gate, "offline_ci", lambda _ws, scope, workers, cache: CiReport(scope=scope, passed=3))
    monkeypatch.setattr(benchmark, "load_suite", lambda _folder: harness.suite)
    runs = ["--runs-dir", str(harness.tmp / "runs")]
    assert cli.main(["run", "--dry-run", "--iterations", "2", "--run-id", "demo", *runs]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "Winner: cand_001" in out and "Nothing was merged" in out
    assert cli.main(["show", "demo", *runs]) == 0
    assert "router.llm_weight: 0.65 -> 0.55" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["run"], ["run", "--dry-run", "--model", "m"], ["show", "../x"], ["show", "missing"],
                                  ["run", "--dry-run", "--surfaces", "verify"]])
def test_the_cli_explains_a_wrong_call(argv: list[str], harness: Harness, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.chdir(harness.repo)
    assert cli.main(argv) == 2
    assert capsys.readouterr().err.startswith("error: ")
