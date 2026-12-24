"""The scorecard, the comparison of experiments, and the command line with its guards against spending."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tribos.eval.ablation import cli, runner
from tribos.eval.ablation.config import CORE, LayerToggleConfig, ModelTier
from tribos.eval.ablation.report import (
    compare_experiments,
    comparison_markdown,
    markdown,
    planned,
    scorecard,
    write,
)
from tribos.eval.ablation.runner import Caps, Cell, Reply, run_experiment
from tribos.evals.schema import EvalCase

from .fakes import GAPS, MODEL, TASKS, FakeExecute, experiment, good_reply, plan

COMPUTED = [t.id for t in TASKS.tasks if t.case.answer and t.case.answer.numeric_answer]
OTHER = ModelTier(model_id="model-b")


def finished(folder: Path, make=good_reply, p=None, **changes):
    exp = experiment(folder, p or plan(task_ids=COMPUTED), **changes)
    run_experiment(exp, TASKS, FakeExecute(make), Caps(max_runs=10_000, max_tokens=10**9))
    return exp


def gaps_help(cell: Cell) -> Reply:
    better = cell.config == GAPS or cell.task.bucket != "analytical"
    return good_reply(cell, status="verified" if better else "checked", tokens=2000 if cell.config == GAPS else 1000)


# -- the scorecard -----------------------------------------------------------------------------------------------------


def test_a_scorecard_from_beginning_to_end(tmp_path):
    card = scorecard([finished(tmp_path, gaps_help)])
    (c,) = card.comparisons
    assert (c.baseline, c.candidate, c.factors, c.verdict) == ("core", "core+gaps", ["gaps"], "win")
    assert c.only_candidate == 7 and c.extra_tokens == 1000 and card.pareto == {MODEL.name: ["core", "core+gaps"]}
    text = markdown(card)
    assert "| **win** |" in text and "gaps 20/20" in text and "partially_verified 7" in text
    assert "With several comparisons one of them can win by luck" in text and "Rehearsal" not in text
    md, js = write(card, tmp_path)
    assert md.read_bytes() == text.encode("utf-8")  # no Windows line ends
    assert json.loads(js.read_text(encoding="utf-8"))["comparisons"][0]["verdict"] == "win"


def test_a_layer_that_only_costs_is_a_candidate_to_turn_off(tmp_path):
    text = markdown(scorecard([finished(tmp_path, lambda c: good_reply(c, tokens=2000 if c.config == GAPS else 1000))]))
    assert "Candidates to turn off by default" in text and "- `gaps` on model-a:medium" in text


def test_a_layer_that_never_did_anything_is_pointed_out(tmp_path):
    card = scorecard([finished(tmp_path, lambda c: good_reply(c, phases=()))])
    assert any("gaps was on and never ran" in n for n in card.notes)


def test_what_limits_a_result_is_said(tmp_path):
    exp = finished(tmp_path, p=plan(task_ids=COMPUTED, offline=True), lean=False, git_dirty=True)
    exp.records.pop()
    text = markdown(scorecard([exp]))
    for part in (
        "Rehearsal with a stand-in model",
        "Lean was not installed",
        "not committed",
        "1 of 40 planned runs have no scored result",
    ):
        assert part in text


def test_two_models_in_one_scorecard(tmp_path):
    def hurt(cell: Cell) -> Reply:
        return good_reply(
            cell, status="checked" if cell.config == GAPS and cell.task.bucket == "analytical" else "verified"
        )

    one = finished(tmp_path / "a", gaps_help)
    two = finished(tmp_path / "b", hurt, plan(task_ids=COMPUTED, models=[OTHER]))
    card = scorecard([one, two])
    (t,) = card.transfer
    assert t.sign_flip == "confirmed" and t.verdicts == {MODEL.name: "win", OTHER.name: "lose"}
    assert "**confirmed**" in markdown(card)


def test_layers_are_compared_with_core_and_with_the_set_without_them():
    full, less = LayerToggleConfig.parse("full"), LayerToggleConfig.parse("full-gaps")
    assert planned([CORE, GAPS, full, less]) == [(CORE, GAPS), (CORE, full), (CORE, less), (less, full)]


# -- what may be compared ----------------------------------------------------------------------------------------------


def test_other_tasks_are_refused_unless_asked_for(tmp_path):
    a = finished(tmp_path / "a")
    b = finished(tmp_path / "b", p=plan(task_ids=COMPUTED, models=[OTHER]), benchmark_sha256="f" * 64)
    for call in (lambda **k: scorecard([a, b], **k), lambda **k: compare_experiments(a, b, **k)):
        with pytest.raises(ValueError, match="different task files"):
            call()
        assert any("different task files" in n for n in call(override=True).notes)


def test_a_rehearsal_is_never_mixed_with_live_runs(tmp_path):
    a = finished(tmp_path / "a")
    b = finished(tmp_path / "b", p=plan(task_ids=COMPUTED, models=[OTHER], offline=True))
    with pytest.raises(ValueError, match="rehearsal"):
        scorecard([a, b])
    with pytest.raises(ValueError, match="rehearsal"):
        compare_experiments(a, b)


def test_two_versions_of_the_harness(tmp_path):
    before = finished(tmp_path / "before", gaps_help)
    after = finished(tmp_path / "after", harness_sha256="n" * 64, git_commit="beef")
    result = compare_experiments(before, after)
    assert [c.factors for c in result.comparisons] == [["harness"], ["harness"]]
    core = result.comparisons[0]
    assert (core.baseline, core.candidate, core.verdict) == ("before/core", "after/core", "win")
    assert "What differs: harness." in comparison_markdown(result)


def test_a_change_of_model_and_harness_credits_neither(tmp_path):
    before = finished(tmp_path / "before")
    after = finished(tmp_path / "after", p=plan(task_ids=COMPUTED, models=[OTHER]), harness_sha256="n" * 64)
    result = compare_experiments(before, after)
    assert (
        set(result.comparisons[0].factors) == {"model_id", "harness"}
        and "no single one can be credited" in result.notes[0]
    )


# -- the command line --------------------------------------------------------------------------------------------------


@pytest.fixture
def no_process(monkeypatch):
    """Any attempt to start a worker fails the test, unless the test puts an executor here."""
    execute = FakeExecute(lambda c: pytest.fail("a run was started"))
    monkeypatch.setattr(runner, "subprocess_execute", lambda *_a, **_k: execute)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *_a, **_k: False)
    return execute


def test_without_a_word_about_it_nothing_runs(no_process, tmp_path, capsys):
    assert cli.main(["run", "--model", "m", "--smoke", "--runs-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "= 110 runs, at most 13,200,000 tokens" in out and "Nothing was run" in out and not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "args,message",
    [
        (["--live", "--model", "m"], "--live needs --max-tokens"),
        (["--live", "--max-tokens", "1000"], "--model"),
        (["--dry-run", "--model", "m"], "leave --model out"),
        (["--dry-run", "--configs", "core+procedural_memory"], "needs --skills"),
        (["--dry-run", "--configs", "core+procedural_memory", "--skills", "missing.db"], "no skill store"),
        (["--dry-run", "--configs", "core+everything"], "unknown or repeated layer"),
        (["--dry-run", "--tasks", "nope"], "no such task"),
        (["--dry-run", "--run-calls", "1"], "max_llm_calls"),
        (["--dry-run", "--run-id", "../escape"], ""),
    ],
)
def test_a_wrong_command_ends_before_anything_runs(no_process, tmp_path, capsys, args, message):
    assert cli.main(["run", *args, "--runs-dir", str(tmp_path)]) == 2
    assert message in capsys.readouterr().err and not no_process.cells


def test_live_and_dry_run_exclude_each_other():
    with pytest.raises(SystemExit):
        cli.main(["run", "--live", "--dry-run"])


def test_a_live_run_with_a_fake_executor(no_process, tmp_path, capsys):
    no_process.make = lambda c: Reply(payload={"response": "x"}, usage={"prompt_tokens": 100})
    args = [
        "run",
        "--live",
        "--model",
        "m:high",
        "--configs",
        "core+gaps",
        "--tasks",
        "abl_a01,abl_a02",
        "--run-tokens",
        "20000",
        "--max-tokens",
        "30000",
        "--run-id",
        "t1",
        "--runs-dir",
        str(tmp_path),
    ]
    assert cli.main([*args, "--max-runs", "3"]) == 0
    out = capsys.readouterr().out
    assert "This spends money: up to 30,000 tokens and 3 runs" in out and "1 of 4 runs are left (--max-runs 3" in out
    assert all(s.reasoning_effort == "high" and not s.offline for s in no_process.specs)
    assert cli.main(args) == 0
    assert "Continuing t1: 3 of 4 runs are finished" in capsys.readouterr().out and len(no_process.cells) == 4
    assert cli.main(["report", str(tmp_path / "t1")]) == 0
    assert (tmp_path / "t1/scorecard.md").is_file()
    assert cli.main(["compare", str(tmp_path / "t1"), str(tmp_path / "t1")]) == 0
    assert "Comparison of two experiments" in capsys.readouterr().out


def test_a_folder_that_is_no_experiment(tmp_path, capsys):
    assert cli.main(["report", str(tmp_path)]) == 2 and "error:" in capsys.readouterr().err


def test_a_rehearsal_in_a_real_process(tmp_path, capsys):
    """The one test that starts the worker: the whole pipeline with the stand-in model and the network closed."""
    assert (
        cli.main(
            [
                "run",
                "--dry-run",
                "--configs",
                "core+math_agent",
                "--tasks",
                "abl_a07",
                "--run-id",
                "real",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    rows = {row["config"]: row for row in runner.read_lines(tmp_path / "real" / runner.RESULTS)}
    # The stand-in model cannot differentiate: only the layer whose code does it can pass.
    assert rows["core"]["layers_that_worked"] == [] and rows["core"]["outcome"] != "verified_pass"
    row = rows["core+math_agent"]
    assert row["layers_that_worked"] == ["math_agent"]
    assert (
        row["outcome"] == "verified_pass" and row["model_calls"] and row["total_tokens"] and row["tokens_estimated"]
    ), row
    text = (tmp_path / "real/scorecard.md").read_text(encoding="utf-8")
    assert "not evidence about any real model" in text and "1 of 2" not in capsys.readouterr().err


def test_every_task_is_a_case_of_the_evals():
    assert all(isinstance(t.case, EvalCase) for t in TASKS.tasks)
