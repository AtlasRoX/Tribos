"""Running a matrix: what counts as a pass, the caps, resuming, and the reasons to stop."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tribos.eval.ablation import runner
from tribos.eval.ablation.config import CORE, LayerToggleConfig, ModelTier, harness_sha256
from tribos.eval.ablation.runner import (
    ANSWERS,
    ATTEMPTS,
    RESULTS,
    BrokenHarness,
    Caps,
    Cell,
    Experiment,
    Limits,
    Reply,
    RunRecord,
    append_line,
    build_manifests,
    read_lines,
    run_experiment,
    score,
    subprocess_execute,
)
from tribos.evolve.benchmark import WORKER_GRACE_S
from tribos.utils.run_notices import RUN_FAILED, RUN_INCOMPLETE, missing_answer

from .fakes import (
    GAPS,
    MODEL,
    RUN_TOKENS,
    TASKS,
    FakeExecute,
    experiment,
    good_reply,
    manifests,
    plan,
)

BY_ID = {t.id: t for t in TASKS.tasks}
PLENTY = Caps(max_runs=1000, max_tokens=10**9)


def cell(task_id: str = "abl_a01", config: LayerToggleConfig = CORE) -> Cell:
    return Cell(MODEL, config, BY_ID[task_id], 0)


# -- what a run counts as ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status,outcome",
    [
        ("verified", "verified_pass"),
        ("checked", "partially_verified"),
        ("not_evaluated", "not_evaluated"),
        ("failed", "failed"),
    ],
)
def test_only_a_verified_answer_passes(status, outcome):
    record = score(cell(), good_reply(cell(), status=status), "m")
    assert record.outcome == outcome and record.passed == (outcome == "verified_pass")
    assert record.agrees_with_reference is True and record.verifier_status == status


def test_a_wrong_answer_does_not_pass_although_it_is_verified():
    reply = good_reply(cell())
    reply.payload["response"] = r"$x = \boxed{99}$"
    record = score(cell(), reply, "m")
    assert (record.outcome, record.verifier_status, record.agrees_with_reference) == ("failed", "verified", False)


def test_a_right_answer_that_the_verifier_rejects_agrees_and_fails():
    reply = good_reply(cell(), status="failed")
    reply.payload["verification_report"].update(
        passed=False, defects=[{"severity": "CRITICAL", "category": "math", "description": "d"}]
    )
    record = score(cell(), reply, "m")
    assert (record.outcome, record.agrees_with_reference, record.critical_defect_count) == ("failed", True, 1)


@pytest.mark.parametrize(
    "proof,outcome",
    [("verified", "verified_pass"), ("failed", "failed"), ("unavailable", "not_evaluated"), (None, "not_evaluated")],
)
def test_a_formal_task_is_settled_by_lean_alone(proof, outcome):
    reply = Reply(
        payload={
            "response": "Proved.",
            "verification_report": {"status": "not_evaluated", "passed": True},
            "execution_artifacts": {"formal_proof": {"status": proof}} if proof else {},
        }
    )
    assert score(cell("abl_f04"), reply, "m").outcome == outcome


def test_the_cost_of_a_run_is_recorded():
    record = score(
        cell(),
        good_reply(cell(), tokens=1234, seconds=5.5, estimated_calls=1, refused=["the run's 30 tool calls are used"]),
        "m",
    )
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (1134, 100, 1234)
    assert (record.model_calls, record.tool_calls, record.wall_clock_sec, record.tokens_estimated) == (3, 1, 5.5, True)
    assert "30 tool calls" in record.limit_reached


def test_a_failure_of_the_service_is_no_result_and_a_crash_is_one():
    crash = Reply(error="ValueError: x", usage={"prompt_tokens": 5})
    assert score(cell(), crash, "m").outcome == "failed"
    outage = Reply(
        error="RuntimeError: x", usage={"prompt_tokens": 5, "outages": ["RateLimitError"], "last_call_failed": True}
    )
    assert score(cell(), outage, "m").outcome == "infrastructure"
    recovered = good_reply(cell(), outages=["RateLimitError"], last_call_failed=False)
    assert score(cell(), recovered, "m").outcome == "verified_pass"


NOTICE = (
    RUN_FAILED + "No answer could be produced. The writing model failed (RunDeadlineExceeded: time budget of 300s used), "
    "and no tool produced a result for this question. No result is available from this run; please try again."
)


def notice_reply(text: str = NOTICE, exhausted: str = "time budget of 300s used", **usage) -> Reply:
    return Reply(
        wall_s=301.0,
        usage={"prompt_tokens": 5, **usage},
        payload={
            "response": text,
            "verification_report": {"status": "not_evaluated", "passed": False, "defects": []},
            "execution_artifacts": {"agent_run": {"phases": [], "budget": {"exhausted_reason": exhausted}}},
        },
    )


def test_a_run_out_of_time_is_a_timeout_and_its_limit_is_not_its_answer():
    record = score(cell(), notice_reply(), "m")
    assert (record.outcome, record.passed, record.scored) == ("timeout", False, True)
    assert record.failed_checks == [] and "time budget of 300s used" in record.reasons[0]
    assert record.limit_reached == "time budget of 300s used"
    for error in ("the run did not finish within 360 s", "TimeoutError: "):
        assert score(cell(), Reply(error=error), "m").outcome == "timeout"


def test_the_notice_is_recognised_as_the_pipeline_stores_it():
    from tribos.agents.authoritative_orchestrator import AuthoritativeOrchestrator

    stored = AuthoritativeOrchestrator()._sanitize_answer(NOTICE)
    assert "time budget of 300s used" in missing_answer(stored)
    assert missing_answer("The pump needs 300 W.") == ""

def test_a_missing_answer_for_another_reason_is_a_failure_with_that_reason():
    text = RUN_INCOMPLETE + "The final answer could not be generated (token budget of 120000 used). Results: 4"
    record = score(cell(), notice_reply(text, "token budget of 120000 used"), "m")
    assert record.outcome == "failed" and "token budget of 120000 used" in record.reasons[0]


def test_an_answer_written_before_the_time_ran_out_is_graded():
    reply = good_reply(cell())
    reply.payload["execution_artifacts"]["agent_run"]["budget"] = {"exhausted_reason": "time budget of 300s used"}
    assert score(cell(), reply, "m").outcome == "verified_pass"


def test_every_run_keeps_its_answer_the_verifier_report_and_its_timeline(tmp_path):
    def make(c: Cell) -> Reply:
        reply = good_reply(c)
        reply.timeline = [{"kind": "model", "at": 0.1, "seconds": 2.0}]
        return reply

    exp = experiment(tmp_path, plan(task_ids=["abl_a01"]))
    run_experiment(exp, TASKS, FakeExecute(make), PLENTY)
    names = {f"model-a-medium__{config}__abl_a01__r0.json" for config in ("core", "core+gaps")}
    assert {f.name for f in (tmp_path / ANSWERS).iterdir()} == names
    kept = json.loads((tmp_path / ANSWERS / "model-a-medium__core__abl_a01__r0.json").read_text(encoding="utf-8"))
    assert "boxed" in kept["response"] and kept["verification_report"]["status"] == "verified"
    assert kept["timeline"][0]["seconds"] == 2.0 and kept["record"]["outcome"] == "verified_pass"
    assert kept["question"] == BY_ID["abl_a01"].case.query and kept["phases"]


def test_sealed_answers_are_not_kept(tmp_path):
    sealed = TASKS.model_copy(update={"split": "sealed_test"})
    exp = experiment(tmp_path, plan([CORE], ["abl_a01"]))
    assert run_experiment(exp, sealed, FakeExecute(), PLENTY).made == 1
    assert not (tmp_path / ANSWERS).exists()


def test_a_layer_that_ran_while_it_was_off_stops_everything():
    with pytest.raises(BrokenHarness, match="nli ran in core"):
        score(cell(), good_reply(cell(), phases=("nli_setup",)), "m")
    with pytest.raises(BrokenHarness, match="no such phase"):
        score(cell(), Reply(broken="cannot switch off gaps: the pipeline has no such phase"), "m")


def test_the_layers_that_worked_are_recorded():
    assert score(cell(config=GAPS), good_reply(cell(config=GAPS)), "m").layers_that_worked == ["gaps"]
    assert score(cell(config=GAPS), good_reply(cell(config=GAPS), phases=()), "m").layers_that_worked == []


# -- the whole matrix --------------------------------------------------------------------------------------------------


def test_every_cell_runs_once_and_a_second_start_runs_nothing(tmp_path):
    p, execute = plan(repeats=2), FakeExecute()
    finish = run_experiment(experiment(tmp_path, p), TASKS, execute, PLENTY)
    assert (finish.made, finish.left, finish.stopped) == (8, 0, "")
    assert len({c.key for c in execute.cells}) == 8 and all(s.max_tokens == RUN_TOKENS for s in execute.specs)
    again = FakeExecute()
    assert run_experiment(experiment(tmp_path, p), TASKS, again, PLENTY).made == 0 and not again.cells


def test_the_configurations_of_a_task_run_next_to_each_other():
    cells = plan(repeats=2, task_ids=["abl_a01", "abl_a02", "abl_n01"]).cells(TASKS)
    blocks = [cells[i : i + 2] for i in range(0, len(cells), 2)]
    assert all(a.task.id == b.task.id and a.repeat == b.repeat and a.config != b.config for a, b in blocks)
    assert cells == plan(repeats=2, task_ids=["abl_a01", "abl_a02", "abl_n01"]).cells(TASKS)  # the order is fixed


def test_the_run_cap_holds_and_a_higher_one_continues(tmp_path):
    p, execute = plan(), FakeExecute()
    finish = run_experiment(experiment(tmp_path, p), TASKS, execute, Caps(max_runs=3, max_tokens=10**9))
    assert (finish.made, finish.left) == (3, 1) and "--max-runs 3" in finish.stopped
    finish = run_experiment(experiment(tmp_path, p), TASKS, execute, PLENTY)
    assert (finish.made, finish.left) == (1, 0) and len({c.key for c in execute.cells}) == len(execute.cells) == 4


def test_no_run_starts_that_could_cross_the_token_cap(tmp_path):
    execute = FakeExecute(lambda c: good_reply(c, tokens=6000))
    exp = experiment(tmp_path, plan())
    finish = run_experiment(exp, TASKS, execute, Caps(max_runs=100, max_tokens=20_000))
    # After two runs 12,000 are spent, and 12,000 + 10,000 > 20,000.
    assert finish.made == 2 and exp.spent() == 12_000 and "--max-tokens" in finish.stopped


def test_runs_side_by_side_hold_their_whole_budget(tmp_path):
    execute = FakeExecute(lambda c: good_reply(c, tokens=10_000))
    exp = experiment(tmp_path, plan(repeats=5, concurrency=4))
    run_experiment(exp, TASKS, execute, Caps(max_runs=100, max_tokens=35_000))
    assert exp.spent() == 30_000


def test_a_run_that_never_reported_back_costs_its_budget_and_runs_again(tmp_path):
    p = plan()
    exp = experiment(tmp_path, p)
    exp.begin(p.cells(TASKS)[0])  # and then the computer went down
    exp = Experiment.load(tmp_path)
    assert exp.spent() == RUN_TOKENS and not exp.done()
    execute = FakeExecute()
    assert run_experiment(exp, TASKS, execute, PLENTY).left == 0 and len(execute.cells) == 4
    assert exp.spent() == RUN_TOKENS + 4 * 1000


def test_a_line_cut_off_by_a_crash_is_dropped(tmp_path):
    file = tmp_path / RESULTS
    append_line(file, {"a": 1})
    with file.open("ab") as fh:
        fh.write(b'{"a": 2')
    assert read_lines(file) == [{"a": 1}]
    append_line(file, {"a": 3})
    assert read_lines(file) == [{"a": 1}, {"a": 3}] and b"\r" not in file.read_bytes()


def test_an_interrupted_run_is_repeated_and_keeps_its_cost(tmp_path):
    p = plan()
    failing = FakeExecute(
        lambda c: (
            Reply(usage={"prompt_tokens": 500, "outages": ["APITimeoutError"], "last_call_failed": True})
            if c.config == GAPS and c.task.id == "abl_a01"
            else good_reply(c)
        )
    )
    finish = run_experiment(experiment(tmp_path, p), TASKS, failing, PLENTY)
    assert (finish.made, finish.left) == (4, 1) and "cut off by the model service" in finish.stopped
    exp, execute = experiment(tmp_path, p), FakeExecute()
    assert run_experiment(exp, TASKS, execute, PLENTY).left == 0 and len(execute.cells) == 1
    assert exp.spent() == 4 * 1000 + 500


def test_an_outage_of_the_service_ends_the_experiment(tmp_path):
    down = FakeExecute(lambda c: Reply(usage={"outages": ["AuthenticationError"], "last_call_failed": True}))
    finish = run_experiment(experiment(tmp_path, plan(repeats=5)), TASKS, down, PLENTY)
    assert finish.made == 3 and "3 times in a row" in finish.stopped


@pytest.mark.parametrize("change", ["harness_sha256", "benchmark_sha256", "temperature", "lean"])
def test_a_changed_manifest_is_not_continued(tmp_path, change):
    p = plan()
    experiment(tmp_path, p)
    values = {"harness_sha256": "x", "benchmark_sha256": "x", "temperature": 0.3, "lean": False}
    with pytest.raises(ValueError, match=f"{change} changed.*--run-id"):
        experiment(tmp_path, p, **{change: values[change]})


def test_another_plan_is_not_continued(tmp_path):
    experiment(tmp_path, plan())
    with pytest.raises(ValueError, match="another plan"):
        experiment(tmp_path, plan(repeats=2))


def test_results_without_a_manifest_are_refused(tmp_path):
    p = plan()
    exp = experiment(tmp_path, p)
    exp.add(score(cell(), good_reply(cell()), "of another experiment"))
    with pytest.raises(ValueError, match="belong to no manifest"):
        Experiment.load(tmp_path)


def test_code_that_changes_during_a_run_ends_it(tmp_path):
    answers = iter([True, True, False])
    with pytest.raises(BrokenHarness, match="changed while the experiment was running"):
        run_experiment(experiment(tmp_path, plan()), TASKS, FakeExecute(), PLENTY, unchanged=lambda: next(answers))
    assert len(Experiment.load(tmp_path).records) == 2


def test_a_leak_ends_the_experiment_without_a_record(tmp_path):
    leak = FakeExecute(lambda c: good_reply(c, phases=("gaps",)))
    with pytest.raises(BrokenHarness, match="gaps ran in core"):
        run_experiment(experiment(tmp_path, plan(configs=[CORE])), TASKS, leak, PLENTY)
    assert not read_lines(tmp_path / RESULTS) and len(read_lines(tmp_path / ATTEMPTS)) == 1


def test_a_stored_pass_is_worked_out_again_from_the_outcome():
    line = score(cell(), good_reply(cell(), status="checked"), "m").model_dump(mode="json")
    assert "passed" not in line and not RunRecord.model_validate({**line, "passed": True}).passed


# -- the manifest of this source tree ----------------------------------------------------------------------------------


def test_the_manifest_describes_the_tree(monkeypatch):
    root = runner.repo_root(Path.cwd())
    monkeypatch.setattr(runner, "lean_available", lambda: False)
    p = plan(configs=[CORE, GAPS])
    made = build_manifests(p, TASKS, root)
    assert [m.config for m in made] == [CORE, GAPS] and made[0].tier == MODEL
    assert made[0].harness_sha256 == harness_sha256(root) and made[0].benchmark_sha256 == TASKS.sha256
    assert made[0].memory_mode == "OFF" and made[0].max_tokens_budget == RUN_TOKENS and len(made[0].git_commit) >= 7


def test_a_better_report_does_not_change_the_harness(tmp_path):
    folder = tmp_path / "tribos/eval/ablation"
    folder.mkdir(parents=True)
    (folder / "worker.py").write_bytes(b"A = 1\n")
    (folder / "report.py").write_bytes(b"B = 1\n")
    first = harness_sha256(tmp_path)
    (folder / "report.py").write_bytes(b"B = 2\n")
    assert harness_sha256(tmp_path) == first
    (folder / "worker.py").write_bytes(b"A = 1\r\n")
    assert harness_sha256(tmp_path) == first  # line ends do not count
    (folder / "worker.py").write_bytes(b"A = 2\n")
    assert harness_sha256(tmp_path) != first


# -- the process of a run ----------------------------------------------------------------------------------------------


def test_what_a_worker_process_is_given(monkeypatch, tmp_path):
    seen = {}

    def run(cmd, *, env, cwd, timeout, **_):
        request = json.loads(Path(cmd[-2]).read_text(encoding="utf-8"))
        seen.update(cmd=cmd, env=env, request=request, state=Path(env["TRIBOS_DATA_DIR"]), timeout=timeout)
        assert seen["state"].is_dir() and not any(seen["state"].iterdir())
        Path(cmd[-1]).write_text(json.dumps({"payload": {"response": "x"}, "wall_s": 1.5}), encoding="utf-8")

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setenv("TRIBOS_COUNTER_EVIDENCE", "on")
    spec = Limits().spec(ModelTier(model_id="m"), offline=False)
    reply = subprocess_execute(tmp_path, base_env={"OPENAI_API_KEY": "k", "SOME_TOKEN": "t"})(cell(config=GAPS), spec)
    assert (
        reply.wall_s == 1.5
        and seen["cmd"][0] == sys.executable
        and seen["timeout"] == spec.max_seconds + WORKER_GRACE_S
    )
    assert seen["request"]["config"]["gaps"] is True and seen["env"]["TRIBOS_COUNTER_EVIDENCE"] == "off"
    assert seen["env"]["OPENAI_API_KEY"] == "k" and "SOME_TOKEN" not in seen["env"]
    assert not seen["state"].exists()  # thrown away


def test_a_worker_that_dies_or_hangs_is_charged_its_whole_budget(monkeypatch, tmp_path):
    spec = Limits().spec(MODEL, offline=True)
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *_a, **_k: runner.subprocess.CompletedProcess([], 3, "", "boom")
    )
    died = subprocess_execute(tmp_path, base_env={})(cell(), spec)

    def hang(*_a, **_k):
        raise runner.subprocess.TimeoutExpired("w", 1)

    monkeypatch.setattr(runner.subprocess, "run", hang)
    hung = subprocess_execute(tmp_path, base_env={})(cell(), spec)
    for reply, text, outcome in ((died, "code 3: boom", "failed"), (hung, "did not finish", "timeout")):
        assert text in str(reply.error)
        record = score(cell(), reply, "m")
        assert record.outcome == outcome and record.total_tokens == spec.max_tokens and record.tokens_estimated


def test_procedural_memory_without_a_store_does_not_run(tmp_path):
    layer = LayerToggleConfig.of(["procedural_memory"])
    with pytest.raises(BrokenHarness, match="no skill store"):
        subprocess_execute(tmp_path, base_env={})(cell(config=layer), Limits().spec(MODEL, offline=True))


def test_manifests_of_a_plan_are_told_apart():
    made = manifests(plan(models=[MODEL, ModelTier(model_id="model-b")]))
    assert len({m.identity for m in made}) == 4
