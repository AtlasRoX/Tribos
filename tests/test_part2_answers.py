"""An answer is never lost or shortened without a word: revisions, continuations, follow-ups on research projects and the
figures of a sandbox run."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

import pytest

from tests.agentic_fakes import collect_events, make_agentic_orchestrator
from tribos.agentic import campaign as cmod
from tribos.agentic import config as agent_config
from tribos.agentic import jobs as jobs_mod
from tribos.agentic.research import judge as jd
from tribos.agentic.research import loop as loop_mod
from tribos.agentic.sandbox import gateway as gw
from tribos.agents import authoritative_orchestrator as orch_module
from tribos.agents.orchestration.whole_answer import flagged_sentences, lost_from

QUESTION = ("A simply supported steel beam of span 3 m carries a central load of 5 kN. E = 200 GPa, I = 8.0e-6 m^4, half depth "
            "75 mm. Find (a) the maximum bending moment, (b) the maximum bending stress and (c) the maximum deflection.")
PART_A = ("### (a) Bending moment\nThe largest bending moment is $M = \\frac{5000 \\times 3}{4} = 3750\\ \\text{N·m}$, at midspan "
          "under the load.\n\n")
PART_B = ("### (b) Stress\nThe bending stress is $\\sigma = \\frac{3750 \\times 0.075}{8.0\\times10^{-6}} = 35.2\\ \\text{MPa}$, well "
          "below the yield strength of the steel.\n\n")
PART_C = ("### (c) Deflection\nThe deflection at midspan is $\\delta = \\frac{5000 \\times 3^3}{48 \\times 200\\times10^9 \\times "
          "8.0\\times10^{-6}} = 17.6\\ \\text{mm}$, against a limit of span/360, which is 8.3 mm. The beam is stiff enough.")
DRAFT = PART_A + PART_B + PART_C
CORRECTED = DRAFT.replace("17.6", "1.76")
REMARK = "I corrected the deflection in part (c); the other parts of the answer are unchanged."
ONLY_THE_FIX = ("The corrected deflection at midspan is $\\delta = 1.76\\ \\text{mm}$, so the beam of 3 m span under the central load of "
                "5 kN stays below the limit of 8.3 mm.")
WITHOUT_B = PART_A + "### (c) Deflection\nThe deflection is $\\delta = 1.76\\ \\text{mm}$, below the limit of 8.3 mm."


class RateLimitError(Exception):
    pass


def answer(monkeypatch, tmp_path, plan: list[Any], query: str = QUESTION, **kwargs: Any) -> tuple[Any, list[dict[str, Any]], int]:
    """One run whose writing model gives `plan` in turn: (text, finish reason), an exception, or both of them (text shown,
    then the exception)."""
    orch, _calls, _llm = make_agentic_orchestrator(monkeypatch, tmp_path)
    real = orch_module.astream_with_reasoning
    calls = [0]

    async def fake(llm, messages, on_reasoning=None, on_text=None, total_timeout=None, on_finish=None, on_usage=None):
        if "[phase:" in str(getattr(messages[0], "content", ""))[:40]:
            return await real(llm, messages, on_reasoning=on_reasoning, on_text=on_text, on_finish=on_finish)
        step = plan[min(calls[0], len(plan) - 1)]
        calls[0] += 1
        if isinstance(step, Exception):
            raise step
        text, end = step
        if on_text:
            await on_text(text)
        if isinstance(end, Exception):
            raise end
        if on_finish:
            on_finish(end)
        return text, ""

    monkeypatch.setattr(orch_module, "astream_with_reasoning", fake)
    monkeypatch.setenv("TRIBOS_BEST_OF_N", "0")
    res, events = asyncio.run(collect_events(orch, query=query, thread_id="t", framework=agent_config.AGENTIC, **kwargs))
    return res, events, calls[0]


def shown(events: list[dict[str, Any]]) -> str:
    """The text on the screen after the last event."""
    text = ""
    for e in events:
        if e.get("type") == "content_reset":
            text = ""
        elif e.get("type") == "content_delta":
            text += e["delta"]
    return text


def titles(events: list[dict[str, Any]]) -> list[str]:
    return [str((e.get("data") or e).get("title") or "") for e in events]


# ------------------------------------------------------------------------------------------------- the revision is whole


@pytest.mark.parametrize("reply", [REMARK, ONLY_THE_FIX, WITHOUT_B])
def test_a_revision_that_is_not_whole_keeps_the_draft(monkeypatch, tmp_path, reply):
    res, events, calls = answer(monkeypatch, tmp_path, [(DRAFT, "stop"), (reply, "stop")])
    assert calls == 2
    assert "3750" in res.response and "35.2" in res.response
    assert "### (b) Stress" in res.response
    assert any("not complete" in t for t in titles(events))


def test_a_whole_revision_is_accepted(monkeypatch, tmp_path):
    res, _events, _calls = answer(monkeypatch, tmp_path, [(DRAFT, "stop"), (CORRECTED, "stop")])
    assert "1.76" in res.response and "17.6" not in res.response and "35.2" in res.response


def defect(**kw: Any) -> SimpleNamespace:
    return SimpleNamespace(**{"sentence": None, "claim": None, "description": "", **kw})


HEATER = "The current is 10 A and the resistance is 23 Ω. The energy used in 3 h is 34.8 MJ."
HEATER_Q = "A heater of 2300 W runs on 230 V for 3 h. Find the current, the resistance and the energy."
ENERGY = [defect(claim="The energy used in 3 h is 34.8 MJ")]


@pytest.mark.parametrize("revised", [
    HEATER.replace("34.8", "24.8"),
    "The current is 10.0 A. The resistance is 23.0 ohm. Over 3 h the heater uses 24.8 MJ of energy.",  # reworded, split
    "The current is 10 A and the resistance is 23 Ω.",  # only the statement at fault is gone
    "The current is 10 A and the resistance is 0.023 kΩ. The energy used in 3 h is 24.8 MJ.",  # another multiple of the unit
])
def test_a_revision_may_reword_and_drop_what_was_flagged(revised):
    assert lost_from(HEATER, revised, ENERGY, HEATER_Q) is None


@pytest.mark.parametrize("revised", [
    "",
    "The energy used in 3 h is 24.8 MJ.",
    "The current is 10 A. The energy used in 3 h is 24.8 MJ, from E = P t with the time in seconds.",
    "The current and the resistance are right. I corrected the energy to 24.8 MJ.",
])
def test_a_short_answer_without_headings_keeps_its_other_results(revised):
    assert lost_from(HEATER, revised, ENERGY, HEATER_Q)


def test_values_that_rest_on_a_corrected_one_may_change_or_go():
    draft = "The area is 0.20 m². The flow is 0.60 m³/s for a speed of 3 m/s. The mass flow is therefore 600 kg/s."
    wrong = [defect(sentence="The area is 0.20 m².")]
    question = "Water flows at 3 m/s in a pipe of 0.2 m diameter. Find the mass flow."
    follows = "The area is 0.0314 m². The flow is 0.0942 m³/s for a speed of 3 m/s. The mass flow is therefore 94.2 kg/s."
    assert lost_from(draft, follows, wrong, question) is None
    assert lost_from(draft, "The area is 0.0314 m². The speed is 3 m/s.", wrong, question)


def test_a_table_and_a_program_belong_to_the_answer():
    table = "| Load (kW) | Loss (W) |\n|---|---|\n| 10 | 152 |\n| 20 | 344 |\n| 30 | 611 |"
    draft = f"Losses at three loads:\n\n{table}\n\nThe loss at 30 kW is 5 percent."
    wrong = [defect(sentence="The loss at 30 kW is 5 percent.")]
    assert lost_from(draft, draft.replace("5 percent", "2.0 percent"), wrong) is None
    assert lost_from(draft, "The loss at 30 kW is 2.0 percent, which follows from 611 W over 30 kW, so it is small.", wrong)
    code = "```python\nx = 41.7\nprint(x * 1234)\n```"
    with_code = f"The mean is 7.25 m.\n\n{code}\n\nThe sum is 9.99 m."
    wrong = [defect(sentence="The sum is 9.99 m.")]
    other = with_code.replace("x = 41.7", "x = 41.75").replace("9.99", "14.5")
    assert lost_from(with_code, other, wrong) is None  # a number in a program is no result of the answer


def test_a_defect_of_the_whole_answer_leaves_room_but_not_for_a_remark():
    whole = [defect(description="Response does not appear to address the primary focus of the user inquiry.")]
    assert flagged_sentences(DRAFT, whole) == ([], False)
    assert lost_from(DRAFT, REMARK, whole, QUESTION)
    assert lost_from(DRAFT, WITHOUT_B, whole, QUESTION)
    shorter = ("(a) The moment is PL/4 at midspan, under the load.\n\n(b) The stress follows from the flexure formula and is far below "
               "yield.\n\n(c) The deflection is $PL^3/(48EI)$, below the limit; the values were not computed in this run.")
    assert lost_from(DRAFT, shorter, whole, QUESTION) is None


def test_a_reply_about_the_change_is_no_answer_even_when_everything_was_flagged():
    draft = "The answer is 17.6 MJ."
    wrong = [defect(sentence=draft)]
    assert lost_from(draft, "I corrected it.", wrong)
    assert lost_from(draft, "The answer is 24.8 MJ.", wrong) is None


# ---------------------------------------------------------------------------------------------- an answer without its end

EXPLAIN = "Explain how a simply supported beam carries a central load: (a) moment, (b) stress, (c) deflection"
FIRST = ("### (a) Bending moment\nThe bending moment of the beam is largest at midspan, under the load.\n\n### (b) Stress\nThe bending "
         "stress follows from the flexure formula, and it")


def cut(res: Any) -> dict[str, Any]:
    status = res.task_status if isinstance(res.task_status, dict) else res.task_status.model_dump()
    assert status["task_status"] == "partial" and status["can_retry"] is True
    assert any("output limit" in r for r in status["incomplete_reasons"])
    assert "The end of this answer is missing" in res.response
    return status


@pytest.mark.parametrize("failure", [RateLimitError("429 too many requests"), RuntimeError("connection dropped")])
def test_a_failed_continuation_keeps_what_was_written(monkeypatch, tmp_path, failure):
    res, events, calls = answer(monkeypatch, tmp_path, [(FIRST, "length"), failure], EXPLAIN)
    assert "largest at midspan" in res.response and "flexure formula" in res.response
    assert "Run Incomplete" not in res.response and "Run Failed" not in res.response
    assert "largest at midspan" in shown(events)
    cut(res)


def test_a_continuation_that_breaks_off_keeps_its_part_and_the_screen_agrees(monkeypatch, tmp_path):
    part = " grows with the distance from the neutral axis"
    res, events, _calls = answer(monkeypatch, tmp_path, [(FIRST, "length"), (part, RateLimitError("429"))], EXPLAIN)
    assert "and it grows with the distance" in res.response
    assert shown(events).count("neutral axis") == 1
    assert any("rate limit" in r for r in cut(res)["incomplete_reasons"])


def test_an_answer_that_stays_cut_off_says_so(monkeypatch, tmp_path):
    res, _events, _calls = answer(monkeypatch, tmp_path, [(FIRST, "length"), (" grows with the load and", "length"),
                                                          (" with the span, while $E = \\frac{", "length")], EXPLAIN)
    cut(res)
    before = res.response.split("> **The end of this answer")[0]
    assert before.count("$") % 2 == 0  # the open formula does not swallow the note


def test_no_budget_for_the_rest_is_reported_too(monkeypatch, tmp_path):
    from tribos.agentic import budget as budget_mod

    real = budget_mod.RunBudget.admit
    drafts = [0]

    def admit(self, phase, *args, **kwargs):
        if phase == "first_draft":
            drafts[0] += 1
            if drafts[0] > 1:
                raise budget_mod.BudgetExhausted("token budget used")
        return real(self, phase, *args, **kwargs)

    monkeypatch.setattr(budget_mod.RunBudget, "admit", admit)
    res, _events, _calls = answer(monkeypatch, tmp_path, [(FIRST, "length")], EXPLAIN)
    assert any("budget" in r for r in cut(res)["incomplete_reasons"])


def test_a_continuation_that_reaches_the_end_leaves_no_note(monkeypatch, tmp_path):
    rest = " grows with the load.\n\n### (c) Deflection\nThe deflection is largest at midspan and falls with the stiffness."
    res, _events, _calls = answer(monkeypatch, tmp_path, [(FIRST, "length"), (rest, "stop")], EXPLAIN)
    assert "falls with the stiffness" in res.response and "is missing" not in res.response
    status = res.task_status if isinstance(res.task_status, dict) else res.task_status.model_dump()
    assert not any("output limit" in r for r in status["incomplete_reasons"])


def test_a_whole_new_text_settles_a_cut_off_answer():
    from tribos.agents.orchestration.whole_answer import cut_off_note, settle_cut_off

    def run() -> SimpleNamespace:
        return SimpleNamespace(cut_off="the answer reached the output limit", answer_outline=[], resolved_query=QUESTION,
                               query=QUESTION, candidate_response=FIRST, output_contract=None)

    same_end = run()
    settle_cut_off(same_end, FIRST, FIRST.replace("largest", "greatest"))
    assert same_end.cut_off
    still_two_parts = run()
    settle_cut_off(still_two_parts, FIRST, FIRST + " grows with the load.")
    assert still_two_parts.cut_off
    whole = run()
    settle_cut_off(whole, FIRST, FIRST + " grows with the load.\n\n### (c) Deflection\nIt is largest at midspan.")
    assert whole.cut_off == ""
    fixed_form = run()
    fixed_form.output_contract = SimpleNamespace(strict_form=True)
    assert cut_off_note(fixed_form) == FIRST


# -------------------------------------------------------------------------------------- a follow-up on a research project

STOP = {"max_rounds": 3, "max_hours": 1, "max_test_runs": 5, "stagnation": 2, "ready_tests": 1}


@pytest.mark.parametrize("rounds, loop, reason", [
    ([{"progress": True, "concluded": True}], {}, "concluded"),
    ([{"progress": False}, {"progress": False}], {}, "stagnated"),
    ([{"progress": True}] * 3, {}, "round ceiling"),
    ([{"progress": True}], {"active_s": 4000.0}, "time ceiling"),
    ([{"progress": True}], {"test_runs": 5}, "test-run ceiling"),
])
def test_every_stop_is_counted_from_the_follow_up(rounds, loop, reason):
    project = {"loop": {"started_at": time.time(), **loop}, "rounds": list(rounds)}
    assert jd.stop_reason(project, **STOP) == reason
    project["loop"]["segment"] = {"rounds": len(rounds), "active_s": loop.get("active_s", 0.0), "test_runs": loop.get("test_runs", 0)}
    assert jd.stop_reason(project, **STOP) is None
    # The new segment has the same rules.
    project["rounds"] += rounds
    for key, value in loop.items():
        project["loop"][key] = 2 * value + 1
    assert jd.stop_reason(project, **STOP) == reason


def test_a_project_with_an_open_deliverable_is_not_concluded():
    project = {"loop": {"started_at": time.time()}, "rounds": [{"progress": True, "concluded": True}],
               "charter": {"deliverables": [{"id": "D1", "status": "done"}, {"id": "D2", "status": "open"}]}}
    assert jd.stop_reason(project, **STOP) is None
    project["charter"]["deliverables"][1]["status"] = "infeasible"
    assert jd.stop_reason(project, **STOP) == "concluded"


class ResearchModel:
    """Settles every deliverable that a finding of its own test serves, unless `settles` is False."""

    settles = True

    async def text(self, system: str, user: Any, **kw: Any) -> str:
        return "Analysis."

    async def json(self, system: str, user: str, **kw: Any) -> Any:
        if "pre-registered study plan" in system:
            return {"summary": "Compute.", "hypotheses": [],
                    "deliverables": [{"id": "D1", "title": "Compute S(10)", "acceptance": "a value", "tier": "computed"}],
                    "tests": [{"id": "T1", "title": "S(10)", "kind": "compute", "objective": "compute S(10)", "serves": ["D1"],
                               "tier": "computed"}]}
        if "Plan tests for the new deliverable" in user:
            return {"new_tests": []}  # the loop then plans one test itself
        done = [{"id": f"D{n}", "status": "done", "evidence": [f"F{n}"]} for n in range(1, 6)] if self.settles else []
        return {"deliverables": done, "hypotheses": [], "new_tests": [], "concluded": True, "headline": "Done."}


async def _finished(m: Any, cid: str) -> dict[str, Any]:
    deadline = time.monotonic() + 60
    while m.store.get(cid)["status"] in cmod.RUNNING and time.monotonic() < deadline:
        await asyncio.sleep(0.02)
    return m.store.get(cid)


@pytest.fixture
def project(tmp_path, monkeypatch):
    written = []

    async def compute(model, test, *, finding_id, **kw):
        return {"id": finding_id, "test_id": test["id"], "kind": "compute", "status": "passed", "tier": "replicated",
                "summary": f"value of {test['id']}", "quantities": [], "series": [], "figures": []}

    async def thesis(model, campaign, files_dir, *, effort):
        written.append(len(campaign["rounds"]))
        return {"status": "succeeded", "markdown": f"thesis {len(written)}", "chapters": [], "written_at": time.time()}

    async def runner(request, *, user_id, event_callback, run_control, api_key=None):
        return {"response": "Known [1].", "thread_id": "t", "task_status": {"task_status": "completed"}, "citations": {}}

    monkeypatch.setattr(loop_mod, "run_compute", compute)
    monkeypatch.setattr(loop_mod, "write_thesis", thesis)
    model = ResearchModel()

    def manager() -> Any:
        jobs = jobs_mod.JobManager(jobs_mod.JobStore(str(tmp_path / "jobs")), runner=runner, workers=1)
        m = cmod.CampaignManager(cmod.CampaignStore(str(tmp_path / "campaigns")), jobs=jobs)
        m.research_model = lambda c: model
        return m

    return SimpleNamespace(manager=manager, model=model, written=written)


def test_a_follow_up_on_a_concluded_project_runs_and_is_settled(project):
    async def go():
        m = project.manager()
        cid = (await m.submit("alice", "Study the sums of the first N squares in detail.", mode="loop"))["campaign_id"]
        first = await _finished(m, cid)
        assert first["loop"]["stop_reason"] == "concluded" and len(first["rounds"]) == 1
        await m.continue_(cid, "alice", "Also compute S(5000).")
        assert "previous" not in cmod.public_campaign(m.store.get(cid))["thesis"]
        return await _finished(m, cid)

    c = asyncio.run(go())
    assert c["status"] == "succeeded" and len(c["rounds"]) == 2
    assert [t["status"] for t in c["charter"]["tests"]] == ["passed", "passed"]
    assert [d["status"] for d in c["charter"]["deliverables"]] == ["done", "done"]
    assert c["loop"]["stop_reason"] == "concluded" and project.written == [1, 2]
    assert c["thesis"]["markdown"] == "thesis 2"


def test_a_follow_up_on_a_stagnated_project_runs(project, monkeypatch):
    # No strong finding and nothing settled: every round is one without progress.
    monkeypatch.setenv("TRIBOS_RESEARCH_STAGNATION_ROUNDS", "1")
    monkeypatch.setattr(loop_mod, "made_progress", lambda *a: project.model.settles)
    project.model.settles = False

    async def go():
        m = project.manager()
        cid = (await m.submit("alice", "Study the sums of the first N squares in detail.", mode="loop"))["campaign_id"]
        first = await _finished(m, cid)
        assert first["loop"]["stop_reason"] == "stagnated"
        project.model.settles = True
        await m.continue_(cid, "alice", "Also compute S(5000).")
        return len(first["rounds"]), await _finished(m, cid)

    before, c = asyncio.run(go())
    assert len(c["rounds"]) == before + 1 and c["loop"]["stop_reason"] == "concluded"
    assert c["charter"]["tests"][-1]["status"] == "passed"


def test_the_thesis_stays_when_no_new_round_could_run(project, monkeypatch):
    async def go():
        m = project.manager()
        cid = (await m.submit("alice", "Study the sums of the first N squares in detail.", mode="loop"))["campaign_id"]
        await _finished(m, cid)
        monkeypatch.setattr(loop_mod.ResearchLoop, "ready_tests", lambda self: [])
        await m.continue_(cid, "alice", "Also compute S(5000).")
        return await _finished(m, cid)

    c = asyncio.run(go())
    assert c["loop"]["stop_reason"] == "nothing left to run" and len(c["rounds"]) == 1
    assert c["thesis"]["markdown"] == "thesis 1" and project.written == [1]


# ------------------------------------------------------------------------------------------- the output of a sandbox run


def _run(monkeypatch, report: dict[str, Any]) -> dict[str, Any]:
    from tribos.agentic.sandbox.backends import empty_report

    class Backend:
        name = "fake"
        os_isolated = True

        def run(self, request):
            return {**empty_report("ok", None), **report}

    monkeypatch.setattr(gw, "_select_backend", lambda engine: (Backend(), None))
    return gw.execute("result = 1\n")


def _notes(report: dict[str, Any]) -> str:
    return json.dumps(report.get("notes"))


def test_a_large_vector_copy_does_not_cost_the_result(monkeypatch):
    source = {"name": "figure_1.png", "png_base64": "p" * 80_000, "svg": "s" * 4_000_000}
    small = {"name": "figure_2.png", "png_base64": "p" * 1000, "svg": "s" * 1000}
    out = _run(monkeypatch, {"result": {"u": 42.0}, "figures": [source, small], "tables": [{"a": 1}]})
    assert out["status"] == "ok" and out["error"] is None and out["result"] == {"u": 42.0}
    assert [len(f["png_base64"]) for f in out["figures"]] == [80_000, 1000]
    assert out["figures"][0]["svg"] is None and out["figures"][1]["svg"]  # only as much as needed
    assert out["tables"] == [{"a": 1}] and "figure_1.png" in _notes(out) and "figure_2" not in _notes(out)
    assert source["svg"]  # the backend's own report is untouched


def test_figures_go_before_tables_and_both_before_the_result(monkeypatch):
    big = {"name": "figure_1.png", "png_base64": "p" * 3_500_000, "svg": "s" * 10}
    small = {"name": "figure_2.png", "png_base64": "p" * 1000, "svg": None}
    out = _run(monkeypatch, {"result": 42, "figures": [big, small], "tables": ["t"]})
    assert out["status"] == "ok" and out["result"] == 42 and [f["name"] for f in out["figures"]] == ["figure_2.png"]
    assert out["tables"] == ["t"] and "figure_1.png" in _notes(out)
    out = _run(monkeypatch, {"result": 42, "figures": [], "tables": ["a", "b" * 3_500_000]})
    assert out["status"] == "ok" and out["result"] == 42 and out["tables"] == ["a"] and "table 2" in _notes(out)


def test_a_result_that_is_too_large_by_itself_still_fails(monkeypatch):
    out = _run(monkeypatch, {"result": "x" * 3_500_000, "figures": [{"png_base64": "p", "svg": None}]})
    assert out["status"] == "error" and "size limit" in out["error"] and len(str(out["result"])) < 200


def test_a_run_that_fits_is_left_alone(monkeypatch):
    out = _run(monkeypatch, {"result": 1, "figures": [{"name": "f", "png_base64": "p", "svg": "s"}]})
    assert out["figures"][0]["svg"] == "s" and out["notes"] == []
