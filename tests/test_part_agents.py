"""The working phases of a run: what one of them computed, or could not do, reaches the model, the next phase and the
writer."""

from __future__ import annotations

import asyncio
import io
import json
from types import SimpleNamespace

import pytest

from tests.agentic_fakes import ScriptedLLM
from tests.fakes import build_recording_registry
from tests.test_agentic_planning import _ctx, make_state
from tests.test_feat_engineering_loop import BEAM, QUESTION, TOOL, _call, _finish, _run, _summary
from tests.test_sandbox import _prov, upload_store  # noqa: F401
from tribos.agentic import analyst
from tribos.agentic.budget import RunBudget
from tribos.agentic.codeact import solve
from tribos.agentic.engineering_loop import EngineeringLoopPhase
from tribos.agentic.fit import FitPhase
from tribos.agentic.plan_execute import PlanExecutePhase
from tribos.agentic.sandbox import bound_scope, current_scope, resolve_inputs
from tribos.agentic.sandbox.session import CellResult
from tribos.extensions.engcalc import register_tools
from tribos.harness.engineering_gates import review_finish
from tribos.tools.registry import ToolResult


# The engineering loop -----------------------------------------------------------------------------------------------
def _loop_state(replies, budget=None):
    registry, _ = build_recording_registry()
    register_tools(registry)
    prompts: list[str] = []

    def model(_system, user):
        prompts.append(user)
        reply = replies[min(len(prompts), len(replies)) - 1]
        return json.dumps(reply() if callable(reply) else reply)

    state, steps, _ = make_state(registry, ctx=_ctx(QUESTION), llm=ScriptedLLM({"engineering_loop": model}), budget=budget)
    return state, prompts, steps


def test_a_looked_up_value_alone_does_not_count_as_a_worked_question(monkeypatch):
    monkeypatch.setattr("tribos.agentic.engineering_loop.EngineeringLoopPhase._done",
                        staticmethod(lambda nodes, _results: {"n1": ("substrate_material_lookup", {"E": 200})} if nodes else {}))
    bad = _call(inputs={**BEAM, "colour": "red"})
    state, _prompts, steps = _loop_state([bad])
    asyncio.run(EngineeringLoopPhase().run(state))
    assert steps[-1]["status"] == "error" and steps[-1]["title"] == "No calculation succeeded"
    assert "engineering_loop_done" not in state.bag and PlanExecutePhase().applies(state)


def test_calls_beyond_the_limit_of_a_turn_are_reported_to_the_model():
    calls = [_call(f"n{i}", {**BEAM, "length": f"{i} m"})["calls"][0] for i in range(1, 6)]
    state, prompts, _ = _run([{"think": "five beams", "calls": calls, "last": True}, _call("n6", {**BEAM, "length": "5 m"}, last=True)])
    assert len(prompts) == 2 and "n5: NOT RUN: only 4 calls run in one turn" in prompts[1]
    assert sum(n["status"] == "done" for n in state.artifacts["agent_plan"]["nodes"]) == 5


def test_the_loop_leaves_time_for_the_next_phase():
    budget = RunBudget(max_seconds=100.0)

    def slow(reply):
        def answer():
            budget.started -= 35.0  # the model thinks for 35 s
            return reply
        return answer

    refused = [slow(_call(f"n{i}", {**BEAM, "colour": f"red{i}"})) for i in range(1, 9)]
    state, prompts, _ = _loop_state(refused, budget)
    asyncio.run(EngineeringLoopPhase().run(state))
    assert len(prompts) == 2 and "kept for the next steps" in state.artifacts["engineering_loop"]["stopped"]
    assert budget.remaining_seconds() > 25 and not budget.exhausted()


def test_with_a_result_the_loop_gets_one_turn_to_finish_when_its_time_is_over():
    budget = RunBudget(max_seconds=100.0)

    def first():
        budget.started -= 70.0
        return _call()

    state, prompts, _ = _loop_state([first, _finish()], budget)
    asyncio.run(EngineeringLoopPhase().run(state))
    assert len(prompts) == 2 and "This is your last turn" in prompts[1]
    assert _summary(state)["confirmed_results"][0]["value"] == 28.125


def test_a_confirmed_result_survives_a_stop_at_the_time_limit():
    registry, _ = build_recording_registry()
    register_tools(registry)
    two_parts = QUESTION + "\n(a) The deflection.\n(b) The stress."
    state, _steps, _ = make_state(registry, ctx=_ctx(two_parts), llm=ScriptedLLM({}))
    replies = iter([_call(), _finish()])  # part (b) is missing, so the finish is sent back

    async def reply(*_args, **_kw):
        found = next(replies, None)
        if found is None:
            await asyncio.sleep(30)
        return found

    state.llm.json = reply

    async def run():
        await asyncio.wait_for(EngineeringLoopPhase().run(state), timeout=5)

    with pytest.raises(TimeoutError):
        asyncio.run(run())
    assert _summary(state)["confirmed_results"][0]["value"] == 28.125
    assert _summary(state)["stopped_early"]


# The review of a finish ---------------------------------------------------------------------------------------------
STEPS = {"n1": (TOOL, {"results": [{"name": "deflection", "value": 0.028125, "unit": "m", "display_value": 28.125, "display_unit": "mm"},
                                   {"name": "stress", "value": 1250.0, "unit": "MPa"}]})}


@pytest.mark.parametrize(("value", "unit", "expected"), [
    ("28.1 mm", "", (28.1, "mm")), ("1,250", "MPa", (1250.0, "MPa")), ("1.25×10^3 MPa", "", (1250.0, "MPa")), ("28.1", "mm", (28.1, "mm")),
])
def test_a_value_written_as_text_is_compared_like_a_number(value, unit, expected):
    review = review_finish({"results": [{"quantity": "x", "value": value, "unit": unit, "from": "n1"}]}, STEPS)
    assert not review.problems and (review.results[0]["value"], review.results[0]["unit"]) == expected


def test_a_wrong_value_written_as_text_is_not_confirmed():
    review = review_finish({"results": [{"quantity": "deflection", "value": "35.7 mm", "from": "n1"}]}, STEPS)
    assert not review.results and "not in that step's output" in review.problems[0]
    words = review_finish({"results": [{"quantity": "regime", "value": "2 or 3 passes", "from": "n1"}]}, STEPS)
    assert words.results[0]["value"] == "2 or 3 passes"


def test_a_list_of_values_is_checked_one_by_one():
    row = {"quantity": "x", "value": [28.125, 99.0], "unit": "mm", "from": "n1"}
    review = review_finish({"results": [row]}, STEPS)
    assert [(r["quantity"], r["value"]) for r in review.results] == [("x (1)", 28.125)] and review.unconfirmed == ["x (2)"]


# The tool plan ------------------------------------------------------------------------------------------------------
def test_a_plan_with_a_wrong_argument_is_sent_back_once():
    registry, calls = build_recording_registry()
    prompts: list[str] = []

    def planner(_system, user):
        prompts.append(user)
        args = {"target": "BRAF"} if len(prompts) == 1 else {"target_symbol": "BRAF"}
        return json.dumps({"rationale": "x", "nodes": [{"id": "n1", "tool": "targetgraph_kegg_pathways", "args": args, "purpose": "pathways"}]})

    state, _steps, _ = make_state(registry, llm=ScriptedLLM({"plan_execute": planner, "plan_join": '{"decision": "finish"}'}))
    asyncio.run(PlanExecutePhase().run(state))
    assert "unknown argument(s) target" in prompts[1]
    assert [n["status"] for n in state.artifacts["agent_plan"]["nodes"]] == ["done"]


# The Python session -------------------------------------------------------------------------------------------------
class _Session:
    def __init__(self):
        self.history = []

    def run(self, code):
        self.history.append(CellResult(code=code, status="ok", stdout="v = 4.2"))
        return self.history[-1]


def _solve(replies, **kw):
    seen: list[str] = []

    async def ask(_system, messages):
        seen.append(messages[-1][1])
        reply = replies[len(seen) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    return asyncio.run(solve("q", ask, session=_Session(), **kw)), seen


CELL = "```python\nprint('v =', 4.2)\n```"


def test_a_failed_model_call_keeps_the_cells_that_ran():
    data, _ = _solve([CELL, TimeoutError()])
    assert data["ok_cells"] == 1 and "TimeoutError" in data["stopped"]
    with pytest.raises(TimeoutError):  # nothing ran: the caller reports the failure
        _solve([TimeoutError()])


@pytest.mark.parametrize("broken", ["", "The check:\n```python\nfrom scipy.integrate import solve_ivp\ndef f(t, y"])
def test_an_empty_or_cut_reply_is_not_a_final_answer(broken):
    data, seen = _solve([CELL, broken, "FINAL ANSWER: 4.2"])
    assert data["final"] == "4.2" and data["stopped"] == "final answer" and "last reply was" in seen[2]
    data, _ = _solve([CELL, broken, broken])
    assert data["final"] == "" and data["stopped"] != "final answer"


# Attached data ------------------------------------------------------------------------------------------------------
def _put(store, name, data):
    return asyncio.run(store.create_from_stream("alice", [data], name, _prov()))


def _table(kind, columns):
    import pandas as pd

    frame, out = pd.DataFrame(columns), io.BytesIO()
    if kind == "xlsx":
        frame.to_excel(out, index=False)
        return out.getvalue()
    return (frame.to_json(orient="records") if kind == "json" else frame.to_csv(index=False)).encode()


@pytest.mark.parametrize("kind", ["csv", "xlsx", "json"])
def test_every_kind_of_table_is_previewed_and_read(monkeypatch, upload_store, kind):  # noqa: F811
    from tribos.extensions import sandbox as sandbox_ext

    monkeypatch.setenv("TRIBOS_SANDBOX", "on")
    rec = _put(upload_store, f"run.{kind}", _table(kind, {"t": [0.5, 1.5, 2.5], "x": [1.5, 2.5, 4.5]}))
    with bound_scope("alice", [rec.id]):
        (inp,), _ = resolve_inputs(current_scope(), [rec.id])
        text = analyst._preview_text(inp, analyst._preview(inp))
        report = sandbox_ext.run_analysis(analyst.deterministic_script(inp, "average of each column"), [rec.id])
    assert "columns (2): t [float64], x [float64]" in text and f"pd.read_{'excel' if kind == 'xlsx' else kind}(" in text
    assert report.success and report.data["result"]["highest_mean_columns"] == {"x": 2.8333, "t": 1.5}


def test_the_arrays_of_a_mat_file_are_named_to_the_model(upload_store):  # noqa: F811
    import numpy as np
    import scipy.io

    out = io.BytesIO()
    scipy.io.savemat(out, {"temperature": np.arange(10.0)})
    rec = _put(upload_store, "run.mat", out.getvalue())
    with bound_scope("alice", [rec.id]):
        (inp,), _ = resolve_inputs(current_scope(), [rec.id])
    text = analyst._preview_text(inp, analyst._preview(inp))
    assert "temperature [1x10" in text and "None" not in text


def _data_state(records, question, llm=None):
    registry, _ = build_recording_registry()
    from tribos.extensions import sandbox as sandbox_ext

    sandbox_ext.register_tools(registry)
    ctx = _ctx(question)
    ctx.attachments = [SimpleNamespace(id=r.id, kind="table", display_name=r.display_name) for r in records]
    state, steps, _ = make_state(registry, ctx=ctx, llm=llm)
    state.user_id = "alice"
    return state, steps


def test_two_attached_tables_are_both_analysed(monkeypatch, upload_store):  # noqa: F811
    monkeypatch.setenv("TRIBOS_SANDBOX", "on")
    records = [_put(upload_store, f"{name}.csv", _table("csv", {"t": [0.0, 1.0], "x": [v, v]})) for name, v in (("a", 1.0), ("b", 3.0))]
    code = "import pandas as pd\nresult = {'gap': float(pd.read_csv('b.csv').x.mean() - pd.read_csv('a.csv').x.mean())}\n"
    llm = ScriptedLLM({"analyst": json.dumps({"plan": ["compare"], "code": code, "done": True})})
    state, _ = _data_state(records, "Compare the average x of the two datasets", llm)
    asyncio.run(analyst.AnalystPhase().run(state))
    assert 'file="a.csv"' in llm.prompts("analyst")[0] and 'file="b.csv"' in llm.prompts("analyst")[0]
    assert state.artifacts["sandbox_analysis"]["result"] == {"gap": 2.0}


def test_the_file_the_question_names_is_the_one_described(monkeypatch, upload_store):  # noqa: F811
    monkeypatch.setenv("TRIBOS_SANDBOX", "on")
    records = [_put(upload_store, f"{name}.csv", _table("csv", {"t": [0.0, 1.0], "x": [v, v]})) for name, v in (("first", 1.0), ("second", 3.0))]
    state, _ = _data_state(records, "What is the average of x in second.csv?")
    asyncio.run(analyst.AnalystPhase().run(state))
    assert state.artifacts["sandbox_analysis"]["result"]["highest_mean_columns"]["x"] == 3.0
    assert "first.csv" in state.scope_notes[-1]


@pytest.mark.parametrize(("question", "asks"), [
    ("Compare the average x of the two datasets", False), ("Do both runs have the same mean?", False),
    ("What is the average of x?", True),
])
def test_which_file_is_only_asked_when_one_is_meant(question, asks):
    from tribos.agentic.clarify import detect_signals

    ctx = _ctx(question)
    ctx.attachments = [SimpleNamespace(id=f"ds_{n}", kind="table", display_name=f"{n}.csv") for n in ("counts_a", "counts_b")]
    assert any(s["signal"] == "multiple_datasets" for s in detect_signals(ctx, question)) is asks


def test_a_fit_made_by_the_analysis_is_not_forbidden_by_the_fit_phase():
    state, _ = _data_state([], "Estimate the parameters of a Weibull distribution from my data")
    asyncio.run(FitPhase().run(state))
    assert state.scope_notes  # nothing was fitted, and the writer is told
    state, _ = _data_state([], "Estimate the parameters of a Weibull distribution from my data")
    state.artifacts["sandbox_analysis"] = {"status": "ok", "result": {"shape": 1.7}}
    asyncio.run(FitPhase().run(state))
    assert not state.scope_notes and "model_calibration" not in state.artifacts


def _fit_state(records):
    state, steps = _data_state(records, "Fit the model")
    fitted: list[dict] = []

    async def call_tool(_tool, **kwargs):
        fitted.append(kwargs)
        return ToolResult(success=False, tool_name="dynamis_fit_parameters", error="stopped here")

    state.call_tool = call_tool
    state.registry = SimpleNamespace(get_entry=lambda _name: object())
    return state, steps, fitted


def test_the_fit_uses_the_attached_file_that_holds_the_states(upload_store):  # noqa: F811
    records = [_put(upload_store, "notes.csv", _table("csv", {"n": [1, 2], "m": [3, 4]})),
               _put(upload_store, "run.csv", _table("csv", {"t": [0.0, 1.0, 2.0], "x": [1.0, 0.6, 0.4]}))]
    state, _steps, fitted = _fit_state(records)
    asyncio.run(FitPhase()._run_ode(state, {"rhs": {"x": "-k*x"}, "parameters": {"k": 1.0}, "initial_state": {"x": 1.0}}))
    assert records[1].id in fitted[0]["data_path"] and "stopped here" in state.scope_notes[-1]


def test_a_measurement_file_that_cannot_be_read_is_reported(monkeypatch, upload_store):  # noqa: F811
    def unreadable(path):
        raise ValueError(f"bad header in {path}")

    monkeypatch.setattr("tribos.dynamis.fitting.load_measurements", unreadable)
    record = _put(upload_store, "run.csv", _table("csv", {"t": [0.0, 1.0], "x": [1.0, 0.6]}))
    state, steps, fitted = _fit_state([record])
    asyncio.run(FitPhase()._run_ode(state, {"rhs": {"x": "-k*x"}, "parameters": {"k": 1.0}}))
    assert not fitted and steps[-1]["status"] == "error" and "run.csv could not be read" in steps[-1]["text"]
    assert "no fitted values" in state.scope_notes[-1] and "uploads" not in state.scope_notes[-1]
