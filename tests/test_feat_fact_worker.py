"""The exact-fact modules share one wall-clock budget and run in a process that is stopped when it is spent."""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from types import SimpleNamespace

import pytest

from tribos.agents.orchestration import presentation
from tribos.writer import fact_worker
from tribos.writer.poly_facts import compute_poly_facts

# A child whose modules are these stand-ins: "slow" works until it is killed, "echo" answers with the question.
_FAKE_CHILD = """
import json, sys, types
sys.path[:] = json.loads(sys.stdin.buffer.readline())
from tribos.writer import fact_worker as worker
def slow(question):
    while True: pass
def nap(question):
    import time; time.sleep(0.4)
def broken(question): raise ValueError("cannot do that")
def noisy(question): print("text on stdout"); return {"parameters": [question]}
def environment(question):
    import os; return {"names": sorted(os.environ)}
sys.modules["fakes"] = module = types.ModuleType("fakes")
worker.MODULES = {f.__name__: ("fakes", f.__name__) for f in (slow, nap, broken, noisy, environment)}
for name, (_m, function) in worker.MODULES.items(): setattr(module, name, globals()[function])
worker.serve()
"""


@pytest.fixture
def fake_child(monkeypatch):
    """Fresh workers with the stand-in modules; every process started is recorded and ended afterwards."""
    fact_worker.close()
    monkeypatch.setattr(fact_worker, "_BOOT", _FAKE_CHILD)
    started: list[subprocess.Popen] = []
    create = fact_worker._Worker.__init__

    def record(self) -> None:
        create(self)
        started.append(self.process)

    monkeypatch.setattr(fact_worker._Worker, "__init__", record)
    yield started
    fact_worker.close()
    for process in started:
        process.kill()


def _run(question: str = "q") -> SimpleNamespace:
    async def nothing(*args, **kwargs):
        return None

    return SimpleNamespace(clean_query=question, resolved_query=question, query=question, answer_outline=None,
                           tool_results={}, execution_artifacts={}, emit=nothing, send=nothing, agent_options={},
                           agent_state=None, run_id="r", user_id="u", synthesis_model="", api_key=None)


def _modules(monkeypatch, stereo: str, *names: str) -> None:
    monkeypatch.setattr(fact_worker, "STEREO_MODULE", stereo)
    monkeypatch.setattr(fact_worker, "FACT_MODULES", dict.fromkeys(names, ("fakes", "")))


def test_a_module_past_its_time_is_stopped_and_its_process_is_gone(fake_child):
    asyncio.run(fact_worker.compute("noisy", "warm", 30))
    began = time.monotonic()
    with pytest.raises(TimeoutError, match="slow"):
        asyncio.run(fact_worker.compute("slow", "q", 1.0))
    assert time.monotonic() - began < 6
    assert len(fake_child) == 1 and fake_child[0].poll() is not None  # not left running, as a thread was


def test_a_cancelled_run_stops_the_process(fake_child):
    async def scenario() -> None:
        await fact_worker.compute("noisy", "warm", 30)
        task = asyncio.create_task(fact_worker.compute("slow", "q", 60))
        await asyncio.sleep(0.5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(asyncio.wait_for(scenario(), 40))
    fake_child[0].wait(timeout=10)


def test_the_modules_of_a_question_share_one_budget(monkeypatch, fake_child):
    """Each used to get the whole limit for itself, so eight modules could take eight times as long."""
    asyncio.run(fact_worker.compute("noisy", "warm", 30))
    monkeypatch.setattr(presentation, "FACTS_TIMEOUT_S", 1.0)
    monkeypatch.setattr(fact_worker, "compute", (calls := _Recorder(fact_worker.compute)))
    _modules(monkeypatch, "nap", *(["nap"] * 1), "slow", "noisy")
    began = time.monotonic()
    run = _run()
    asyncio.run(presentation.compute_results(run))
    assert time.monotonic() - began < 6
    assert [name for name, _left in calls.seen] == ["nap", "nap", "slow"]
    left = [seconds for _name, seconds in calls.seen]
    assert left[0] > left[1] > left[2] and left[2] < 0.3
    assert run.tool_results == {} and fake_child[0].poll() is not None


class _Recorder:
    def __init__(self, real):
        self.real, self.seen = real, []

    async def __call__(self, module, question, seconds):
        self.seen.append((module, seconds))
        return await self.real(module, question, seconds)


def test_a_failed_module_keeps_its_worker_and_prints_do_not_disturb_the_replies(fake_child):
    with pytest.raises(fact_worker.FactWorkerError, match="ValueError: cannot do that"):
        asyncio.run(fact_worker.compute("broken", "q", 30))
    assert asyncio.run(fact_worker.compute("noisy", "x²", 30)) == {"parameters": ["x²"]}
    assert len(fake_child) == 1


def test_the_worker_gets_no_keys(monkeypatch, fake_child):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("TRIBOS_API_TOKENS", "token:user")
    monkeypatch.setenv("TRIBOS_JWT_SECRET", "secret")
    names = asyncio.run(fact_worker.compute("environment", "q", 30))["names"]
    assert not {"OPENAI_API_KEY", "TRIBOS_API_TOKENS", "TRIBOS_JWT_SECRET"} & set(names)
    assert "PATH" in {n.upper() for n in names}


def test_a_dead_worker_is_replaced(fake_child):
    asyncio.run(fact_worker.compute("noisy", "a", 30))
    fake_child[0].kill()
    fake_child[0].wait(timeout=10)
    assert asyncio.run(fact_worker.compute("noisy", "b", 30)) == {"parameters": ["b"]}
    assert len(fake_child) == 2


def test_the_real_modules_answer_as_they_do_in_this_process():
    import json

    question = "Is P(x,y) = x^2 - 2xy + y^2 + 1 nonnegative, and is it a sum of squares?"
    expected = json.loads(json.dumps(compute_poly_facts(question), default=fact_worker._plain))
    assert asyncio.run(fact_worker.compute("poly", question, 60)) == expected
    assert asyncio.run(fact_worker.compute("ode", "What is the speed of light?", 60)) is None


def test_the_stage_still_computes_the_facts_before_drafting():
    run = _run("Isolate the real roots of p(x) = x^5 - 4x + 2 and list them.")
    asyncio.run(presentation.compute_results(run))
    data = run.tool_results[presentation.COMPUTED_RESULTS].data
    assert data["kind"] == "polynomial_roots" and all(c["passed"] for c in data["checks"])


def test_a_child_left_alone_ends_itself(fake_child, monkeypatch):
    """The parent may be gone: nobody kills the child then."""
    worker = fact_worker._Worker()
    worker._send('{"module": "slow", "question": "q", "seconds": -4.5}')  # its own limit is 5 s later
    assert worker.process.wait(timeout=30) == 1
    assert os.getpid() != worker.process.pid
