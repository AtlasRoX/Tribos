"""Background jobs that still waited when the app was closed run after the next start, without another job to wake them."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from tribos.agentic import jobs as jobs_mod


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIBOS_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("TRIBOS_CAMPAIGNS_DIR", str(tmp_path / "campaigns"))
    yield jobs_mod.JobStore(str(tmp_path / "jobs"))
    jobs_mod.set_job_manager(None)


def _submitted(store, message, **more):
    return store.create("u", {"message": message, "thread_id": "t"}, **more)["job_id"]


def test_a_waiting_job_runs_after_a_start(store):
    waiting, step, running = _submitted(store, "q1"), _submitted(store, "step", origin="campaign"), _submitted(store, "q2")
    store.update(running, status="running")
    ran = []

    async def runner(request, **_):
        ran.append(request["message"])
        return {"response": "42"}

    manager = jobs_mod.JobManager(jobs_mod.JobStore(store.storage_dir), runner=runner, workers=1)
    jobs_mod.set_job_manager(manager)
    from app.backend.main import app

    with TestClient(app):
        end = time.monotonic() + 20
        while store.get(waiting)["status"] in jobs_mod.ACTIVE and time.monotonic() < end:
            time.sleep(0.02)
    assert store.get(waiting)["status"] == "succeeded"
    assert ran == ["q1"]
    assert store.get(running)["status"] == "interrupted"  # it may have cost money already: the user resumes it
    # The project submits its step again, so the old one neither runs twice nor counts as waiting.
    assert store.get(step)["status"] == "cancelled" and "research project" in store.get(step)["error"]
    assert store.count_active("u") == 0


def test_nothing_is_started_when_no_job_waits(store):
    manager = jobs_mod.JobManager(store, workers=1)
    manager.run_waiting()  # outside an event loop: it would fail if it started workers
    assert not manager._workers
