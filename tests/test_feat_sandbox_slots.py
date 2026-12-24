"""TRIBOS_SANDBOX_MAX_CONCURRENCY and TRIBOS_SANDBOX_STRICT_LIMITS reach the Python runner, and a refused run leaves no
folder behind (audit findings S2 and S3)."""

from __future__ import annotations

import os
import threading
from typing import Any

import pytest

from tribos.agentic.sandbox import backends, container, runner
from tribos.agentic.sandbox.backends import ExecutionRequest


@pytest.fixture
def slots(monkeypatch: pytest.MonkeyPatch) -> runner.RunSlots:
    fresh = runner.RunSlots()
    monkeypatch.setattr(runner, "_RUN_SLOTS", fresh)
    return fresh


@pytest.fixture
def run_folders(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    """Every run folder of the test goes here."""
    monkeypatch.setattr(runner.tempfile, "tempdir", str(tmp_path))
    return tmp_path


def _request(code: str = "result = 1\n", timeout_s: int = 20) -> ExecutionRequest:
    return ExecutionRequest(code=code, engine="python", timeout_s=timeout_s)


def test_the_slots_follow_the_setting(monkeypatch: pytest.MonkeyPatch, slots: runner.RunSlots) -> None:
    monkeypatch.setenv("TRIBOS_SANDBOX_MAX_CONCURRENCY", "1")
    assert slots.acquire(0) and not slots.acquire(0)
    monkeypatch.setenv("TRIBOS_SANDBOX_MAX_CONCURRENCY", "2")
    assert slots.acquire(0) and not slots.acquire(0)
    slots.release()
    assert slots.acquire(0)


def test_a_waiting_run_gets_the_slot_that_is_freed(monkeypatch: pytest.MonkeyPatch, slots: runner.RunSlots) -> None:
    monkeypatch.setenv("TRIBOS_SANDBOX_MAX_CONCURRENCY", "1")
    assert slots.acquire(0)
    threading.Timer(0.1, slots.release).start()
    assert slots.acquire(10)


def test_a_run_waits_as_long_as_the_runs_ahead_of_it_may_take() -> None:
    assert runner.queue_wait_s(5) == runner.queue_timeout_s
    assert runner.queue_wait_s(runner.queue_timeout_s + 60) == runner.queue_timeout_s + 60


@pytest.mark.parametrize("backend", ["runner", "container"])
def test_a_run_over_the_limit_is_busy_and_leaves_nothing(monkeypatch: pytest.MonkeyPatch, slots: runner.RunSlots,
                                                         run_folders: Any, backend: str) -> None:
    monkeypatch.setenv("TRIBOS_SANDBOX_MAX_CONCURRENCY", "1")
    monkeypatch.setattr(runner, "queue_wait_s", lambda _t: 0.05)
    monkeypatch.setattr(container, "_container_engine", lambda: "docker")
    assert slots.acquire(0)
    report = backends.run_python(_request()) if backend == "runner" else container.ContainerBackend().run(_request())
    assert report["status"] == "busy"
    assert os.listdir(run_folders) == [] and slots.in_use == 1


def test_a_finished_run_gives_its_slot_back(slots: runner.RunSlots, run_folders: Any) -> None:
    report = backends.run_python(_request("result = 1 + 1\n", timeout_s=60))
    assert (report["status"], report["result"]) == ("ok", 2)
    assert slots.in_use == 0 and os.listdir(run_folders) == []


def test_a_run_that_cannot_start_gives_its_slot_back(monkeypatch: pytest.MonkeyPatch, slots: runner.RunSlots) -> None:
    def no_space(**_kwargs: Any) -> str:
        raise OSError("no space left")

    monkeypatch.setattr(runner.tempfile, "mkdtemp", no_space)
    monkeypatch.setattr(container, "_container_engine", lambda: "docker")
    assert backends.run_python(_request())["status"] == "failed"
    assert container.ContainerBackend().run(_request())["status"] == "failed"
    assert slots.in_use == 0


@pytest.mark.parametrize(("strict", "status"), [("1", "failed"), ("0", "ok")])
def test_strict_limits_fail_a_run_without_its_limits(monkeypatch: pytest.MonkeyPatch, slots: runner.RunSlots,
                                                     strict: str, status: str) -> None:
    degraded = '_LIMITS = {"memory": "none", "cpu": "none", "processes": "unrestricted", "degraded": False'
    assert degraded in runner._BOOTSTRAP
    # The limits are "applied", then the child reports that one was not.
    boot = runner._BOOTSTRAP.replace("def _main():", '_LIMITS.update(degraded=True, degraded_reason="no job")\n\n\ndef _main():')
    assert boot != runner._BOOTSTRAP
    monkeypatch.setattr(runner, "_BOOTSTRAP", boot)
    monkeypatch.setenv("TRIBOS_SANDBOX_STRICT_LIMITS", strict)
    report = backends.run_python(_request(timeout_s=60))
    assert report["status"] == status
    if status == "failed":
        assert "could not enforce its resource limits: no job" in report["error"]


def test_a_normal_run_passes_in_strict_mode(monkeypatch: pytest.MonkeyPatch, slots: runner.RunSlots) -> None:
    monkeypatch.setenv("TRIBOS_SANDBOX_STRICT_LIMITS", "1")
    if os.name != "nt":
        pytest.skip("whether every POSIX limit applies depends on the host")
    assert backends.run_python(_request(timeout_s=60))["status"] == "ok"
