"""How jobs are isolated, watched and judged (tribos/continuum/runner.py, drivers/run_steps.py)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tribos.continuum import runner as runner_module
from tribos.continuum.runner import (
    ContainerRunner,
    Limits,
    LocalRunner,
    SolverJob,
    Step,
    UnavailableRunner,
    default_runner,
)

LIMITS = Limits(timeout_s=60, memory_mb=1024, cpus=1.5, disk_mb=64)


def _python(code: str, name: str = "work", **changes: Any) -> Step:
    return Step(name, ("{python}", "-c", code), **changes)


def _run(tmp_path: Path, *steps: Step, limits: Limits = LIMITS, outputs: tuple[str, ...] = ("*.txt",), **files: bytes) -> Any:
    named = {name.replace("__", "/"): content for name, content in files.items()}
    return LocalRunner(limits).run(SolverJob("The test program", steps, named, outputs), tmp_path / "keep")


def test_a_job_leaves_the_files_it_was_asked_for(tmp_path: Path) -> None:
    run = _run(tmp_path, _python("open('b.txt','w').write(open('case/a').read()*2); open('c.bin','w'); print('hello')"),
               case__a=b"xy")
    assert run.ok and run.exit_code("work") == 0
    assert run.text("b.txt") == "xyxy" and run.text("work.log").strip() == "hello"
    assert sorted(run.files) == ["b.txt", "work.log"]
    assert run.environment == {"backend": "local", "isolated": False}


def test_a_missing_program_is_unavailable(tmp_path: Path) -> None:
    run = _run(tmp_path, Step("solve", ("no-such-solver-binary", "-i", "deck")), _python("print(1)", "after"))
    assert run.status == "solver_unavailable" and "no-such-solver-binary is not installed" in run.error
    assert run.exit_code("after") is None  # nothing ran in its place


def test_a_program_that_fails_stops_the_job(tmp_path: Path) -> None:
    run = _run(tmp_path, _python("print('bad deck'); raise SystemExit(3)"), _python("print(1)", "after"))
    assert run.status == "error" and "exit code 3" in run.error and "bad deck" in run.error
    assert run.exit_code("after") is None
    run = _run(tmp_path, _python("raise SystemExit(3)", may_fail=True), _python("print(1)", "after"))
    assert run.ok and run.exit_code("work") == 3 and run.exit_code("after") == 0


def test_a_program_past_its_time_is_stopped(tmp_path: Path) -> None:
    run = _run(tmp_path, _python("import time; time.sleep(60)", timeout_s=0.5))
    assert run.status == "timeout" and run.seconds < 30


@pytest.mark.parametrize(
    ("limits", "code", "reason"),
    [
        (Limits(60, 1024, 1, 1), "f=open('x','wb')\nfor _ in range(300): f.write(b'0'*100000); f.flush()\nimport time; time.sleep(60)", "1 MB"),
        (Limits(60, 60, 1, 64), "x=bytearray(b'1')*150_000_000\nimport time; time.sleep(60)", "60 MB of memory"),
    ],
)
def test_a_job_over_its_budget_is_stopped(limits: Limits, code: str, reason: str, tmp_path: Path) -> None:
    run = _run(tmp_path, _python(code), limits=limits)
    assert run.status == "over_budget" and reason in run.error and run.seconds < 40


def test_results_over_the_budget_are_named(tmp_path: Path) -> None:
    run = _run(tmp_path, _python("open('big.txt','w').write('0'*700_000); open('small.txt','w').write('1')"),
               limits=Limits(60, 1024, 1, 1))
    assert run.dropped == ["big.txt"] and "small.txt" in run.files


@pytest.mark.parametrize("name", ["../x", "/etc/passwd", "a/../../b", "-rf", "C:\\x", ""])
def test_a_file_name_stays_inside_the_job(name: str, tmp_path: Path) -> None:
    job = SolverJob("The test program", (_python("pass"),), {name: b""}, ())
    with pytest.raises(ValueError, match="safe file name"):
        LocalRunner(LIMITS).run(job, tmp_path)


@pytest.mark.skipif(os.name != "posix", reason="links need a privilege on Windows")
def test_a_link_is_not_followed_out_of_the_job(tmp_path: Path) -> None:
    (tmp_path / "secret").write_text("secret")
    run = _run(tmp_path, _python(f"import os; os.symlink({str(tmp_path / 'secret')!r}, 'x.txt')"))
    assert "x.txt" not in run.files


def test_the_job_does_not_see_the_servers_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("META_API_KEY", "sk-secret")
    run = _run(tmp_path, _python("import os; print(dict(os.environ))"))
    assert "sk-secret" not in run.text("work.log")


# =============================================================================
# The container


def test_the_container_has_every_barrier(tmp_path: Path) -> None:
    argv = ContainerRunner(LIMITS, "tribos-continuum:local").argv("docker", tmp_path, "name")
    joined = " ".join(argv)
    for flag in ("--network none", "--read-only", "--pull never", "--cap-drop ALL", "--security-opt no-new-privileges",
                 "--memory 1024m", "--memory-swap 1024m", "--cpus 1.5", "--pids-limit 128", "--user 65534:65534",
                 "size=64m", "dst=/in,readonly"):
        assert flag in joined, flag
    assert "--privileged" not in joined and "docker.sock" not in joined


class _Engine:
    """Answers `image inspect` and `info`."""

    def __init__(self, image: int, info: int):
        self.codes = {"image": image, "info": info}

    def __call__(self, engine: str, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, self.codes[args[0]], "sha256:abc\n", "")


@pytest.mark.parametrize(
    ("engine", "answers", "reason"),
    [
        (None, (0, 0), "neither Docker nor Podman is installed"),
        ("docker", (1, 0), "is not built"),
        ("docker", (1, 1), "installed but not running"),
    ],
)
def test_why_the_container_cannot_run(
    engine: str | None, answers: tuple[int, int], reason: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ContainerRunner, "_probed", {})
    monkeypatch.setattr(ContainerRunner, "engine", staticmethod(lambda: engine))
    monkeypatch.setattr(runner_module, "_engine_call", _Engine(*answers))
    monkeypatch.setattr(ContainerRunner, "start", lambda *a: pytest.fail("a job started"))
    run = ContainerRunner(LIMITS, "img").run(SolverJob("CalculiX", (_python("pass"),), {}, ()), tmp_path)
    assert run.status == "solver_unavailable" and "CalculiX did not run" in run.error and reason in run.error


def test_a_job_runs_through_the_container_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The client is replaced by a program that does what the container would do with its mounts."""
    monkeypatch.setattr(ContainerRunner, "_probed", {})
    monkeypatch.setattr(ContainerRunner, "engine", staticmethod(lambda: "docker"))
    monkeypatch.setattr(runner_module, "_engine_call", _Engine(0, 0))

    def argv(self: ContainerRunner, engine: str, root: Path, name: str) -> list[str]:
        return [sys.executable, "-I", str(root / "in" / "run_steps.py"), str(root / "in"), str(root / "out"),
                str(root / "work")]

    monkeypatch.setattr(ContainerRunner, "argv", argv)
    run = ContainerRunner(LIMITS, "img").run(SolverJob("X", (_python("print(7)"),), {}, ()), tmp_path)
    assert run.ok and run.text("work.log").strip() == "7"
    assert run.environment == {"backend": "container", "isolated": True, "image": "img", "image_id": "sha256:abc"}


@pytest.mark.parametrize(("backend", "kind"), [("off", UnavailableRunner), ("local", LocalRunner),
                                               ("container", ContainerRunner), ("auto", ContainerRunner)])
def test_the_setting_chooses_and_auto_never_means_local(
    backend: str, kind: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRIBOS_CONTINUUM_BACKEND", backend)
    monkeypatch.setenv("TRIBOS_CONTINUUM_MEMORY_MB", "2048")
    runner = default_runner()
    assert type(runner) is kind
    if isinstance(runner, LocalRunner):
        assert runner.limits.memory_mb == 2048
