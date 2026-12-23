"""Runs CAD, meshing and solver programs isolated from the server, or says that it cannot.

The programs are large native codes (CadQuery, Gmsh, CalculiX, ngspice, OpenFOAM), so they are not part of the Tribos
install. They live in an optional container image (docker/Dockerfile.continuum) and every job runs in a container of
its own: no network, a read-only root, no capabilities, a non-root user, and hard limits on CPU, memory, processes,
disk and wall-clock time.

TRIBOS_CONTINUUM_BACKEND chooses where jobs run:

- auto, container   the container image. Without Docker or Podman, or without the image, nothing runs.
- local             the programs installed on this computer. The limits are watched from outside and there is no
                    network isolation, so this is for development and never chosen automatically.
- off               nothing runs.

When a program cannot run, the status is `solver_unavailable`. Nothing here, and nothing that calls it, replaces a
missing solver with an estimate.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import subprocess  # nosec B404 - runs the container engine or our own driver with a fixed argument list, no shell
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from tribos.agentic.sandbox.process import (
    RUN_PREFIX,
    allowlisted_env,
    dir_size_bytes,
    kill_tree,
    process_group_kwargs,
    read_capped,
    rmtree,
)

logger = logging.getLogger(__name__)

Status = Literal["ok", "error", "timeout", "over_budget", "solver_unavailable"]
DRIVERS = Path(__file__).parent / "drivers"
NOT_FOUND, TIMEOUT = 127, 124
_PROBE_S = 8
_POLL_S = 0.25
_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*(/[A-Za-z0-9_][A-Za-z0-9_.-]*)*$")


@dataclass(frozen=True)
class Step:
    """One program of a job. "{python}" stands for the Python interpreter and "{in}" for the job's input directory."""

    name: str
    argv: tuple[str, ...]
    timeout_s: float | None = None
    cwd: str = "."
    may_fail: bool = False

    @property
    def log(self) -> str:
        return f"{self.name}.log"


@dataclass(frozen=True)
class SolverJob:
    """Programs to run in order, the files they need, and the result files to keep (names or glob patterns)."""

    program: str  # what the user would have to install, for the message when it is missing
    steps: tuple[Step, ...]
    files: Mapping[str, bytes | Path]
    outputs: tuple[str, ...]


@dataclass
class SolverRun:
    """What happened. `files` maps a result's name to its place in the artifact directory."""

    status: Status
    error: str | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    files: dict[str, Path] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)
    seconds: float = 0.0
    environment: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def exit_code(self, step: str) -> int | None:
        """The program's exit code, or None when it did not run."""
        return next((int(s["exit"]) for s in self.steps if s.get("name") == step), None)

    def text(self, name: str, limit: int = 20_000_000) -> str:
        """A text result; empty when it is missing."""
        path = self.files.get(name)
        return read_capped(str(path), limit) if path is not None else ""


class SolverRunner(Protocol):
    """Runs a job and leaves its results in `keep`. Tests pass a fake."""

    def run(self, job: SolverJob, keep: Path) -> SolverRun: ...


@dataclass(frozen=True)
class Limits:
    timeout_s: float
    memory_mb: int
    cpus: float
    disk_mb: int
    processes: int = 128


def configured_limits() -> Limits:
    from tribos.config.settings import get_float, get_int

    return Limits(
        timeout_s=float(get_int("TRIBOS_CONTINUUM_TIMEOUT_S")),
        memory_mb=get_int("TRIBOS_CONTINUUM_MEMORY_MB"),
        cpus=get_float("TRIBOS_CONTINUUM_CPUS"),
        disk_mb=get_int("TRIBOS_CONTINUUM_DISK_MB"),
    )


def default_runner() -> SolverRunner:
    """The runner the settings ask for."""
    from tribos.config.settings import get_str

    backend = get_str("TRIBOS_CONTINUUM_BACKEND")
    if backend == "off":
        return UnavailableRunner("the solvers are switched off (TRIBOS_CONTINUUM_BACKEND=off)")
    if backend == "local":
        return LocalRunner(configured_limits())
    return ContainerRunner(configured_limits(), get_str("TRIBOS_CONTINUUM_IMAGE"))


@dataclass(frozen=True)
class UnavailableRunner:
    reason: str

    def run(self, job: SolverJob, keep: Path) -> SolverRun:
        return SolverRun("solver_unavailable", f"{job.program} did not run: {self.reason}")


# One job at a time: a solver may use all of the memory it is allowed.
_ONE_JOB = threading.Lock()


class _Runner:
    """What the container and the local runner share: the job's directories, the watch over it, reading the results."""

    def __init__(self, limits: Limits) -> None:
        self.limits = limits

    def unavailable(self) -> str | None:
        """Why nothing can run at all, or None."""
        raise NotImplementedError

    def start(self, root: Path, log: Any) -> subprocess.Popen[Any]:
        raise NotImplementedError

    def stop(self, process: subprocess.Popen[Any]) -> None:
        kill_tree(process)

    def used_memory_mb(self, process: subprocess.Popen[Any]) -> float:
        """Memory to compare with the limit; 0 where the operating system enforces it."""
        return 0.0

    def environment(self) -> dict[str, Any]:
        raise NotImplementedError

    def run(self, job: SolverJob, keep: Path) -> SolverRun:
        reason = self.unavailable()
        if reason is not None:
            return SolverRun("solver_unavailable", f"{job.program} did not run: {reason}")
        for name in (*job.files, *(s.log for s in job.steps)):
            if not _NAME_RE.match(name):
                raise ValueError(f"{name!r} is not a safe file name")
        root = Path(tempfile.mkdtemp(prefix=RUN_PREFIX))
        try:
            with _ONE_JOB:
                return self._run(job, keep, root)
        finally:
            rmtree(str(root))

    def _run(self, job: SolverJob, keep: Path, root: Path) -> SolverRun:
        self._write_inputs(job, root)
        started = time.monotonic()
        problem: tuple[Status, str] | None = None
        with open(root / "engine.log", "wb") as log:
            process = self.start(root, log)
            try:
                problem = self._watch(process, root, started)
            finally:
                if process.poll() is None:
                    self.stop(process)
        seconds = round(time.monotonic() - started, 3)
        run = SolverRun("ok", seconds=seconds, environment=self.environment())
        try:
            record = json.loads((root / "out" / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = {}
        run.steps = [s for s in record.get("steps") or [] if isinstance(s, dict)]
        run.dropped = [str(n) for n in record.get("dropped") or []]
        run.files = _collect(root / "out" / "files", keep)
        if problem is not None:
            run.status, run.error = problem
        elif not record:
            tail = read_capped(str(root / "engine.log"), 600, tail=True).strip()
            run.status, run.error = "error", f"the job ended without a record: {tail or process.returncode}"
        else:
            self._judge_steps(job, run)
        return run

    def _write_inputs(self, job: SolverJob, root: Path) -> None:
        for name in ("in/files", "out", "work"):
            (root / name).mkdir(parents=True)
        for name, content in job.files.items():
            target = root / "in" / "files" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, Path):
                shutil.copyfile(content, target)
            else:
                target.write_bytes(content)
        for driver in DRIVERS.glob("*.py"):
            shutil.copyfile(driver, root / "in" / driver.name)
        (root / "in" / "job.json").write_text(
            json.dumps(
                {
                    "files": sorted(job.files),
                    "steps": [
                        {"name": s.name, "argv": list(s.argv), "log": s.log, "timeout_s": s.timeout_s, "cwd": s.cwd,
                         "may_fail": s.may_fail}
                        for s in job.steps
                    ],
                    "outputs": list(job.outputs),
                    "timeout_s": self.limits.timeout_s,
                    "max_output_bytes": self.limits.disk_mb * 1024 * 1024 // 2,
                }
            ),
            encoding="utf-8",
        )
        if os.name == "posix":  # the container's user is nobody on this computer
            for path in (root, *root.rglob("*")):
                path.chmod(0o755 if path.is_dir() else 0o644)
            (root / "out").chmod(0o707)  # nosec B103 - the only directory that user writes to

    def _watch(self, process: subprocess.Popen[Any], root: Path, started: float) -> tuple[Status, str] | None:
        """Wait for the end, or for the first limit that is passed."""
        limits, measured = self.limits, 0.0
        while process.poll() is None:
            now = time.monotonic()
            if now - started > limits.timeout_s + 15:  # the driver stops its programs at the limit itself
                return "timeout", f"the job passed its {limits.timeout_s:g} s limit and was stopped"
            if now - measured > 2:
                measured = now
                written = dir_size_bytes(str(root / "out")) + dir_size_bytes(str(root / "work"))
                if written > limits.disk_mb * 1024 * 1024:
                    return "over_budget", f"the job wrote more than its {limits.disk_mb} MB limit and was stopped"
                if self.used_memory_mb(process) > limits.memory_mb:
                    return "over_budget", f"the job used more than its {limits.memory_mb} MB of memory and was stopped"
            time.sleep(_POLL_S)
        return None

    @staticmethod
    def _judge_steps(job: SolverJob, run: SolverRun) -> None:
        by_name = {s.get("name"): s for s in run.steps}
        for step in job.steps:
            code = by_name.get(step.name, {}).get("exit")
            if code == NOT_FOUND:
                run.status = "solver_unavailable"
                run.error = f"{job.program} did not run: {step.argv[0]} is not installed"
            elif code == TIMEOUT:
                run.status, run.error = "timeout", f"{step.name} passed its time limit and was stopped"
            elif code is None or (code != 0 and not step.may_fail):
                tail = run.text(step.log).strip()[-600:]
                run.status, run.error = "error", f"{step.name} failed (exit code {code}): {tail}"
            else:
                continue
            return


def _collect(source: Path, keep: Path) -> dict[str, Path]:
    """Copy the results into the artifact directory. The job owned `source`, so links in it are not followed."""
    found: dict[str, Path] = {}
    if not source.is_dir() or source.is_symlink():
        return found
    for path in sorted(source.rglob("*")):
        name = path.relative_to(source).as_posix()
        if path.is_symlink() or not path.is_file() or not _NAME_RE.match(name) or not path.resolve().is_relative_to(
            source.resolve()
        ):
            continue
        target = keep / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        found[name] = target
    return found


class ContainerRunner(_Runner):
    """One hardened container per job."""

    _probed: dict[tuple[str, str], tuple[float, str | None, str]] = {}

    def __init__(self, limits: Limits, image: str) -> None:
        super().__init__(limits)
        self.image = image
        self._name = ""

    @staticmethod
    def engine() -> str | None:
        from tribos.agentic.sandbox.container import _container_engine

        return _container_engine()

    def _probe(self) -> tuple[str | None, str]:
        """(why the image cannot run, its id). An answer is kept for a minute, so a container engine that is started or
        an image that is built is noticed."""
        engine = self.engine()
        if engine is None:
            return "neither Docker nor Podman is installed", ""
        key = (engine, self.image)
        kept = self._probed.get(key)
        if kept is not None and time.monotonic() - kept[0] < 60:
            return kept[1], kept[2]
        reason: str | None = None
        image_id = ""
        try:
            found = _engine_call(engine, "image", "inspect", "--format", "{{.Id}}", self.image)
            image_id = found.stdout.strip()
            if found.returncode != 0:
                alive = _engine_call(engine, "info").returncode == 0
                reason = (
                    f"the image {self.image} is not built (see docker/Dockerfile.continuum)" if alive
                    else f"{Path(engine).stem} is installed but not running"
                )
        except (OSError, subprocess.SubprocessError) as exc:
            reason = f"{Path(engine).stem} does not answer ({type(exc).__name__})"
        self._probed[key] = (time.monotonic(), reason, image_id)
        return reason, image_id

    def unavailable(self) -> str | None:
        return self._probe()[0]

    def environment(self) -> dict[str, Any]:
        return {"backend": "container", "isolated": True, "image": self.image, "image_id": self._probe()[1]}

    def argv(self, engine: str, root: Path, name: str) -> list[str]:
        """The whole boundary in one place: removing a flag weakens it."""
        from tribos.agentic.sandbox.container import CONTAINER_USER

        limits = self.limits
        return [
            engine, "run", "--rm", "--name", name,
            "--pull", "never",
            "--network", "none",
            "--read-only",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m",  # nosec B108 - a private tmpfs inside the container
            # Results are written in memory first and only copied out at the end, within the budget.
            "--tmpfs", f"/work:rw,nosuid,nodev,size={limits.disk_mb}m,mode=1777",
            "--memory", f"{limits.memory_mb}m",
            "--memory-swap", f"{limits.memory_mb}m",
            "--cpus", f"{limits.cpus:g}",
            "--pids-limit", str(limits.processes),
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", CONTAINER_USER,
            "--mount", f"type=bind,src={root / 'in'},dst=/in,readonly",
            "--mount", f"type=bind,src={root / 'out'},dst=/out",
            "--workdir", "/work",
            "--env", "HOME=/tmp",
            "--env", f"OMP_NUM_THREADS={max(1, int(limits.cpus))}",
            self.image,
            "python3", "-I", "/in/run_steps.py", "/in", "/out", "/work",
        ]

    def start(self, root: Path, log: Any) -> subprocess.Popen[Any]:
        engine = self.engine() or ""
        self._name = f"tribos-continuum-{secrets.token_hex(6)}"
        return subprocess.Popen(  # nosec B603 - a fixed argument list, no shell
            self.argv(engine, root, self._name), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            env=_engine_env(), **process_group_kwargs(),
        )

    def stop(self, process: subprocess.Popen[Any]) -> None:
        # Ending the client leaves the container running, so the container is ended first.
        engine = self.engine()
        if engine is not None:
            try:
                _engine_call(engine, "kill", self._name)
            except (OSError, subprocess.SubprocessError) as exc:
                logger.warning("Continuum: the container %s could not be stopped: %s", self._name, exc)
        kill_tree(process)


def _engine_env() -> dict[str, str]:
    """What the container client needs to find its engine; never the server's keys."""
    names = ("PATH", "SYSTEMROOT", "WINDIR", "PATHEXT", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA",
             "XDG_RUNTIME_DIR", "DOCKER_HOST", "DOCKER_CONTEXT", "CONTAINER_HOST", "TEMP", "TMP")
    return {name: os.environ[name] for name in names if os.environ.get(name)}


def _engine_call(engine: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # nosec B603 - a fixed argument list, no shell
        [engine, *args], capture_output=True, text=True, timeout=_PROBE_S, env=_engine_env(), check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


class LocalRunner(_Runner):
    """The programs installed on this computer, for development. See the module docstring for what is missing."""

    def __init__(self, limits: Limits, python: str = sys.executable, path: Sequence[str] = ()) -> None:
        super().__init__(limits)
        self.python, self.path = python, tuple(path)

    def unavailable(self) -> str | None:
        return None  # each program is looked for when it is its turn

    def environment(self) -> dict[str, Any]:
        return {"backend": "local", "isolated": False}

    def start(self, root: Path, log: Any) -> subprocess.Popen[Any]:
        env = allowlisted_env(str(root), str(root))
        env["HOME"] = env["USERPROFILE"] = str(root)  # some libraries keep settings there; never the user's own
        env["PATH"] = os.pathsep.join([*self.path, str(Path(self.python).parent), env.get("PATH", "")])
        return subprocess.Popen(  # nosec B603 - our own driver, a fixed argument list, no shell
            [self.python, "-I", str(root / "in" / "run_steps.py"), str(root / "in"), str(root / "out"),
             str(root / "work")],
            cwd=root / "work", stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
            **process_group_kwargs(),
        )

    def used_memory_mb(self, process: subprocess.Popen[Any]) -> float:
        import psutil

        try:
            parent = psutil.Process(process.pid)
            family = [parent, *parent.children(recursive=True)]
        except psutil.Error:
            return 0.0
        total = 0
        for member in family:
            try:
                total += member.memory_info().rss
            except psutil.Error:
                continue
        return total / 1024 / 1024


__all__ = ["ContainerRunner", "Limits", "LocalRunner", "SolverJob", "SolverRun", "SolverRunner", "Step",
           "UnavailableRunner", "configured_limits", "default_runner"]
