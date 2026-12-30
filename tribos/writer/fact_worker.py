"""
The exact-fact modules, and the symbolic tools of Axiom, in a process of their own, so that a computation can be stopped.

A thread cannot be ended: a slow symbolic step kept a processor core busy after its answer was already written without
it. Here each module runs in a child process that is killed when its time is up.

- A worker loads the modules once (a few seconds) and then answers one question after the other. Up to MAX_IDLE workers
  wait for the next question; a killed one is replaced when it is needed.
- Parent and child exchange one line of JSON each way. The child's output is read as data, never unpickled.
- The child gets no keys, tokens or passwords: the modules parse text the user, or a page they quoted, wrote.
- The child ends itself a little after its time limit, so none is left behind when this process is gone.
"""

from __future__ import annotations

import asyncio
import atexit
import importlib
import json
import logging
import os
import re
import subprocess  # nosec B404 - only this Python interpreter, with a fixed argument list and no shell
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, BinaryIO

logger = logging.getLogger(__name__)

# In the order they are asked; the first that recognises the question answers it.
FACT_MODULES: dict[str, tuple[str, str]] = {
    # A gravitational N-body problem stated in full.
    "nbody": ("tribos.writer.nbody_facts", "compute_nbody_facts"),
    # The 1-D heat equation with a manufactured (sine) solution, and the Poisson equation: grid refinement studies.
    "pde": ("tribos.writer.pde_facts", "compute_pde_facts"),
    # Two or more stated (or named) first-order equations: integrated by two methods, invariants checked.
    "system": ("tribos.writer.system_facts", "compute_system_facts"),
    "ode": ("tribos.writer.facts", "compute_ode_facts"),
    # Finite number theory (Collatz orbits, Goldbach partitions, prime counts), run and verified by code.
    "number": ("tribos.writer.number_facts", "compute_number_facts"),
    # The real roots of a stated polynomial: exact Sturm count, rational isolating intervals, residuals.
    "roots": ("tribos.writer.roots_facts", "compute_roots_facts"),
    # A stated real polynomial (nonnegativity, minimum, sums of squares): sampled, minimised, checked exactly.
    "poly": ("tribos.writer.poly_facts", "compute_poly_facts"),
}
STEREO_MODULE = "option_stereo"  # not a fact about the answer: asked first, for the options' geometry
# The tools of Axiom are asked by compute_tool, with a request in place of a question.
MODULES = {STEREO_MODULE: ("tribos.physis.chemistry", "compute_option_stereo"), **FACT_MODULES, "axiom": ("tribos.axiom.worker", "answer")}

MAX_WORKERS = 4  # computations at the same time; a further one waits, within its own time limit
MAX_IDLE = 2
_SELF_STOP_S = 5.0  # how long after its limit a child that was not stopped ends itself
# What Python, its libraries and the operating system need; everything else stays with the parent.
_ENV_ALLOWLIST = ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC", "HOME", "USERPROFILE", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "TZ", "PYTHONPATH", "PYTHONUTF8",
                  "PYTHONIOENCODING", "VIRTUAL_ENV", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "NUMBER_OF_PROCESSORS",
                  "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|COOKIE|_(?:URL|URI|DSN)$", re.I)
_BOOT = ("import json, sys; sys.path[:] = json.loads(sys.stdin.buffer.readline()); "
         "from tribos.writer.fact_worker import serve; serve()")


class FactWorkerError(RuntimeError):
    """The module raised, or its process ended without an answer."""


# --- the child ------------------------------------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    """What json cannot write: a NumPy scalar or array as its Python value, anything else as text."""
    tolist = getattr(value, "tolist", None)
    return tolist() if callable(tolist) else str(value)


def _answer(request: dict[str, Any]) -> dict[str, Any]:
    try:
        module, function = MODULES[request["module"]]
        return {"data": getattr(importlib.import_module(module), function)(request["question"])}
    except Exception as exc:  # noqa: BLE001 - reported to the parent, which goes on without the fact
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def serve() -> None:
    """The child's loop: one JSON request per line in, one JSON reply per line out, until the input ends."""
    replies = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # a print in a library must not end up between the replies
    for module, _function in MODULES.values():
        importlib.import_module(module)
    for line in iter(sys.stdin.buffer.readline, b""):
        request = json.loads(line)
        limit = threading.Timer(float(request["seconds"]) + _SELF_STOP_S, os._exit, (1,))
        limit.daemon = True
        limit.start()
        try:
            reply = json.dumps(_answer(request), default=_plain)
        except (TypeError, ValueError) as exc:  # a key that is no text, or an integer with more digits than Python prints
            reply = json.dumps({"error": f"{type(exc).__name__}: {str(exc)[:300]}"})
        limit.cancel()
        replies.write(reply.encode("utf-8") + b"\n")
        replies.flush()


# --- the parent -----------------------------------------------------------------------------------------------------


def _child_env() -> dict[str, str]:
    """The child's environment: an allowlist, and Tribos' own settings that hold no secret."""
    from ..config.settings import REGISTRY

    settings = {name for name, setting in REGISTRY.items() if not setting.secret and not _SECRET_NAME.search(name)}
    allowed = {name.upper() for name in (*_ENV_ALLOWLIST, *settings)}  # Windows does not tell the case of a name apart
    return {name: value for name, value in os.environ.items() if name.upper() in allowed}


class _Worker:
    def __init__(self) -> None:
        from ..agentic.sandbox.process import process_group_kwargs

        self.errors = tempfile.TemporaryFile()  # noqa: SIM115 - lives as long as the process; a pipe nobody reads could block it
        self.process = subprocess.Popen(  # nosec B603 - this interpreter, a fixed argument list, no shell
            [sys.executable, "-P", "-c", _BOOT], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.errors, env=_child_env(), **process_group_kwargs(),
        )
        self._send(json.dumps(sys.path))

    def _send(self, line: str) -> None:
        pipe: BinaryIO = self.process.stdin  # type: ignore[assignment]
        try:
            pipe.write(line.encode("utf-8") + b"\n")
            pipe.flush()
        except OSError as exc:
            raise FactWorkerError("the process ended") from exc

    def ask(self, module: str, question: Any, seconds: float) -> dict[str, Any] | None:
        """The module's result. TimeoutError when it took longer than `seconds`; the worker is killed then."""
        expired = threading.Event()

        def stop() -> None:
            expired.set()
            self.kill()

        timer = threading.Timer(seconds, stop)
        timer.daemon = True
        timer.start()
        try:
            self._send(json.dumps({"module": module, "question": question, "seconds": seconds}, default=_plain))
            assert self.process.stdout is not None
            line = self.process.stdout.readline()
        except (FactWorkerError, OSError, ValueError):  # killed while it was written to or read from
            line = b""
        finally:
            timer.cancel()
        if expired.is_set():
            raise TimeoutError(f"{module}: stopped after {seconds:.0f} s")
        if not line:
            raise FactWorkerError(f"{module}: the process ended without an answer{self._last_error()}")
        reply = json.loads(line)
        if reply.get("error"):
            raise FactWorkerError(f"{module}: {reply['error']}")
        data = reply.get("data")
        return data if isinstance(data, dict) else None

    def _last_error(self) -> str:
        """The last line the process wrote to its error output, so that a crash is not only "no answer"."""
        try:
            self.process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            pass
        try:
            size = self.errors.seek(0, os.SEEK_END)
            self.errors.seek(max(0, size - 4000))
            lines = self.errors.read().decode("utf-8", "replace").strip().splitlines()
        except (OSError, ValueError):
            return ""
        return f" ({lines[-1].strip()[:300]})" if lines else ""

    def alive(self) -> bool:
        return self.process.poll() is None

    def kill(self) -> None:
        from ..agentic.sandbox.process import kill_tree

        kill_tree(self.process, grace_s=0.0)
        self.errors.close()


_idle: list[_Worker] = []
_lock = threading.Lock()
_slots = threading.BoundedSemaphore(MAX_WORKERS)
_tool_slots: threading.BoundedSemaphore | None = None  # its own places: four slow tools must not leave an answer without its facts
# Threads that wait for a worker; each ends with its call's time limit. The event loop's own pool has a few threads for everything.
_waiting = ThreadPoolExecutor(max_workers=64, thread_name_prefix="fact-worker")


def _take() -> _Worker:
    with _lock:
        while _idle:
            worker = _idle.pop()
            if worker.alive():
                return worker
    return _Worker()


def _give_back(worker: _Worker) -> None:
    with _lock:
        if worker.alive() and len(_idle) < MAX_IDLE:
            _idle.append(worker)
            return
    worker.kill()


class _Call:
    """One computation, which another thread may cancel."""

    def __init__(self, slots: threading.BoundedSemaphore) -> None:
        self._slots = slots
        self._worker: _Worker | None = None
        self._cancelled = False
        self._lock = threading.Lock()

    def run(self, module: str, question: Any, seconds: float, deadline: float) -> dict[str, Any] | None:
        if not self._slots.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise TimeoutError(f"{module}: no free worker within {seconds:.0f} s")
        worker: _Worker | None = None
        answered = False
        try:
            worker = _take()
            with self._lock:
                self._worker = worker
                if self._cancelled:
                    return None
            data = worker.ask(module, question, max(0.0, deadline - time.monotonic()))
            answered = True
            return data
        except FactWorkerError:
            answered = worker is not None and worker.alive()  # the module raised; its process is still good
            raise
        finally:
            with self._lock:
                self._worker = None
            if worker is not None:
                if answered:
                    _give_back(worker)
                else:
                    worker.kill()
            self._slots.release()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            worker = self._worker
        if worker is not None:
            worker.kill()


async def _compute(module: str, question: Any, seconds: float, slots: threading.BoundedSemaphore) -> dict[str, Any] | None:
    if seconds <= 0:
        raise TimeoutError(f"{module}: no time left")
    call = _Call(slots)
    try:
        return await asyncio.get_running_loop().run_in_executor(
            _waiting, call.run, module, question, seconds, time.monotonic() + seconds)
    except asyncio.CancelledError:
        # In a thread of its own: this task is being cancelled and must not wait for the process to end.
        threading.Thread(target=call.cancel, name="fact-worker-stop", daemon=True).start()
        raise


async def compute(module: str, question: str, seconds: float) -> dict[str, Any] | None:
    """The result of one module (a name in MODULES) for the question, or None when it does not apply. TimeoutError after
    `seconds`, FactWorkerError when the module failed. Its process is stopped on a timeout and when the caller is
    cancelled."""
    return await _compute(module, question, seconds, _slots)


async def compute_tool(module: str, request: dict[str, Any], seconds: float) -> dict[str, Any] | None:
    """The same for a tool call, with TRIBOS_NATIVE_WORKERS calls at the same time."""
    global _tool_slots
    if _tool_slots is None:
        from ..config.settings import get_int

        _tool_slots = threading.BoundedSemaphore(int(get_int("TRIBOS_NATIVE_WORKERS")))
    return await _compute(module, request, seconds, _tool_slots)


def prepare() -> None:
    """Start a worker now, so that the first question does not wait for its imports. Never raises."""
    try:
        with _lock:
            if _idle:
                return
        _give_back(_Worker())
    except Exception as exc:  # noqa: BLE001 - the first question starts one, or goes on without computed facts
        logger.warning("The fact worker could not be started: %s: %s", type(exc).__name__, exc)


def close() -> None:
    """End the idle workers."""
    with _lock:
        workers, _idle[:] = list(_idle), []
    for worker in workers:
        worker.kill()


atexit.register(close)

__all__ = ["FACT_MODULES", "MODULES", "STEREO_MODULE", "FactWorkerError", "close", "compute", "compute_tool", "prepare", "serve"]
