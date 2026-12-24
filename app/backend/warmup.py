"""
Loading of the modules that `import app.backend.main` leaves out: the research engine with SymPy, SciPy, Pint and the
OpenAI client. They are most of the import time and no route of the start page needs them.

- A server (uvicorn, Docker) loads them in the application's startup, before it accepts requests: nothing changes for it.
- The desktop app calls `postpone()`, answers its first requests at once and then calls `run()` in a thread
  (app/backend/desktop.py). Routes that start the engine await `finished()` first, so its imports never block the event
  loop; anything else that needs one of the modules meanwhile waits for it on Python's import lock.

A module that cannot be loaded is logged with its traceback and listed in DISABLED_ROUTERS (/api/health), so a broken
installation shows before the first question does.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
import threading
import time
from collections.abc import Callable

logger = logging.getLogger("tribos.backend.warmup")

ENGINE = "tribos.agents.authoritative_orchestrator"
LLM_CLIENT = "langchain_openai"
# (module, the router it was split from, or None for the engine itself).
DEFERRED: tuple[tuple[str, str | None], ...] = (
    (LLM_CLIENT, None),
    (ENGINE, None),
    ("tribos.dynamis.interactive", "app.backend.routers.simulate"),
    ("tribos.harness.preflight", "app.backend.routers.harness"),
)


_done = threading.Event()
_done.set()  # nothing is pending unless a launcher postpones it


def postpone() -> None:
    """The caller will call run() once the server answers; until then the engine counts as not loaded."""
    _done.clear()


def postponed() -> bool:
    return not _done.is_set()


async def finished() -> None:
    """Return once a postponed warm-up is over (at once when there is none); also a FastAPI dependency."""
    while not _done.is_set():
        await asyncio.sleep(0.05)


def wait() -> None:
    """The same for a thread."""
    _done.wait()


def run(disabled: dict[str, str]) -> bool:
    """The postponed warm-up, in the calling thread: True when everything loaded. Never raises."""
    started = time.perf_counter()
    ok = False
    try:
        ok = not load_deferred(disabled)
        ok = prepare_first_question() and ok
    except Exception:
        logger.exception("The warm-up stopped")
    finally:
        _done.set()
    logger.info("Warm-up %s in %d ms", "finished" if ok else "ended with errors", (time.perf_counter() - started) * 1000)
    return ok


def load_deferred(disabled: dict[str, str], *, strict: bool = False) -> list[str]:
    """Import the deferred modules; returns those that failed, which are logged and recorded in `disabled` (module or
    router name -> exception type). strict (a server's startup): a broken engine is an error, as a broken router is
    with TRIBOS_STRICT_ROUTERS=1."""
    failed: list[str] = []
    strict_routers = os.getenv("TRIBOS_STRICT_ROUTERS", "").strip().lower() in ("1", "true", "yes", "on")
    for module, router in DEFERRED:
        try:
            _timed(module, lambda m=module: importlib.import_module(m))  # type: ignore[misc]
        except Exception as exc:
            if strict and (router is None or strict_routers):
                raise
            logger.warning("%s could not be loaded: %s", module, exc, exc_info=True)
            disabled[router or module] = type(exc).__name__
            failed.append(module)
    return failed


def prepare_first_question() -> bool:
    """Build the tool registry with every extension, as the first question would; False when that failed (logged). The
    process that computes exact facts starts loading beside it."""
    try:
        from tribos.writer import fact_worker

        fact_worker.prepare()
        _timed("the tools", _load_tools)
        return True
    except Exception as exc:  # noqa: BLE001 - the question reports its own error
        logger.warning("The tools could not be prepared: %s", exc, exc_info=True)
        return False


def prepare_sandbox() -> bool | None:
    """Let the AppContainer check itself now, not in the first question that runs code: its first use on a computer
    grants read rights on the Python runtime (seconds to a minute). Runs after finished(), so only a request that
    executes code can wait for it. None when another sandbox backend is configured. Never raises."""
    started = time.perf_counter()
    try:
        from tribos.agentic.sandbox import sandbox_backend, sandbox_enabled

        if not sandbox_enabled() or sandbox_backend() != "appcontainer":
            return None
        from tribos.agentic.sandbox.appcontainer import appcontainer_available

        available, reason = appcontainer_available()
    except Exception as exc:  # noqa: BLE001 - the sandbox itself refuses to run code when it cannot isolate it
        logger.warning("The sandbox could not be checked: %s", exc, exc_info=True)
        return False
    logger.log(logging.INFO if available else logging.WARNING, "Sandbox isolation %s after %d ms: %s",
               "available" if available else "NOT available", (time.perf_counter() - started) * 1000, reason)
    return available


def _load_tools() -> None:
    from tribos.tools.registry import get_tool_registry

    get_tool_registry()


def _timed(name: str, step: Callable[[], object]) -> None:
    started = time.perf_counter()
    step()
    logger.info("Loaded %s in %d ms", name, (time.perf_counter() - started) * 1000)
