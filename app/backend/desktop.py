"""
Backend entry point of the Windows desktop app: `python -m app.backend.desktop`, started by the Tauri shell (desktop/).

The shell and this process talk over the standard streams only, one JSON object per line:

  shell -> backend  {"token": "...", "env": {...}}   first line: this launch's bearer token and the saved API keys
  backend -> shell  {"event": "listening", "port": N}
  backend -> shell  {"event": "ready", "ms": N}       the API answers requests
  shell -> backend  {"env": {"OPENAI_API_KEY": "..."}}  a key changed; null removes it
  shell closes stdin                                  shut down

- The port is bound before the heavy imports, so the shell learns it at once. Requests the page sends meanwhile wait
  in the listen backlog and are answered as soon as the app is up: nothing polls.
- The operating system picks the port, on the loopback interface only.
- Keys and the token arrive over stdin, so they are never on a command line or in the process's initial environment.
- The two pipes move to private descriptors first: Windows serialises the operations on a pipe, so while one thread
  waits for the shell's next line, any library that asks what kind of file descriptor 0 is (numpy's DLLs do, when they
  load) would wait with it, forever. Child processes get NUL as their input, never the shell's pipe.
- End of file on stdin means the shell is gone, including after a crash, so the backend can never outlive it.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import logging.handlers
import os
import socket
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any

DESKTOP_USER = "local_dev_user"  # the user id of local mode, so a data folder moved from it keeps its history
# The page's origin in the shell's webview (Tauri serves the bundled UI from this address on Windows).
DESKTOP_ORIGIN = "http://tauri.localhost"
LISTEN_BACKLOG = 128
SHUTDOWN_GRACE_S = 3
# Access control stays with the launcher: a message on stdin can set provider keys, never these.
_RESERVED_SECRETS = frozenset({"TRIBOS_API_TOKENS", "TRIBOS_JWT_SECRET"})

logger = logging.getLogger("tribos.desktop")


def settable_names() -> frozenset[str]:
    """The environment names the shell may set: the registry's secrets (provider keys), minus access control."""
    from tribos.config.settings import REGISTRY

    return frozenset(name for name, s in REGISTRY.items() if s.secret) - _RESERVED_SECRETS


def is_provider_key(name: Any) -> bool:
    """The key of an AI provider the user added: TRIBOS_PROVIDER_KEY_<ID>."""
    from tribos.config.settings import PROVIDER_KEY_RE

    return isinstance(name, str) and PROVIDER_KEY_RE.fullmatch(name) is not None


def note_app_keys(names: list[str]) -> None:
    """Which keys are the app's own: the settings page tells them from keys found in the computer's environment."""
    from tribos.utils.llm import providers

    kept = (providers.app_keys or set()) | set(names)
    providers.app_keys = {n for n in kept if os.environ.get(n)}


def apply_env(values: Any, allowed: frozenset[str]) -> list[str]:
    """Set (or, for null and blank values, remove) the allowed names; returns the names that changed."""
    changed: list[str] = []
    for name, value in (values.items() if isinstance(values, Mapping) else ()):
        if name not in allowed and not is_provider_key(name):
            logger.warning("Ignoring unknown key name from the shell")
            continue
        text = value.strip() if isinstance(value, str) else ""
        if "\0" in text:  # not storable in an environment: keep the old value
            continue
        if text:
            os.environ[name] = text
        else:
            os.environ.pop(name, None)
        changed.append(name)
    return changed


def read_message(stream: IO[str]) -> dict[str, Any] | None:
    """The next JSON object from the shell, {} for a line that is not one, None at end of file."""
    try:
        line = stream.readline()
    except OSError:  # a broken pipe: the shell is gone
        return None
    if not line:
        return None
    try:
        message = json.loads(line)
    except (ValueError, RecursionError):
        return {}
    return message if isinstance(message, dict) else {}


def claim_stdio() -> tuple[IO[str], IO[str]]:
    """The shell's two pipes as private streams (from, to). Descriptor 0 becomes NUL and 1 becomes stderr, so neither a
    library nor a child process can block on, read from, write to or hold open the pipes. Call before reading stdin."""
    # os.dup returns non-inheritable descriptors. Undecodable bytes make a line that is not JSON, not an exception.
    from_shell = os.fdopen(os.dup(0), "r", encoding="utf-8", errors="replace")
    to_shell = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    try:
        os.dup2(2, 1)
    except OSError:  # started without a stderr
        os.dup2(null, 1)
    os.close(null)
    if sys.platform == "win32":  # the Win32 standard handles, which DLLs and CreateProcess read, follow the descriptors
        import ctypes
        import msvcrt

        set_std_handle = ctypes.WinDLL("kernel32", use_last_error=True).SetStdHandle
        set_std_handle.argtypes = (ctypes.c_ulong, ctypes.c_void_p)
        for fd, std_handle in ((0, -10), (1, -11)):  # STD_INPUT_HANDLE, STD_OUTPUT_HANDLE
            set_std_handle(std_handle & 0xFFFFFFFF, msvcrt.get_osfhandle(fd))
    sys.stdin = open(0, encoding="utf-8", closefd=False)  # noqa: SIM115 - lives as long as the process
    sys.stdout = sys.stderr
    return from_shell, to_shell


def default_data_dir() -> Path:
    """The folder the shell passes as TRIBOS_DATA_DIR. (LOCALAPPDATA/Tribos is where the installer puts the program.)"""
    return Path(os.environ.get("LocalAppData") or Path.home()) / "engineering.chronostrider.tribos" / "data"


def desktop_environment(token: str, data_dir: Path, origins: str = DESKTOP_ORIGIN) -> dict[str, str]:
    """Settings of the desktop app that differ from a server's."""
    return {
        "TRIBOS_AUTH_MODE": "bearer",
        "TRIBOS_API_TOKENS": f"{token}:{DESKTOP_USER}",
        "TRIBOS_ALLOWED_HOSTS": "127.0.0.1",
        "TRIBOS_CORS_ORIGINS": origins,
        "TRIBOS_DATA_DIR": str(data_dir),
        "TRIBOS_PROVIDER_SETTINGS": "on",  # the user owns this server
        "TRIBOS_LOAD_DOTENV": "0",  # only <data>/settings.env is read, never a stray .env near the install folder
    }


def load_settings_file(path: Path) -> None:
    """Optional TRIBOS_* settings of an advanced user. A variable already set wins."""
    if path.is_file():
        from dotenv import load_dotenv

        load_dotenv(path, override=False)


def require_isolation() -> None:
    """Model-written code runs behind the operating system's boundary or not at all: without this the sandbox would
    look for a container engine first. A value already set wins; a blank one counts as not set."""
    if sys.platform == "win32" and not os.environ.get("TRIBOS_SANDBOX_BACKEND", "").strip():
        os.environ["TRIBOS_SANDBOX_BACKEND"] = "appcontainer"


def _configure_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        log_dir / "backend.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, handlers=[handler],
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def bind_loopback() -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows: no other program may bind the same port over ours
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(LISTEN_BACKLOG)
    return sock


def _load_the_rest(disabled_routers: dict[str, str]) -> None:
    """What the first question needs, loaded after "ready" (before it, the window would open seconds later)."""
    from app.backend import warmup

    try:
        warmup.run(disabled_routers)
    finally:
        # Modules live as long as the process: keep the collector from walking them again and again.
        gc.freeze()
        gc.enable()
    warmup.prepare_sandbox()  # late: up to a minute on a computer's first start, and nothing waits for it
    with contextlib.suppress(Exception):
        from tribos.agentic.sandbox.process import sweep_stale_runs

        sweep_stale_runs()  # folders of code runs, with copies of datasets, that an engine left when it was ended


def main() -> int:
    started = time.perf_counter()
    gc.disable()  # imports make almost no garbage, and scanning for it slows them; on again in _load_the_rest
    from_shell, to_shell = claim_stdio()

    def emit(event: str, **fields: Any) -> None:
        with contextlib.suppress(OSError):  # the shell is gone: the end of file on its other pipe stops the process
            to_shell.write(json.dumps({"event": event, **fields}) + "\n")
            to_shell.flush()

    hello = read_message(from_shell)
    token = str((hello or {}).get("token") or "")
    if len(token) < 32:
        emit("error", detail="The shell sent no access token.")
        return 2

    sock = bind_loopback()
    emit("listening", port=sock.getsockname()[1])

    data_dir = Path(os.environ.get("TRIBOS_DATA_DIR") or default_data_dir())
    data_dir.mkdir(parents=True, exist_ok=True)
    origins = os.environ.get("TRIBOS_CORS_ORIGINS") or DESKTOP_ORIGIN
    os.environ.update(desktop_environment(token, data_dir, origins))
    _configure_logging(data_dir / "logs")
    load_settings_file(data_dir / "settings.env")
    require_isolation()
    allowed = settable_names()
    note_app_keys(apply_env((hello or {}).get("env"), allowed))

    import uvicorn

    server: uvicorn.Server | None = None
    closing = threading.Event()

    def follow_shell() -> None:
        while (message := read_message(from_shell)) is not None:
            changed = apply_env(message.get("env"), allowed)
            note_app_keys(changed)
            if changed:
                logger.info("Keys updated: %s", ", ".join(changed))
        closing.set()
        if server is not None:
            server.should_exit = True
        # A native call or a stuck thread must not keep the process alive once the shell has gone.
        time.sleep(SHUTDOWN_GRACE_S * 2)
        os._exit(0)

    threading.Thread(target=follow_shell, name="shell-link", daemon=True).start()

    try:
        from app.backend import warmup
        from app.backend.main import DISABLED_ROUTERS, app
    except Exception as exc:  # noqa: BLE001 - the shell shows the reason; the traceback is in the log
        logger.exception("The backend could not start")
        emit("error", detail=f"{type(exc).__name__}: {exc}"[:500])
        return 1

    class DesktopServer(uvicorn.Server):
        async def startup(self, sockets: list[socket.socket] | None = None) -> None:
            await super().startup(sockets=sockets)
            if self.started:
                ms = round((time.perf_counter() - started) * 1000)
                logger.info("Ready in %d ms", ms)
                emit("ready", ms=ms)
                threading.Thread(target=_load_the_rest, args=(DISABLED_ROUTERS,), name="warm-up", daemon=True).start()

    warmup.postpone()
    server = DesktopServer(uvicorn.Config(
        app, ws="none", log_config=None, access_log=False, server_header=False,
        timeout_graceful_shutdown=SHUTDOWN_GRACE_S))
    if not closing.is_set():
        server.run(sockets=[sock])
        if not server.started:
            emit("error", detail="The API could not start; the reason is in logs/backend.log.")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
