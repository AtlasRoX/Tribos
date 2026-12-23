"""The desktop app's backend process (app/backend/desktop.py), its fast start and its warm-up (app/backend/warmup.py)."""

from __future__ import annotations

import asyncio
import importlib
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from app.backend import desktop, warmup

REPO = Path(__file__).resolve().parents[1]
TOKEN = "t" * 64


def _env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRIBOS_")}
    return {**env, "PYTHONPATH": str(REPO), "PYTHONUTF8": "1", "TRIBOS_LOAD_DOTENV": "0", **extra}


# -- Messages and settings ----------------------------------------------------------------------------------------

def test_only_provider_keys_can_be_set(monkeypatch):
    allowed = desktop.settable_names()
    assert "OPENAI_API_KEY" in allowed and "META_API_KEY" in allowed
    assert not allowed & {"TRIBOS_API_TOKENS", "TRIBOS_JWT_SECRET", "TRIBOS_AUTH_MODE", "PATH"}

    monkeypatch.setenv("TRIBOS_API_TOKENS", "good:user")
    monkeypatch.setenv("META_API_KEY", "old")
    monkeypatch.setenv("OPENAI_API_KEY", "old")
    monkeypatch.delenv("TRIBOS_JWT_SECRET", raising=False)
    path = os.environ["PATH"]
    changed = desktop.apply_env(
        {"TRIBOS_API_TOKENS": "evil:x", "TRIBOS_JWT_SECRET": "evil", "PATH": "evil", "META_API_KEY": " new ",
         "OPENAI_API_KEY": None}, allowed)
    assert sorted(changed) == ["META_API_KEY", "OPENAI_API_KEY"]
    assert os.environ["META_API_KEY"] == "new" and "OPENAI_API_KEY" not in os.environ
    assert os.environ["TRIBOS_API_TOKENS"] == "good:user" and "TRIBOS_JWT_SECRET" not in os.environ
    assert os.environ["PATH"] == path


def test_a_value_an_environment_cannot_hold_changes_nothing(monkeypatch):
    monkeypatch.setenv("META_API_KEY", "old")
    assert desktop.apply_env({"META_API_KEY": "a\0b"}, desktop.settable_names()) == []
    assert os.environ["META_API_KEY"] == "old"
    assert desktop.apply_env("not a mapping", desktop.settable_names()) == []


def test_read_message():
    lines = '{"env": {}}\nnot json\n[1, 2]\n' + "[" * 100_000 + '\n\n{"token": "x"}'
    stream = io.StringIO(lines)
    assert [desktop.read_message(stream) for _ in range(7)] == [{"env": {}}, {}, {}, {}, {}, {"token": "x"}, None]


def test_a_broken_pipe_reads_as_the_end():
    class Broken(io.StringIO):
        def readline(self, *_: Any) -> str:
            raise OSError("broken pipe")

    assert desktop.read_message(Broken()) is None


def test_desktop_environment(tmp_path):
    env = desktop.desktop_environment(TOKEN, tmp_path)
    assert env["TRIBOS_AUTH_MODE"] == "bearer" and env["TRIBOS_API_TOKENS"] == f"{TOKEN}:{desktop.DESKTOP_USER}"
    assert env["TRIBOS_ALLOWED_HOSTS"] == "127.0.0.1" and env["TRIBOS_CORS_ORIGINS"] == desktop.DESKTOP_ORIGIN
    assert env["TRIBOS_DATA_DIR"] == str(tmp_path) and env["TRIBOS_LOAD_DOTENV"] == "0"


@pytest.mark.skipif(sys.platform != "win32", reason="AppContainers exist only on Windows")
@pytest.mark.parametrize(("line", "backend"), [
    ("", "appcontainer"), ("TRIBOS_SANDBOX_BACKEND=\n", "appcontainer"), ("TRIBOS_SANDBOX_BACKEND=container\n", "container"),
])
def test_code_runs_isolated_unless_the_settings_file_says_otherwise(monkeypatch, tmp_path, line, backend):
    monkeypatch.setenv("TRIBOS_SANDBOX_BACKEND", "x")  # so that monkeypatch restores what the code below sets
    monkeypatch.delenv("TRIBOS_SANDBOX_BACKEND")
    (tmp_path / "settings.env").write_text(line, encoding="utf-8")
    desktop.load_settings_file(tmp_path / "settings.env")
    desktop.require_isolation()
    assert os.environ["TRIBOS_SANDBOX_BACKEND"] == backend


def test_the_default_data_folder_is_the_shells(monkeypatch, tmp_path):
    monkeypatch.setenv("LocalAppData", str(tmp_path))
    assert desktop.default_data_dir() == tmp_path / "engineering.chronostrider.tribos" / "data"


def test_bind_loopback_only():
    with desktop.bind_loopback() as sock:
        host, port = sock.getsockname()
        assert host == "127.0.0.1" and port > 0
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            pass


# -- The process --------------------------------------------------------------------------------------------------

def test_the_shells_pipes_are_private():
    """While a thread waits for the shell's next line, descriptor 0 must stay usable (numpy's DLLs ask for its type when
    they load and blocked for ever), a child must not inherit the pipe, and stray output must not reach the protocol."""
    script = (
        "import os, subprocess, sys, threading, time\n"
        "from app.backend.desktop import claim_stdio, read_message\n"
        "link, out = claim_stdio()\n"
        "first = read_message(link)\n"
        "threading.Thread(target=read_message, args=(link,), daemon=True).start()\n"
        "time.sleep(0.3)\n"
        "os.fstat(0); sys.stdin.isatty(); assert sys.stdin.read() == ''\n"
        "import numpy\n"
        "print('stray'); os.write(1, b'stray')\n"
        "subprocess.run([sys.executable, '-c', 'import sys; print(repr(sys.stdin.read()))'], check=True, timeout=60)\n"
        "out.write(repr(first)); out.flush(); os._exit(0)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", script], cwd=REPO, env=_env(), text=True, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert proc.stdin and proc.stdout and proc.stderr
        proc.stdin.write('{"token": "x"}\n')
        proc.stdin.flush()  # and stays open: the thread above is blocked in its read
        killer = threading.Timer(120, proc.kill)
        killer.start()
        out, err = proc.stdout.read(), proc.stderr.read()
        killer.cancel()
        assert out == "{'token': 'x'}", err[-2000:]
        assert "stray" in err and "''" in err
    finally:
        proc.kill()
        proc.communicate()


def test_a_short_token_is_refused(tmp_path):
    proc = subprocess.run([sys.executable, "-m", "app.backend.desktop"], cwd=tmp_path, text=True, timeout=120,
                          env=_env(TRIBOS_DATA_DIR=str(tmp_path)), input='{"token": "short"}\n', capture_output=True)
    assert proc.returncode == 2
    assert [json.loads(line)["event"] for line in proc.stdout.splitlines()] == ["error"]


def test_the_protocol_end_to_end(tmp_path):
    with open(tmp_path / "stderr.log", "w", encoding="utf-8") as stderr:
        proc = subprocess.Popen([sys.executable, "-m", "app.backend.desktop"], cwd=tmp_path, text=True, stderr=stderr,
                                env=_env(TRIBOS_DATA_DIR=str(tmp_path / "data")), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE)
    assert proc.stdin and proc.stdout
    killer = threading.Timer(240, proc.kill)
    killer.start()
    log = tmp_path / "data" / "logs" / "backend.log"

    def send(message: dict[str, Any]) -> None:
        assert proc.stdin
        proc.stdin.write(json.dumps(message) + "\n")
        proc.stdin.flush()

    def get(path: str, token: str | None = TOKEN, **headers: str) -> tuple[int, Any]:
        auth = {"Authorization": f"Bearer {token}"} if token else {}
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={**auth, **headers})
        try:
            with urllib.request.urlopen(request, timeout=120) as res:
                return res.status, json.loads(res.read())
        except urllib.error.HTTPError as exc:
            return exc.code, None

    try:
        send({"token": TOKEN, "env": {}})
        listening = json.loads(proc.stdout.readline())  # the port first, before the application is even imported
        assert listening["event"] == "listening"
        port = listening["port"]
        ready = json.loads(proc.stdout.readline())
        assert ready["event"] == "ready" and ready["ms"] > 0

        status, health = get("/api/health", token=None)
        assert status == 200 and health["auth"] == {"mode": "bearer"} and health["disabled_routers"] == {}
        assert get("/api/memory/stats", token=None)[0] == 401
        assert get("/api/memory/stats", token="x" * 64)[0] == 401
        assert get("/api/memory/stats")[0] == 200
        assert get("/api/health", Host="evil.example")[0] == 400

        assert health["llm_providers"]["meta"]["available"] is False
        send({"env": {"META_API_KEY": "abc123realkey", "TRIBOS_API_TOKENS": "evil:x"}})
        deadline = time.monotonic() + 30
        while not get("/api/health")[1]["llm_providers"]["meta"]["available"]:
            assert time.monotonic() < deadline, "the key change did not arrive"
            time.sleep(0.05)
        assert get("/api/memory/stats")[0] == 200  # the token is still the shell's

        # The rest loads while the shell's pipe has a blocked reader, and reports nothing broken.
        while "Warm-up" not in log.read_text(encoding="utf-8"):
            time.sleep(0.1)
            assert proc.poll() is None, "the process ended (or hung until it was stopped) during the warm-up"
        assert "Warm-up finished" in log.read_text(encoding="utf-8")
        assert get("/api/health")[1]["disabled_routers"] == {}

        proc.stdin.close()  # on Windows this is during the sandbox check, which must not hold the exit up
        assert proc.wait(timeout=30) == 0
        assert "Application shutdown complete" in log.read_text(encoding="utf-8")  # not the forced exit
    finally:
        killer.cancel()
        proc.kill()
        proc.wait()
        proc.stdout.close()


# -- The import stays light ---------------------------------------------------------------------------------------

HEAVY = ("httpx", "langchain_core", "langchain_openai", "matplotlib", "mem0", "numpy", "openai", "pandas", "pint",
         "requests", "rich", "scipy", "sympy", "torch", "transformers", "tribos.agents.authoritative_orchestrator")


def test_importing_the_api_loads_no_heavy_library(tmp_path):
    """These were most of a 5-10 s start. An import of one of them at module level, anywhere below app.backend.main,
    brings that back: import it in the function that needs it, or add the module to warmup.DEFERRED."""
    script = f"import sys, app.backend.main as m; print([x for x in {HEAVY!r} if x in sys.modules], m.DISABLED_ROUTERS)"
    proc = subprocess.run([sys.executable, "-c", script], cwd=REPO, capture_output=True, text=True, timeout=300,
                          env=_env(TRIBOS_DATA_DIR=str(tmp_path)))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == "[] {}"


@pytest.mark.parametrize("package", ["tribos.dynamis", "tribos.harness"])
def test_lazy_packages_still_export_everything(package):
    module = importlib.import_module(package)
    for name in module.__all__:
        assert getattr(module, name) is not None
    assert set(module.__all__) <= set(dir(module))
    with pytest.raises(AttributeError):
        module.no_such_name  # noqa: B018


# -- The warm-up --------------------------------------------------------------------------------------------------

@pytest.fixture
def broken(monkeypatch):
    monkeypatch.setattr(warmup, "DEFERRED", (("tribos.no_such_engine", None), ("tribos.no_such", "a.router"), ("json", None)))
    monkeypatch.setattr(warmup, "prepare_first_question", lambda: True)
    monkeypatch.delenv("TRIBOS_STRICT_ROUTERS", raising=False)


def test_a_broken_module_is_logged_and_listed(broken, caplog):
    disabled: dict[str, str] = {}
    warmup.postpone()
    assert warmup.run(disabled) is False
    assert not warmup.postponed()
    assert disabled == {"tribos.no_such_engine": "ModuleNotFoundError", "a.router": "ModuleNotFoundError"}
    records = [r for r in caplog.records if "could not be loaded" in r.getMessage()]
    assert len(records) == 2 and all(r.exc_info for r in records)


def test_a_server_refuses_to_start_without_its_engine(broken, monkeypatch):
    with pytest.raises(ModuleNotFoundError):
        warmup.load_deferred({}, strict=True)
    monkeypatch.setattr(warmup, "DEFERRED", (("tribos.no_such", "a.router"),))
    disabled: dict[str, str] = {}
    assert warmup.load_deferred(disabled, strict=True) == ["tribos.no_such"] and "a.router" in disabled
    monkeypatch.setenv("TRIBOS_STRICT_ROUTERS", "1")
    with pytest.raises(ModuleNotFoundError):
        warmup.load_deferred({}, strict=True)


def test_requests_for_the_engine_wait_for_a_postponed_warm_up(monkeypatch):
    monkeypatch.setattr(warmup, "DEFERRED", ())
    monkeypatch.setattr(warmup, "prepare_first_question", lambda: True)

    async def scenario() -> None:
        await asyncio.wait_for(warmup.finished(), 1)  # nothing postponed: no wait
        warmup.postpone()
        try:
            waiting = asyncio.create_task(warmup.finished())
            await asyncio.sleep(0.15)
            assert not waiting.done()
            await asyncio.to_thread(warmup.run, {})
            await asyncio.wait_for(waiting, 5)
        finally:
            warmup.run({})

    asyncio.run(scenario())


def test_the_sandbox_is_checked_last_and_only_when_it_is_the_backend(monkeypatch, caplog):
    from tribos.agentic.sandbox import appcontainer

    calls: list[bool] = []

    def available() -> tuple[bool, str]:
        calls.append(warmup.postponed())
        return False, "no reason"

    monkeypatch.setattr(appcontainer, "appcontainer_available", available)
    monkeypatch.setenv("TRIBOS_SANDBOX_BACKEND", "container")
    assert warmup.prepare_sandbox() is None and calls == []

    monkeypatch.setenv("TRIBOS_SANDBOX_BACKEND", "appcontainer")
    monkeypatch.setattr(warmup, "DEFERRED", ())
    monkeypatch.setattr(warmup, "prepare_first_question", lambda: True)
    monkeypatch.setattr(desktop.gc, "freeze", lambda: None)
    warmup.postpone()
    desktop._load_the_rest({})
    assert calls == [False]  # requests that wait for the engine were released before the check began
    assert any(r.levelname == "WARNING" and "NOT available" in r.getMessage() for r in caplog.records)


def test_stopping_the_server_creates_no_python_worker(monkeypatch):
    from fastapi.testclient import TestClient

    from app.backend.main import app
    from tribos.scientific import worker

    monkeypatch.setattr(worker, "_WORKER_INSTANCE", None)
    with TestClient(app, base_url="http://localhost"):
        pass
    assert worker._WORKER_INSTANCE is None
