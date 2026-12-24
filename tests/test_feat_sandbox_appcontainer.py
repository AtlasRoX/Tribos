"""
The AppContainer isolation backend (tribos/agentic/sandbox/appcontainer.py): how the gateway selects it, and, on
Windows, the boundary itself.

The boundary tests start a real child WITHOUT the bootstrap, so none of the Python-level guards is in the way: what
stops the code is the operating system. The same script also runs as an ordinary process and must succeed there, so a
refusal can only come from the container.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tribos.agentic.sandbox import appcontainer, runner
from tribos.agentic.sandbox import gateway as gw
from tribos.agentic.sandbox.appcontainer import AppContainerBackend, appcontainer_available
from tribos.agentic.sandbox.backends import ExecutionRequest, SubprocessBackend
from tribos.agentic.sandbox.container import ContainerBackend
from tribos.agentic.sandbox.process import allowlisted_env, rmtree

REPO_ROOT = Path(__file__).resolve().parent.parent
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="AppContainers exist only on Windows")


# =============================================================================
# Selection


@pytest.fixture
def select(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Select a backend for the given setting on a machine where the given kinds of isolation work."""

    def _select(backend: str, *, container: bool = False, appcontainer: bool = False, strict: bool = False,
                unisolated: bool = False) -> Any:
        monkeypatch.setenv("TRIBOS_SANDBOX_BACKEND", backend)
        monkeypatch.setenv("TRIBOS_SANDBOX_STRICT_LIMITS", "on" if strict else "off")
        monkeypatch.setenv("TRIBOS_SANDBOX_ALLOW_UNISOLATED", "on" if unisolated else "off")
        monkeypatch.setattr("tribos.agentic.sandbox.container.container_available", lambda: (container, "no runtime"))
        monkeypatch.setattr(
            "tribos.agentic.sandbox.appcontainer.appcontainer_available", lambda: (appcontainer, "no isolation")
        )
        return gw._select_backend("python")

    return _select


@pytest.mark.parametrize(
    ("container", "appcontainer", "expected"),
    [
        (True, True, ContainerBackend),
        (True, False, ContainerBackend),
        (False, True, AppContainerBackend),
        (False, False, SubprocessBackend),
    ],
)
def test_auto_takes_the_strongest_isolation_that_works(
    select: Any, container: bool, appcontainer: bool, expected: type
) -> None:
    backend, reason = select("auto", container=container, appcontainer=appcontainer, unisolated=True)
    assert isinstance(backend, expected)
    assert reason is None


@pytest.mark.parametrize("setting", ["auto", "appcontainer"])
def test_strict_mode_accepts_the_appcontainer(select: Any, setting: str) -> None:
    backend, _reason = select(setting, appcontainer=True, strict=True)
    assert isinstance(backend, AppContainerBackend)
    status = gw.isolation_status()
    assert status == {"backend": "appcontainer", "os_isolated": True, "refused_reason": None}


@pytest.mark.parametrize("strict", [False, True])
def test_auto_refuses_when_no_isolation_works(select: Any, strict: bool) -> None:
    backend, reason = select("auto", strict=strict)
    assert backend is None
    assert "no OS-level isolation is available" in reason
    assert gw.isolation_status()["os_isolated"] is False


@pytest.mark.parametrize("strict", [False, True])
def test_an_explicit_appcontainer_fails_closed(select: Any, strict: bool) -> None:
    """Even where a container or the subprocess backend would run: the operator asked for this boundary."""
    backend, reason = select("appcontainer", container=True, strict=strict)
    assert backend is None
    assert "not available" in reason and "no isolation" in reason
    assert gw.isolation_status()["os_isolated"] is False


def test_the_subprocess_backend_never_claims_isolation(select: Any) -> None:
    select("subprocess", container=True, appcontainer=True, unisolated=True)
    assert gw.isolation_status() == {"backend": "subprocess", "os_isolated": False, "refused_reason": None}


def test_the_backend_itself_refuses_without_a_confirmed_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(appcontainer, "appcontainer_available", lambda: (False, "no isolation"))
    report = AppContainerBackend().run(ExecutionRequest(code="result = 1\n"))
    assert report["status"] == "failed"
    assert "no isolation" in report["error"]


def test_a_probe_that_breaks_means_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def _broken() -> tuple[bool, str]:
        raise OSError("no such API")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(appcontainer, "_probe_result", None)
    monkeypatch.setattr(appcontainer, "_probe", _broken)
    available, reason = appcontainer_available()
    assert available is False
    assert "no such API" in reason


def test_the_probe_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(appcontainer, "_probe_result", None)
    monkeypatch.setattr(appcontainer, "_probe", lambda: (calls.append(1) is None, "ok"))
    assert appcontainer_available() == appcontainer_available() == (True, "ok")
    assert len(calls) == 1


def test_other_platforms_have_no_appcontainer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert appcontainer_available() == (False, "AppContainers exist only on Windows")


def test_the_child_cannot_choose_which_file_the_server_reads(tmp_path: Path) -> None:
    """A result file that is a link would make the server read, and return, a file the child cannot open itself."""
    secret = tmp_path / "secret.json"
    secret.write_text(json.dumps({"status": "ok", "result": "secret"}), encoding="utf-8")
    try:
        os.symlink(secret, tmp_path / "probe")
    except OSError:
        pytest.skip("this account may not create symbolic links")

    def _spawn(argv: list[str], **kwargs: Any) -> Any:
        config = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
        os.symlink(secret, config["out_path"])
        return subprocess.Popen([sys.executable, "-c", "pass"], stdout=kwargs["stdout"], stderr=kwargs["stderr"])

    report = runner.run_code("result = 1\n", spawn=_spawn)
    assert report["status"] == "error"
    assert "secret" not in json.dumps(report)


# =============================================================================
# The real container


@pytest.fixture(scope="module")
def isolated() -> None:
    """On Windows this must work: skipping here would hide a boundary that broke."""
    available, reason = appcontainer_available()
    assert available, reason


class RawRun:
    """A run directory in which a script runs without the sandbox bootstrap."""

    def __init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="tribos-sbx-"))
        for name in ("work", "io", "tmp"):
            (self.root / name).mkdir()

    def start(self, code: str, *args: object, spawn: Any = appcontainer.spawn, memory_mb: int = 1024) -> Any:
        script = self.root / "io" / "script.py"
        if script.exists():
            script.unlink()
        script.write_text(code, encoding="utf-8")
        inputs = list((self.root / "work").iterdir())
        with open(self.root / "io" / "out.txt", "wb") as out:
            return spawn(
                [sys.executable, "-I", str(script), *map(str, args)],
                root=str(self.root),
                read_only=[str(p) for p in (script, *inputs)],
                cwd=str(self.root / "work"),
                env=allowlisted_env(str(self.root), str(self.root / "tmp")),
                stdout=out,
                stderr=out,
                memory_mb=memory_mb,
                cpu_s=60,
                max_processes=8,
            )

    def run(self, code: str, *args: object, **kwargs: Any) -> Any:
        """The JSON document the script prints."""
        code_ = self.start(code, *args, **kwargs).wait(timeout=60)
        text = (self.root / "io" / "out.txt").read_text(encoding="utf-8", errors="replace")
        assert code_ == 0, text
        return json.loads(text)


@pytest.fixture
def raw(isolated: None) -> Iterator[RawRun]:
    run = RawRun()
    yield run
    rmtree(str(run.root))


# Prints what each attempt did: "done", or the error.
_ATTEMPTS = """
import json, os, socket, subprocess, sys, winreg
outcome = {}

def attempt(name, action):
    try:
        action()
        outcome[name] = "done"
    except OSError as exc:
        outcome[name] = f"{type(exc).__name__} {getattr(exc, 'winerror', None) or ''}".strip()

def take_over(path):
    # Opens a file to change its access list, which Windows usually lets the owner do whatever the list says.
    import ctypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = ctypes.c_void_p
    opened = kernel32.CreateFileW(path, 0x00040000, 7, None, 3, 0, None)  # WRITE_DAC, share all, OPEN_EXISTING
    if opened == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
"""


def _reach_out(run: RawRun, spawn: Any) -> dict[str, str]:
    """Try to read, change and create files in the profile and the repository, read the registry and connect."""
    code = _ATTEMPTS + """
port = int(sys.argv[1])
for folder in sys.argv[2:]:
    secret = os.path.join(folder, "secret.txt")
    attempt(f"read {folder}", lambda: open(secret).read())
    attempt(f"change {folder}", lambda: open(secret, "a").write("x"))
    attempt(f"create {folder}", lambda: open(os.path.join(folder, "new.txt"), "w").write("x"))
    attempt(f"list {folder}", lambda: os.listdir(folder))
    attempt(f"take over {folder}", lambda: take_over(secret))
attempt("registry", lambda: winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment"))
attempt("tcp", lambda: socket.create_connection(("127.0.0.1", port), 2))
print(json.dumps(outcome))
"""
    folders = [Path(tempfile.mkdtemp(prefix="tribos-boundary-", dir=base)) for base in (Path.home(), REPO_ROOT)]
    try:
        for folder in folders:
            (folder / "secret.txt").write_text("secret", encoding="utf-8")
        with socket.create_server(("127.0.0.1", 0)) as listener:
            outcome = run.run(code, listener.getsockname()[1], *folders, spawn=spawn)
        for folder in folders:
            changed = (folder / "secret.txt").read_text(encoding="utf-8") != "secret" or (folder / "new.txt").exists()
            assert changed is (spawn is not appcontainer.spawn)
        return outcome
    finally:
        for folder in folders:
            shutil.rmtree(folder)


@windows_only
def test_files_registry_and_local_services_are_out_of_reach(raw: RawRun) -> None:
    ordinary = _reach_out(raw, runner._spawn_subprocess)
    assert set(ordinary.values()) == {"done"}, "the control run must reach everything"

    outcome = _reach_out(raw, appcontainer.spawn)
    tcp = outcome.pop("tcp")
    assert tcp.startswith(("TimeoutError", "PermissionError"))
    assert len(outcome) == 11
    assert all(value.startswith("PermissionError") for value in outcome.values()), outcome


@windows_only
def test_outbound_connections_are_refused_by_windows(raw: RawRun) -> None:
    # 192.0.2.1 is a documentation address: nothing answers there, so only the refusal itself is measured.
    outcome = raw.run(
        _ATTEMPTS + 'attempt("tcp", lambda: socket.create_connection(("192.0.2.1", 443), 5))\nprint(json.dumps(outcome))'
    )
    assert outcome["tcp"] == "PermissionError 10013"  # WSAEACCES


@windows_only
def test_datagrams_do_not_arrive(raw: RawRun) -> None:
    """sendto() reports success in the container; what counts is that nothing arrives."""
    code = "import socket, sys\nsocket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b'x', ('127.0.0.1', int(sys.argv[1])))\nprint(1)"
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(1)
        raw.run(code, receiver.getsockname()[1], spawn=runner._spawn_subprocess)
        assert receiver.recv(10) == b"x", "the control datagram must arrive"
        raw.run(code, receiver.getsockname()[1])
        with pytest.raises(TimeoutError):
            receiver.recv(10)


@windows_only
def test_the_screen_and_the_clipboard_are_out_of_reach(raw: RawRun) -> None:
    code = """
import ctypes, json
from ctypes import c_void_p as handle
user, gdi = ctypes.WinDLL("user32"), ctypes.WinDLL("gdi32")
for function in (user.GetDC, gdi.CreateCompatibleDC, gdi.CreateCompatibleBitmap, user.OpenWindowStationW,
                 user.OpenDesktopW):
    function.restype = handle
screen = handle(user.GetDC(None))
memory, bitmap = handle(gdi.CreateCompatibleDC(screen)), handle(gdi.CreateCompatibleBitmap(screen, 64, 64))
gdi.SelectObject(memory, bitmap)
user.OpenClipboard(None)
print(json.dumps({
    "copied": gdi.BitBlt(memory, 0, 0, 64, 64, screen, 0, 0, 0x00CC0020),
    "station": user.OpenWindowStationW("WinSta0", False, 0x02000000),
    "desktop": user.OpenDesktopW("Default", 0, False, 0x02000000),
    "clipboard": user.CountClipboardFormats(),
}))
"""
    assert raw.run(code) == {"copied": 0, "station": None, "desktop": None, "clipboard": 0}


@windows_only
def test_the_code_may_not_change_its_inputs_or_the_program_it_runs(raw: RawRun) -> None:
    data = raw.root / "work" / "data.csv"
    data.write_text("a,b\n1,2\n", encoding="utf-8")
    outcome = raw.run(
        _ATTEMPTS + """
attempt("read input", lambda: open("data.csv").read())
attempt("write output", lambda: open("result.txt", "w").write("x"))
attempt("delete output", lambda: os.remove("result.txt"))
for name, path in (("input", "data.csv"), ("program", __file__)):
    attempt(f"change {name}", lambda: open(path, "a").write("x"))
    attempt(f"delete {name}", lambda: os.remove(path))
    attempt(f"take over {name}", lambda: take_over(path))
    attempt(f"replace {name}", lambda: (open("other", "w").close(), os.replace("other", path)))
attempt("replace work", lambda: os.rename(os.getcwd(), os.getcwd() + "2"))
print(json.dumps(outcome))
"""
    )
    allowed = {name for name, value in outcome.items() if value == "done"}
    assert allowed == {"read input", "write output", "delete output"}, outcome
    assert data.read_text(encoding="utf-8") == "a,b\n1,2\n"


@pytest.fixture(params=["own", "logon session"])
def default_access(request: pytest.FixtureRequest) -> Iterator[None]:
    """This process's default access list: as it is, and with the logon session in it, as Windows sets it up for most
    accounts. Every run has the logon session in common, so the runs must not take the entry over."""
    logon = appcontainer._own_sids()[1]
    if request.param == "own" or logon is None:
        yield
        return
    import ctypes

    token = appcontainer._open_token(appcontainer._api().GetCurrentProcess(), 0x0008 | 0x0080)
    try:
        before = appcontainer._token_info(token, 6)  # TokenDefaultDacl
        user = appcontainer._own_sids()[0]
        appcontainer._set_default_dacl(token, f"D:(A;;GA;;;{user})(A;;GA;;;SY)(A;;GXGR;;;{logon})")
        try:
            yield
        finally:
            assert appcontainer._api().SetTokenInformation(token, 6, before, ctypes.sizeof(ctypes.c_void_p))
    finally:
        appcontainer._api().CloseHandle(token)


@windows_only
def test_runs_at_the_same_time_cannot_reach_each_other(raw: RawRun, default_access: None) -> None:
    other = RawRun()
    (other.root / "work" / "data.csv").write_text("other", encoding="utf-8")
    process = other.start("import time\ntime.sleep(60)\n")
    try:
        outcome = raw.run(
            _ATTEMPTS + """
import ctypes
work, pid = sys.argv[1], int(sys.argv[2])
attempt("read", lambda: open(os.path.join(work, "data.csv")).read())
attempt("list", lambda: os.listdir(work))
attempt("create", lambda: open(os.path.join(work, "new"), "w"))
outcome["process"] = ctypes.WinDLL("kernel32").OpenProcess(0x0010, False, pid)  # PROCESS_VM_READ
print(json.dumps(outcome))
""",
            other.root / "work",
            process.pid,
        )
        assert process.poll() is None
    finally:
        process.kill()
        process.wait(timeout=10)
        rmtree(str(other.root))
    assert outcome.pop("process") == 0
    assert all(value.startswith("PermissionError") for value in outcome.values()), outcome


@windows_only
def test_the_parents_job_caps_memory(raw: RawRun) -> None:
    code = "import json\ntry:\n    print(len(bytearray(600 * 1024 * 1024)))\nexcept MemoryError:\n    print('\"refused\"')"
    assert raw.run(code, memory_mb=1024) == 600 * 1024 * 1024
    assert raw.run(code, memory_mb=256) == "refused"


@windows_only
def test_a_process_outside_the_container_is_not_accepted_as_isolated() -> None:
    with pytest.raises(OSError, match="AppContainer"):
        appcontainer._require_isolated(appcontainer._api().GetCurrentProcess())


@windows_only
def test_no_secret_is_in_the_environment(isolated: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("A_TEST_SECRET", "must-not-appear")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-appear")
    report = runner.run_code(
        "import os\nresult = dict(os.environ)\n", timeout_s=30, _unsafe_skip_policy=True, spawn=appcontainer.spawn
    )
    assert report["status"] == "ok", report
    assert "must-not-appear" not in json.dumps(report)
    # The per-user folder is the run's own, not the user's.
    assert "tribos-sbx-" in report["result"]["LOCALAPPDATA"] and "tribos-sbx-" in report["result"]["TEMP"]


@windows_only
def test_a_timeout_ends_the_process_and_removes_the_directory(isolated: None) -> None:
    import psutil

    started: list[Any] = []
    folders: list[str] = []

    def _spawn(argv: list[str], **kwargs: Any) -> Any:
        folders.append(kwargs["root"])
        return appcontainer.spawn(argv, **kwargs)

    begun = time.perf_counter()
    report = runner.run_code("while True:\n    pass\n", timeout_s=3, on_spawn=started.append, spawn=_spawn)
    assert report["status"] == "timeout"
    assert time.perf_counter() - begun < 20
    assert started[0].poll() is not None
    pid = started[0].pid
    started.clear()  # the last handle on the process
    assert not psutil.pid_exists(pid) or psutil.Process(pid).create_time() < time.time() - 60
    assert not os.path.exists(folders[0])


@windows_only
def test_the_scientific_stack_works_through_the_gateway(
    isolated: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TRIBOS_SANDBOX_BACKEND", "appcontainer")
    monkeypatch.setenv("TRIBOS_SANDBOX_STRICT_LIMITS", "on")
    data = tmp_path / "data.csv"
    data.write_text("x,y\n1,2\n2,4\n3,6\n", encoding="utf-8")
    report = gw.execute(
        """
import numpy as np
import pandas as pd
import sympy as sp
import matplotlib.pyplot as plt
from scipy.integrate import quad

df = pd.read_csv("data.csv")
x = sp.symbols("x")
plt.plot(df["x"], df["y"])
plt.title("line")
print("printed")
result = {
    "slope": float(np.polyfit(df["x"], df["y"], 1)[0]),
    "integral": str(sp.integrate(sp.sin(x), (x, 0, sp.pi))),
    "quad": quad(np.cos, 0, np.pi / 2)[0],
}
""",
        input_files={"data.csv": str(data)},
        timeout_s=60,
    )
    assert report["status"] == "ok", report
    assert report["result"]["slope"] == pytest.approx(2.0)
    assert report["result"]["integral"] == "2"
    assert report["result"]["quad"] == pytest.approx(1.0)
    assert report["stdout"].strip() == "printed"
    assert len(report["figures"]) == 1 and report["figures"][0]["png_base64"]
    assert report["limits"]["backend"] == "appcontainer"
    assert report["limits"]["os_isolated"] is True
    # The bootstrap's own job object nests inside the parent's.
    assert not report["limits"].get("degraded"), report["limits"]


# =============================================================================
# The grants on the Python runtime


@pytest.fixture
def runtime(isolated: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A stand-in for the runtime directory, with one installed package, that only this user may read."""
    package = tmp_path / "runtime" / "Lib" / "site-packages" / "one-1.0.dist-info"
    package.mkdir(parents=True)
    (package / "METADATA").write_text("one", encoding="utf-8")
    folder = tmp_path / "runtime"
    appcontainer._write_dacl(str(folder), f"D:P(A;OICI;FA;;;{appcontainer._own_sids()[0]})")
    monkeypatch.setattr(appcontainer, "_runtime_dirs", lambda: [str(folder)])
    return folder


@windows_only
def test_the_runtime_grant_is_read_only_and_made_once(
    runtime: Path, raw: RawRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = runtime / "Lib" / "site-packages" / "one-1.0.dist-info" / "METADATA"
    code = _ATTEMPTS + """
attempt("read", lambda: open(sys.argv[1]).read())
attempt("change", lambda: open(sys.argv[1], "a").write("x"))
print(json.dumps(outcome))
"""
    assert raw.run(code, metadata)["read"].startswith("PermissionError")
    appcontainer._grant_runtime()
    outcome = raw.run(code, metadata)
    assert outcome["read"] == "done"
    assert outcome["change"].startswith("PermissionError")

    before = appcontainer._read_dacl(str(runtime))
    monkeypatch.setattr(appcontainer, "_write_dacl", lambda *a, **k: pytest.fail("granted twice"))
    appcontainer._grant_runtime()
    assert appcontainer._read_dacl(str(runtime)) == before


def _granted(path: Path) -> bool:
    return appcontainer._RUNTIME_SID in appcontainer._read_dacl(str(path))


def _install_linked(runtime: Path, name: str) -> Path:
    """Install a package the way uv does: hard links, which keep the access list of the package cache."""
    cache = runtime.parent / f"{name}-cache"
    cache.mkdir()
    for file, text in (("METADATA", name), ("RECORD", f"{name}/code.py,,\n{name}-1.0.dist-info/RECORD,,\n"), ("code.py", "")):
        (cache / file).write_text(text, encoding="utf-8")
    packages = runtime / "Lib" / "site-packages"
    for folder, files in ((f"{name}-1.0.dist-info", ("METADATA", "RECORD")), (name, ("code.py",))):
        (packages / folder).mkdir()
        for file in files:
            os.link(cache / file, packages / folder / file)
    return packages / name / "code.py"


@windows_only
def test_a_package_installed_after_the_grant_is_granted_too(runtime: Path) -> None:
    appcontainer._grant_runtime()
    code = _install_linked(runtime, "two")
    assert not _granted(code)
    appcontainer._grant_runtime()
    assert _granted(code)
    assert _granted(code.parent.parent / "two-1.0.dist-info" / "RECORD")


@windows_only
def test_an_interrupted_grant_is_completed(runtime: Path) -> None:
    folder = str(runtime)
    appcontainer._grant_runtime()
    done = appcontainer._read_dacl(folder)
    assert appcontainer._GRANT_STARTED not in done
    code = _install_linked(runtime, "two")
    appcontainer._write_dacl(folder, appcontainer._add_entries(done, appcontainer._GRANT_STARTED), propagate=False)
    appcontainer._grant_runtime()
    assert appcontainer._read_dacl(folder) == done
    assert all(_granted(path) for path in (code, *runtime.rglob("*")))


@windows_only
def test_a_refused_grant_is_not_an_error(
    runtime: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The probe, not the grant, decides whether the container can read a directory this user may not change."""

    def _refuse(*_args: Any, **_kwargs: Any) -> None:
        raise PermissionError("not the owner")

    monkeypatch.setattr(appcontainer, "_write_dacl", _refuse)
    with caplog.at_level("INFO"):
        appcontainer._grant_runtime()
    assert "could not grant" in caplog.text
