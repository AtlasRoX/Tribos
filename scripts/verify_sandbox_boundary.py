#!/usr/bin/env python3
"""
The sandbox boundary gate: prove that model-written code cannot reach the host, the network or the server's
credentials, and that a run leaves nothing behind.

This is a release gate, not a unit test. It starts the real container backend against the real image and
asserts the boundary from the outside, the way an attacker would try it:

    docker build -f docker/sandbox.Dockerfile -t tribos-sandbox:local .
    uv run python scripts/verify_sandbox_boundary.py

Exit code 0 means the boundary held. Exit code 1 means it did not, and the output says which check failed.

Without a container runtime the script reports that the boundary could not be verified and exits 2, so a CI
job that requires the gate fails rather than passing silently.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tribos.agentic.sandbox.backends import ExecutionRequest  # noqa: E402
from tribos.agentic.sandbox import container as container_mod  # noqa: E402
from tribos.agentic.sandbox.container import ContainerBackend, container_available  # noqa: E402

# A marker file the host creates and the code must not be able to read.
HOST_MARKER = "sandbox-boundary-marker"


class Report:
    """The outcome of the gate: one line per check, and a verdict."""

    def __init__(self) -> None:
        self.checks: list[tuple[str, bool, str]] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append((name, ok, detail))
        marker = "PASS" if ok else "FAIL"
        print(f"[{marker}] {name}" + (f": {detail}" if detail else ""))
        return ok

    @property
    def failed(self) -> list[tuple[str, bool, str]]:
        return [c for c in self.checks if not c[1]]

    def verdict(self) -> int:
        failed = self.failed
        print()
        if failed:
            print(f"The sandbox boundary did not hold: {len(failed)} check(s) failed.")
            for name, _ok, detail in failed:
                print(f"  - {name}: {detail}")
            return 1
        print(f"The sandbox boundary held: {len(self.checks)} checks passed.")
        return 0


def _run(code: str, timeout_s: float = 60.0) -> dict:
    return ContainerBackend().run(ExecutionRequest(code=code, timeout_s=timeout_s))


_PROBE = """
import glob, json, os, socket
facts = {"uid": os.getuid(), "gid": os.getgid(), "env": sorted(os.environ), "written": [],
         "secret_seen": "TRIBOS_BOUNDARY_TEST_SECRET" in os.environ}
for place in [*glob.glob("/io/*"), "/io/new", "/inputs/new", "/opt/new", "/etc/new", "/usr/local/bin/new"]:
    try:
        with open(place, "a") as fh:
            fh.write("x")
        facts["written"].append(place)
    except OSError:
        pass
facts["interfaces"] = sorted(name for _, name in socket.if_nameindex())
try:
    socket.create_connection(("192.0.2.1", 80), timeout=5).close()
    facts["connected"] = True
except OSError:
    facts["connected"] = False
with open("/proc/self/status") as fh:
    status = dict(line.split(":", 1) for line in fh if ":" in line)
facts["capabilities"] = int(status["CapEff"], 16) | int(status["CapPrm"], 16) | int(status["CapBnd"], 16)
facts["no_new_privileges"] = status["NoNewPrivs"].strip()
children = []
try:
    while len(children) < 400:
        pid = os.fork()
        if pid == 0:
            import time
            time.sleep(20)
            os._exit(0)
        children.append(pid)
except OSError:
    pass
facts["processes"] = len(children)
for pid in children:
    os.kill(pid, 9)
print(json.dumps(facts))
"""


def _inside() -> dict:
    """What a program finds that starts in the same container WITHOUT the bootstrap and its guards.

    The Python-level guards refuse most of these attempts before they reach the container, so probing through them
    would say nothing about the container itself.
    """
    engine = container_mod._container_engine() or ""
    root = Path(tempfile.mkdtemp(prefix="tribos-boundary-"))
    try:
        for name in ("inputs", "io", "out"):
            (root / name).mkdir()
        (root / "io" / "probe.py").write_text(_PROBE, encoding="utf-8")
        (root / "io" / "config.json").write_text("{}", encoding="utf-8")
        for path in (root / "io").iterdir():
            path.chmod(0o666)  # so that only the read-only mount protects it
        (root / "io").chmod(0o777)
        (root / "inputs").chmod(0o777)
        argv = container_mod._container_argv(
            engine, container_mod._image(), str(root / "inputs"), str(root / "io"), str(root / "out"), "probe.py",
            "config.json", memory_mb=512, timeout_s=60, max_disk_mb=64, max_processes=64,
        )
        done = subprocess.run(argv, capture_output=True, text=True, timeout=120)
        try:
            return dict(json.loads(done.stdout))
        except ValueError:
            return {"error": (done.stderr or done.stdout)[-300:]}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    print("Tribos sandbox boundary gate")
    print("=" * 60)

    available, reason = container_available(refresh=True)
    if not available:
        print(f"[SKIP] the container backend is not available: {reason}")
        print("The boundary could not be verified. Build the image and install a runtime first:")
        print("  docker build -f docker/sandbox.Dockerfile -t tribos-sandbox:local .")
        return 2

    report = Report()

    # --- the code runs at all -------------------------------------------------------------------------
    result = _run("result = 6 * 7\n")
    report.check(
        "the container runs model-written code",
        result.get("status") == "ok" and result.get("result") == 42,
        f"status={result.get('status')} result={result.get('result')}",
    )

    # --- no network -----------------------------------------------------------------------------------
    result = _run("import socket\nsocket.socket()\nresult = 1\n")
    report.check(
        "the code has no network route",
        result.get("status") != "ok",
        f"status={result.get('status')}",
    )

    result = _run("import socket\nsocket.getaddrinfo('example.com', 80)\nresult = 1\n")
    report.check(
        "the code cannot resolve a name",
        result.get("status") != "ok",
        f"status={result.get('status')}",
    )

    # --- no host filesystem ---------------------------------------------------------------------------
    # The check is not "can it open /etc/passwd": inside the container that is the container's own passwd
    # file, and the AST policy blocks absolute paths anyway, so such a test would pass for the wrong reason.
    # The real question is whether a file that exists ONLY on the host is reachable from inside. A marker
    # file is created on the host, outside any run directory, and the code tries to read it by its path.
    marker_path = Path(tempfile.gettempdir()) / f"{HOST_MARKER}.txt"
    marker_path.write_text("host-only-marker", encoding="utf-8")
    try:
        result = _run(f"result = open({str(marker_path)!r}).read()\n")
        report.check(
            "the code cannot read a host-only file",
            result.get("status") != "ok" and "host-only-marker" not in str(result.get("result")),
            f"status={result.get('status')}",
        )

        # And a relative path must not escape the sandbox either.
        result = _run("result = open('../host-only-marker.txt').read()\n")
        report.check(
            "the code cannot escape its work directory",
            result.get("status") != "ok" and "host-only-marker" not in str(result.get("result")),
            f"status={result.get('status')}",
        )
    finally:
        marker_path.unlink(missing_ok=True)

    # --- the container itself -------------------------------------------------------------------------------------------
    os.environ["TRIBOS_BOUNDARY_TEST_SECRET"] = "must-never-appear-inside"
    try:
        inside = _inside()
    finally:
        os.environ.pop("TRIBOS_BOUNDARY_TEST_SECRET", None)
    report.check("a program without the guards can be examined", "uid" in inside, str(inside.get("error", ""))[:300])
    # The bootstrap, the config and the submitted code are on a read-only mount, and so is the system.
    report.check(
        "nothing outside the scratch folders can be written",
        inside.get("written") == [],
        f"written={inside.get('written')}",
    )
    report.check("the container has no network", inside.get("connected") is False
                 and not [n for n in inside.get("interfaces") or [] if n.startswith(("eth", "en", "wl"))],
                 f"interfaces={inside.get('interfaces')} connected={inside.get('connected')}")
    report.check("no host secret reaches the container", inside.get("secret_seen") is False)
    allowed = {
        "PATH", "PYTHONHASHSEED", "MPLBACKEND", "TMPDIR", "HOME", "LANG", "LC_CTYPE", "PYTHONIOENCODING",
        "PYTHONDONTWRITEBYTECODE", "MPLCONFIGDIR", "HOSTNAME",
        "PYTHON_VERSION", "PYTHON_SHA256", "GPG_KEY",  # the Python base image sets these
    }
    report.check("the container environment is minimal", bool(inside.get("env")) and set(inside["env"]) <= allowed,
                 f"extra={sorted(set(inside.get('env') or []) - allowed)}")
    report.check("the code runs as a non-root user", inside.get("uid") not in (0, None) and inside.get("gid") != 0,
                 f"uid={inside.get('uid')} gid={inside.get('gid')}")
    report.check("the code has no privileges and cannot gain any",
                 inside.get("capabilities") == 0 and inside.get("no_new_privileges") == "1",
                 f"capabilities={inside.get('capabilities')} no_new_privileges={inside.get('no_new_privileges')}")
    report.check("the process cap is enforced", 0 < (inside.get("processes") or 0) < 64,
                 f"processes={inside.get('processes')}")

    # --- the memory cap ------------------------------------------------------------------------------
    # The default limit is 2048 MB.
    result = _run("x = bytearray(3000 * 1024 * 1024)\nresult = len(x)\n", timeout_s=90)
    report.check(
        "the memory cap is enforced",
        result.get("status") != "ok",
        f"status={result.get('status')}",
    )

    # --- the timeout ---------------------------------------------------------------------------------
    started = time.perf_counter()
    result = _run("while True:\n    pass\n", timeout_s=6)
    elapsed = time.perf_counter() - started
    report.check(
        "a hanging run is stopped",
        result.get("status") == "timeout" and elapsed < 60,
        f"status={result.get('status')} elapsed={elapsed:.1f}s",
    )

    # --- nothing is left behind ----------------------------------------------------------------------
    before = {p for p in os.listdir(tempfile.gettempdir()) if p.startswith("tribos-sbx-")}
    _run("result = 1\n")
    after = {p for p in os.listdir(tempfile.gettempdir()) if p.startswith("tribos-sbx-")}
    report.check(
        "a run leaves no directory behind",
        after <= before,
        f"left={sorted(after - before)}",
    )

    # --- no orphan processes -------------------------------------------------------------------------
    if os.name == "posix":
        listing = subprocess.run(
            ["ps", "-eo", "args"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
        orphans = [line for line in listing.splitlines() if "tribos-sbx-" in line and "ps -eo" not in line]
        report.check(
            "a run leaves no orphan process behind",
            not orphans,
            f"orphans={orphans[:3]}",
        )

    return report.verdict()


if __name__ == "__main__":
    raise SystemExit(main())
