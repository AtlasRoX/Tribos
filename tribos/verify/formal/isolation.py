"""How the Lean checker runs model-written code: its environment, the commands it refuses, and its isolation.

Lean runs programs while it checks a file (`#eval`, elaborators, `initialize`), so a proof from a model is
untrusted code like any other:

- `runs_code` finds the commands that execute something; the runner refuses such a file before Lean starts;
- `lean_env` is the child's whole environment, an allowlist without keys or tokens;
- `choose` runs Lean in the Windows AppContainer when the sandbox settings allow it and a trial proof compiles in
  there. The container image has no Lean, so elsewhere there is no OS-level boundary, and strict isolation (or an
  explicitly chosen container backend) refuses the check instead.
"""

from __future__ import annotations

import logging
import math
import os
import re
import subprocess  # nosec B404 - only the configured Lean toolchain, with a list argv and no shell
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# What Lean and lake need beyond the sandbox's allowlist to find the toolchain and its libraries. Paths, no secrets.
LEAN_ENV_ALLOWLIST = ("ELAN_HOME", "ELAN_TOOLCHAIN", "LAKE_HOME", "LEAN_SYSROOT", "LEAN_PATH")
MAX_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_PROCESSES = 16
_QUERY_TIMEOUT_S = 60.0
_TRIAL_TIMEOUT_S = 120.0
_TRIAL_PROOF = "theorem tribos_trial : True := trivial\n"

# Commands, attributes and terms that execute code, or register code to execute, while Lean elaborates a file. No
# proof needs one: tactics that Lean and Mathlib already define are used by name.
_RUNS_CODE = re.compile(
    r"#eval\b|#exec\b|\brun_(?:cmd|elab|meta|tac)\b|\b(?:builtin_)?initialize\b|\b(?:by_)?elab(?:_rules)?\b"
    r"|\bmacro(?:_rules)?\b|\b(?:builtin_)?d?simproc(?:_decl|_pattern)?\b|\b(?:term|command|tactic|do)_elab\b"
    r"|\bdeclare_syntax_cat\b|\b(?:Base|E)?IO\b|\bunsafe\w*|\bimplemented_by\b|\binclude_(?:str|bytes)\b"
    r"|@\[[^\]]*\b(?:builtin_\w+|init|tactic|extern|export)\b[^\]]*\]"
    r"|\battribute\s*\[[^\]]*\b(?:builtin_\w+|init|tactic|extern|export)\b[^\]]*\]"
    r"|\bimport\s+(?:(?:public|meta|all)\s+)*(?:Lean|Lake)\b|\bMathlib\s*\.\s*Util\s*\.\s*RunCommand\b"
    # Lean's own meta-programming, and "#exit", after which nothing in the file is checked.
    r"|\bLean\s*\.\s*(?:CoreM|MetaM|Elab|Meta|Environment|Macro)\b|\bopen\s+(?:[\w.]+\s+)*Lean\b|\bregister_\w+|#exit\b"
    r"|\bset_option\s+(?:debug|compiler)\.[\w.]+"
)
_COMMENT = re.compile(r"/-.*?-/|--[^\n]*", re.S)


def runs_code(code: str) -> list[str]:
    """The commands in the file that would execute code while Lean checks it ([] when there are none).

    Comments are ignored, except in a file with a string or a «quoted» name: "/-" inside one is not a comment to
    Lean, and could hide the command after it from this check."""
    body = code if '"' in code or "«" in code else _COMMENT.sub(" ", code)
    return sorted({" ".join(m.group(0).split())[:60] for m in _RUNS_CODE.finditer(body)})


def lean_env(root: str, tmp: str) -> dict[str, str]:
    """The checker's whole environment: the sandbox's allowlist and where the Lean toolchain is. HOME is the run
    directory, so elan's default (~/.elan) is named explicitly."""
    from tribos.agentic.sandbox.process import allowlisted_env

    env = allowlisted_env(root, tmp, extra={k: v for k in LEAN_ENV_ALLOWLIST if (v := os.environ.get(k))})
    default = os.path.join(os.path.expanduser("~"), ".elan")
    if "ELAN_HOME" not in env and os.path.isdir(default):
        env["ELAN_HOME"] = default
    env["HOME"] = env["USERPROFILE"] = root
    return env


@dataclass(frozen=True)
class Isolation:
    """Where the checker runs. `refused`: the settings require an OS-level boundary and there is none for Lean."""

    name: str = "subprocess"
    refused: str | None = None
    argv: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)

    @property
    def os_isolated(self) -> bool:
        return self.name == "appcontainer"


_LOCK = threading.Lock()
_PREPARED: dict[tuple[str, ...], tuple[Isolation | None, str]] = {}
_AGAIN_AT: dict[tuple[str, ...], float] = {}  # when a checker that could not be prepared is tried again


def choose(command: dict[str, Any]) -> Isolation:
    """The isolation for this checker command under the current sandbox settings."""
    from tribos.agentic.sandbox import sandbox_allow_unisolated, sandbox_backend

    backend = sandbox_backend()
    reason = "the container image does not carry Lean" if backend == "container" else "the subprocess backend is no OS-level boundary"
    if backend in ("auto", "appcontainer"):
        isolation, reason = _appcontainer(command)
        if isolation is not None:
            return isolation
    # The same rule as for model-written Python (sandbox/gateway.py): without an OS-level boundary, only on request.
    if not sandbox_allow_unisolated():
        return Isolation(refused=f"Lean needs OS-level isolation, which is not available here: {reason}. For local development only, set "
                                 "TRIBOS_SANDBOX_ALLOW_UNISOLATED=1")
    return Isolation()


def _appcontainer(command: dict[str, Any]) -> tuple[Isolation | None, str]:
    """Lean in the AppContainer, or (None, why not). Prepared once per checker command and process; a failure can pass (too
    little memory, a slow start), so it is tried again after a pause."""
    from tribos.agentic.sandbox.appcontainer import appcontainer_available, retry_pause

    available, reason = appcontainer_available()
    if not available:
        return None, reason
    key = (*command["argv"], str(command["cwd"]))
    with _LOCK:
        if key not in _PREPARED or time.monotonic() >= _AGAIN_AT.get(key, math.inf):
            started = time.monotonic()
            _AGAIN_AT.pop(key, None)
            try:
                _PREPARED[key] = _prepare(command)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                _PREPARED[key] = None, f"{type(exc).__name__}: {str(exc)[:200]}"
            if _PREPARED[key][0] is None:
                now = time.monotonic()
                _AGAIN_AT[key] = now + retry_pause(now - started)
                logger.warning("Lean: it does not run in the AppContainer (%s); without strict isolation it runs as a "
                               "plain subprocess with an allowlisted environment.", _PREPARED[key][1])
        return _PREPARED[key]


def _prepare(command: dict[str, Any]) -> tuple[Isolation | None, str]:
    """Find the real compiler and its libraries, let the AppContainer read them, and try one proof in there."""
    from tribos.agentic.sandbox.appcontainer import grant_read

    argv = list(command["argv"])
    env: dict[str, str] = {}
    if argv[0] == sys.executable:  # a checker written in Python
        readable = [os.path.dirname(os.path.abspath(argv[-1]))]
    else:
        # `lean` may be elan's launcher and `lake env` reads the project: both run out here, on trusted files only,
        # and only the compiler they lead to runs in the container.
        prefix = _query([*argv, "--print-prefix"], command["cwd"])
        compiler = os.path.join(prefix, "bin", "lean.exe" if os.name == "nt" else "lean")
        if not os.path.isfile(compiler):
            return None, "the Lean toolchain was not found"
        argv, readable = [compiler], [prefix]
        if command["kind"] == "lake":
            show = "import os; print(os.environ.get('LEAN_PATH', ''))"
            env["LEAN_PATH"] = _query([*command["argv"][:-1], sys.executable, "-c", show], command["cwd"])
            readable += [p for p in env["LEAN_PATH"].split(os.pathsep) if os.path.isdir(p)]
    home = os.path.normcase(os.path.realpath(os.path.expanduser("~")))
    for path in readable:
        # Never open a folder that holds the user's own files: a drive, the home directory or anything above it.
        real = os.path.normcase(os.path.realpath(path))
        if os.path.dirname(real) == real or (home + os.sep).startswith(real + os.sep):
            return None, "the Lean files lie directly in a drive or in the home directory"
    grant_read(readable)
    isolation = Isolation("appcontainer", argv=tuple(argv), env=env)
    trial = run_isolated(isolation, _TRIAL_PROOF, _TRIAL_TIMEOUT_S)
    if trial.returncode != 0:
        output = (trial.stderr or trial.stdout or f"exit code {trial.returncode}").strip()
        return None, f"a trial proof did not compile in there: {output[-200:]}"
    return isolation, ""


def _query(argv: list[str], cwd: str | None) -> str:
    """The last line a toolchain command prints, run outside the container on trusted files."""
    with tempfile.TemporaryDirectory(prefix="tribos-lean-") as work:
        done = subprocess.run(argv, cwd=cwd or work, env=lean_env(work, work), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=_QUERY_TIMEOUT_S, check=True,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    lines = done.stdout.strip().splitlines()
    if not lines:
        raise ValueError(f"{os.path.basename(argv[0])} printed nothing")
    return lines[-1].strip()


def run_isolated(isolation: Isolation, code: str, timeout: float) -> subprocess.CompletedProcess[str]:
    """Check the code in the AppContainer; subprocess.TimeoutExpired when it takes too long. Lean sees the file as
    Proof.lean in a fresh directory that is removed afterwards."""
    from tribos.agentic.sandbox.appcontainer import spawn
    from tribos.agentic.sandbox.process import RUN_PREFIX, read_capped, rmtree

    from .runner import MEMORY_LIMIT_MB

    root = tempfile.mkdtemp(prefix=RUN_PREFIX)
    try:
        work, io_dir, tmp = (os.path.join(root, name) for name in ("work", "io", "tmp"))
        for folder in (work, io_dir, tmp):
            os.makedirs(folder)
        proof, out_path, err_path = (os.path.join(io_dir, n) for n in ("Proof.lean", "out.txt", "err.txt"))
        with open(proof, "w", encoding="utf-8") as fh:
            fh.write(code)
        argv = [*isolation.argv, proof]
        with open(out_path, "wb") as out_fh, open(err_path, "wb") as err_fh:
            process = spawn(argv, root=root, read_only=[proof], cwd=work, env={**lean_env(root, tmp), **isolation.env},
                            stdout=out_fh, stderr=err_fh, memory_mb=MEMORY_LIMIT_MB,
                            cpu_s=timeout * (os.cpu_count() or 1), max_processes=MAX_PROCESSES)
            try:
                returncode = process.wait(timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(10.0)
                raise
        output, errors = (read_capped(p, MAX_OUTPUT_BYTES).replace("\r\n", "\n").replace(proof, "Proof.lean")
                          for p in (out_path, err_path))
        return subprocess.CompletedProcess(argv, returncode, output, errors)
    finally:
        rmtree(root)


def forget() -> None:
    """Prepare every checker again at its next use (tests, or a changed toolchain)."""
    with _LOCK:
        _PREPARED.clear()
        _AGAIN_AT.clear()


__all__ = ["Isolation", "LEAN_ENV_ALLOWLIST", "choose", "forget", "lean_env", "run_isolated", "runs_code"]
