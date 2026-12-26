"""Model-written Lean code is untrusted code: Lean executes programs while it checks a file.

The checker ran as a plain child process with the server's whole environment, API keys included, and nothing refused
`#eval` (audit 2026-12-24, P0-3). Tested with a stub checker, a Python script in the place of `lean`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from tribos.verify.formal import isolation, runner

GOOD = "theorem two_add_two : 2 + 2 = 4 := by\n  rfl\n"

# Prints what it can see as a Lean message, then behaves like Lean on a correct file.
STUB = textwrap.dedent('''
    import json, os, pathlib, sys
    here = pathlib.Path(__file__)
    code = pathlib.Path(sys.argv[-1]).read_text(encoding="utf-8")
    def can(action):
        try:
            action()
            return True
        except OSError:
            return False
    seen = {"env": dict(os.environ), "reads": can(lambda: open(CANARY).read()),
            "writes": can(lambda: open(here.with_suffix(".started"), "a").write("x"))}
    print("Proof.lean:1:0: info: " + json.dumps(seen))
    for line in code.splitlines():
        if line.startswith('#eval IO.println "'):
            print(line.split('"')[1])
        elif line.startswith("#print axioms "):
            print(f"'{line.split()[-1]}' does not depend on any axioms")
''')


@pytest.fixture
def stub(tmp_path, monkeypatch) -> Path:
    canary = tmp_path / "private" / "canary.txt"
    canary.parent.mkdir()
    canary.write_text("secret", encoding="utf-8")
    script = tmp_path / "toolchain" / "lean.py"
    script.parent.mkdir()
    script.write_text(STUB.replace("CANARY", repr(str(canary))), encoding="utf-8")
    monkeypatch.setenv("TRIBOS_LEAN_PATH", str(script))
    monkeypatch.setenv("TRIBOS_SANDBOX_BACKEND", "subprocess")
    monkeypatch.setenv("TRIBOS_SANDBOX_ALLOW_UNISOLATED", "1")  # the stub runs as a plain subprocess
    runner.clear_cache()
    isolation.forget()
    yield script
    runner.clear_cache()
    isolation.forget()


def _started(script: Path) -> bool:
    return script.with_suffix(".started").exists()


def _seen(result: dict) -> dict:
    return json.loads(next(m["message"] for m in result["messages"] if m["severity"] == "info").split("\n")[0])


REFUSED = {
    "#eval": '#eval (1 : Nat)',
    "#eval!": '#eval! (1 : Nat)',
    "run_cmd": "run_cmd pure ()",
    "run_tac": "example : True := by run_tac pure ()",
    "initialize": "initialize counter : Nat ← pure 0",
    "builtin_initialize": "builtin_initialize pure ()",
    "elab": 'elab "go" : command => pure ()',
    "elab_rules": "elab_rules : command | _ => pure ()",
    "by_elab": "def x : Nat := by_elab pure (.lit (.natVal 1))",
    "macro": 'macro "go" : tactic => `(tactic| rfl)',
    "macro_rules": "macro_rules | `(tactic| go) => `(tactic| rfl)",
    "IO.": "def main := IO.FS.readFile \"/etc/passwd\"",
    "simproc": "simproc go (_ + _) := fun _ => pure .continue",
    "command_elab": "@[command_elab foo] def go := 1",
    "tactic attribute": "attribute [tactic foo] go",
    "init attribute": "@[init] def go := 1",
    "extern": '@[extern "system"] def go (s : String) : UInt32 := 0',
    "include_str": 'def s := include_str "/etc/passwd"',
    "unsafe": "unsafe def go := 1",
    "import Lean": "import Lean",
    "kernel check off": "set_option debug.skipKernelTC true",
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_a_file_that_runs_code_is_refused_before_lean_starts(stub, case):
    result = runner.check_lean(f"{REFUSED[case]}\n{GOOD}")
    assert result["status"] == "failed" and result["refused"] and "not started" in result["error"]
    assert not _started(stub)


@pytest.mark.parametrize("code", [
    'def a := "/-"\n#eval 1\ndef b := "-/"\n' + GOOD,  # to Lean, the text between two strings is no comment
    'def a := "--" #eval 1\n' + GOOD,
    "def «/-» := 1\n#eval 1\ndef «-/» := 1\n" + GOOD,
    "/- note -/ #eval 1\n" + GOOD,
])
def test_a_command_cannot_hide_behind_a_comment_that_is_none(stub, code):
    assert runner.check_lean(code)["refused"] == ["#eval"] and not _started(stub)


@pytest.mark.parametrize("code", [
    GOOD,
    "-- initialize the induction; no macro is needed\n" + GOOD,
    "/- #eval 2 + 2 -/\n" + GOOD,
    "import Mathlib.Tactic.Ring\nopen Real in\n@[simp] theorem t (x : Nat) : x + 0 = x := by simp\n",
    "set_option maxHeartbeats 400000 in\n" + GOOD,
    "theorem elaborate (macros : Nat) : macros = macros := rfl\n",
    "attribute [local simp] Nat.add_comm\n#check Nat.add_comm\n" + GOOD,
])
def test_ordinary_proofs_are_not_refused(code):
    assert isolation.runs_code(code) == []


SECRETS = {"OPENAI_API_KEY": "sk-1", "ANTHROPIC_API_KEY": "sk-2", "TRIBOS_API_TOKEN": "t", "DATABASE_URL": "postgres://u:p@h",
           "AWS_SECRET_ACCESS_KEY": "a", "SOME_NEW_SERVICE": "value-nobody-listed"}


def _assert_no_secrets(env: dict[str, str]) -> None:
    assert not {k.upper() for k in SECRETS} & {k.upper() for k in env}
    assert not set(SECRETS.values()) & set(env.values())
    assert not [k for k in env if k.upper().startswith("TRIBOS_")]


def test_the_checker_sees_no_secret_in_its_environment(stub, monkeypatch):
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("ELAN_HOME", str(stub.parent))
    result = runner.check_lean(GOOD)
    assert result["status"] == "verified" and result["isolation"] == "subprocess"
    env = _seen(result)["env"]
    _assert_no_secrets(env)
    assert env["ELAN_HOME"] == str(stub.parent) and "PATH" in {k.upper() for k in env}  # the toolchain is still found


def test_a_child_started_without_an_environment_gets_the_allowlist(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-1")
    done = runner._run_tree([sys.executable, "-c", "import os; print(os.environ.get('OPENAI_API_KEY'))"], str(tmp_path), 60)
    assert done.stdout.strip() == "None"


# -- isolation ---------------------------------------------------------------------------------------------------------


def _no_appcontainer(monkeypatch) -> None:
    from tribos.agentic.sandbox import appcontainer

    monkeypatch.setattr(appcontainer, "appcontainer_available", lambda **_: (False, "not on this machine"))


@pytest.mark.parametrize("settings", [
    {"TRIBOS_SANDBOX_BACKEND": "auto"},  # it fell back to a plain subprocess (audit of 2026-12-26)
    {"TRIBOS_SANDBOX_BACKEND": "subprocess"},
    {"TRIBOS_SANDBOX_BACKEND": "auto", "TRIBOS_SANDBOX_STRICT_LIMITS": "1"},
    {"TRIBOS_SANDBOX_BACKEND": "subprocess", "TRIBOS_SANDBOX_STRICT_LIMITS": "1"},
    {"TRIBOS_SANDBOX_BACKEND": "container"},  # an OS-level boundary was asked for; the image has no Lean
    {"TRIBOS_SANDBOX_BACKEND": "appcontainer"},
])
def test_without_a_boundary_lean_is_refused(stub, monkeypatch, settings):
    _no_appcontainer(monkeypatch)
    monkeypatch.delenv("TRIBOS_SANDBOX_ALLOW_UNISOLATED")
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    result = runner.check_lean(GOOD)
    assert result["status"] == "unavailable" and "isolation" in result["error"] and not _started(stub)
    monkeypatch.setenv("TRIBOS_SANDBOX_ALLOW_UNISOLATED", "1")  # the operator's explicit exception
    assert runner.check_lean(GOOD)["status"] == "verified"


def test_a_cached_proof_does_not_get_round_the_settings(stub, monkeypatch):
    assert runner.check_lean(GOOD)["status"] == "verified"
    monkeypatch.delenv("TRIBOS_SANDBOX_ALLOW_UNISOLATED")
    assert runner.check_lean(GOOD)["status"] == "unavailable"


def test_auto_uses_the_boundary_when_lean_runs_in_it(stub, monkeypatch):
    chosen = isolation.Isolation("appcontainer", argv=("lean",))
    monkeypatch.setenv("TRIBOS_SANDBOX_BACKEND", "auto")
    monkeypatch.setattr(isolation, "_appcontainer", lambda command: (chosen, ""))
    ran = []

    def run(where, code, timeout):
        ran.append(where)
        nonce = code.split('TRIBOS_AXIOM_AUDIT ')[1].split('"')[0]
        report = "'two_add_two' does not depend on any axioms"
        return subprocess.CompletedProcess(["lean"], 0, f"TRIBOS_AXIOM_AUDIT {nonce}\n{report}\n", "")

    monkeypatch.setattr(isolation, "run_isolated", run)
    result = runner.check_lean(GOOD)
    assert ran == [chosen] and result["status"] == "verified" and result["isolation"] == "appcontainer"
    assert not _started(stub)


@pytest.mark.parametrize("folder", ["home", "above home", "drive"])
def test_the_container_is_never_given_the_home_directory(monkeypatch, folder):
    from tribos.agentic.sandbox import appcontainer

    home = Path.home().resolve()
    path = {"home": home, "above home": home.parent, "drive": Path(home.anchor)}[folder]
    monkeypatch.setattr(appcontainer, "grant_read", lambda paths: pytest.fail(f"granted {paths}"))
    found, reason = isolation._prepare({"argv": [sys.executable, str(path / "lean.py")], "cwd": None, "kind": "lean"})
    assert found is None and "home directory" in reason


def _appcontainer_works() -> bool:
    if sys.platform != "win32":
        return False
    from tribos.agentic.sandbox.appcontainer import appcontainer_available

    return appcontainer_available()[0]


def _like_an_installed_toolchain(folder: Path) -> None:
    """Name the user on the folder's access list, as folders in a profile do. Python's private temporary folders name
    only the "owner", which Windows does not count for a restricted process."""
    from tribos.agentic.sandbox.appcontainer import _own_sids, _write_dacl

    _write_dacl(str(folder), "D:P(A;OICI;FA;;;SY)" + f"(A;OICI;FA;;;{_own_sids()[0]})")


@pytest.mark.skipif(sys.platform != "win32", reason="AppContainers exist only on Windows")
def test_the_checker_really_is_confined_in_the_appcontainer(stub, monkeypatch):
    if not _appcontainer_works():
        pytest.skip("the AppContainer does not work on this machine")
    _like_an_installed_toolchain(stub.parent)
    outside = _seen(runner.check_lean(GOOD))
    assert outside["reads"] and outside["writes"]  # the control: unconfined, the stub reaches both files
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TRIBOS_SANDBOX_BACKEND", "appcontainer")
    monkeypatch.setenv("TRIBOS_SANDBOX_STRICT_LIMITS", "1")
    result = runner.check_lean(GOOD + "\n-- again\n")
    assert result["status"] == "verified" and result["isolation"] == "appcontainer"
    inside = _seen(result)
    assert not inside["reads"] and not inside["writes"]
    _assert_no_secrets(inside["env"])


@pytest.mark.skipif(sys.platform != "win32", reason="AppContainers exist only on Windows")
def test_a_check_that_hangs_in_the_appcontainer_times_out(stub, monkeypatch):
    if not _appcontainer_works():
        pytest.skip("the AppContainer does not work on this machine")
    _like_an_installed_toolchain(stub.parent)
    stub.write_text(stub.read_text(encoding="utf-8") + '\nif "SLEEP" in code:\n    import time; time.sleep(60)\n', encoding="utf-8")
    monkeypatch.setenv("TRIBOS_SANDBOX_BACKEND", "appcontainer")
    result = runner.check_lean("-- SLEEP\n" + GOOD, timeout_s=3)
    assert result["status"] == "timeout"
