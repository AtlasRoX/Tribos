r"""The desktop shell started Python as \\?\A:\TribosApp\runtime\python.exe. The sandbox then refused Python its own standard
library, and every calculation in Python failed in the installed app."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from tribos.agentic.sandbox import runner
from tribos.scientific.worker import validate_execution_outputs

VERBATIM = "\\\\?\\"


@pytest.mark.skipif(sys.platform != "win32", reason="paths of Windows")
def test_python_started_by_its_long_path_can_read_its_library(monkeypatch: pytest.MonkeyPatch) -> None:
    # The interpreter itself, not the launcher of a virtual environment: only it takes its folders from the path it got.
    monkeypatch.setattr(runner, "sandbox_python", lambda: VERBATIM + getattr(sys, "_base_executable", sys.executable))
    report = runner.run_code("import statistics\nresult = statistics.mean([1, 2, 6])")
    assert report["status"] == "ok", report["error"]
    assert report["result"] == 3


def _guard(work: Path, root: str) -> Callable[..., None]:
    """The file guard of the sandbox child, with `root` as the folder of its Python."""
    source = runner._BOOTSTRAP
    names = {"_os": os, "_WORK": str(work), "_WRITE_ROOTS": frozenset()}
    exec(source[source.index("def _real(path)"):source.index("def _read_roots()")], names)  # noqa: S102
    exec(source[source.index("def _under(real, roots)"):source.index("class _CappedHandle")], names)  # noqa: S102
    names["_READ_ROOTS"] = frozenset({names["_norm"](root)})
    return names["_check_access"]


@pytest.mark.skipif(sys.platform != "win32", reason="paths of Windows")
@pytest.mark.parametrize("root_prefix", ["", VERBATIM])
@pytest.mark.parametrize("file_prefix", ["", VERBATIM])
def test_both_forms_of_a_path_are_the_same_place(tmp_path: Path, root_prefix: str, file_prefix: str) -> None:
    runtime, other = tmp_path / "runtime", tmp_path / "runtime-other"
    for folder in (runtime, other):
        folder.mkdir()
        (folder / "a.py").write_text("", encoding="utf-8")
    check = _guard(tmp_path / "work", root_prefix + str(runtime))
    check(f"{file_prefix}{runtime}\\a.py", False)
    for refused in (f"{other}\\a.py", f"{runtime}\\..\\runtime-other\\a.py", str(tmp_path), "C:\\Windows\\win.ini"):
        with pytest.raises(PermissionError):
            check(file_prefix + refused, False)
    with pytest.raises(PermissionError):
        check(f"{file_prefix}{runtime}\\a.py", True)  # reading is all it may do there


def test_a_missing_result_is_not_called_nan() -> None:
    missing = validate_execution_outputs(None, {})
    assert not missing["passed"]
    assert "set no `result`" in str(missing["errors"]) and "NaN" not in str(missing["errors"])
    assert "NaN" in str(validate_execution_outputs({"x": float("nan")}, {})["errors"])
