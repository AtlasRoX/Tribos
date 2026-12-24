"""The result file is written by sandboxed code, so the server reads it only when it is a plain file of that run (audit
finding S4)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tribos.agentic.sandbox import container, process
from tribos.agentic.sandbox.backends import ExecutionRequest


def _link(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link)
    except OSError as exc:  # Windows without the symlink privilege
        pytest.skip(f"links cannot be made here: {exc}")


@pytest.fixture
def secret(tmp_path: Path) -> Path:
    path = tmp_path / "secret.json"
    path.write_text(json.dumps({"status": "ok", "result": "server secret"}), encoding="utf-8")
    return path


def test_a_plain_result_file_is_read(tmp_path: Path) -> None:
    (tmp_path / "out.json").write_text('{"status": "ok"}', encoding="utf-8")
    assert process.read_result_file(str(tmp_path / "out.json"), str(tmp_path)) == {"status": "ok"}


def test_a_link_is_refused(tmp_path: Path, secret: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    _link(secret, out / "result.json")
    with pytest.raises(OSError, match="regular file"):
        process.read_result_file(str(out / "result.json"), str(out))


def test_a_file_that_resolves_outside_the_run_is_refused(tmp_path: Path, secret: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(OSError, match="outside the run directory"):
        process.read_result_file(str(secret), str(out))


def test_folders_large_files_and_other_json_are_refused(tmp_path: Path) -> None:
    (tmp_path / "folder").mkdir()
    (tmp_path / "list.json").write_text("[1]", encoding="utf-8")
    with pytest.raises(OSError):
        process.read_result_file(str(tmp_path / "folder"), str(tmp_path))
    with pytest.raises(ValueError):
        process.read_result_file(str(tmp_path / "list.json"), str(tmp_path))
    with pytest.raises(OSError, match="accepted size"):
        process.read_result_file(str(tmp_path / "list.json"), str(tmp_path), limit=2)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes need POSIX")
def test_a_pipe_does_not_block_the_server(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(OSError, match="regular file"):
        process.read_result_file(str(tmp_path / "pipe"), str(tmp_path))


def _run_container(monkeypatch: pytest.MonkeyPatch, leave_result: Any) -> dict[str, Any]:
    """One container run in which `leave_result(path)` plays the sandboxed code."""
    seen: dict[str, str] = {}

    def argv(_engine: str, _image: str, _inputs: str, io_dir: str, out_dir: str, _boot: str, cfg_path: str,
             **_kwargs: Any) -> list[str]:
        seen["out"] = os.path.join(out_dir, os.path.basename(json.loads(Path(cfg_path).read_text("utf-8"))["out_path"]))
        return ["docker"]

    def popen(*_args: Any, **_kwargs: Any) -> Any:
        leave_result(Path(seen["out"]))
        return SimpleNamespace(pid=0, returncode=0, poll=lambda: 0, wait=lambda timeout=None: 0)

    monkeypatch.setattr(container, "_container_engine", lambda: "docker")
    monkeypatch.setattr(container, "_container_argv", argv)
    monkeypatch.setattr(container.subprocess, "Popen", popen)
    return container.ContainerBackend().run(ExecutionRequest(code="result = 1", engine="python", timeout_s=5))


def test_the_container_backend_reads_a_plain_result(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _run_container(monkeypatch, lambda out: out.write_text('{"status": "ok", "result": 7}', encoding="utf-8"))
    assert (report["status"], report["result"]) == ("ok", 7)


def test_the_container_backend_does_not_follow_a_link(monkeypatch: pytest.MonkeyPatch, secret: Path) -> None:
    report = _run_container(monkeypatch, lambda out: _link(secret, out))
    assert report["status"] == "error" and "server secret" not in json.dumps(report)
    assert secret.exists()


def test_the_container_backend_checks_for_links_without_the_privilege(monkeypatch: pytest.MonkeyPatch, secret: Path) -> None:
    """The same check where the system does not let a test create links: the result file is reported as one."""
    real = os.path.islink
    monkeypatch.setattr(process.os.path, "islink", lambda p: os.path.basename(str(p)).startswith("out_") or real(p))
    report = _run_container(monkeypatch, lambda out: out.write_bytes(secret.read_bytes()))
    assert report["status"] == "error" and "server secret" not in json.dumps(report)
