"""Where the files of a run are kept, and how a finished run is written down.

Every run has a directory of its own: <TRIBOS_CONTINUUM_DIR>/<run id>/. The CAD files, meshes, solver output and logs
stay there, with result.json, the compact typed result. Only the result travels further; its `artifacts` name every
file with its size and SHA-256, so a reproducibility bundle can include them and a reader can check them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import secrets
import shutil
from pathlib import Path

from pydantic import ValidationError

from tribos.config.settings import get_int, get_path
from tribos.utils.files import replace_file
from tribos.utils.paths import data_root

from .models import Artifact, ContinuumResult

logger = logging.getLogger(__name__)

RESULT = "result.json"
_RUN_ID_RE = re.compile(r"^cnt_[0-9a-f]{20}$")


def runs_root() -> Path:
    chosen = get_path("TRIBOS_CONTINUUM_DIR")
    if chosen is not None:
        return Path(chosen)
    root = data_root()
    return (root if root is not None else Path("data")) / "continuum"


def new_run() -> tuple[str, Path]:
    """A new run id and its empty directory."""
    run_id = f"cnt_{secrets.token_hex(10)}"
    path = runs_root() / run_id
    path.mkdir(parents=True)
    return run_id, path


def run_dir(run_id: str) -> Path | None:
    """The directory of a run, or None. The id is checked, so it cannot name a place outside the store."""
    path = runs_root() / run_id
    return path if _RUN_ID_RE.match(run_id) and path.is_dir() else None


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def artifacts(directory: Path) -> list[Artifact]:
    """Every file of a run except the result itself."""
    files = sorted(p for p in directory.rglob("*") if p.is_file() and not p.is_symlink())
    return [
        Artifact(name=p.relative_to(directory).as_posix(), bytes=p.stat().st_size, sha256=digest(p))
        for p in files if p != directory / RESULT
    ]


def save(result: ContinuumResult, directory: Path) -> ContinuumResult:
    """Write a result with the list of its files, and return it."""
    result = result.model_copy(update={"artifacts": artifacts(directory)})
    temporary = directory / f"{RESULT}.tmp"
    temporary.write_text(json.dumps(result.model_dump(mode="json"), indent=1), encoding="utf-8")
    replace_file(temporary, directory / RESULT)
    return result


def load(run_id: str) -> ContinuumResult | None:
    """A stored result, or None when it is missing or damaged."""
    directory = run_dir(run_id)
    if directory is None:
        return None
    try:
        return ContinuumResult.model_validate_json((directory / RESULT).read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        logger.warning("Continuum: the result of %s cannot be read: %s", run_id, type(exc).__name__)
        return None


def artifact_path(run_id: str, name: str) -> Path | None:
    """A file a stored result lists, unchanged since it was written; None otherwise."""
    result, directory = load(run_id), run_dir(run_id)
    listed = next((a for a in result.artifacts if a.name == name), None) if result is not None else None
    if listed is None or directory is None:
        return None
    path = directory / name
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(directory.resolve()):
        return None
    return path if digest(path) == listed.sha256 else None


def prune() -> int:
    """Delete all but the newest TRIBOS_CONTINUUM_MAX_RUNS runs; the number deleted."""
    root = runs_root()
    if not root.is_dir():
        return 0
    runs = sorted((p for p in root.iterdir() if _RUN_ID_RE.match(p.name) and p.is_dir() and not p.is_symlink()),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    old = runs[get_int("TRIBOS_CONTINUUM_MAX_RUNS"):]
    for path in old:
        shutil.rmtree(path, ignore_errors=True)
    return len(old)


__all__ = ["artifact_path", "artifacts", "digest", "load", "new_run", "prune", "run_dir", "runs_root", "save"]
