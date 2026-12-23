"""The files behind a finding, and the one narrow way for a model to look at them.

Every finding is written out once under <project>_files/artifacts/r<round>/<finding>/: summary.json always, and code.py,
output.txt, series.json, proof.md, proof.lean, physics.json and the end of each solver log when it has them. Prompts
carry only the reference, `artifact://r07/F17/summary.json`. The judge may ask for a part of a file; `inspect_artifact`
returns it as marked data, cut to a fixed size.

`inspect_artifact` reads and never writes, and stays inside the folder of the one project it is given: a reference is
matched against a strict pattern, then resolved and compared with that folder, and links are refused.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..guardrails import spotlight
from .state import count_tokens

logger = logging.getLogger(__name__)

SCHEME = "artifact://"
MAX_READ_TOKENS = 1500
_MAX_BYTES = 8 << 20
_TAIL_BYTES = 1 << 20
_LOG_BYTES = 64 << 10
_REF_RE = re.compile(r"artifact://([A-Za-z0-9_][A-Za-z0-9_.-]{0,99}(?:/[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}){0,5})")
_TEXT = frozenset({".json", ".txt", ".log", ".md", ".csv", ".py", ".lean", ".cir", ".inp", ".dat"})
_DEVICES = frozenset({"con", "prn", "aux", "nul", *(f"{d}{i}" for d in ("com", "lpt") for i in range(10))})
_STEP_RE = re.compile(r"([^.\[\]]+)|\[(-?\d*)(:?)(-?\d*)\]")


class ArtifactError(ValueError):
    """The reference or the section cannot be served. The message is safe to show to the model."""


def artifacts_root(files_dir: str | os.PathLike[str]) -> Path:
    return Path(files_dir) / "artifacts"


def finding_ref(finding: Mapping[str, Any], name: str = "summary.json") -> str:
    return f"{SCHEME}r{int(finding.get('round') or 0):02d}/{finding.get('id')}/{name}"


def record_ref(round_no: int) -> str:
    return f"{SCHEME}state/record_r{round_no:03d}.json"


# =============================================================================
# Writing


def write_file(root: Path, relative: str, text: str) -> None:
    """Write a file once; one that exists stays as it is."""
    target = root / relative
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{uuid.uuid4().hex}.tmp"
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=1, default=str)


def write_finding(root: Path, finding: Mapping[str, Any]) -> str:
    """Write the files of a finished finding and return the reference of its summary."""
    folder = f"r{int(finding.get('round') or 0):02d}/{finding['id']}"
    proof = finding.get("proof") or {}
    cells = [c for c in finding.get("cells") or [] if isinstance(c, Mapping)]
    texts = {
        "code.py": "\n\n# ---\n\n".join(str(c.get("code") or "") for c in cells),
        "output.txt": "\n".join(f"[cell {i}: {c.get('status')}]\n{c.get('stdout') or ''}{c.get('error') or ''}"
                                for i, c in enumerate(cells, 1)),
        "series.json": _json(finding["series"]) if finding.get("series") else "",
        "proof.md": str(proof.get("text") or ""), "proof.lean": str(proof.get("lean_code") or ""),
        "physics.json": _json(finding["physics"]) if finding.get("physics") else "",
        **_logs(finding),
    }
    for name, text in texts.items():
        if text.strip():
            write_file(root, f"{folder}/{name}", text)
    skip = {"cells", "series", "proof", "physics", "lean_failures"}
    summary = {k: v for k, v in finding.items() if k not in skip}
    if proof:
        summary["proof"] = {k: v for k, v in proof.items() if k not in ("text", "lean_code")}
    summary["files"] = sorted(name for name, text in texts.items() if text.strip())
    write_file(root, f"{folder}/summary.json", _json(summary))
    return finding_ref(finding)


def _logs(finding: Mapping[str, Any]) -> dict[str, str]:
    """The end of each log of the solver run, where a solver says why it stopped."""
    run_id = str((finding.get("physics") or {}).get("run_id") or "")
    if not run_id:
        return {}
    from ...continuum.store import run_dir

    folder, out = run_dir(run_id), {}
    for path in sorted(folder.rglob("*.log"))[:6] if folder is not None else []:
        if path.is_file() and not path.is_symlink():
            out[re.sub(r"[^A-Za-z0-9_.-]", "_", path.stem)[:60] + "_tail.log"] = _tail(path, _LOG_BYTES)
    return out


def _tail(path: Path, limit: int) -> str:
    with open(path, "rb") as fh:
        size = fh.seek(0, os.SEEK_END)
        fh.seek(max(0, size - limit))
        return fh.read(limit).decode("utf-8", "replace")


# =============================================================================
# Reading


def resolve_ref(root: Path, ref: Any) -> Path:
    """The file a reference names. Raises ArtifactError unless it is a plain file inside `root`."""
    match = _REF_RE.fullmatch(str(ref or "").strip())
    if match is None:
        raise ArtifactError("not a valid reference; it has the form artifact://r07/F17/summary.json")
    parts = match.group(1).split("/")
    if any(p.endswith(".") or p.split(".")[0].lower() in _DEVICES for p in parts):
        raise ArtifactError("not a valid reference")
    base, path = root.resolve(), root
    for part in parts:
        path = path / part
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ArtifactError("no such artifact")
    if not path.resolve().is_relative_to(base) or not path.is_file():
        raise ArtifactError("no such artifact")
    return path


def inspect_artifact(root: Path, artifact_ref: Any, section_or_slice: Any = "", *, max_tokens: int = MAX_READ_TOKENS) -> str:
    """A part of one artifact of this project as marked data, at most `max_tokens` long. JSON files take a path
    ("quantities[0:5]", "checks[2].detail"), text files lines ("10-60", "head 40", "tail 40"). Without a section a long
    JSON file is shown as an outline and a long text from its start. Raises ArtifactError."""
    path = resolve_ref(root, artifact_ref)
    section = re.sub(r"\s+", " ", str(section_or_slice or "")).strip()[:200]
    size = path.stat().st_size
    if path.suffix.lower() not in _TEXT:
        body = f"{path.suffix or 'binary'} file, {size} bytes; it cannot be read as text"
    elif path.suffix.lower() == ".json":
        body = _json_part(path, size, section, max_tokens)
    else:
        body = _text_part(path, size, section)
    return _wrapped(body, f"{str(artifact_ref).strip()}{' ' + section if section else ''}", max_tokens)


def _wrapped(body: str, source: str, max_tokens: int) -> str:
    """The body as marked data within the limit. Escaping makes text longer, so the finished block is what is measured."""
    note = "\n[cut: ask for a smaller section]"
    block, keep = spotlight(body, source, max_chars=len(body) + 1), len(body)
    while count_tokens(block) > max_tokens and keep > 0:
        keep = min(keep - 1, int(keep * max_tokens / count_tokens(block) * 0.97))
        block = spotlight(body[:max(0, keep)] + note, source, max_chars=len(body) + len(note) + 1)
    return block


def _json_part(path: Path, size: int, section: str, max_tokens: int) -> str:
    if size > _MAX_BYTES:
        raise ArtifactError(f"the file has {size} bytes, too many to read")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise ArtifactError("the file cannot be read as JSON") from exc
    for step in _steps(section):
        try:
            value = value[int(step)] if isinstance(step, str) and isinstance(value, list) and step.isdigit() else value[step]
        except (KeyError, IndexError, TypeError) as exc:
            raise ArtifactError(f"there is no {section!r}; here there is: {_outline(value)[:600]}") from exc
    text = json.dumps(value, ensure_ascii=False, indent=None)
    if count_tokens(text) > max_tokens * 0.9 and isinstance(value, (dict, list)) and not section.endswith("]"):
        return "Too long to show whole. It has these parts:\n" + _outline(value)
    return text


def _steps(section: str) -> list[Any]:
    out: list[Any] = []
    at = 0
    while at < len(section):
        if section[at] == "." and at > 0:
            at += 1
        match = _STEP_RE.match(section, at)
        if match is None or match.end() == at:
            raise ArtifactError(f"{section!r} is not a path like quantities[0:5] or checks[2].detail")
        name, start, colon, stop = match.groups()
        if name is not None:
            out.append(name)
        elif colon:
            out.append(slice(int(start) if start not in ("", "-") else None, int(stop) if stop not in ("", "-") else None))
        elif start in ("", "-") or stop:
            raise ArtifactError(f"{section!r} is not a path like quantities[0:5] or checks[2].detail")
        else:
            out.append(int(start))
        at = match.end()
    return out


def _outline(value: Any) -> str:
    def kind(v: Any) -> str:
        if isinstance(v, dict):
            return f"object with {', '.join(map(str, list(v)[:12]))}"
        if isinstance(v, list):
            return f"list of {len(v)}"
        return f"{type(v).__name__} of {len(v)} characters" if isinstance(v, str) else str(v)[:40]

    if isinstance(value, dict):
        return "\n".join(f"- {k}: {kind(v)}" for k, v in list(value.items())[:60])
    return "\n".join([kind(value), *(f"- [{i}]: {kind(v)}" for i, v in enumerate(value[:10]))]) if isinstance(value, list) \
        else kind(value)


def _text_part(path: Path, size: int, section: str) -> str:
    match = re.fullmatch(r"(?:lines? )?(\d{1,9})\s*[-:]\s*(\d{1,9})|(head|tail) (\d{1,6})", section, re.I)
    if section and match is None:
        raise ArtifactError("a text file takes lines: '10-60', 'head 40' or 'tail 40'")
    if match and (match.group(3) or "").lower() == "tail":
        return "\n".join(deque(_tail(path, _TAIL_BYTES).splitlines(), maxlen=int(match.group(4))))
    with open(path, "rb") as fh:
        lines = fh.read(_MAX_BYTES).decode("utf-8", "replace").splitlines()
    first, last = (1, len(lines)) if match is None else (
        (1, int(match.group(4))) if match.group(3) else (int(match.group(1)), int(match.group(2))))
    shown = lines[max(0, first - 1): max(0, last)]
    return f"lines {first} to {min(last, len(lines))} of {len(lines)}{' or more' if size > _MAX_BYTES else ''}\n" + "\n".join(shown)


__all__ = ["MAX_READ_TOKENS", "ArtifactError", "artifacts_root", "finding_ref", "inspect_artifact", "record_ref",
           "resolve_ref", "write_file", "write_finding"]
