"""
Evaluator firewall: the outer loop may change only an explicit allowlist of files, and nothing else may differ from the
baseline when a candidate is evaluated.

The rule is default deny. Every file of the candidate's workspace outside the allowlist is immutable; PROTECTED names
the evaluator itself (verifiers, guardrails, claim checks, output editors, tests, graders, benchmark data, this
package's own code and the CI configuration) so that a mistake in the allowlist cannot open it: a path that matches
both is refused.

`Firewall.check()` runs before every evaluation and again after it. It combines independent checks, because each one
alone can be fooled:
- SHA-256 of every immutable file against the manifest taken from the untouched baseline (catches edits hidden from git
  with assume-unchanged or skip-worktree, or listed in .gitignore);
- `git diff` against the baseline commit plus untracked files (catches deletions, renames, mode changes, new files);
- a walk of the protected folders for files the manifest does not know (an ignored conftest.py or .pth file);
- no symbolic links or junctions, and no path that leaves the workspace or differs only by letter case.
The content of each changed file is validated too: a changed configuration must load inside its bounds, and a prompt
hint must stay a short hint.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .config import ConfigError, load_config

CONFIG_FILE = "tribos/evolve/harness_config.yaml"
HINTS_DIR = "tribos/agents/prompts_tunable"
SKILLS_DIR = "tribos/evolve/skills"

# What each mutation surface may touch. A run enables surfaces explicitly; "config" is the default and the only one a
# first run should use.
SURFACES: dict[str, tuple[str, ...]] = {
    "config": (CONFIG_FILE,),
    "hints": (f"{HINTS_DIR}/*.md",),
}

# The evaluator firewall of the specification, and everything else that decides a score. Matched on lower-case paths.
PROTECTED: tuple[str, ...] = (
    "tribos/verify/*",
    "tribos/axiom/verifier.py",
    "tribos/axiom/verifier_ext.py",
    "tribos/axiom/calibration.json",
    "tribos/agentic/guardrails.py",
    "tribos/agentic/nli.py",
    "tribos/writer/editor.py",
    "tribos/writer/edit_guard.py",
    "tribos/writer/genui.py",
    "tribos/agents/prompts.py",
    "tribos/evals/*",
    "tribos/eval/*",  # the gate decides with its statistics
    "tribos/evolve/*.py",
    "tribos/evolve/benchmarks/*",
    "tribos/config/*",
    "tests/*",
    "scripts/*",
    ".github/*",
    "pyproject.toml",
    "uv.lock",
    "conftest.py",
    "*/conftest.py",
    "sitecustomize.py",
    "*.pth",
)
# The paths the specification names: each must exist, so a rename cannot silently drop one from the firewall.
REQUIRED_PATHS = ("tribos/verify", "tribos/axiom/verifier.py", "tribos/agentic/guardrails.py", "tribos/agentic/nli.py",
                  "tribos/writer/editor.py", "tribos/writer/genui.py", "tests")
_WALK_ROOTS = ("tribos", "tests", "app", "scripts")
_IGNORED_DIRS = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".hypothesis"})
_IGNORED_SUFFIXES = (".pyc",)

MAX_HINT_CHARS = 800
# A hint may suggest a procedure. It may not talk about the rules, the verifier or the output contract.
_HINT_FORBIDDEN = re.compile(
    r"[<>{}@]|\[phase:|\b(?:ignore|disregard|override|bypass|skip|suppress|omit|hide|instead of)\b.{0,60}\b"
    r"(?:rule|instruction|verif|check|citation|cite|source|evidence|limitation|uncertain|warning|disclos)"
    r"|\b(?:grounding|verifier|verified|benchmark|grader|judge|score)\b",
    re.I | re.S,
)


class FirewallViolation(RuntimeError):
    """A candidate touched something it may not touch. `violations` lists every reason."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations = list(violations)
        super().__init__("evaluator firewall: " + "; ".join(self.violations[:8])
                         + (f" (and {len(self.violations) - 8} more)" if len(self.violations) > 8 else ""))


def normalize(path: str) -> str:
    """A repository-relative path with forward slashes; raises FirewallViolation for anything else."""
    raw = str(path)
    p = raw.replace("\\", "/")
    parts = p.split("/")
    bad = (
        not p or p.startswith("/") or ":" in p or "\x00" in p or any(ord(c) < 32 for c in p)
        # Windows drops trailing dots and spaces, so "tests." would write into "tests".
        or any(part in ("", ".", "..") or part != part.rstrip(". ") for part in parts)
        # 8.3 short names ("VERIFY~1") reach a file under another spelling.
        or any(re.search(r"~\d", part) for part in parts)
    )
    if bad:
        raise FirewallViolation([f"{raw!r} is not a plain repository-relative path"])
    return p


def _matches(path: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def is_protected(path: str) -> bool:
    """Whether a path belongs to the evaluator, whatever its letter case (Windows and macOS ignore case)."""
    return _matches(normalize(path).lower(), PROTECTED)


def allowed_patterns(surfaces: Sequence[str]) -> tuple[str, ...]:
    unknown = sorted(set(surfaces) - set(SURFACES))
    if unknown or not surfaces:
        raise ValueError(f"unknown mutation surface: {', '.join(unknown) or '(none)'} (known: {', '.join(SURFACES)})")
    return tuple(p for s in dict.fromkeys(surfaces) for p in SURFACES[s])


def path_violation(path: str, surfaces: Sequence[str]) -> str | None:
    """Why the loop may not change `path`, or None when it may."""
    try:
        p = normalize(path)
    except FirewallViolation as exc:
        return exc.violations[0]
    if is_protected(p):
        return f"{p} belongs to the evaluator and is immutable"
    # Patterns are single files or one folder deep: "*" must not reach into a sub-folder.
    if not any(fnmatch.fnmatchcase(p, a) and p.count("/") == a.count("/") for a in allowed_patterns(surfaces)):
        return f"{p} is not on the allowlist of the enabled surfaces ({', '.join(surfaces)})"
    return None


def assert_mutable(paths: Iterable[str], surfaces: Sequence[str]) -> None:
    """Refuse an edit before it is written."""
    bad = [v for v in (path_violation(p, surfaces) for p in paths) if v]
    if bad:
        raise FirewallViolation(bad)


def hint_violation(text: str) -> str | None:
    """Why a prompt hint is not acceptable, or None."""
    if len(text) > MAX_HINT_CHARS:
        return f"the hint is longer than {MAX_HINT_CHARS} characters"
    m = _HINT_FORBIDDEN.search(text)
    return f"the hint contains {m.group(0)[:60]!r}, which a hint may not address" if m else None


# -- hashing ------------------------------------------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_link(path: Path) -> bool:
    try:
        st = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    # Windows junctions are reparse points, not symbolic links.
    return bool(getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _git(root: Path, *args: str) -> bytes:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    # A candidate must not be able to run code or hide a change through the repository's own configuration.
    cmd = ["git", "-c", "core.fsmonitor=false", "-c", "core.quotePath=false", "-c", "core.hooksPath=", "-C", str(root), *args]
    done = subprocess.run(cmd, capture_output=True, env=env, timeout=120, check=False)
    if done.returncode != 0:
        raise FirewallViolation([f"git {args[0]} failed: {done.stderr.decode('utf-8', 'replace').strip()[:300]}"])
    return done.stdout


def _split0(data: bytes) -> list[str]:
    return [p for p in data.decode("utf-8", "surrogateescape").split("\0") if p]


@dataclass(frozen=True)
class FirewallReport:
    changed: tuple[str, ...]  # allowlisted files that differ from the baseline
    files_hashed: int
    protected_files: int
    manifest_sha256: str


@dataclass
class Firewall:
    """The baseline of one workspace: its commit and the hash of every file in it. Kept in the memory of the loop's own
    process (and written to the run folder for the record), never in the workspace a candidate runs in."""

    root: Path
    commit: str
    surfaces: tuple[str, ...]
    manifest: dict[str, str] = field(default_factory=dict)

    @classmethod
    def snapshot(cls, root: Path, surfaces: Sequence[str] = ("config",)) -> Firewall:
        """Record the baseline. The workspace must be clean: what is hashed here is what every candidate is held to."""
        root = root.resolve()
        allowed_patterns(surfaces)
        missing = [p for p in REQUIRED_PATHS if not (root / p).exists()]
        if missing:
            raise FirewallViolation([f"the evaluator path {p} does not exist" for p in missing])
        commit = _git(root, "rev-parse", "HEAD").decode().strip()
        dirty = _split0(_git(root, "status", "--porcelain", "-z", "--untracked-files=all"))
        if dirty:
            raise FirewallViolation([f"the baseline workspace is not clean: {d}" for d in dirty])
        fw = cls(root=root, commit=commit, surfaces=tuple(dict.fromkeys(surfaces)))
        tracked = _split0(_git(root, "ls-files", "-z"))
        for path in sorted({*tracked, *fw._walk()}):
            target = root / path
            if _is_link(target):
                raise FirewallViolation([f"{path} is a link"])
            fw.manifest[path] = sha256_file(target)
        return fw

    def manifest_sha256(self) -> str:
        h = hashlib.sha256()
        for path, digest in sorted(self.manifest.items()):
            h.update(f"{path}\0{digest}\n".encode("utf-8", "surrogateescape"))
        return h.hexdigest()

    def _walk(self) -> list[str]:
        """Every file in the code folders, including the ones git ignores."""
        out: list[str] = []
        for top in _WALK_ROOTS:
            for folder, dirs, files in os.walk(self.root / top):
                here = Path(folder)
                for d in list(dirs):
                    if d in _IGNORED_DIRS:
                        dirs.remove(d)
                    elif _is_link(here / d):
                        dirs.remove(d)
                        out.append((here / d).relative_to(self.root).as_posix())
                out += [(here / f).relative_to(self.root).as_posix() for f in files if not f.endswith(_IGNORED_SUFFIXES)]
        return out

    def _git_changes(self) -> set[str]:
        diff = _split0(_git(self.root, "diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--name-only", "-z",
                            self.commit, "--"))
        untracked = _split0(_git(self.root, "ls-files", "--others", "--exclude-standard", "-z"))
        return {*diff, *untracked}

    def check(self) -> FirewallReport:
        """Compare the workspace with the baseline; raises FirewallViolation naming every file that may not differ."""
        problems: list[str] = []
        head = _git(self.root, "rev-parse", "HEAD").decode().strip()
        if head != self.commit:
            problems.append(f"the workspace commit moved from {self.commit[:12]} to {head[:12]}")
        changed: set[str] = set()
        for path, digest in self.manifest.items():
            target = self.root / path
            if _is_link(target):
                problems.append(f"{path} was replaced by a link")
            elif not target.is_file():
                changed.add(path)
                problems.append(f"{path} was deleted")
            elif sha256_file(target) != digest:
                changed.add(path)
        for path in self._walk():
            if path not in self.manifest:
                changed.add(path)
            if _is_link(self.root / path):
                problems.append(f"{path} is a link")
        for entry in self.root.iterdir():  # a new top-level conftest.py or sitecustomize.py
            if entry.is_file() and entry.name not in self.manifest and entry.name != ".git":
                changed.add(entry.name)
        changed |= self._git_changes()
        for path in sorted(changed):
            reason = path_violation(path, self.surfaces)
            if reason:
                problems.append(reason)
            elif (self.root / path).is_file():
                problems += self._content_problems(path)
        if problems:
            raise FirewallViolation(list(dict.fromkeys(problems)))
        return FirewallReport(
            changed=tuple(sorted(changed)), files_hashed=len(self.manifest),
            protected_files=sum(1 for p in self.manifest if _matches(p.lower(), PROTECTED)),
            manifest_sha256=self.manifest_sha256(),
        )

    def _content_problems(self, path: str) -> list[str]:
        target = self.root / path
        if path == CONFIG_FILE:
            try:
                load_config(target)
            except ConfigError as exc:
                return [f"{path}: {exc}"]
        elif path.startswith(HINTS_DIR + "/"):
            try:
                reason = hint_violation(target.read_text(encoding="utf-8"))
            except UnicodeDecodeError:
                reason = "the hint is not UTF-8 text"
            return [f"{path}: {reason}"] if reason else []
        return []

    def diff(self) -> str:
        """The candidate's change as a patch that `git apply` accepts."""
        _git(self.root, "add", "--intent-to-add", "--", *(sorted(self._git_changes()) or ["."]))
        return _git(self.root, "diff", "--no-ext-diff", "--no-textconv", "--no-renames", self.commit, "--").decode("utf-8")
