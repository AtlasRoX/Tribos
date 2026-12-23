"""
The disposable copy of the repository in which candidates are applied and evaluated.

The copy has a git history of its own (one baseline commit), so nothing here touches the user's repository, index,
branches or worktrees. It holds the tracked files and the new files git does not ignore: never a local .env, database
or cache.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .firewall import FirewallViolation, _git, _is_link, _split0, normalize

_IDENTITY = ("-c", "user.name=tribos-evolve", "-c", "user.email=evolve@localhost", "-c", "commit.gpgsign=false",
             "-c", "core.autocrlf=false", "-c", "core.longpaths=true")


def repo_root(start: Path) -> Path:
    return Path(_git(start, "rev-parse", "--show-toplevel").decode("utf-8").strip()).resolve()


def source_state(root: Path) -> tuple[str, list[str]]:
    """(commit, changed or new files) of the repository a run starts from."""
    commit = _git(root, "rev-parse", "HEAD").decode().strip()
    status = _split0(_git(root, "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames"))
    return commit, sorted(s[3:] for s in status)


class Workspace:
    """A baseline copy of the source tree that can be returned to its first state."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @classmethod
    def create(cls, source: Path, dest: Path) -> Workspace:
        if dest.exists():
            raise FileExistsError(f"{dest} already exists")
        files = _split0(_git(source, "ls-files", "--cached", "--others", "--exclude-standard", "-z"))
        dest.mkdir(parents=True)
        for name in files:
            origin = source / name
            if _is_link(origin):
                raise FirewallViolation([f"{name} is a link; the workspace copies plain files only"])
            if not origin.is_file():  # deleted but not yet committed
                continue
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, target)
        ws = cls(dest.resolve())
        subprocess.run(["git", "init", "-q", str(ws.root)], check=True, capture_output=True, timeout=60)
        ws._run("config", "core.autocrlf", "false")
        ws._run("config", "core.longpaths", "true")
        ws._run("add", "--all", "--force")
        ws._run(*_IDENTITY, "commit", "-q", "--no-verify", "-m", "baseline")
        # Files as git writes them, so that a later reset cannot change line endings and look like an edit.
        ws._run("checkout-index", "--all", "--force")
        return ws

    def _run(self, *args: str) -> None:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        done = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, env=env, timeout=300, check=False)
        if done.returncode:
            raise RuntimeError(f"git {' '.join(args[:3])} failed: {done.stderr.decode('utf-8', 'replace')[:400]}")

    def reset(self) -> None:
        """Back to the baseline commit, including files a test run left behind."""
        if not (self.root / ".git").is_dir():
            # Without a repository of its own, git would act on the enclosing one: the user's.
            raise RuntimeError(f"{self.root} is not a workspace")
        self._run("reset", "-q", "--hard")
        self._run("clean", "-ffdxq")

    def apply(self, files: dict[str, str]) -> None:
        for name, text in files.items():
            target = self.root / normalize(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8", newline="\n")
