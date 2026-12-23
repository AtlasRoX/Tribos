"""Shared pieces for the outer-loop tests: a miniature repository with the evaluator's paths, on its own git history."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tribos.evolve.config import HarnessConfig, dump_config
from tribos.evolve.firewall import CONFIG_FILE

MINI_REPO = {
    ".gitignore": "ignored/\n*.log\nconftest.py\n",
    CONFIG_FILE: dump_config(HarnessConfig()),
    "tribos/__init__.py": "",
    "tribos/evolve/gate.py": "GATE = 1\n",
    "tribos/evolve/benchmarks/seed/train.jsonl": "{}\n",
    "tribos/verify/verifier.py": "def verify():\n    return False\n",
    "tribos/verify/formal/correspondence.py": "OK = 1\n",
    "tribos/axiom/verifier.py": "CHECK = 1\n",
    "tribos/agentic/guardrails.py": "G = 1\n",
    "tribos/agentic/nli.py": "N = 1\n",
    "tribos/agentic/router.py": "R = 1\n",
    "tribos/writer/editor.py": "E = 1\n",
    "tribos/writer/genui.py": "U = 1\n",
    "tribos/agents/prompts.py": "GROUNDING = 'cite sources'\n",
    "tribos/agents/prompts_tunable/planner.md": "",
    "tests/test_verifier.py": "def test_it():\n    assert True\n",
}


def git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args],
                          capture_output=True, text=True, check=True)
    return done.stdout


@pytest.fixture
def mini_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for name, text in MINI_REPO.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    git(tmp_path, "init", "-q", str(root))
    git(root, "add", "-A")
    git(root, "commit", "-qm", "baseline")
    return root
