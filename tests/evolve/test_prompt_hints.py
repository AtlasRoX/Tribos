"""Tunable prompt hints: absent by default, and always subordinate to the rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from tribos.agentic import planner
from tribos.agents import prompts_tunable as hints
from tribos.evolve.firewall import HINTS_DIR, hint_violation
from tribos.evolve.proposer import HINT_STAGES

FOLDER = Path(hints.__file__).parent


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(hints, "__file__", str(tmp_path / "__init__.py"))
    hints._hint.cache_clear()
    yield tmp_path
    hints._hint.cache_clear()


def test_every_stage_has_a_file_that_passes_the_firewall() -> None:
    assert FOLDER.as_posix().endswith(HINTS_DIR) and HINT_STAGES == hints.STAGES
    for stage in hints.STAGES:
        assert hint_violation((FOLDER / f"{stage}.md").read_text(encoding="utf-8")) is None


def test_an_empty_or_missing_hint_leaves_the_prompt_as_it_is(folder: Path) -> None:
    (folder / "planner.md").write_text(" \n", encoding="utf-8")
    assert hints.with_hint("RULES", "planner") == "RULES" and hints.with_hint("RULES", "lean") == "RULES"


def test_a_hint_comes_after_the_rules_and_says_that_they_win(folder: Path) -> None:
    (folder / "planner.md").write_text("Use calculators first.\n", encoding="utf-8")
    out = hints.with_hint(planner.PLAN_SYSTEM, "planner")
    assert out.startswith(planner.PLAN_SYSTEM) and out.endswith("Use calculators first.")
    assert "every rule above takes precedence" in out


def test_a_long_hint_is_cut_and_an_unknown_stage_is_an_error(folder: Path) -> None:
    (folder / "lean.md").write_text("x" * 5000, encoding="utf-8")
    assert hints.with_hint("R", "lean").count("x") == hints.MAX_HINT_CHARS
    with pytest.raises(ValueError):
        hints.with_hint("R", "synthesis")
