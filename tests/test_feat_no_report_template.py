"""Answers open with the answer itself: no prompt asks for a report template, and a stock heading is dropped."""

from __future__ import annotations

import pytest

from tribos.agents.evidence_need import CLOSED_COMPUTATION_ANSWER_NOTE
from tribos.agents.prompts import CONCISE_ANSWER_RULE, CORRECTION_SYSTEM_PROMPT
from tribos.writer.editor import EDITOR_SYSTEM_PROMPT
from tribos.writer.lint import clean_presentation


@pytest.mark.parametrize(("draft", "shown"), [
    ("### Executive Summary\n\nThe oil leaves at 48.3 °C.\n\n### Calculation\n\nq = 3 kW",
     "The oil leaves at 48.3 °C.\n\n### Calculation\n\nq = 3 kW"),
    ("It is 2.\n\n### Brief analysis\n\nBecause 1 + 1 = 2.", "It is 2.\n\nBecause 1 + 1 = 2."),
    ("It is 2.\n\n### Brief analysis\nBecause 1 + 1 = 2.", "It is 2.\n\nBecause 1 + 1 = 2."),
    ("**Executive Summary.** The system is damped.", "The system is damped."),
    ("**Bottom line:** the flow is turbulent.", "The flow is turbulent."),
    ("Executive Summary: x = 2", "x = 2"),
])
def test_stock_headings_are_dropped(draft, shown):
    assert clean_presentation(draft) == shown


@pytest.mark.parametrize("text", [
    "The bottom line of the table holds the total.",
    "Bottom line spacing is 2 mm.",
    "### 1. Executive summary of the design\n\nIt holds.",
    "```\n### Executive Summary\n```",
])
def test_other_text_is_untouched(text):
    assert clean_presentation(text) == text


def test_a_summary_the_question_asks_for_is_kept():
    draft = "### Executive Summary\n\nIt holds."
    assert clean_presentation(draft, "Write a report with an executive summary.") == draft


def test_no_prompt_asks_for_the_template():
    assert "Executive Summary" not in CONCISE_ANSWER_RULE
    assert "executive summary" not in CORRECTION_SYSTEM_PROMPT.lower()
    assert "Organise the answer as" not in EDITOR_SYSTEM_PROMPT
    assert "Verification section" not in CLOSED_COMPUTATION_ANSWER_NOTE
