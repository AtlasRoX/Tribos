"""Answers open with the answer itself: no prompt asks for a report template, and a stock heading is dropped."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tribos.agentic.config import AGENTIC
from tribos.agentic.ode_verification import ENGINEERING_REPORT_NOTE
from tribos.agents.evidence_need import CLOSED_CHECKS_SENTENCE, CLOSED_COMPUTATION_ANSWER_NOTE
from tribos.agents.orchestration.scientific import answer_scientific_request
from tribos.agents.prompts import CONCISE_ANSWER_RULE, CORRECTION_SYSTEM_PROMPT
from tribos.writer.editor import EDITOR_SYSTEM_PROMPT
from tribos.scientific.requests import CompositeScientificRequest, parse_scientific_request
from tribos.writer.lint import clean_presentation


@pytest.mark.parametrize(("draft", "shown"), [
    ("### Executive Summary\n\nThe oil leaves at 48.3 °C.\n\n### Heat balance\n\nq = 3 kW",
     "The oil leaves at 48.3 °C.\n\n### Heat balance\n\nq = 3 kW"),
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
    assert "Evidence classification" not in ENGINEERING_REPORT_NOTE and "6. Reproducibility" not in ENGINEERING_REPORT_NOTE


def test_the_concise_style_can_replace_the_sentence_about_checks():
    assert CLOSED_COMPUTATION_ANSWER_NOTE.count(CLOSED_CHECKS_SENTENCE) == 1


TWO_TASKS = """1. RC circuit: Vs = 5 V, R = 1000 ohm, C = 100 uF, initially uncharged, t = 0.2 s.
2. Rectangular cantilever beam: length L = 2 m, width b = 40 mm, height h = 60 mm, E = 70 GPa, tip point load P = 300 N at free end.
"""


def test_a_question_with_several_tasks_is_left_to_the_writer():
    """It used to get a stored report with the numbers of one benchmark question (9 V, 4700 ohm) in its text."""
    assert isinstance(parse_scientific_request(TWO_TASKS), CompositeScientificRequest)
    run = SimpleNamespace(query=TWO_TASKS, dataset_ids=None, project_instructions="", framework=AGENTIC,
                          agent_options={}, recall_memory=False)
    assert asyncio.run(answer_scientific_request(run)) is None
