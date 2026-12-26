"""No tool returned data: a defect only when the answer leans on evidence or the question asked for sources."""

from __future__ import annotations

import pytest

from tribos.agents.query_planner import build_query_context
from tribos.tools.registry import get_tool_registry
from tribos.verify.verifier import TribosVerifier, asks_for_sources, rests_on_evidence

NO_DATA = "All tool executions yielded no data"

DUCKS = ("Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends "
         "every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in "
         "dollars does she make every day at the farmers' market?",
         "She sells 16 - 3 - 4 = 9 eggs per day and makes 9 * 2 = $18 every day.")
REFRACTION = ("Does light bend towards the normal when it enters glass from air?",
              "Yes. Glass has a larger refractive index than air, so light slows down and bends towards the normal when "
              "it enters glass.")
OXIDATION = ("Which reagent converts a primary alcohol to an aldehyde without over-oxidation?",
             "PCC converts a primary alcohol to an aldehyde without over-oxidation.")


async def _report(question: str, answer: str, with_context: bool = True):
    ctx = None
    if with_context:
        ctx = await build_query_context(
            query=question, clean_query=question, registry=get_tool_registry(), enable_web_search=False, attachments=[],
            attachment_errors=[], user_id="u", thread_id="t", model_name="", api_key=None)
    return TribosVerifier().verify_response(query=question, response_markdown=answer, tool_results={}, query_context=ctx)


def _no_data_defects(report) -> list[str]:
    return [d.severity.value for d in report.defects if d.description.startswith(NO_DATA)]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_context", [True, False])
@pytest.mark.parametrize(("question", "answer", "status"), [
    (*DUCKS, "verified"),  # its arithmetic is recomputed by the claim auditor, which needs no tool
    (*REFRACTION, "not_evaluated"),
    (*OXIDATION, "not_evaluated"),
], ids=["ducks", "refraction", "oxidation"])
async def test_an_ordinary_question_without_tool_data_has_no_defect(question, answer, status, with_context) -> None:
    report = await _report(question, answer, with_context)
    assert report.defects == []
    assert report.passed is True  # a failed report would force a revision and a warning banner
    assert report.status == status


@pytest.mark.asyncio
@pytest.mark.parametrize("with_context", [True, False])
@pytest.mark.parametrize(("question", "answer"), [
    # The question asks for literature and the answer gives a finding with no source.
    ("What does the published literature report about the fatigue limit of titanium alloys?",
     "The fatigue limit of titanium alloys is about half of the tensile strength."),
    ("Which papers report the band gap of GaN?", "The band gap of GaN is 3.4 eV."),
    # An ordinary question, answered by appeal to unnamed studies, a citation, or a check that never ran.
    (OXIDATION[0], OXIDATION[1] + " Several studies report yields above 90%."),
    (OXIDATION[0], OXIDATION[1] + " See Corey et al. for the original procedure."),
    (REFRACTION[0], REFRACTION[1] + " This was verified with a numerical simulation."),
])
async def test_an_answer_that_leans_on_missing_evidence_still_fails(question, answer, with_context) -> None:
    report = await _report(question, answer, with_context)
    assert _no_data_defects(report) == ["CRITICAL"]
    assert report.passed is False and report.status == "failed"


@pytest.mark.parametrize("answer", [
    "Water boils at a lower temperature at altitude [3].", "This is well known [3, 7–9].", "Smith (2020) measured it.", "It was measured (Lee and Park, 2019).",
    "See https://example.org/paper.", "Reported in arXiv:2312.04511.", "According to a recent study, it doubles.",
    "The literature suggests otherwise.", "**References:**\n- none", "I ran a simulation of the flow.",
    "The result was checked numerically.", "The value has been verified.", "The simulation confirms the bound.",
    "We verified the root using SymPy.",
])
def test_sources_and_claimed_checks_are_recognised(answer: str) -> None:
    assert rests_on_evidence(answer)


@pytest.mark.parametrize("answer", [
    DUCKS[1], REFRACTION[1], OXIDATION[1],
    "Check: 9 * 2 = 18, so the total is right.", "The entries a[1] and x[0] lie in the interval [0, 1], not on [2, 3].",
    "The value was not verified numerically.", "I have not checked this with a tool.",
    "This paper cup holds 200 mL, and the study of light is called optics.", "In 2020 (a leap year) there were 366 days.",
])
def test_plain_reasoning_claims_no_evidence(answer: str) -> None:
    assert not rests_on_evidence(answer)


def test_a_question_that_asks_for_sources_is_recognised() -> None:
    assert asks_for_sources("Give references for the measured band gap of GaN.")
    narrated = "Find the limit of sin(x)/x according to L'Hopital's rule."
    assert not asks_for_sources(narrated, explicit=True)
    assert not asks_for_sources(REFRACTION[0]) and not asks_for_sources(DUCKS[0])
