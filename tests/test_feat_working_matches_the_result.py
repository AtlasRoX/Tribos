"""Both live plate runs of 2026-12-26 gave the right 159.58 °C and described the replaced calculation next to it: a slab of 20 mm
where the question gives 40 mm on each side. The answer check passed both. The replaced calculation no longer reaches the
writer, and a working that states the other length is reported."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.test_feat_length_as_given import BOTH_FACES, CALL, _finish, _real_run
from tests.test_feat_simulation_checked_twice import PLATE
from tribos.agentic.evidence import render_agent_evidence
from tribos.agents.orchestration import codeact_stage
from tribos.harness.engineering_gates import worded_lengths
from tribos.verify.run_claims import lengths_used, working_with_another_length
from tribos.verify.verifier import TribosVerifier

WORDS = "40 mm thick on each side of its mid-plane"
VALUE = "\n\n$$\\boxed{159.6\\ ^\\circ\\text{C}}$$"


@pytest.fixture(scope="module")
def replaced():
    """The model takes the value of the calculation with the length as given."""
    return _real_run([CALL, _finish(159.58209, "n2")])[0]


@pytest.fixture(scope="module")
def kept():
    """The model stays with the value of the misread length."""
    return _real_run([CALL, _finish(82.1638, "n1"), _finish(82.1638, "n1")])[0]


def _evidence(state):
    return "\n".join(render_agent_evidence(state.tool_results, state.evidence_labels, []))


def test_the_writer_does_not_see_the_replaced_calculation(replaced):
    assert "[0.0, 0.04]" in _evidence(replaced) and "[0.0, 0.02]" not in _evidence(replaced) and "82.16" not in _evidence(replaced)
    assert replaced.artifacts["engineering_loop"]["replaced"] == ["n1"]
    assert any(key.endswith(".1.dynamis") for key in replaced.tool_results)  # the record of the run keeps it


def test_the_writer_is_told_the_length_that_was_used(replaced):
    assert lengths_used(replaced.tool_results) == [{"the_question_says": WORDS, "in_the_calculation": "0.04 m"}]
    note = codeact_stage.simulation_note(SimpleNamespace(tool_results=replaced.tool_results, execution_artifacts=replaced.artifacts))
    assert f'"{WORDS}" as 0.04 m' in note[0]


def test_both_calculations_stay_in_sight_while_the_result_is_open(kept):
    assert "[0.0, 0.02]" in _evidence(kept) and "[0.0, 0.04]" in _evidence(kept)
    assert not lengths_used(kept.tool_results) and not kept.artifacts["engineering_loop"].get("replaced")


@pytest.mark.parametrize("working", [
    "We solve the conduction problem on $0\\le x\\le 0.02\\ \\text{m}$ (equivalently the full 40 mm slab).",
    "Model it as a slab of thickness $L=0.020\\,\\mathrm{m}$, so Bi = 0.75.",
    "The half-thickness is $L = 0.02$ m.",
    "The half-thickness is 20 mm.",
    "The half-thickness is 2 cm.",
])
def test_a_working_with_the_other_length_is_reported(replaced, working):
    found = working_with_another_length(working + VALUE, PLATE, replaced.tool_results)
    assert [row[1:] for row in found] == [(WORDS, "0.04 m")]


@pytest.mark.parametrize("working", [
    "The half-thickness is $L = 0.04$ m, so Bi = 1.5.",
    "The half-thickness is 0.04 m, not 0.02 m.",
    "At $x = 0.02$ m the plate is at 144.7 °C.",
    "Halfway to the surface, 20 mm in, it is at 144.7 °C.",
    "A flow of 0.02 m/s and an area of 0.02 m^2 play no part.",
    "The whole plate is 80 mm thick.",
])
def test_other_numbers_are_left_alone(replaced, working):
    assert not working_with_another_length(working + VALUE, PLATE, replaced.tool_results)


def test_a_question_that_allows_the_half_rules_nothing_out():
    assert not worded_lengths(BOTH_FACES)
    assert [row[0] for row in worded_lengths(PLATE)] == [WORDS]


def test_the_answer_check_sends_the_working_back_and_keeps_the_result(replaced):
    wrong, right = (f"The half-thickness is $L = {length}$ m.{VALUE}" for length in ("0.020", "0.04"))
    reports = [TribosVerifier().verify_response(PLATE, a, replaced.tool_results) for a in (wrong, right)]
    found = [[d for d in r.defects if "working does not lead" in d.description] for r in reports]
    assert [len(f) for f in found] == [1, 0]
    assert found[0][0].severity.name == "MAJOR" and found[0][0].suggested_correction.startswith("Keep the result.")
