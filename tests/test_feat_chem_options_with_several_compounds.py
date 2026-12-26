"""Answer options that name several compounds ("X and Y"): code builds them, compares a target with them only when it is
a mixture too, and counts their atoms against the compound to be made. OPSIN is replaced by a table, so no test needs
Java. Questions are written for the tests, never copied from a benchmark."""

from __future__ import annotations

import asyncio
import json

import pytest

from tests.agentic_fakes import collect_events, make_agentic_orchestrator
from tests.test_feat_chem_agent import HYDROBORATION, chem_only  # noqa: F401 - a fixture
from tribos.agentic import chem_agent as ca
from tribos.agentic import config as agent_config
from tribos.physis import opsin

TARGET = "methyl 4-methylcyclohexa-1,4-diene-1-carboxylate"
DIELS_ALDER = (
    f"Which starting materials give {TARGET} in one step?\n"
    "(A) 2-methylbuta-1,3-diene and methyl prop-2-ynoate\n(B) 2-methylbuta-1,3-diene and methyl prop-2-enoate\n"
    "(C) buta-1,3-diene and methyl prop-2-ynoate\n(D) buta-1,3-diene and methyl prop-2-enoate\n\n"
    "Choose the single correct option."
)
ISOPRENE, PROPIOLATE, ACRYLATE = "C=CC(=C)C", "COC(=O)C#C", "COC(=O)C=C"
NAMES = {TARGET: "COC(=O)C1=CCC(C)=CC1", "methyl prop-2-ynoate": PROPIOLATE, "methyl prop-2-enoate": ACRYLATE,
         "2-methylbuta-1,3-diene": ISOPRENE, "buta-1,3-diene": "C=CC=C"}


@pytest.fixture(autouse=True)
def table(monkeypatch):
    monkeypatch.setattr(opsin, "structures", lambda names: {n: NAMES[n] for n in names if n in NAMES})


def _solution(smiles: str, answer: str) -> ca.ChemSolution:
    return ca.ChemSolution.model_validate(
        {"target": {"role": "starting material", "name": "starting materials", "smiles": smiles}, "answer": answer})


def test_the_question_reaches_the_chemistry_agent():
    assert ca.is_organic_question(DIELS_ALDER)


def test_each_option_is_built_from_all_its_compounds():
    built = {o["option"]: (o["formula"], o["compounds"]) for o in ca.option_structures(DIELS_ALDER)}
    assert built == {"A": ("C9H12O2", 2), "B": ("C9H14O2", 2), "C": ("C8H10O2", 2), "D": ("C8H12O2", 2)}


def test_an_option_with_an_unread_compound_is_left_out(monkeypatch):
    monkeypatch.setattr(opsin, "structures", lambda names: {})
    assert ca.option_structures(DIELS_ALDER) == []


@pytest.mark.parametrize(("body", "names"), [
    ("ethyl acetate and methanol.", ["ethyl acetate", "methanol"]),
    ("toluene; ethanol", ["toluene", "ethanol"]),
    ("A = toluene, B = ethanol", []),
    ("the product is formed by an addition and a loss of water", []),
])
def test_the_compounds_of_an_option(body, names):
    assert ca._compounds(body) == names


def test_a_mixture_is_matched_to_its_option():
    report = ca.check_solution(DIELS_ALDER, _solution(f"{PROPIOLATE}.{ISOPRENE}", "A"))
    assert report["status"] == "matched" and report["match"]["exact"] == ["A"]
    wrong = ca.check_solution(DIELS_ALDER, _solution(f"{PROPIOLATE}.{ISOPRENE}", "B"))
    assert wrong["status"] == "mismatch" and "is option A by code" in ca.repair_feedback(wrong, "B")


def test_one_compound_of_a_mixture_is_no_disagreement():
    """The model wrote only the diene: code has nothing to compare, and must not call the answer wrong."""
    report = ca.check_solution(DIELS_ALDER, _solution(ISOPRENE, "A"))
    assert report["status"] == "checked" and not report["match"] and ca.repair_feedback(report, "A") == ""


def test_the_atoms_of_each_option_are_counted_against_the_target():
    balance = ca.atom_balance(DIELS_ALDER, ca.option_structures(DIELS_ALDER))
    assert balance == {"target": TARGET, "formula": "C9H12O2", "differences": {
        "A": "", "B": "2 H too many", "C": "1 C too few, 2 H too few", "D": "1 C too few"}}
    assert ca.balance_note(balance, "A") == ""
    note = ca.balance_note(balance, "B")
    assert "option B have 2 H too many" in note and "option A are exactly those" in note


def test_no_note_when_no_option_has_the_atoms_of_the_target():
    """An esterification loses water: every option differs, so the count says nothing about the choice."""
    balance = {"target": "x", "formula": "C2H6O", "differences": {"A": "2 H too many", "B": "1 O too many"}}
    assert ca.balance_note(balance, "A") == "" and ca.balance_note({}, "A") == ""


def test_other_questions_have_no_atom_count():
    assert ca.atom_balance(HYDROBORATION, ca.option_structures(HYDROBORATION)) == {}
    two = DIELS_ALDER.replace("in one step", "and not methyl prop-2-enoate")
    assert ca.atom_balance(two, ca.option_structures(two)) == {}  # which of the two is made is not code's to say


def test_the_count_leads_to_a_second_look_and_reaches_the_writer(monkeypatch, tmp_path, chem_only):  # noqa: F811
    replies = iter([_solution(f"{ACRYLATE}.{ISOPRENE}", "B").model_dump(),
                    _solution(f"{PROPIOLATE}.{ISOPRENE}", "A").model_dump()])
    orch, _calls, llm = make_agentic_orchestrator(
        monkeypatch, tmp_path, responses={"chem_agent": lambda s, u: json.dumps(next(replies))})
    res, _ = asyncio.run(collect_events(orch, query=DIELS_ALDER, thread_id="tmix", framework=agent_config.AGENTIC,
                                        enable_web_search=False))
    prompts = llm.prompts("chem_agent")
    assert len(prompts) == 2 and "Atom count by code" in prompts[1]
    art = res.execution_artifacts["chem_agent"]
    assert art["status"] == "matched" and art["answer"] == "A"
    assert f'<atom_count target="{TARGET}" formula="C9H12O2"' in " ".join(llm.prompts("synthesis"))
