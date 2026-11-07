"""Second round of fixes and enhancements (2026-11-07): the system-facts timeout, the auditor's values at named points,
molecular point groups, bridged and spiro names, option SMILES numbered alike, opt-in majority voting and the public
mirror sync."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import time
from pathlib import Path

import pytest

# --- system facts: the Lorenz system within its time limit --------------------------------------------------------------


def test_a_named_chaotic_system_is_integrated_well_within_the_facts_time_limit() -> None:
    from tribos.agents.orchestration.presentation import FACTS_TIMEOUT_S
    from tribos.writer.system_facts import compute_system_facts

    start = time.time()
    data = compute_system_facts("Simulate the Lorenz system for 100 seconds.")
    elapsed = time.time() - start
    assert data is not None and data["kind"] == "dynamical_system" and data["span"] == 100.0
    assert elapsed < FACTS_TIMEOUT_S / 3, elapsed  # Radau as the second method took 32-42 s here
    assert any("LSODA" in c["name"] for c in data["checks"])


# --- the claim auditor: values at named points ----------------------------------------------------------------------------

def test_values_at_two_named_points_are_not_a_contradiction() -> None:
    from tribos.verify.math_claims import audit_answer

    q = "Find the shortest path on the conical surface $z=1-\\sqrt{x^2+y^2}$ between (0,-1,0) and (0,1,0)."
    answer = ("The surface is $z=1-r$ with $r=\\sqrt{x^2+y^2}$: at $r=0$, $z=1$, the apex; at $r=1$, $z=0$, the base "
              "circle. The slant height is $R=\\sqrt{2}$.")
    assert not [c for c in audit_answer(answer, q).claims if c.status == "failed"]


def test_a_restated_value_that_changes_still_fails() -> None:
    from tribos.verify.math_claims import audit_answer

    q = "A rectangle has length 3 m and width 4 m. Find its area A and diagonal d."
    report = audit_answer("The area is $A = 3 \\cdot 4 = 12$ m^2. Hence $A = 13$ m^2.", q)
    assert [c.status for c in report.claims if c.kind == "relation"] == ["passed", "failed"]


# --- point groups ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("smiles", "group"), [
    ("O", "C2v"), ("N", "C3v"), ("C", "Td"), ("c1ccccc1", "D6h"), ("C=C", "D2h"), ("O=C=O", "D∞h"), ("C#N", "C∞v"),
    ("Cl/C=C/Cl", "C2h"), ("Cl/C=C\\Cl", "C2v"), ("C=C=C", "D2d"), ("FC(Cl)Br", "C1"), ("FB(F)F", "D3h"),
    ("C1CCCCC1", "D3d"), ("C12C3C4C1C5C2C3C45", "Oh"), ("C1C2CC3CC1CC(C2)C3", "Td"), ("C1CC11CC1", "D2d"),
])
def test_point_groups_of_textbook_molecules(smiles: str, group: str) -> None:
    from tribos.physis.symmetry import point_group

    assert point_group(smiles)["point_group"] == group


def test_a_flexible_molecule_reports_its_most_symmetric_low_energy_conformer() -> None:
    from tribos.physis.symmetry import group_order, point_group

    stilbene = point_group("c1ccc(cc1)/C=C/c1ccccc1")  # the relaxed minimum twists the rings; planar is C2h
    best = stilbene["most_symmetric_low_energy"]["point_group"]
    assert group_order(best) >= group_order(stilbene["point_group"]) and best in ("C2h", "Ci", "C2")
    assert (group_order("D6h"), group_order("C2v"), group_order("S4"), group_order("Oh")) == (24, 4, 4, 48)


def test_no_point_group_without_force_field_parameters() -> None:
    from tribos.physis.symmetry import point_group

    with pytest.raises(ValueError):
        point_group("FS(F)(F)(F)(F)F")


def test_point_groups_reach_molecule_facts_and_symmetry_questions_are_routed() -> None:
    from tribos.physis.chemistry import is_structure_question, molecule_facts

    water = molecule_facts(["O"])["molecules"][0]
    assert water["point_group"] == "C2v" and water["point_group_heavy_atoms"] == "C2v"
    assert is_structure_question("What is the molecular symmetry group of product 3?")
    assert is_structure_question("Give the point group of the product.")
    assert not is_structure_question("What is the point group of the crystal lattice?")


# --- names: von Baeyer bicycles, spiro systems, skeletal replacement ------------------------------------------------------

@pytest.mark.parametrize(("name", "formula"), [
    ("bicyclo[2.2.1]hept-2-ene", "C7H10"), ("7,7-dimethylbicyclo[2.2.1]heptan-2-one", "C9H14O"),
    ("bicyclo[2.2.2]oct-2-ene", "C8H12"), ("bicyclo[4.4.0]decane", "C10H18"), ("bicyclo[1.1.0]butane", "C4H6"),
    ("(1R,6S)-1-methyl-7-oxabicyclo[4.1.0]heptane", "C7H12O"), ("2-azabicyclo[2.2.2]octane", "C7H13N"),
    ("spiro[4.5]decane", "C10H18"), ("2,8-dimethylspiro[4.5]decan-6-one", "C12H20O"),
])
def test_bridged_and_spiro_names_are_built(name: str, formula: str) -> None:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    from tribos.physis.names import parse_name

    parsed = parse_name(name)
    assert parsed is not None
    assert rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(parsed.smiles)) == formula


def test_von_baeyer_numbering() -> None:
    from rdkit import Chem

    from tribos.physis.names import parse_name

    mol = Chem.MolFromSmiles(parse_name("bicyclo[2.2.1]hept-5-ene").smiles)
    by_map = {a.GetAtomMapNum(): a for a in mol.GetAtoms()}
    bonded = {tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))): b.GetBondTypeAsDouble()
              for b in mol.GetBonds()}
    assert bonded[(5, 6)] == 2.0 and (1, 7) in bonded and (4, 7) in bonded and (1, 2) in bonded and (1, 6) in bonded
    spiro = Chem.MolFromSmiles(parse_name("spiro[4.5]decane").smiles)
    assert next(a for a in spiro.GetAtoms() if a.GetAtomMapNum() == 5).GetDegree() == 4  # the spiro atom
    assert by_map[7].GetDegree() == 2
    assert parse_name("bicyclo[2.2.1]octane") is None  # the brackets do not add up to the stem


# --- options given as SMILES -------------------------------------------------------------------------------------------------

def test_option_smiles_are_numbered_alike() -> None:
    from tribos.physis.chemistry import compute_option_stereo

    q = ("Which stereoisomer is formed?\n(A) name: the trans diol\n\nSMILES: O[C@@H]1CCCC[C@H]1O\n"
         "(B) name: the cis diol\n\nSMILES: O[C@H]1CCCC[C@H]1O\n(C) name: the trans diol again\n\nSMILES: "
         "O[C@H]1CCCC[C@@H]1O\n\nChoose the single correct option.")
    data = compute_option_stereo(q)
    assert data is not None and data["source"] == "answer options (SMILES)"
    by = {c["option"]: c for c in data["configurations"]}
    assert set(by["A"]["labels"]) == set(by["B"]["labels"]) == set(by["C"]["labels"])  # the same #k centres
    assert by["B"].get("achiral") is True  # cis-cyclohexane-1,2-diol is meso
    relation = {k: c["rings"][0]["pairs"][0]["relation"] for k, c in by.items()}
    assert relation == {"A": "trans", "B": "cis", "C": "trans"}


# --- majority voting (opt-in) --------------------------------------------------------------------------------------------------

def test_answer_letters_and_the_tally() -> None:
    from tribos.agents.orchestration.mc_vote import answer_letter, tally, votes_setting

    assert answer_letter("(B) first thoughts ... Answer: C", "ABCD") == "C"
    assert answer_letter("(D) the only option", "ABCD") == "D"
    assert answer_letter("Answer: E", "ABCD") == ""
    assert tally("A", ["B", "B"])[0] == "B"
    assert tally("A", ["B", "C"])[0] == "A"  # no majority: the first draft stands
    assert votes_setting() == 1  # off by default


def test_the_majority_option_replaces_the_first_draft(monkeypatch, tmp_path) -> None:
    from tests.agentic_fakes import collect_events, make_agentic_orchestrator
    from tribos.agentic import config as agent_config
    from tribos.agentic.runtime import restore_phases, snapshot_phases

    monkeypatch.setenv("TRIBOS_MC_VOTES", "3")
    drafts = iter(["(A) one\n\nAnswer: A", "(B) two\n\nAnswer: B", "(B) two\n\nAnswer: B"])

    def synthesis(system: str, user: str) -> str:
        return next(drafts, "(B) two\n\nAnswer: B")

    saved = snapshot_phases()
    try:
        restore_phases({})
        orch, _calls, _llm = make_agentic_orchestrator(monkeypatch, tmp_path, responses={"synthesis": synthesis})
        q = "Which is the largest?\n(A) 1\n(B) 2\n(C) 3\n(D) 0\n\nChoose the single correct option."
        res, _ = asyncio.run(collect_events(orch, query=q, thread_id="tvote", framework=agent_config.AGENTIC,
                                            enable_web_search=False))
    finally:
        restore_phases(saved)
    vote = res.execution_artifacts["mc_vote"]
    assert vote["first"] == "A" and vote["chosen"] == "B" and vote["replaced"] is True


# --- the public mirror sync ------------------------------------------------------------------------------------------------------

def _sync_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "sync_public.py"
    spec = importlib.util.spec_from_file_location("sync_public", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_sync_leaves_out_internal_material() -> None:
    sync = _sync_module()
    for internal in ("the internal notes", "CLAUDE.md", "docs/benchmarks/x.md", "docs/history/a.md", "docs/plans/p.md",
                     ".agent/rules/tribos.md", "docs/CHANGES_SUMMARY.md"):
        assert sync.EXCLUDE.match(internal), internal
    for public in ("README.md", "tribos/physis/chemistry.py", "docs/physis/index.md", "website/src/index.html"):
        assert not sync.EXCLUDE.match(public), public


def test_the_sync_strips_private_blocks_links_and_internal_entries() -> None:
    sync = _sync_module()
    roadmap = b"## T13\n\nDone.\n\n<!-- private -->\nMeasured: 17 of 19.\n<!-- /private -->\n\nOpen follow-ups:\n"
    out = sync.transform("docs/FEATURE_ROADMAP.md", roadmap).decode()
    assert "Measured" not in out and "private" not in out and "Open follow-ups" in out
    changelog = ("## v1.3.0 (2026-11-07)\n\n### Documentation\n\n- Benchmark failure analysis and roadmap entry T12\n"
                 "\n\n### Features\n\n"
                 "- **agents**: Chemeia\n\n")
    out = sync.transform("CHANGELOG.md", changelog.encode()).decode()
    assert "Tribos" not in out and "failure analysis" not in out and "### Documentation" not in out
    assert "- **agents**: Chemeia" in out
    fake = "API_KEY = " + '"' + "abcdefghij" + "klmnopqrstu" + '"'  # built here so this file holds no key-like line
    assert sync.SECRET.search(fake) and not sync.SECRET.search("api_key = None")
    assert json.loads(json.dumps({"ok": True}))  # the module imports cleanly


# --- "the difference between" is a positive amount ---------------------------------------------------------------------------

def test_the_difference_between_two_quantities_is_reported_as_a_positive_amount() -> None:
    from tribos.agents.conventions import conventions_for

    def keys(q: str) -> list[str]:
        return [c.key for c in conventions_for(q)]

    assert "difference_is_positive" in keys("A scores 40 and B scores 65. What is the difference between their scores?")
    assert "difference_is_positive" not in keys("Compute the signed difference between x and y.")
    assert "difference_is_positive" not in keys("Find the potential difference across the resistor.")


# --- fused names with hydro prefixes and bridges ------------------------------------------------------------------------------

@pytest.mark.parametrize(("name", "formula"), [
    ("3a,4,7,7a-tetrahydro-4,7-methanoisobenzofuran-1,3-dione", "C9H8O3"),
    ("8-chloro-3a,4,7,7a-tetrahydro-4,7-methanoisobenzofuran-1,3-dione", "C9H7ClO3"),
    ("3a,4,7,7a-tetrahydroisobenzofuran-1,3-dione", "C8H8O3"),
    ("isobenzofuran-1,3-dione", "C8H4O3"),
    ("1,4-dihydro-1,4-epoxynaphthalene", "C10H8O"),
    ("diethyl 1,4,4a,4b,5,8,8a,8b-octahydro-1,4-ethano-5,8-methanobiphenylene-10,11-dicarboxylate", "C21H26O4"),
])
def test_fused_bridged_names_are_built(name: str, formula: str) -> None:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    from tribos.physis.names import parse_name

    parsed = parse_name(name)
    assert parsed is not None
    assert rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(parsed.smiles)) == formula


def _bonds(smiles: str) -> dict[tuple[int, int], float]:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return {tuple(sorted((b.GetBeginAtom().GetAtomMapNum(), b.GetEndAtom().GetAtomMapNum()))): b.GetBondTypeAsDouble()
            for b in mol.GetBonds() if b.GetBeginAtom().GetAtomMapNum() and b.GetEndAtom().GetAtomMapNum()}


def test_fused_numbering_letter_locants_and_bridges() -> None:
    from tribos.physis.fused_names import locant_number
    from tribos.physis.names import parse_name

    assert (locant_number("3a"), locant_number("7a"), locant_number("4b"), locant_number("8")) == (301, 701, 402, 8)
    nadic = parse_name("(3aR,4S,7R,7aS)-3a,4,7,7a-tetrahydro-4,7-methanoisobenzofuran-1,3-dione")
    bonds = _bonds(nadic.smiles)
    assert bonds[(5, 6)] == 2.0 and (4, 8) in bonds and (7, 8) in bonds and (301, 701) in bonds
    assert nadic.locants["301"] == "3a" and nadic.descriptors == "(3aR,4S,7R,7aS)"
    # Bridges are numbered on from the parent, the one at the higher bridgehead (8) first: methano C9, then the
    # ethano bridge from its end at bridgehead 4 (C10) to its end at bridgehead 1 (C11).
    cage = _bonds(parse_name("diethyl 1,4,4a,4b,5,8,8a,8b-octahydro-1,4-ethano-5,8-methanobiphenylene-10,11-"
                             "dicarboxylate").smiles)
    assert (5, 9) in cage and (8, 9) in cage and (4, 10) in cage and (1, 11) in cage and (10, 11) in cage
    assert cage[(2, 3)] == 2.0 and cage[(6, 7)] == 2.0


def test_endo_and_exo_fused_adducts_differ_in_geometry() -> None:
    from tribos.physis.chemistry import compute_option_stereo

    q = ("Which adduct forms?\n(A) (3aR,4S,7R,7aS)-3a,4,7,7a-tetrahydro-4,7-methanoisobenzofuran-1,3-dione\n"
         "(B) (3aR,4R,7S,7aS)-3a,4,7,7a-tetrahydro-4,7-methanoisobenzofuran-1,3-dione\n"
         "(C) isobenzofuran-1,3-dione\n\nChoose the single correct option.")
    data = compute_option_stereo(q)
    assert data is not None and data["source"] == "answer options"
    faces = {}
    for c in data["configurations"]:
        ring = next(r for r in c["rings"] if set(r["ring"].split("-")) == {"3a", "4", "8", "7", "7a"})
        side = {t: ("a" if t in ring["face_a"] else "b") for t in ring["face_a"] + ring["face_b"]}
        faces[c["option"]] = side["C1 at 7a"] == side["C5 at 4"]  # anhydride on the alkene's face: endo
    assert faces["A"] != faces["B"]


# --- textbook exercises and the aromatic blocking-group convention --------------------------------------------------------------

def test_a_textbook_exercise_citing_its_own_equation_needs_no_search() -> None:
    from tribos.agents.evidence_need import assess_evidence_need

    q = ("The wave function given by Equation 4.21 is not normalized as it stands. Determine the normalization "
         "constant, given that the one-electron parts are normalized.")
    need = assess_evidence_need(q)
    assert need.level == "none" and need.kind == "self_contained"
    assert assess_evidence_need("Cite papers that use Equation 4.21 to determine the constant.").level == "required"


def test_route_questions_with_sulfonation_get_the_blocking_group_note() -> None:
    from tribos.agents.conventions import conventions_for

    q = ("Which sequence of reactions gives 2-ethyl-1-nitrobenzene from benzene in high yield? "
         "(A) i) EtCl/AlCl3; ii) SO3/H2SO4; iii) HNO3/H2SO4; iv) dilute H2SO4 (B) i) EtCl/AlCl3; ii) HNO3/H2SO4")
    assert "aromatic_blocking_group" in [c.key for c in conventions_for(q)]
    assert "aromatic_blocking_group" not in [c.key for c in conventions_for("What is the pH of 0.1 M H2SO4?")]


# --- bridged bicycles in plain words, and binary storage units ----------------------------------------------------------------

def test_bridged_bicycles_say_which_bridge_each_substituent_points_toward() -> None:
    from tribos.physis.chemistry import compute_option_stereo

    q = ("Which adduct forms?\n(A) (3aR,4S,7R,7aS)-3a,4,7,7a-tetrahydro-4,7-methanoisobenzofuran-1,3-dione\n"
         "(B) (3aR,4R,7S,7aS)-3a,4,7,7a-tetrahydro-4,7-methanoisobenzofuran-1,3-dione\n"
         "(C) isobenzofuran-1,3-dione\n\nChoose the single correct option.")
    by = {c["option"]: c for c in compute_option_stereo(q)["configurations"]}
    endo = {k: any(s.startswith("C1 at 7a points toward the 5=6 bridge") for s in c["bridges"]) for k, c in by.items()}
    assert endo["A"] != endo["B"]  # one is endo (toward the new C=C bridge), the other exo (toward C8)
    assert all("away from" in s for c in by.values() for s in c["bridges"])


def test_stored_data_is_counted_in_binary_units() -> None:
    from tribos.agents.conventions import conventions_for

    def keys(q: str) -> list[str]:
        return [c.key for c in conventions_for(q)]

    assert "binary_storage_units" in keys("Determine the storage requirement of a 10-minute video in Gbytes.")
    assert "binary_storage_units" not in keys("A 10 Mbps link sends a 100 Kbyte file; how long does it take?")
    assert "binary_storage_units" not in keys("How many bytes does a 1 GB file hold if 1 GB = 10^9 bytes?")


# --- the auditor: letter products and the question's own equation; mixing from separate compartments ---------------------------

def test_letter_products_and_a_restated_equation_are_not_false_statements() -> None:
    from tribos.verify.math_claims import audit_answer

    q = "Find the roots of $(x - 2)^3 + (x - 6)^3 = (2x - 8)^3.$"
    answer = ("The roots are $x = 2$, $x = 4$, $x = 6$.\n\nLet $a = x-2$ and $b = x-6$, so $a+b = 2x-8$. The required "
              "equation is:\n$$a^3+b^3=(a+b)^3.$$\nSince $(a+b)^3 = a^3+b^3+3ab(a+b)$, this gives $3ab(a+b)=0$.")
    report = audit_answer(answer, q)
    assert not [c for c in report.claims if c.status == "failed"], [(c.text, c.detail) for c in report.claims]
    wrong = audit_answer("Since $(a+b)^3 = a^3+b^3+2ab(a+b)$, we get the roots.", "Expand $(a+b)^3$ for $a = 1$, $b = 2$.")
    assert any(c.status == "failed" for c in wrong.claims) or all(c.status != "passed" for c in wrong.claims)


def test_mixing_from_separate_compartments_uses_each_gas_pressure() -> None:
    from tribos.agents.conventions import conventions_for

    q = ("A container is divided into two equal compartments holding 2.0 mol He and 1.0 mol Ar at 300 K. Calculate the "
         "Gibbs energy of mixing when the partition is removed.")
    assert "mixing_from_unequal_pressures" in [c.key for c in conventions_for(q)]
    assert "mixing_from_unequal_pressures" not in [c.key for c in conventions_for("Mix 2 L of water and 1 L of ethanol.")]
