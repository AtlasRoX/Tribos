"""What a question asks for: "the ground state is nondegenerate" is no request to state something, and "the product
obtained when A is reacted with these reagents" asks for the product, not for the reagents."""

from __future__ import annotations

import pytest

from tribos.agents.deliverables import requested_items


def _items(question: str) -> list[str]:
    return [r["item"] for r in requested_items(question)]


@pytest.mark.parametrize(("question", "items"), [
    ("Determine the molar entropy. The ground electronic state is nondegenerate.", ["molar entropy"]),
    ("Compute the drag. The report of the wind tunnel gives the speed.", ["drag"]),
    ("State variables are x and y. Compute the period.", ["period"]),
    ("What does the 2018 report on drag say? Compute the lift.", ["lift"]),
])
def test_a_noun_is_no_request(question, items):
    assert _items(question) == items


@pytest.mark.parametrize(("question", "items"), [
    ("State the boundary conditions.", ["boundary conditions"]),
    ("1. State the boundary conditions.", ["boundary conditions"]),
    ("Please state the value of k.", ["value of k"]),
    ("Compute the period, and report the amplitude.", ["period", "amplitude"]),
    ("Report in kelvin the final temperature.", ["in kelvin the final temperature"]),
    ("Calculate the drag, and report on the error.", ["drag", "on the error"]),
])
def test_a_request_is_kept(question, items):
    assert _items(question) == items


@pytest.mark.parametrize(("question", "items"), [
    ("Determine the product obtained when hexanedial is reacted with the following set of reagents.", ["product"]),
    ("Identify the product formed when benzene is treated with bromine.", ["product"]),
])
def test_the_product_is_asked_for_and_not_the_reagents(question, items):
    assert _items(question) == items


def test_a_list_after_with_is_still_a_list_of_requests():
    assert _items("Provide a table with the period and the amplitude.") == ["period", "amplitude"]
