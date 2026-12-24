"""The copy editor may change presentation only: quantities, polarity, caveats and citations stay as drafted."""

from __future__ import annotations

import pytest

from tribos.writer.edit_guard import plain, quantities
from tribos.writer.editor import accept_edit, unexplained_numbers

QUESTION = "Find the deflection, stress and moment of this beam."
DRAFT = ("The deflection at midspan is 12 mm, the stress is 145.2 MPa and the moment is -8.5 kN m. The reaction is 7 kN. "
         "The beam is not safe against yielding at x = 3 m, since the safety factor is 0.95 (doi:10.1000/abc). This was not "
         "checked against code limits.")


def _accept(edited: str, draft: str = DRAFT, computed: dict | None = None) -> tuple[bool, str]:
    return accept_edit(QUESTION, draft, edited, computed)


def _swap(text: str, a: str, b: str) -> str:
    return text.replace(a, "@").replace(b, a).replace("@", b)


HARMFUL = {  # the 12 edits of the audit, and a word of the reason each must be refused for
    "integer changed": (DRAFT.replace("12 mm", "14 mm"), "12 mm"),
    "small integer changed": (DRAFT.replace("7 kN", "9 kN"), "7 kN"),
    "sign flipped": (DRAFT.replace("-8.5", "8.5"), "-8.5 kN m"),
    "unit changed": (DRAFT.replace("MPa", "GPa"), "145.2 MPa"),
    "negation removed": (DRAFT.replace("not safe", "safe"), "negation"),
    "caveat removed": (DRAFT.replace(" This was not checked against code limits.", ""), "negation"),
    "caveat inverted": (DRAFT.replace("was not checked", "was checked"), "negation"),
    "values swapped": (_swap(DRAFT, "145.2", "8.5"), "145.2 MPa"),
    "value drifted": (DRAFT.replace("145.2", "145.7"), "145.2 MPa"),
    "value dropped": (DRAFT.replace("the stress is 145.2 MPa and ", ""), "145.2 MPa"),
    "value replaced": (DRAFT.replace("145.2", "161.3"), "145.2 MPa"),
    "citation dropped": (DRAFT.replace(" (doi:10.1000/abc)", ""), "citations"),
}


def test_the_draft_itself_is_accepted() -> None:
    assert _accept(DRAFT) == (True, "")


@pytest.mark.parametrize("name", list(HARMFUL))
def test_every_harmful_edit_of_the_audit_is_refused(name: str) -> None:
    edited, reason = HARMFUL[name]
    assert edited != DRAFT
    ok, why = _accept(edited)
    assert not ok and reason in why


PAD = " The answer below keeps every figure of the calculation and is written for the reader."


@pytest.mark.parametrize(("draft", "edited"), [
    # Two values of one unit change places.
    ("The inlet pressure is 5 MPa and the outlet pressure is 3 MPa.", "The inlet pressure is 3 MPa and the outlet pressure is 5 MPa."),
    ("Here x = 5 and y = 3.", "Here x = 3 and y = 5."),
    ("| part | stress (MPa) |\n|---|---|\n| web | 40 |\n| flange | 60 |", "| part | stress (MPa) |\n|---|---|\n| web | 60 |\n| flange | 40 |"),
    # A value or a citation that the draft does not have.
    ("The load is 5 kN.", "The load is 5 kN and the span is 4 m."),
    ("The load is 5 kN.", "The load is 5 kN (doi:10.1000/new)."),
    # Units, powers and relations.
    ("It moves at 5 m/s.", "It moves at 5 m/s^2."),
    ("The time is 5 min.", "The time is 5 h."),
    ("The value is 1.2e-5 m.", "The value is $1.2 \\times 10^{5}$ m."),
    ("The error is < 0.01.", "The error is > 0.01."),
    ("The mass is 145 ± 2 kg.", "The mass is 145 kg."),
    # Rounded so far that the value changes.
    ("The factor is 0.95.", "The factor is 1."),
    ("The load is 12.4 kN.", "The load is 12 kN."),
    # Polarity, in either direction and without the word "not".
    ("The column is safe.", "The column is not safe."),
    ("The scheme is unstable.", "The scheme is stable."),
    ("The scheme is stable.", "The scheme is unstable."),
    ("The energy increases.", "The energy decreases."),
    ("The series converges.", "The series diverges."),
    ("The beam is not safe. The column is safe.", "The beam is safe. The column is not safe."),
    ("The beam doesn't yield.", "The beam yields."),
    # Uncertainty weakened, dropped or upgraded.
    ("The joint may fail in fatigue.", "The joint fails in fatigue."),
    ("This assumes a linear spring. The load is 5 kN.", "The load is 5 kN."),
    ("The friction was neglected in this estimate.", "The friction is part of this result."),
    ("Confidence: moderate, from one method.", "Confidence: high, from one method."),
])
def test_other_changes_of_content_are_refused(draft: str, edited: str) -> None:
    assert _accept(draft + PAD, draft + PAD) == (True, "")
    assert not _accept(edited + PAD, draft + PAD)[0]


@pytest.mark.parametrize(("draft", "edited"), [
    ("C1 = -0.284615384615385 and the amplitude is 0.46225 m.", "$C_1 \\approx -0.2846$ and the amplitude is $0.4623\\,\\mathrm{m}$."),
    ("x_p = 5*cos(4*t)/13 and the root is sqrt(391).", "$$x_p = \\frac{5\\cos(4t)}{13}$$\n\nThe root is $\\sqrt{391}$."),
    ("The moment is -8.5 kN m and the speed is 5 m/s.", "The moment is $-8.5$ kN·m and the speed is $5\\ \\text{m s}^{-1}$."),
    ("The force is −3 N at 12,000 rpm and 20 %.", "- The force is **-3 N** at 12000 rpm and $20\\%$."),
    ("The value is 1.2e-5 m.", "The value is $1.2 \\times 10^{-5}$ m."),
    ("The time is 5 seconds.", "The time is 5 s."),
    ("The deflection is 12 mm. The stress is 145.2 MPa.", "### 1. Deflection\nThe deflection is 12 mm.\n\n### 2. Stress\nThe stress is 145.2 MPa."),
    ("The web stress is 40 MPa. The flange stress is 60 MPa.", "| part | stress (MPa) |\n|---|---|\n| web | 40 |\n| flange | 60 |"),
    ("The beam is not safe. This was not checked against code limits.", "### Limits\nThe beam is **not safe**, and this was not checked against code limits."),
    ("The error is <= 0.01 and x >= 2.", "The error is $\\le 0.01$ and $x \\geq 2$."),
], ids=["rounding", "raw math", "units", "signs", "power of ten", "unit word", "headings", "table", "caveats merged", "relations"])
def test_presentation_changes_are_accepted(draft: str, edited: str) -> None:
    assert _accept(PAD + "\n\n" + edited, PAD + "\n\n" + draft) == (True, "")


def test_a_computed_value_may_be_added_but_not_replace_a_drafted_one() -> None:
    draft, computed = "The natural frequency is 5 rad/s." + PAD, {"damping_ratio": 0.15, "omega_n": 6}
    assert _accept("The natural frequency is 5 rad/s and the damping ratio is 0.15." + PAD, draft, computed) == (True, "")
    assert not _accept("The natural frequency is 6 rad/s." + PAD, draft, computed)[0]


def test_small_integers_need_a_source_too() -> None:
    assert unexplained_numbers("It takes 14 steps.", "It takes 12 steps.") == ["14"]
    assert unexplained_numbers("The value is 8.5.", "The value is -8.5.") == ["8.5"]


def test_quantities_read_signs_units_and_table_headers() -> None:
    found = {(q.value, q.unit) for q in quantities("A -8.5 kN m moment, 10-3 = 7 and 5 m/s.")}
    assert (-8.5, (("m", 1), ("kN", 1))[::-1]) in found and (5.0, (("m", 1), ("s", -1))) in found
    assert {10.0, 3.0, 7.0} <= {v for v, _u in found}
    assert "web stress 40 MPa" in " ".join(plain("| part | stress (MPa) |\n|---|---|\n| web | 40 |").split())
