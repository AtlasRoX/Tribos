"""Inequalities are judged on the values as printed: rounding never makes a false one pass.

The auditor widened every inequality by one unit in the last printed place, so "1.5 GPa <= 1.4 GPa" and
"0.58 > 0.6" counted as verified (audit 2026-12-24, P0-2).
"""

from __future__ import annotations

import pytest

from tribos.verify.math_claims import _order, audit_answer


def _status(answer: str, query: str = "Check it.") -> str:
    """failed when any claim failed, passed when all passed, else inconclusive."""
    found = [c.status for c in audit_answer(answer, query=query).claims]
    assert found, "no claim was read"
    return "failed" if "failed" in found else "passed" if set(found) == {"passed"} else "inconclusive"


# The seven probe cases of the audit.
AUDIT_CASES = [
    r"The limit holds: $1.5\,\text{GPa} \le 1.4\,\text{GPa}$.",
    r"The ratio is $145/250 = 0.58 > 0.6$.",
    r"Then $\sqrt{2} = 1.41 > 1.5$.",
    r"So $3/2 = 1.5 < 1.4$.",
    r"We have $0.9 > 1.0$.",
    r"Since $\pi > 3.2$ we are done.",
    r"The load is allowed: $251 \le 250$.",
]


@pytest.mark.parametrize("answer", AUDIT_CASES)
def test_the_false_inequalities_of_the_audit_fail(answer):
    assert _status(answer) == "failed"


@pytest.mark.parametrize("claim", [
    r"e^1 < 2.5", r"\sqrt{2} > 1.5", r"1.4 \ge 1.5", r"2.1 \le 2.0", r"1.0 > 1.05", r"2 < 2", r"0.58 > 0.58",
    r"1.41 \ne 1.41", r"250.4 < 250", r"-1.4 < -1.5", r"\pi > 3.1416", r"2 \times 10^{-15} \le 1 \times 10^{-15}",
    r"260\,\text{MPa} < 250\,\text{MPa}", r"250.9\,\text{MPa} \le 250\,\text{MPa}",
])
def test_other_false_inequalities_fail(claim):
    assert _status(f"We have ${claim}$.") == "failed"


@pytest.mark.parametrize("claim", [
    r"1.4 \le 1.5", r"145/250 = 0.58 < 0.6", r"\sqrt{2} = 1.41 < 1.5", r"3/2 = 1.5 > 1.4", r"0.9 < 1.0", r"\pi < 3.2",
    r"250 \le 250", r"249.9 < 250", r"\pi < 3.1416", r"\sqrt{2} \ne 1.41", r"0.58 \ge 0.58", r"-1.5 < -1.4",
    r"3/2 = 1.5 \le 1.5", r"1.4\,\text{GPa} \le 1.5\,\text{GPa}", r"0.1 + 0.2 \le 0.3",
    r"1 \times 10^{-15} < 2 \times 10^{-15}", r"1400\,\text{MPa} \le 1.5\,\text{GPa}",
])
def test_true_inequalities_near_the_limit_pass(claim):
    assert _status(f"We have ${claim}$.") == "passed"


@pytest.mark.parametrize("claim", [
    r"290/199 = 1.5 \ge 1.5",  # the quotient is 1.457: only its rounding meets the limit
    r"2/3 = 0.67 \le 2/3",  # false as printed, true for the value that was rounded
    r"1.5 \le 1.5 = 290/199",
])
def test_an_inequality_that_only_rounding_decides_is_inconclusive(claim):
    assert _status(f"We have ${claim}$.") == "inconclusive"


@pytest.mark.parametrize("relation", ["<", ">"])
def test_a_value_computed_from_a_rounded_one_is_inconclusive_within_that_rounding(relation):
    # r = 0.67 stands for 0.665 to 0.675, so 3r lies between 1.995 and 2.025: 2 is inside.
    audit = audit_answer(f"The ratio is $r = 0.67$.\n\nThen $3 r {relation} 2$.", query="Compute the ratio.")
    assert [c.status for c in audit.claims if relation in c.text] == ["inconclusive"]


def test_a_value_computed_from_a_rounded_one_is_judged_outside_that_rounding():
    def judged(claim: str) -> list[str]:
        audit = audit_answer(f"The ratio is $r = 0.67$.\n\nThen ${claim}$.", query="Compute the ratio.")
        return [c.status for c in audit.claims if "3" in c.text]

    assert judged("3 r > 1.9") == ["passed"] and judged("3 r < 1.9") == ["failed"]


@pytest.mark.parametrize("rel, left, right, slack, verdict", [
    ("lt", 1.0, 2.0, 0.0, "passed"), ("lt", 2.0, 1.0, 0.0, "failed"), ("lt", 1.0, 1.0, 0.0, "failed"),
    ("le", 1.0, 1.0, 0.0, "passed"), ("ge", 1.0, 1.0, 0.1, "passed"), ("gt", 1.0, 1.0, 0.1, "inconclusive"),
    ("ge", 1.4, 1.5, 0.05, "failed"), ("ge", 1.46, 1.5, 0.05, "inconclusive"), ("ge", 1.54, 1.5, 0.05, "inconclusive"),
    ("ge", 1.6, 1.5, 0.05, "passed"), ("ne", 1.0, 1.0, 0.0, "failed"), ("ne", 1.0, 1.1, 0.0, "passed"),
])
def test_the_verdict_table(rel, left, right, slack, verdict):
    assert _order(left, right, rel, slack, 1.0) == verdict


def test_slack_never_turns_a_false_inequality_into_a_pass():
    values = [-1.5, -0.1, 0.0, 1e-9, 0.1, 1.4, 1.5]
    false = {"lt": lambda a, b: a >= b, "le": lambda a, b: a > b, "gt": lambda a, b: a <= b, "ge": lambda a, b: a < b}
    for rel, is_false in false.items():
        for a in values:
            for b in values:
                for slack in (0.0, 0.01, 0.2, 10.0):
                    if is_false(a, b):
                        assert _order(a, b, rel, slack, 1.0) != "passed", (a, rel, b, slack)


def test_a_false_safety_check_is_never_reported_as_verified():
    from tribos.verify.verifier import TribosVerifier

    report = TribosVerifier().verify_response(
        query="Is a stress of 1.5 GPa allowed when the limit is 1.4 GPa?",
        response_markdown=r"The stress is allowed, because $1.5\,\text{GPa} \le 1.4\,\text{GPa}$.", tool_results={})
    assert not report.passed and not report.fully_verified
