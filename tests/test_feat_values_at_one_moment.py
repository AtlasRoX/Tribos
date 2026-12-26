"""The sphere's live answers ended in "x = 77.293 m", and the check then said that x(0) = 0 and the equations of motion
were wrong: it had taken the value at landing for x(t) at every time. Two different starts in one answer are still
reported."""

from __future__ import annotations

import pytest

from tribos.verify.math_claims import audit_answer

Q = "The position x(t) of a ball obeys x''(t) = -0.1 x'(t). Find x at landing."


def _claims(answer: str, query: str = "Find x(t).") -> list[tuple[str, str]]:
    return [(c.status, c.text) for c in audit_answer(answer, query).claims]


def test_a_value_at_landing_says_nothing_about_the_start_or_the_rate():
    claims = _claims("At landing $$x = 77.293$$ and $$x'(t) = 20.5$$ and $$x(0) = 0$$", Q)
    assert len(claims) >= 2 and "failed" not in {status for status, _ in claims}


def test_a_formula_is_still_used_at_every_time():
    assert _claims("$$x(t) = 3 + t$$\n\n$$x(0) = 3$$")[-1][0] == "passed"
    assert _claims("$$x(t) = 3 + t$$\n\n$$x(0) = 4$$")[-1][0] == "failed"


@pytest.mark.parametrize("answer", [
    "$$x(0) = 0$$\n\nThen\n\n$$x(0) = 5$$",
    "$$x(0) = 0\\ \\text{m}$$\n\nThen\n\n$$x(0) = 5\\ \\text{m}$$",
])
def test_two_starts_are_reported(answer):
    assert [status for status, _ in _claims(answer)] == ["inconclusive", "failed"]


@pytest.mark.parametrize("answer", [
    "$$x(0) = 0.1$$\n\nThen\n\n$$x(0) = 0.10$$",
    "$$x(0) = 1/3$$\n\nThen\n\n$$x(0) = 0.33$$",
    "$x(0) = 0$ and $x'(0) = 5$.",
    "## Method A\n$$x(0) = 0$$\n\n## Method B\n$$x(0) = 5$$",
    "$x(0) = 0$ m. The other mass has $x(0) = 5$ m.",
    "$x(1) = 2$ and then $x(1) = 3$.",
])
def test_these_are_no_second_start(answer):
    assert "failed" not in {status for status, _ in _claims(answer)}
