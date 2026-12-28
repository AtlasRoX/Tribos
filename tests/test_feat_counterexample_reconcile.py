"""An answer cancels a machine-checked counterexample only when it says that the witness lies outside the domain."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tribos.agents.orchestration.verify import reconcile_math_artifacts_with_answer, rejects_witness_domain


def _reconciled(answer: str, witness: Any) -> dict[str, Any]:
    art = {"status": "verified", "results": [{"counterexample": witness, "status": "disproved"}]}
    tool = SimpleNamespace(success=True, error=None, metadata=None, tool_name="axiom_solve_problem")
    run = SimpleNamespace(candidate_response=answer, execution_artifacts={"math_agent": art}, agent_state=None,
                          tool_results={"agent.math_agent.result": tool})
    reconcile_math_artifacts_with_answer(run)  # type: ignore[arg-type]
    out = run.execution_artifacts["math_agent"]
    assert run.tool_results["agent.math_agent.result"].success is (out["status"] == "verified")
    assert tool.success  # the object that the cache and the run record hold is not changed
    return out


@pytest.mark.parametrize(("answer", "witness"), [
    # The four audit probes: each answer agrees with the counterexample.
    ("The claim is false: at n = 4 it fails. Note 4 is not in conflict with the hypothesis.", "4"),
    ("The claim is false. A counterexample is x = 2. (The limit is not in question.)", "2"),
    ("The statement is false; x = 2 violates it, so we reject the statement.", "2"),
    ("The claim is false: a counterexample is x = 2.", "2"),
    # A bound, or a quoted universal claim, says nothing about the witness.
    ("The claim fails at x = 2, although f(x) >= 1 elsewhere.", "2"),
    ("The bound 7i + 1 >= 1 > 0 is used below. The claim is false at i = 3.", "3"),
    ("It is false that for all x, x^2 > x holds: take x = 1/2.", "1/2"),
    # Another value is out of domain, or the same digits belong to another number.
    ("The claim fails at n = 4, while n = -1 is outside the domain.", "4"),
    ("x = 12 is outside the domain. The counterexample is x = 2.", "2"),
    ("x = -2 is outside the domain, but x = 2 is a counterexample.", "2"),
    # The refuting value, not the witness, is what is "not an integer" or "not in the interval".
    ("The claim is false: at n = 3, sqrt(n) is not an integer.", "3"),
    ("At x = 2, f(x) is not in the interval [0, 1], so the claim fails.", "2"),
    ("Not every root is an integer: 1/2 is not an integer, so we reject the claim.", "1/2"),
    ("f is not defined everywhere: x = 2 is outside the domain of f.", "2"),
    ("The map is not onto: 2 is not in the range of f.", "2"),
    ("Not every prime is odd: 2 is not an odd number.", "2"),
    ("Not every odd number above 1 is prime: 9 is not a prime number.", "9"),
    # The answer confirms the domain, or only supposes otherwise.
    ("x = 2 is not outside the domain, so the claim is false.", "2"),
    ("If x = 2 were outside the domain, the claim would survive; it is inside.", "2"),
    ("x = 2 is a positive integer in the domain, so the invalid claim is refuted.", "2"),
])
def test_an_answer_that_does_not_reject_the_witness_keeps_the_verified_result(answer: str, witness: str) -> None:
    art = _reconciled(answer, witness)
    assert art["status"] == "verified" and "invalidated" not in art


@pytest.mark.parametrize(("answer", "witness"), [
    ("The candidate x = -3 lies outside the stated domain of positive integers, so it refutes nothing.", "-3"),
    ("Candidate i = -1/7 gives a = b = 5/7, but is rejected as out of domain.", "-1/7"),
    (r"The candidate $i = -\frac{1}{7}$ is not a nonnegative integer, so it is discarded.", "-1/7"),
    ("x = 0.5 is outside the domain of the claim.", "0.5"),
    ("We reject x = 0.5 because it is not in the domain.", "0.5"),
    ("n = −2 is not a positive integer and is excluded.", "-2"),
    (r"The value $x = 1/2 \notin \mathbb{Z}$, so it is discarded.", "1/2"),
    ("The witness x = -3 is outside the domain.", {"x": "-3"}),
    ("The witness x = -3 is outside the domain.", "{'x': -3}"),
])
def test_an_explicit_out_of_domain_rejection_cancels_it(answer: str, witness: Any) -> None:
    art = _reconciled(answer, witness)
    assert art["status"] == "rejected" and art["invalidated"] is True
    assert "rejected in revised answer as out of domain" in art["invalidation_reason"]


def test_a_witness_without_a_value_is_never_matched() -> None:
    assert not rejects_witness_domain("x is outside the domain", {"error": "shape mismatch: container vs scalar"})
