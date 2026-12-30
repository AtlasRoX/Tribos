r"""The fourth derivative f^{(4)}(0) is no fourth power of f(0): a right Taylor series had been called wrong."""

from __future__ import annotations

import pytest

from tribos.verify.math_claims import audit_answer
from tribos.verify.result_record import given_values

SERIES = r"""Let $f(x)=\ln(1+x)$, so $f(0)=0$.

$$f'(x)=\frac{1}{1+x}, \quad f'(0)=1$$

$$f'''(x)=\frac{2}{(1+x)^3}, \quad f'''(0)=2$$

$$f^{(4)}(x)=-\frac{6}{(1+x)^4}, \quad f^{(4)}(0)=%s$$
"""


def _failed(text, question="Find the Taylor series of the function about 0."):
    return [c.text for c in audit_answer(text, query=question).failed]


def test_the_fourth_derivative_at_a_point():
    assert not _failed(SERIES % "-6")
    assert _failed(SERIES % "-24")


@pytest.mark.parametrize(("right", "wrong"), [
    (r"f^{(4)}(x)=\sin x", r"f^{(4)}(x)=-\sin x"),
    (r"f^{(2)}(0)=0", r"f^{(2)}(0)=1"),
    (r"f^{(5)}(0)=1", r"f^{(5)}(0)=-1"),
])
def test_orders_of_a_sine(right, wrong):
    assert not _failed(rf"Let $f(x)=\sin x$. Then ${right}$.")
    assert _failed(rf"Let $f(x)=\sin x$. Then ${wrong}$.")


def test_a_general_order_and_a_number_of_a_solution_are_not_judged():
    assert not _failed(r"Let $f(x)=\ln(1+x)$. Then $f^{(n)}(0)=(-1)^{n-1}(n-1)!$.")
    assert not _failed(r"Let $x(t)=\cos t$. The first of the solutions is $x^{(1)}(t)=\cos t$.")


def test_a_power_stays_a_power():
    assert not _failed(r"Let $f(x)=x+1$. Then $f(x)^{2}=x^2+2x+1$ and $x^{2}(x+1)=x^3+x^2$.")
    assert _failed(r"Let $f(x)=x+1$. Then $f(x)^{2}=x^2+3x+1$.")


def test_e_to_the_power_zero_is_no_unit():
    question = "A tank of 2 m^3 drains with a flow of 4 L/s that decays with exp(-t). Find the flow at the start."
    assert not _failed(r"At the start $Q = 4e^{0} = 4$, so $Q = 4\ \text{L/s}$.", question)


GAIN = ("The open-loop transfer function of a unity feedback loop is K/(s (s + 3)(s + 8)). Find (a) the largest gain K for which the "
        "closed loop is stable and (b) the steady-state error to a unit ramp at K = 60.")


def test_a_value_set_for_one_part_is_not_given_for_the_others():
    assert not _failed("### a.\n\nThe boundary is $K_{crit}=264$. At $K=264$ the roots are $-11$ and $\\pm j\\sqrt{24}$.\n", GAIN)
    assert given_values(GAIN) == {}
    # Given before the parts, or once for a question without parts: it holds everywhere.
    assert given_values("For a loop with K = 60, find (a) the error and (b) the crossover.")["K"]["value"] == 60
    assert given_values("Find the error at K = 60.")["K"]["value"] == 60
