r"""The live questions of 2026-12-26. A correct beam answer was reported as wrong because "20\,000" was read as 20 x 000. A
correct oscillator answer said it agreed with a run that gave another value: the simulator had ignored m, c and k."""

from __future__ import annotations

import pytest

from tribos.agents.stem_evidence import render_dynamis
from tribos.dynamis.engine import dynamis_fit_parameters, dynamis_parameter_scan, dynamis_simulate_ode
from tribos.dynamis.pde import solve_pde
from tribos.tools.registry import ToolResult
from tribos.verify.digit_groups import join_digit_groups, read_number
from tribos.verify.latex_math import tokenize
from tribos.verify.math_claims import audit_answer, claim_defects

BEAM_Q = ("A simply supported steel beam of span 4 m carries a uniform load of 10 kN/m. E = 200 GPa and I = 8.0e-6 m^4. "
          "Find the maximum bending moment and the maximum deflection.")
BEAM = r"""The maximum bending moment is 20.0 kN·m and the maximum deflection is 20.8 mm.

$$M_{\max}=\frac{wL^2}{8}=\frac{(10\,000\ \text{N/m})(4\ \text{m})^2}{8}=20\,000\ \text{N·m}=20.0\ \text{kN·m}$$

$$\delta_{\max}=\frac{5wL^4}{384EI}=\frac{5(10\,000\ \text{N/m})(4\ \text{m})^4}{384(200\times10^9\ \text{Pa})(8.0\times10^{-6}\ \text{m}^4)}=0.0208333\ \text{m}=20.8\ \text{mm}$$
"""
FORCE_Q = "A steel cable carries a force of 20 kN. Find the force in N."
SEPARATORS = [r"\,", r"\;", r"\ ", "~", "{,}", r"{\,}", r",\!", ",", " ", "\u2009", "\u202f", "\u00a0"]


def _statuses(text: str, question: str = "") -> list[str]:
    return [c.status for c in audit_answer(text, question).claims]


# -- grouped digits -------------------------------------------------------------------------------------------------------
def test_the_beam_answer_has_no_false_alarm():
    audit = audit_answer(BEAM, BEAM_Q)
    assert claim_defects(audit) == []
    links = [link.status for c in audit.claims for link in c.links]
    assert links.count("passed") == 4 and "failed" not in links


@pytest.mark.parametrize("wrong", [(r"=20\,000\ ", r"=25\,000\ "), ("0.0208333", "0.0308333"), (r"(10\,000\ ", r"(12\,000\ ")])
def test_a_wrong_number_in_the_beam_answer_is_still_caught(wrong):
    assert claim_defects(audit_answer(BEAM.replace(wrong[0], wrong[1], 1), BEAM_Q))


@pytest.mark.parametrize("sep", SEPARATORS)
def test_every_separator_is_read(sep):
    right = rf"$F = 20{sep}000\ \text{{N}} = 20.0\ \text{{kN}}$"
    assert "failed" not in _statuses(right, FORCE_Q) and "passed" in _statuses(right, FORCE_Q)
    assert "failed" in _statuses(right.replace("20.0", "21.0"), FORCE_Q)


@pytest.mark.parametrize(("text", "number"), [
    (r"1\,234\,567.891\,2", "1234567.8912"), (r"0.020\,833\,3\ m", "0.0208333"), ("12,500}", "12500"), ("3.14", "3.14"), (".5", ".5"),
    (r"1\,234\,56", "1"), (r"10\,0000", "10"), (r"0\,500", "0"), (r"2024\,100", "2024"), (r"0.125\,10^{3}", "0.125"), ("1, 234", "1"),
])
def test_what_is_one_number(text, number):
    found = read_number(text, 0)
    assert found is not None and found[0] == number


def test_pairs_lists_and_powers_stay_apart():
    assert [t.value for t in tokenize("(100,200)") if t.kind == "num"] == ["100", "200"]
    assert [t.value for t in tokenize("(20,000)") if t.kind == "num"] == ["20000"]
    assert join_digit_groups(r"x \in (100,200)") == r"x \in (100,200)"
    assert join_digit_groups("10^3 200 N at step 5 200 N") == "10^3 200 N at step 5 200 N"
    assert _statuses(r"$10^3\,200 = 200000$") == ["passed"]


# -- the zeta function and series -----------------------------------------------------------------------------------------
def test_values_of_the_zeta_function():
    assert _statuses(r"$2\zeta(3) \approx 2.40411$") == ["passed"]
    assert _statuses(r"$2\zeta(3) \approx 2.50411$") == ["failed"]
    assert _statuses(r"$\int_0^\infty \frac{x^2}{e^x-1}dx = 2\zeta(3)$") == ["passed"]


def test_a_damping_ratio_is_no_zeta_function():
    assert "failed" not in _statuses(r"With $\zeta = 0.2$ the decay rate is $\zeta(5) = 1$.", "damped oscillator, damping ratio")
    assert "passed" not in _statuses(r"With $\zeta = 0.2$: $\zeta(3) \approx 1.20206$.")


def test_a_series_is_added_up_only_where_it_converges():
    assert _statuses(r"$\frac{1}{e^{x}-1}=\sum_{n=1}^{\infty}e^{-nx}$") == ["passed"]
    # A false identity on its own may be an equation to solve, so it is left open; it must never pass.
    assert "passed" not in _statuses(r"$\frac{1}{e^{x}-1}=\sum_{n=0}^{\infty}e^{-nx}$")
    assert "failed" not in _statuses(r"$\frac{1}{1-x}=\sum_{n=0}^{\infty}x^n$")  # true for |x| < 1 only


# -- agreement ------------------------------------------------------------------------------------------------------------
X1 = r"$$x(1)=0.1e^{-1}\left[\cos(4.89898)+0.204124\sin(4.89898)\right]=-5.54445\times10^{-4}\ \text{m}.$$" "\n\n"


def _agreement(text: str) -> list[str]:
    return [c.detail for c in audit_answer(text).claims if c.kind == "agreement"]


def test_a_false_agreement_is_reported():
    found = _agreement(X1 + "This agrees with an independent RK45 integration of the same system, which gives $x(1)=-0.0189737$ m.")
    assert len(found) == 1 and "-0.0189737" in found[0] and "-0.000554445" in found[0]


@pytest.mark.parametrize("sentence", [
    r"This agrees with RK45, which gives $x(1)=-5.5444\times10^{-4}$ m.",
    r"This matches the simulation, $x(1)=-0.554445$ mm.",
    r"This does not agree with the preset run, which gives $x(1)=-0.0189737$ m.",
    r"Euler with a coarse step gives $x(1)=-0.0189737$ m.",
    r"This agrees with RK45, which gives $x(2)=-0.0189737$ m.",
])
def test_other_sentences_are_left_alone(sentence):
    assert _agreement(X1 + sentence) == []


# -- parameters the solver would ignore -----------------------------------------------------------------------------------
def test_a_preset_refuses_names_it_does_not_use():
    with pytest.raises(ValueError, match=r"c, k, m .*omega, zeta.*Nothing was run"):
        dynamis_simulate_ode(model_name="damped_oscillator", parameters={"m": 2.0, "k": 50.0, "c": 4.0},
                             initial_state={"x": 0.1, "v": 0.0}, t_span=(0.0, 1.0))
    with pytest.raises(ValueError, match="x0"):
        dynamis_simulate_ode(model_name="damped_oscillator", initial_state={"x0": 0.1})
    with pytest.raises(ValueError, match="does not use"):
        dynamis_fit_parameters(model_name="damped_oscillator", parameters={"c": 4.0}, param_names=["zeta"],
                               data={"t": [0.0, 1.0, 2.0], "x": [1.0, 0.5, 0.2]})


def test_the_preset_with_its_own_names_gives_the_exact_value():
    run = dynamis_simulate_ode(model_name="damped_oscillator", parameters={"omega": 5.0, "zeta": 0.2},
                               initial_state={"x": 0.1, "v": 0.0}, t_span=(0.0, 1.0))
    assert run["summary"]["x"]["final"] == pytest.approx(-5.54445e-4, rel=1e-4)
    assert "preset_defaults" not in run


def test_values_the_preset_filled_in_are_named():
    run = dynamis_simulate_ode(model_name="damped_oscillator", parameters={"omega": 5.0}, t_span=(0.0, 1.0))
    assert run["preset_defaults"] == {"zeta": 0.15, "x": 1.0, "v": 0.0}
    evidence = "\n".join(render_dynamis(ToolResult(success=True, tool_name="dynamis_simulate_ode", data=run)))
    assert "<preset_defaults" in evidence and "not values of the question" in evidence


def test_scan_and_pde_refuse_what_they_would_ignore():
    with pytest.raises(ValueError, match="in no equation"):
        dynamis_parameter_scan(rhs={"x": "-a*x"}, initial_state={"x": 1.0}, parameter="b", scan_range=(0.0, 1.0),
                               base_parameters={"a": 1.0})
    with pytest.raises(ValueError, match=r"cp, rho.*alpha = k/\(rho\*cp\)"):
        solve_pde("heat", parameters={"k": 50.0, "rho": 7800.0, "cp": 470.0}, initial_condition="sin(pi*x)", num_points=11)
    with pytest.raises(ValueError, match="both mean alpha"):
        solve_pde("heat", parameters={"k": 50.0, "alpha": 1e-5}, initial_condition="sin(pi*x)", num_points=11)
    assert solve_pde("heat", parameters={"alpha": 0.1, "A": 2.0}, initial_condition="A*sin(pi*x)", num_points=11, t_span=(0.0, 0.1))
