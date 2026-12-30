"""What a reader's test runs of 1.6.10 showed (2026-12-29): a run that stopped at t = 60 when the question said "up to
t = 100", inputs that were not read, a beam depth nobody gave, a heat-equation card at another instant than the one asked
for, and simulations without figures."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
from types import SimpleNamespace

import numpy as np
import pytest

from tribos.agentic.campaign import _title
from tribos.agents.entity_lexicon import find_offline_quantities
from tribos.agents.orchestration import simulation_figures as figures
from tribos.agents.query_planner import parse_duration
from tribos.axiom.problem import parse_problem
from tribos.dynamis.engine import dynamis_simulate_ode
from tribos.dynamis.stated_ode import named_ode_system
from tribos.engcalc.core import without_unstated_section_sizes
from tribos.writer.genui import _pde_ui
from tribos.writer.lint import clean_presentation
from tribos.writer.pde_facts import compute_pde_facts, parse_heat

VDP = ("Simulate x'' − μ(1 − x²)x' + x = 0 with μ = 1, x(0) = 2, x'(0) = 0 up to t = 100. "
       "Give the steady amplitude and period.")
BEAM = ("A simply supported 4 m steel beam carries 10 kN at midspan. E = 200 GPa, I = 8×10⁻⁶ m⁴. "
        "Find the maximum deflection and moment.")


@pytest.mark.parametrize("question, seconds, explicit", [
    (VDP, 100.0, True),
    ("Simulate x' = -x until t = 20 s", 20.0, True),
    ("Simulate x' = -x up to t = 2 min", 120.0, True),
    ("Simulate x' = -x up to t = 5 days", 60.0, False),  # an unsupported unit is not read as seconds
    ("Simulate x' = -x over 10 s", 10.0, True),
    ("Simulate x' = -x", 60.0, False),
])
def test_the_run_ends_where_the_question_says(question, seconds, explicit):
    parsed = parse_duration(question)
    assert (parsed.seconds, parsed.explicit) == (seconds, explicit)


def test_a_stated_parameter_stays_a_parameter():
    spec = parse_problem(VDP)
    assert spec.ics == {"x(0)": "2", "x'(0)": "0"}
    system = named_ode_system(spec)
    assert system["parameters"] == {"mu": 1.0} and "mu" in system["rhs"]["v"]
    named = dynamis_simulate_ode(rhs=system["rhs"], initial_state=system["initial_state"], parameters=system["parameters"], t_span=(0, 10))
    plain = dynamis_simulate_ode(rhs={"x": "v", "v": "(1 - x**2)*v - x"}, initial_state={"x": 2.0, "v": 0.0}, t_span=(0, 10))
    assert named["summary"]["x"]["final"] == pytest.approx(plain["summary"]["x"]["final"], abs=1e-6)


def test_an_initial_condition_does_not_take_in_the_run_length():
    spec = parse_problem("Simulate x'' + 4x = 0 with x(0) = 1, x'(0) = 0.5 up to t = 30")
    assert spec.ics == {"x(0)": "1", "x'(0)": "0.5"}
    assert named_ode_system(spec)["initial_state"] == {"x": 1.0, "v": 0.5}


@pytest.mark.parametrize("text, labels", [
    (BEAM, ["4 m", "10 kN", "E = 200 GPa", "I = 8×10⁻⁶ m⁴"]),
    ("L = 1.000 ± 0.002 m and T = 2.007 ± 0.005 s", ["L = 1.000 ± 0.002 m", "T = 2.007 ± 0.005 s"]),
    ("0.05 m³/s of water at 30 m head, pump efficiency 0.72", ["0.05 m³/s", "30 m", "pump efficiency 0.72"]),
    ("a moment of 12 kN·m and I = 8 x 10^-6 m^4", ["12 kN·m", "I = 8 x 10^-6 m^4"]),
])
def test_every_given_quantity_is_read(text, labels):
    hits = find_offline_quantities(text)
    assert [h["label"] for h in hits] == labels
    assert not any(h.get("ambiguous") for h in hits)


def test_a_power_of_ten_is_part_of_the_value():
    assert find_offline_quantities("I = 8×10⁻⁶ m⁴")[0]["value"] == pytest.approx(8e-6)


def test_a_section_depth_nobody_gave_is_left_out():
    call = {"calculator": "beam", "inputs": {"length": "4 m", "second_moment_of_area": "8e-6 m^4", "extreme_fibre_distance": "0.1 m"}}
    assert "extreme_fibre_distance" not in without_unstated_section_sizes(BEAM, call, call)["inputs"]
    assert without_unstated_section_sizes(BEAM + " The section is 200 mm deep.", call, call) == call
    assert without_unstated_section_sizes("Design a 4 m beam for 10 kN.", call, call) == call  # sizes are the model's to choose
    earlier = {"calculator": "beam", "inputs": {**call["inputs"], "extreme_fibre_distance": "$n1.c"}}
    assert without_unstated_section_sizes(BEAM, call, earlier) == call  # worked out by an earlier step


def test_an_assumption_is_not_called_stated():
    text = "Euler–Bernoulli theory is valid; self-weight is neglected as stated."
    assert clean_presentation(text, BEAM).endswith("self-weight is neglected.")
    assert clean_presentation(text, BEAM + " Neglect self-weight.") == text


def test_the_heat_card_shows_the_value_asked_for():
    question = "Solve u_t = 0.01 u_xx on 0 ≤ x ≤ 1 with u = 0 at both ends and u(x,0) = sin(πx). What is u(0.5, 5)?"
    facts = compute_pde_facts(question)
    assert facts["t_end"] == 5.0 and all(c["passed"] for c in facts["checks"])
    assert facts["parameters"][0]["name"] == "u(0.5, 5)"
    assert float(facts["parameters"][0]["value"]) == pytest.approx(0.610498, abs=1e-6)
    assert _pde_ui(facts)["blocks"][0]["title"] == "Result and measured convergence"
    boundary = parse_heat("Solve u_t = u_xx on 0 ≤ x ≤ 1, u(x,0) = sin(πx), u(0, 1) = 0 for 0 ≤ t ≤ 0.2")
    assert boundary["t_end"] == 0.2 and "x_at" not in boundary


def test_a_name_does_not_stop_before_the_clause_it_needs():
    name = _title("For x → r x(1 − x), find the r where the nonzero fixed point loses stability and the r where the cycle does.")
    assert name.startswith("For x → r x(1 − x), find the r where")


@pytest.fixture(scope="module")
def van_der_pol():
    return dynamis_simulate_ode(rhs={"x": "v", "v": "mu*(1 - x**2)*v - x"}, initial_state={"x": 2.0, "v": 0.0},
                                parameters={"mu": 1.0}, t_span=(0, 100), num_points=10000)


def test_a_simulation_gets_its_time_course_and_phase_portrait(van_der_pol):
    drawn = figures.draw(van_der_pol)
    assert [f["name"] for f in drawn] == ["time_course.png", "phase_portrait.png"]
    assert all(base64.b64decode(f["png_base64"]).startswith(b"\x89PNG") for f in drawn)
    settled = figures.oscillation(np.array(van_der_pol["t"]), np.array(van_der_pol["trajectories"]["x"]))
    assert settled["peak"] == pytest.approx(2.00862, abs=1e-5) and settled["period"] == pytest.approx(6.66329, abs=1e-4)


def test_the_files_of_a_simulation_are_named_after_what_they_show(van_der_pol):
    from tribos.agents.orchestration.plot_stage import plot_files

    plot = {"source": "simulation", "code": "x = 1", "figures": figures.draw(van_der_pol)}
    files = plot_files("Simulate x'' - mu(1 - x^2)x' + x = 0 with mu = 1", plot)
    assert [name for _, name, _ in files] == ["time_course.png", "phase_portrait.png", "simulation.py"]


def test_no_steady_value_is_claimed_for_a_run_that_still_changes():
    t = np.linspace(0, 60, 6001)
    assert figures.oscillation(t, np.exp(-0.05 * t) * np.cos(t)) is None
    assert figures.oscillation(t, np.ones_like(t)) is None
    assert figures.oscillation(t, np.exp(-t)) is None


def test_the_script_solves_the_same_system(van_der_pol):
    import matplotlib

    matplotlib.use("Agg")
    space: dict = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(figures.script(van_der_pol), "figure", "exec"), space)  # noqa: S102 - the module's own output
    assert space["sol"].y[0, -1] == pytest.approx(van_der_pol["summary"]["x"]["final"], abs=1e-4)


def _run(data, **artifacts):
    async def emit(*_a, **_k):
        return None

    result = SimpleNamespace(success=True, tool_name="dynamis_simulate_ode", data=data)
    return SimpleNamespace(tool_results={"dynamis": result}, execution_artifacts=dict(artifacts), scope_notes=[], emit=emit,
                           ctx=SimpleNamespace(scope="research"))


def test_the_figures_reach_the_answer_and_never_replace_a_requested_plot(van_der_pol):
    run = _run(van_der_pol)
    asyncio.run(figures.run_simulation_figures(run))
    assert run.execution_artifacts["plot"]["source"] == "simulation" and "period = 6.6632" in run.execution_artifacts["plot"]["stdout"]
    asked = _run(van_der_pol, plot={"figures": ["the reader's"]})
    asyncio.run(figures.run_simulation_figures(asked))
    assert asked.execution_artifacts["plot"] == {"figures": ["the reader's"]}


# ---- a process in phases: a rocket that burns and then coasts (run of 2026-12-30, drawn only from t = 20 s on) ----

DRAG = "0.5*1.225*exp(-h/8500)*Abs(v)*v*0.45*0.0201061929829747"
UNITS = {"t": "s", "h": "m", "v": "m/s"}


@pytest.fixture(scope="module")
def flight():
    burn = dynamis_simulate_ode(rhs={"h": "v", "v": f"(2000 - {DRAG})/(50 - t) - 9.81"}, initial_state={"h": 0.0, "v": 0.0}, t_span=(0, 20))
    coast = dynamis_simulate_ode(rhs={"h": "v", "v": f"-9.81 - {DRAG}/30"}, initial_state={"h": 6025.73, "v": 577.744}, t_span=(20, 200),
                                 stop_when="v")
    return {**burn, "units": UNITS}, {**coast, "units": UNITS}


def _runs(*shown_last):
    run = _run(shown_last[-1])
    run.tool_results = {f"call_{i}": SimpleNamespace(success=True, tool_name="dynamis_simulate_ode", data=d) for i, d in enumerate(shown_last)}
    return run


def test_the_figure_shows_every_phase_of_a_flight(flight):
    burn, coast = flight
    other = {**burn, "trajectories": {n: [0.9 * v for v in values] for n, values in burn["trajectories"].items()}}  # another mass
    for runs in ((other, burn, coast), (burn, other, coast), (coast, burn)):
        phases = figures.phases_of(_runs(*runs), coast)
        assert phases == [burn, coast]
    assert figures.phases_of(_runs(burn, coast), burn) == [burn, coast]
    whole = figures.joined([burn, coast])
    assert whole["t"][0] == 0 and whole["t"][-1] == pytest.approx(59.836, abs=1e-3) and whole["joints"] == [20.0]
    assert max(whole["trajectories"]["h"]) == pytest.approx(15054, abs=1)
    assert [f["name"] for f in figures.draw(whole)] == ["time_course.png", "phase_portrait.png"]
    run = _runs(burn, coast)
    asyncio.run(figures.run_simulation_figures(run))
    assert len(run.execution_artifacts["plot"]["figures"]) == 2 and run.execution_artifacts["plot"]["code"] == ""


def test_a_phase_may_restart_its_clock_or_drop_a_state(flight):
    """Both ways the model wrote it in two live runs: the mass as a state of the burn only, and a coast from t = 0 again."""
    _, late = flight
    burn = {**dynamis_simulate_ode(rhs={"h": "v", "v": f"(2000 - {DRAG})/m - 9.81", "m": "-1.0"},
                                   initial_state={"h": 0.0, "v": 0.0, "m": 50.0}, t_span=(0, 20)), "units": {**UNITS, "m": "kg"}}
    draft, coast = ({**dynamis_simulate_ode(rhs={"h": "v", "v": f"-9.81 - {DRAG}/30"}, initial_state={"h": h, "v": v}, t_span=(0, 200),
                                            stop_when="v"), "units": {"t": "s"}} for h, v in ((6025.0, 577.0), (6025.7299, 577.74404)))
    for shown in (burn, coast):
        phases = figures.phases_of(_runs(burn, coast, draft, burn), shown)
        assert [d["t"][-1] for d in phases] == [burn["t"][-1], coast["t"][-1]]
    assert len(figures.phases_of(_runs(draft, burn), burn)) == 2  # the draft is better than half a flight
    whole = figures.joined([burn, coast])
    assert list(whole["trajectories"]) == ["h", "v"] and whole["joints"] == [20.0] and whole["units"]["h"] == "m"
    assert whole["t"][-1] == pytest.approx(59.836, abs=1e-3) and (np.diff(whole["t"]) >= 0).all()
    assert whole["t"][-1] == pytest.approx(late["t"][-1], abs=1e-4)
    assert [f["name"] for f in figures.draw(whole)] == ["time_course.png", "phase_portrait.png"]


def test_the_same_process_with_other_parameters_is_no_next_phase():
    runs = [dynamis_simulate_ode(rhs={"x": "v", "v": "-w*w*x"}, initial_state={"x": 1.0, "v": 0.0}, parameters={"w": w}, t_span=(0, 6.283185307179586))
            for w in (1.0, 2.0, 3.0)]  # each ends where all of them start
    assert figures.phases_of(_runs(*runs), runs[1]) == [runs[1]]


def test_runs_that_do_not_continue_each_other_stay_apart(flight):
    burn, coast = flight
    assert figures.phases_of(_runs(burn), burn) == [burn]
    for changed in ({"units": {**UNITS, "h": "km"}}, {"t": [v + 5 for v in burn["t"]]}, {"t": [v / 2 for v in burn["t"]]},
                    {"trajectories": {"h": burn["trajectories"]["h"]}},
                    {"trajectories": {**burn["trajectories"], "v": [1.01 * v for v in burn["trajectories"]["v"]]}}):
        assert figures.phases_of(_runs({**burn, **changed}, coast), coast) == [coast]


# ---- a stated model fitted to the attached data ----

LOGISTIC = "Fit dN/dt = r N (1 − N/K) to my data. Give r and K with 95% confidence intervals."


@pytest.mark.parametrize(("question", "rhs", "unknown", "known"), [
    (LOGISTIC, {"N": "r*N*(1-N/K)"}, ["r", "K"], {}),
    ("Estimate r and K in dN/dt = rN(1-N/K).", {"N": "r*N*(1-N/K)"}, ["r", "K"], {}),
    ("fit dS/dt = -beta*S*I, dI/dt = β S I − γ I to the data", {"S": "-beta*S*I", "I": "beta*S*I-gamma*I"}, ["beta", "gamma"], {}),
    ("Fit dT/dt = -k (T - Ta) with Ta = 20 to my data", {"T": "-k*(T-Ta)"}, ["k"], {"Ta": 20.0}),
    ("Fit dC/dt = -k C² to my data", {"C": "-k*C**2"}, ["k"], {}),
])
def test_the_stated_rate_equation_is_read_with_its_unknown_constants(question, rhs, unknown, known):
    from tribos.dynamis.stated_fit import stated_rates

    read = stated_rates(question)
    assert (read["rhs"], read["unknown"], read["known"]) == (rhs, unknown, known)


@pytest.mark.parametrize("question", ["Simulate dN/dt = r N from N(0) = 2", "Fit y = a x + b to my data", "What does the fit show?"])
def test_nothing_is_fitted_without_a_rate_equation_and_a_request_to_fit_it(question):
    from tribos.dynamis.stated_fit import stated_rates

    assert stated_rates(question) is None


@pytest.mark.parametrize("columns", [("t", "N"), ("time", "population")])
def test_the_fit_finds_the_constants_behind_the_data(columns):
    import numpy as np
    import pandas as pd

    from tribos.dynamis.fitting import fit_ode
    from tribos.dynamis.stated_fit import complete, stated_rates

    t = np.linspace(0, 12, 25)
    noise = np.random.default_rng(3).normal(0, 0.3, t.size)
    frame = pd.DataFrame({columns[0]: t, columns[1]: 50 / (1 + 24 * np.exp(-0.8 * t)) + noise})
    spec = complete(stated_rates(LOGISTIC), frame)
    fit = fit_ode(model_name=None, data=frame.to_dict("list"), data_path=None, bounds=None, n_starts=1, loss="linear", seed=0,
                  max_nfev=200, method="RK45", **spec)
    for name, true in (("r", 0.8), ("K", 50.0)):
        low, high = fit["confidence_intervals"][name]
        assert low < true < high and high - low < 0.1 * true
    drawn = figures.draw_fit({**fit, "parameters": fit["parameter_estimates"]})
    assert [f["name"] for f in drawn] == ["fit.png"]


def test_columns_that_do_not_match_the_model_are_not_guessed():
    import pandas as pd

    from tribos.dynamis.stated_fit import complete, stated_rates

    assert complete(stated_rates(LOGISTIC), pd.DataFrame({"t": [0, 1, 2, 3], "a": [1, 2, 3, 4], "b": [4, 3, 2, 1]})) is None


def test_a_question_that_asks_for_values_from_the_data_is_an_analysis():
    from tribos.agentic.analyst import has_analysis_intent

    assert has_analysis_intent("Fit y = a x + b to my data") and has_analysis_intent("What is the mean of column N?")
    assert not has_analysis_intent("Who wrote this file?")


# ---- formulas, switching equations, early ends, and projects that resume ----

@pytest.mark.parametrize(("question", "expression"), [
    ("Fit N(t) = K/(1 + A exp(-r t)) to the attached data and give K, A and r.", "K/(1+A*exp(-r*t))"),
    ("Fit y = a x + b to my data", "a*x+b"),
    ("Fit dN/dt = r N to my data", None),
    ("Estimate k with r = 0.5 from the data", None),
    ("Plot y = a x + b", None),
])
def test_the_stated_formula_is_read(question, expression):
    from tribos.dynamis.stated_fit import stated_formula

    assert (stated_formula(question) or {}).get("expression") == expression


def test_a_formula_fit_agrees_with_its_own_script(tmp_path):
    import subprocess
    import sys

    import numpy as np
    import pandas as pd

    from tribos.dynamis.stated_fit import fit_formula, stated_formula

    x = np.linspace(0, 10, 30)
    frame = pd.DataFrame({"x": x, "y": 3 * np.exp(-0.4 * x) + 1 + np.random.default_rng(1).normal(0, 0.02, x.size)})
    data = fit_formula(stated_formula("Fit y = a exp(-b x) + c to my data"), frame)
    fit = {**data, "parameters": data["parameter_estimates"]}
    assert data["parameters"] == pytest.approx({"a": 3.0, "b": 0.4, "c": 1.0}, rel=0.05)
    assert [f["name"] for f in figures.draw_fit(fit)] == ["fit.png"]
    file = tmp_path / "fit.py"
    file.write_text("import matplotlib\nmatplotlib.use('Agg')\n" + figures.fit_script(fit), encoding="utf-8")
    printed = subprocess.run([sys.executable, str(file)], capture_output=True, text=True, check=True).stdout
    assert f"a = {data['parameters']['a']:.4g}"[:9] in printed and printed.count("95% CI") == 3


MOTOR = {
    "initial_state": {"i": 0.0, "omega": 0.0, "T": 25.0},
    "parameters": {"V": 48.0, "R0": 0.5, "L": 0.002, "K": 0.12, "J": 0.004, "b": 2e-4, "load": 1.2, "C": 120.0, "Rth": 1.5},
}


def _motor(case: str) -> dict[str, str]:
    return {"i": "(V - R0*(1 + 0.00393*(T - 20))*i - K*omega)/L", "omega": case, "T": "(R0*(1 + 0.00393*(T - 20))*i**2 - (T - 25)/Rth)/C"}


@pytest.mark.parametrize("case", [
    "(K*i - b*omega - load)/J if omega > 0 or K*i > load else 0",
    "Piecewise((0, (omega <= 0) & (K*i <= load)), ((K*i - b*omega - load)/J, True))",
])
@pytest.mark.parametrize("method", ["RK45", "Radau"])
def test_friction_that_holds_the_shaft_is_simulated_to_the_end(case, method):
    from tribos.dynamis.engine import dynamis_simulate_ode

    run = dynamis_simulate_ode(rhs=_motor(case), t_span=(0.0, 600.0), method=method, **MOTOR)
    # Reference: both phases integrated one after the other with Radau at rtol 1e-11.
    assert run["summary"]["omega"]["final"] == pytest.approx(335.4438, rel=1e-5)
    assert run["summary"]["T"]["final"] == pytest.approx(138.9198, rel=1e-5)
    assert run["extrema"]["i"]["dense_max"] == pytest.approx(87.7821, rel=1e-4)  # 15 ms into 600 s
    assert run["method"] == "LSODA" and run["requested_method"] == method and run["method_note"]
    assert run["cross_check"]["agrees"] is not False


def test_a_condition_must_be_a_comparison():
    from tribos.axiom.engine import safe_parse_expr

    assert str(safe_parse_expr("max(0.0, x - 1)")) == "Max(0, x - 1)" or "Max(" in str(safe_parse_expr("max(0.0, x - 1)"))
    for text in ("x if y else z", "x if __import__('os') else y"):
        with pytest.raises(ValueError):
            safe_parse_expr(text)


def test_a_run_that_ended_early_gives_no_later_value():
    from tribos.dynamis.engine import dynamis_simulate_ode
    from tribos.harness.engineering_gates import review_finish

    run = dynamis_simulate_ode(rhs=_motor("0"), t_span=(0.0, 600.0), stop_when="K*i - 1.2", **MOTOR)
    assert run["stopped"]["requested_t_end"] == 600.0
    final = run["summary"]["T"]["final"]

    def review(quantity: str):
        return review_finish({"results": [{"quantity": quantity, "value": final, "unit": "degC", "from": "n1"}]},
                             {"n1": ("dynamis_simulate_ode", run)}, simulation=True)

    late = review("winding temperature at t = 600 s")
    assert not late.results and "says nothing about t = 600 s" in late.problems[0]
    assert review("winding temperature when the shaft starts").results


def test_a_project_closed_with_the_app_continues_at_the_next_start(tmp_path, monkeypatch):
    import time

    from tribos.agentic import campaign as cmod

    store = cmod.CampaignStore(str(tmp_path))
    made = cmod.CampaignManager(store)
    ids = {}
    for name, error, age in (("closed", cmod.STOPPED_BY_SERVER, 60), ("old", cmod.STOPPED_BY_SERVER, 30 * 86400), ("other", "out of quota", 60)):
        c = made.create("alice", name)
        c.update(status="interrupted", error=error, finished_at=time.time() - age, owner=None)
        store.save(c)
        ids[name] = c["campaign_id"]
    manager = cmod.CampaignManager(cmod.CampaignStore(str(tmp_path)))
    monkeypatch.setattr(manager, "start", lambda _cid: None)
    assert manager.autostart() == [ids["closed"]]


def test_a_passing_outage_of_the_provider_is_waited_out(monkeypatch):
    import asyncio

    from tribos.vision import vlm

    class Outage(Exception):
        status_code = 503

    calls = []

    async def call():
        calls.append(1)
        if len(calls) < 3:
            raise Outage
        return "read"

    monkeypatch.setattr(vlm, "RETRY_AFTER_S", (0.0, 0.0))
    assert asyncio.run(vlm._patient(call)) == "read" and len(calls) == 3

    async def refused():
        calls.append(1)
        raise ValueError("bad image")

    calls.clear()
    with pytest.raises(ValueError):
        asyncio.run(vlm._patient(refused))
    assert len(calls) == 1


def test_a_reply_without_code_is_asked_for_code_once():
    import asyncio

    from tribos.agentic import codeact

    class Cell:
        status, stdout, error, notes = "ok", "4", "", []

        def to_dict(self):
            return {"status": "ok", "stdout": "4", "code": "print(4)"}

    class Session:
        history: list = []

        def run(self, _code):
            self.history.append(Cell())
            return self.history[-1]

    replies = iter(["We could compute this with a loop.", "```python3\nprint(4)\n```", "FINAL ANSWER: 4"])

    async def ask(_system, _messages):
        return next(replies)

    out = asyncio.run(codeact.solve("2+2?", ask, session=Session()))
    assert out["final"] == "4" and out["ok_cells"] == 1


@pytest.mark.parametrize("written", ["1/deg C", "1/°C", "1/degrees C", "1/K", "1/(deg C)"])
def test_a_coefficient_per_degree_celsius_is_per_kelvin(written):
    from tribos.dynamis.unit_check import parse_unit

    assert parse_unit(written).dimensionality == parse_unit("1/K").dimensionality


def test_a_missing_unit_of_time_is_seconds_when_the_others_count_in_seconds():
    from tribos.dynamis.unit_check import with_time_unit

    assert with_time_unit({"v": "m/s", "m": "kg"})["t"] == "s"
    assert "t" not in with_time_unit({"k": "1/h", "x": "mol"})
    assert "t" not in with_time_unit({"k": "1/s", "q": "L/min"})
    assert "t" not in with_time_unit({"x": "m", "m": "kg"})
    assert with_time_unit({"v": "m/s", "t": "min"})["t"] == "min"


def test_a_fit_that_succeeded_covers_the_question():
    from tribos.agents.orchestration.presentation import computations_cover_question
    from tribos.tools.registry import ToolResult

    def result(**data):
        return {"fit": ToolResult(tool_name="dynamis_fit_parameters", success=True, data=data)}

    assert computations_cover_question(result(converged=True, parameter_estimates={"r": 0.8}))
    assert not computations_cover_question(result(converged=False, parameter_estimates={"r": 0.8}))


def test_a_fit_without_computed_results_still_gets_its_confidence():
    """The confidence step read the computed results of a run that had only a fit, and failed."""
    from tribos.agentic.confidence import compute_claim_confidence
    from tribos.tools.registry import ToolResult

    fit = ToolResult(tool_name="dynamis_fit_parameters", success=True, data={"converged": True, "parameter_estimates": {"r": 0.8}})
    state = SimpleNamespace(artifacts={}, tool_results={"fit": fit}, verification=None, ctx=None, query="Fit r", clean_query="Fit r",
                            draft="r = 0.8", llm=None, bag={}, options={}, claims=[], effort_level="medium")
    artifact = asyncio.run(compute_claim_confidence(state, publish=None))
    assert artifact is None or isinstance(artifact, dict)


def test_a_question_with_many_parts_gets_more_turns():
    from tribos.agentic.engineering_loop import _parts, turns_for

    assert [turns_for(n) for n in (0, 4, 8, 30)] == [8, 8, 12, 14]
    assert len(_parts("Find:\n" + "\n".join(f"({c}) the value number {c} in A" for c in "abcdefgh"))) == 8


HELD_MOTOR = {
    "rhs": {"i": "(V - K*omega - R0*(1+alpha*(T-20))*i)/L",
            "omega": "(K*i - b*omega - Tload*(1 if omega>0 or K*i>Tload else 0))/J",
            "T": "(R0*(1+alpha*(T-20))*i**2 - (T-Troom)/Rth)/Cth"},
    "initial_state": {"i": 0.0, "omega": 0.0, "T": 25.0},
    "parameters": {"V": 48.0, "K": 0.12, "R0": 0.5, "alpha": 0.00393, "L": 0.002, "b": 0.0002, "J": 0.004, "Tload": 1.2,
                   "Rth": 1.5, "Cth": 120.0, "Troom": 25.0},
}


def test_a_shaft_held_by_friction_is_solved_through_its_switch():
    """The friction term switches without end while the shaft is held; every run stopped at t = 2e-10. The expected values
    come from two separate runs with their own equations: held, then turning."""
    run = dynamis_simulate_ode(**HELD_MOTOR, t_span=(0.0, 600.0), method="Radau")
    final = {n: v["final"] for n, v in run["summary"].items()}
    assert final["i"] == pytest.approx(10.5588, rel=1e-4) and final["omega"] == pytest.approx(335.444, rel=1e-4)
    assert final["T"] == pytest.approx(138.920, rel=1e-4)
    assert run["extrema"]["i"]["dense_max"] == pytest.approx(87.782, rel=2e-4)
    assert run["verified"] and run["cross_check"]["agrees"] and "ten times narrower" in run["switches"]["note"]
    assert run["spec"]["rhs"] == HELD_MOTOR["rhs"]  # the equations as asked; what was solved is under "switches"
    assert "tanh" in figures.script(run) and "tanh" in run["switches"]["rhs"]["omega"]


def test_the_moment_a_held_shaft_starts_to_move():
    run = dynamis_simulate_ode(**HELD_MOTOR, t_span=(0.0, 600.0), stop_when="K*i - Tload")
    assert run["stopped"]["t"] == pytest.approx(4.40498e-4, rel=1e-4) and run["stopped"]["when"] == "K*i - Tload = 0"
    assert abs(run["summary"]["omega"]["final"]) < 1e-4


def test_friction_against_a_growing_push_matches_the_exact_solution():
    push = "5*(1-exp(-t))"
    run = dynamis_simulate_ode(rhs={"x": "v", "v": f"({push} - (3 if v>0 or {push}>3 else 0))/2"},
                               initial_state={"x": 0.0, "v": 0.0}, t_span=(0.0, 5.0))
    assert run["summary"]["v"]["final"] == pytest.approx(3.1005541, rel=1e-4)
    assert run["summary"]["x"]["final"] == pytest.approx(5.2377866, rel=1e-4)


def test_a_run_that_stands_still_without_a_switch_is_still_refused():
    with pytest.raises(RuntimeError):
        dynamis_simulate_ode(rhs={"h": "-sqrt(h)"}, initial_state={"h": 1.0}, t_span=(0.0, 10.0))


def test_a_swing_that_dies_out_is_not_a_period_doubling():
    from tribos.dynamis.interactive import bifurcation

    damped = {"rhs": {"x": "v", "v": "-k*x/m - c*v/m"}, "parameters": {"k": 2000, "m": 2, "c": 3},
              "initial_state": {"x": 0.01, "v": 0}, "t_span": [0, 2]}
    points = bifurcation(damped, "c", 1, 6, steps=6)["points"]
    assert all(p["settling"] and len(p["maxima"]) > 1 for p in points)
    # The Roessler system has a period-1 orbit at c = 2.5 and a period-2 orbit at c = 3.5.
    rossler = {"rhs": {"x": "-y - z", "y": "x + a*y", "z": "b + z*(x - c)"}, "parameters": {"a": 0.2, "b": 0.2, "c": 2.5},
               "initial_state": {"x": 1, "y": 1, "z": 0}, "t_span": [0, 600]}
    one, two = bifurcation(rossler, "c", 2.5, 3.5, steps=2, transient_fraction=0.8)["points"]
    assert not one["settling"] and len(one["maxima"]) == 1, one
    assert not two["settling"] and len(two["maxima"]) == 2, two


def test_a_sweep_sees_the_motion_of_a_very_small_quantity():
    from tribos.dynamis.interactive import bifurcation

    # The same undamped swing in metres: 1 m and 10 nm must both show one maximum, at the size of the start.
    for size in (1.0, 1e-8):
        spec = {"rhs": {"x": "v", "v": "-w*w*x"}, "parameters": {"w": 3.0}, "initial_state": {"x": size, "v": 0},
                "t_span": [0, 40]}
        for point in bifurcation(spec, "w", 2.0, 4.0, steps=3)["points"]:
            assert not point["steady"] and max(point["maxima"]) == pytest.approx(size, rel=1e-3), (size, point)


LETTERED = """A motor drives a load of 1.2 N*m from 48 V. The equations of motion are J w' = K i - T and L i' = V - R i - K w. Find:
(a) the time at which the shaft starts to move, in ms
(b) the peak current in A and its time
(c) explain why the current falls again
(d) the energy taken in 600 s"""


@pytest.mark.parametrize("finish, still_open", [
    ({"results": [{"part": "a", "value": 0.44}, {"part": "(b)", "value": 87.8}, {"part": "part d", "value": 3e5}]}, []),
    ({"results": [{"part": "a", "value": 0.44}, {"part": "b", "value": 87.8}], "not_done": [{"part": "b", "reason": "no time"}]}, ["b", "d"]),
    ({"results": [{"value": 1}, {"value": 2}]}, ["a", "b", "d"]),
    ({"results": [{"value": 1}, {"value": 2}, {"value": 3}, {"value": 4}]}, []),
])
def test_the_loop_names_the_parts_without_a_value(finish, still_open):
    from tribos.agentic.engineering_loop import open_parts

    assert [p["part"] for p in open_parts(LETTERED, finish)] == still_open


def test_parts_left_open_go_to_python_and_not_to_the_writer(monkeypatch):
    from types import SimpleNamespace

    from tribos.agents.orchestration import codeact_stage as stage
    from tribos.tools.registry import ToolResult

    monkeypatch.setattr("tribos.agentic.codeact.session_available", lambda: True)
    left = [{"part": "d", "asks": "the energy taken in 600 s", "reason": "the turns were used up"}]
    known = {"confirmed_results": [{"part": "a", "quantity": "start", "value": 0.4405, "unit": "ms"}]}
    run = SimpleNamespace(
        execution_artifacts={"engineering_loop": {"simulation": True, "answered": True, "stopped": "", "open_parts": left}},
        agent_state=None, agent_options={}, clean_query=LETTERED, query=LETTERED,
        tool_results={"s": ToolResult(success=True, tool_name="engineering_loop", data=known)},
        ctx=SimpleNamespace(scope="research", suppress_simulation=False, dataset_attachment=None))
    assert stage.wants_codeact(run) and not stage.nothing_left_to_work_out(run)
    context = stage._context(run)
    assert "- (d) the energy taken in 600 s [not done before: the turns were used up]" in context and "start: 0.4405 ms" in context
    assert stage.open_parts_note(run)[0].startswith("PARTS (d) WERE NOT COMPUTED")
    cells = [{"code": "print(E)", "status": "ok", "stdout": "(d) E = 305000 J"}]
    run.tool_results["codeact"] = ToolResult(success=True, tool_name="codeact", data={
        "cells": cells, "final": "305 kJ", "stopped": "final answer", "steps": 1, "ok_cells": 1})
    assert stage.open_parts_note(run)[0].startswith("PARTS (d) WERE COMPUTED IN THE PYTHON SESSION") and stage.nothing_left_to_work_out(run)
    run.execution_artifacts["engineering_loop"]["open_parts"] = []
    assert stage.open_parts_note(run) == [] and not stage.wants_codeact(run)


MOTOR_ANSWER = r"""The motor obeys

$$V=R(T)i+L\frac{di}{dt}+K\omega,\quad J\dot\omega = Ki-b\omega-1.2.$$

It turns at 3382 rpm at 1 s and 3203 rpm at 600 s.

### f. the steady state

About 3182.1 rpm ($\omega\approx 333.23$ rad/s), 10.555 A and 151.87 °C in the warm steady state.

### g. coasting down

About 1.088 s, from the coast-down with $i=0$:

$$J\dot\omega=-b\omega-1.2.$$

### h. the voltage

About 45.66 V, from $V=R(T)i+K\omega$ at $\omega=3000\times2\pi/60$."""


def _motor_results(omega_rhs="(K*i - Tload - b*omega)/J"):
    from tribos.tools.registry import ToolResult

    spec = {"rhs": {"i": "(V - R0*i - K*omega)/L", "omega": omega_rhs},
            "parameters": {"V": 48, "R0": 0.5, "L": 0.002, "K": 0.12, "J": 0.004, "b": 0.0002, "Tload": 1.2}}
    summary = {"i": {"initial": 0, "final": 10.559, "min": 0, "max": 87.78, "mean": 11}, "omega": {"initial": 0, "final": 335.44, "min": 0, "max": 354.1, "mean": 340}}
    run = {"spec": spec, "summary": summary, "t_span": [0, 600], "units": {"i": "A", "omega": "rad/s", "t": "s"}}
    steady = {"stdout": "omega_ss = 333.2269 rad/s, 3182.08 rpm, i_ss = 10.5554 A, T_ss = 151.867"}
    return {"dynamis": ToolResult(success=True, tool_name="dynamis_simulate_ode", data=run),
            "python": ToolResult(success=True, tool_name="calcula_run_python", data=steady)}


def test_a_right_motor_answer_is_not_called_contradicted():
    from tribos.verify.verifier import TribosVerifier

    report = TribosVerifier().verify_response(query="Find the steady state of the motor.", response_markdown=MOTOR_ANSWER, tool_results=_motor_results())
    said = [f"{d.category}: {d.description}" for d in report.defects if d.category in ("MATH_CONSISTENCY", "NUMERICAL", "MODELING_DISTINCTION")]
    assert not said, said


def test_the_equation_with_the_current_at_zero_is_the_one_that_ran():
    from tribos.verify.run_equations import other_equations

    assert other_equations(MOTOR_ANSWER, _motor_results()) == []
    # Another friction in the coast-down is still another system, and so is a missing current that no words set to zero.
    assert other_equations(MOTOR_ANSWER.replace(r"=-b\omega-1.2", r"=-b\omega-2.4"), _motor_results())
    assert other_equations(MOTOR_ANSWER.replace("with $i=0$", "of the shaft"), _motor_results())


def test_an_end_value_called_steady_is_still_reported():
    from tribos.verify.verifier import TribosVerifier

    answer = r"The steady state is $\omega\approx 335.44$ rad/s."
    report = TribosVerifier().verify_response(query="Find the steady state.", response_markdown=answer, tool_results=_motor_results())
    assert any(d.category == "MODELING_DISTINCTION" for d in report.defects)


def test_degrees_celsius_are_written_as_a_reader_writes_them():
    from tribos.writer.lint import clean_presentation

    said = clean_presentation("At 600 s: 138.92 degC, $T$ in deg C, $T = 25\\ \\text{degC}$, `T_degC = 25 degC`, 60 degrees Celsius.")
    assert said == "At 600 s: 138.92 °C, $T$ in °C, $T = 25\\,^\\circ\\mathrm{C}$, `T_degC = 25 degC`, 60 °C."


SPEEDS = r"""The model is $J\frac{d\omega}{dt}=Ki-b\omega-T_{load}$ with $T_{load}=1.2$.

### c. the speed at t = 1.0 s

$n\approx 3382$ rpm ($\omega\approx 354.1$ rad/s).

### d. the speed at t = 600 s

$n\approx 3203$ rpm ($\omega\approx 335.4$ rad/s).

### f. the steady state

$n\approx 3182$ rpm."""


def test_a_speed_at_two_times_is_no_contradiction():
    from tribos.verify.math_claims import audit_answer
    from tribos.verify.moments import changing_names

    asked = "Find (c) the speed in rpm at t = 1.0 s (d) the speed in rpm at t = 600 s (f) the final steady speed."
    assert not audit_answer(SPEEDS, asked, {}).failed
    # Two speeds in one part are still a contradiction, and so are two in an answer where nothing changes with time.
    assert audit_answer(SPEEDS + "\n\nSo $n\\approx 3000$ rpm.", asked, {}).failed
    still = SPEEDS.replace(r"$J\frac{d\omega}{dt}=Ki-b\omega-T_{load}$", "$P = 2 M$").replace(r"($\omega\approx 354.1$ rad/s)", "").replace(r"($\omega\approx 335.4$ rad/s)", "")
    assert audit_answer(still, "Find the speed of the shaft.", {}).failed
    assert changing_names(r"\dot\omega, \frac{d\theta}{dt}, \dot{\phi}_1, \dot m") == {"omega", "theta", "phi_1"}


# --- Two simulations at the same time, and values at the times the question names ------------------------------------

def _stiff_run(end: float, **more):
    from tribos.dynamis.engine import dynamis_simulate_ode

    return dynamis_simulate_ode(rhs={"i": "(48 - 0.5*i - 0.12*w)/0.002", "w": "(0.12*i - 1.2)/0.004 if w > 0 or 0.12*i > 1.2 else 0"},
                                initial_state={"i": 0.0, "w": 0.0}, t_span=(0.0, end), method="LSODA", num_points=400, **more)


def test_simulations_at_the_same_time_do_not_break_each_other():
    from concurrent.futures import ThreadPoolExecutor

    alone = [_stiff_run(end)["summary"]["w"]["final"] for end in (1.0, 60.0)]
    with ThreadPoolExecutor(6) as pool:
        together = list(pool.map(lambda end: _stiff_run(end)["summary"]["w"]["final"], (1.0, 60.0) * 3))
    assert together == pytest.approx(alone * 3, rel=1e-9)


def test_a_run_states_the_values_at_the_times_asked_for():
    from tribos.agents.stem_evidence import render_dynamis

    out = _stiff_run(60.0, report_at=[1.0, 60.0, 99.0])
    assert [row["t"] for row in out["at"]] == [1.0, 60.0]
    assert out["at"][0]["w"] == pytest.approx(_stiff_run(1.0)["summary"]["w"]["final"], rel=1e-6)
    assert "values_at_times" in "\n".join(map(str, render_dynamis(SimpleNamespace(data=out, tool_name="dynamis_simulate_ode"))))


@pytest.mark.parametrize("question, units, expected", [
    ("Find the current at t = 1.0 s and the speed at $t = 600\\ \\mathrm{s}$.", {"t": "s"}, [1.0, 600.0]),
    ("How warm is it after 10 min?", {"t": "s"}, [600.0]),
    ("Give x at t = 5.", None, [5.0]),
    ("The room is at 25 °C. Compare it at 3 points, at 20 A.", {"t": "s"}, []),
    ("What is it at t = 900 s?", {"t": "s"}, []),
])
def test_the_times_a_question_names_are_found(question, units, expected):
    from tribos.dynamis.unit_check import asked_times

    assert asked_times(question, {"t_span": [0, 600], "units": units}) == expected


@pytest.mark.parametrize("written, shown", [
    ("Then\n\n$$V=45.7\\ \\mathrm{V}.$\n$$$", "Then\n\n$$V=45.7\\ \\mathrm{V}.$$"),
    ("Then\n\n$$V=45.7$\n\nand $x$ is 2.", "Then\n\n$$V=45.7$$\n\nand $x$ is 2."),
    ("$$a=1$$\n$$b=2$$\n\nSo $a<b$ and $$c=3$$ holds.", "$$a=1$$\n$$b=2$$\n\nSo $a<b$ and $$c=3$$ holds."),
    ("```\necho $$x\n```\n\n$$\na=1\n$$", "```\necho $$x\n```\n\n$$\na=1\n$$"),
])
def test_a_display_formula_is_closed(written, shown):
    from tribos.writer.lint import clean_presentation

    assert clean_presentation(written).strip() == shown


# --- What the motor question of 2026-12-29 showed: a right answer with five false alarms ----------------------------

def test_a_condition_in_spreadsheet_style_is_solved_and_its_units_are_checked():
    from tribos.dynamis.engine import dynamis_simulate_ode
    from tribos.dynamis.unit_check import UnitsDisagree

    values = {"V": 48.0, "R": 0.5, "K": 0.12, "L": 0.002, "J": 0.004, "b": 2e-4, "Tl": 1.2}
    units = {"t": "s", "i": "A", "w": "rad/s", "V": "V", "R": "ohm", "K": "V*s/rad", "L": "H", "J": "kg*m^2", "b": "N*m*s/rad", "Tl": "N*m"}

    def run(speed, units):
        return dynamis_simulate_ode(rhs={"i": "(V - R*i - K*w)/L", "w": speed}, initial_state={"i": 0.0, "w": 0.0}, t_span=(0.0, 1.0),
                                    parameters=values, units=units)

    sheet = run("if(w>0, (K*i - Tl - b*w)/J, if(K*i>Tl, (K*i-Tl)/J, 0))", units)
    python = run("(K*i - Tl - b*w)/J if w > 0 or K*i > Tl else 0", units)
    assert sheet["summary"]["w"]["final"] == pytest.approx(python["summary"]["w"]["final"], rel=1e-6)
    assert sheet["unit_check"]["decided"] == python["unit_check"]["decided"] == 2
    with pytest.raises(UnitsDisagree):
        run("(K*i - Tl - b*w)/J if i > Tl else 0", units)


def test_a_right_steady_state_in_two_units_raises_no_alarm():
    from tribos.verify.math_claims import audit_answer

    question = "A motor has K = 0.12 N m/A and b = 2.0e-4 N m s/rad and drives the load torque T_load = 1.2 N m. Find the steady speed in rpm."
    answer = r"""### f. the steady state

Steady state $di/dt=d\omega/dt=dT/dt=0$ satisfies $KI=T_{load}+b\omega$.

$$\omega\approx 333.2\:\text{rad/s}\approx 3182\:\text{rpm},\quad I\approx 10.56\:\text{A}.$$

Indeed $T_{load}+b\omega\approx 1.267$ N m.

### g. the stop

$$\theta=\frac{J}{b}\omega_0\approx 180.8\:\text{rad}\approx 28.78\:\text{revolutions}.$$
"""
    assert [c.text for c in audit_answer(answer, question, {}).claims if c.status == "failed"] == []
    wrong = answer.replace("28.78", "31.78").replace("approx 1.267", "approx 1.467").replace("$T_{load}+b", "$1.2+0.0002").replace(r"\approx 3182", r"\approx 3482")
    assert len([c for c in audit_answer(wrong, question, {}).claims if c.status == "failed"]) >= 3


def test_a_run_ends_at_a_condition_that_lies_on_a_switch():
    from tribos.dynamis.engine import dynamis_simulate_ode

    out = dynamis_simulate_ode(
        rhs={"i": "(V - R0*(1+alpha*(T-20))*i - K*w)/L", "w": "(K*i - b*w - Tl)/J if w > 0 or K*i > Tl else 0",
             "T": "(R0*(1+alpha*(T-20))*i**2 - (T-Ta)/Rth)/Cth"},
        initial_state={"i": 0.0, "w": 0.0, "T": 25.0}, t_span=(0.0, 0.01), stop_when="K*i - Tl", num_points=5000,
        parameters={"V": 48.0, "R0": 0.5, "alpha": 0.00393, "L": 0.002, "K": 0.12, "J": 0.004, "b": 2e-4, "Tl": 1.2, "Ta": 25.0,
                    "Rth": 1.5, "Cth": 120.0})
    assert out["stopped"]["t"] == pytest.approx(4.405e-4, rel=1e-3)


def test_too_few_equations_are_named():
    from tribos.dynamis.engine import dynamis_root_find

    with pytest.raises(ValueError, match="2 equations cannot fix 3 unknowns"):
        dynamis_root_find(["x + y - 3", "x - z"], {"x": 1.0, "y": 1.0, "z": 1.0})


@pytest.mark.parametrize("record, session, settled", [
    ({"answered": True}, False, True), ({"answered": True, "open_parts": [{"part": "h"}]}, False, False),
    ({"answered": True, "open_parts": [{"part": "h"}]}, True, True), ({"answered": False}, False, False),
])
def test_a_failed_step_counts_only_when_a_part_is_missing(record, session, settled):
    from tribos.agents.orchestration.codeact_stage import CODEACT, settle_failed_steps

    failed = SimpleNamespace(success=False, metadata=None, data=None)
    results = {"agent.engineering_loop.1.dynamis": SimpleNamespace(success=True, metadata={}, data={}),
               "agent.engineering_loop.2.dynamis": failed}
    if session:
        results[CODEACT] = SimpleNamespace(success=True, metadata={}, data={"ok_cells": 1, "stopped": "final answer", "cells": [{"status": "ok", "stdout": "45.7"}]})
    settle_failed_steps(SimpleNamespace(execution_artifacts={"engineering_loop": record}, agent_state=None, tool_results=results))
    assert bool((failed.metadata or {}).get("recovered_by")) == settled
