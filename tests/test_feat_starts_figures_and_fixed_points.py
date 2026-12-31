"""Faults seen in answers of 1.8.0: a start written as a point was asked for again, "the largest stress with its place" was
reported as unanswered, the condition for a fixed point was checked with the end of the run, labels were black on a dark figure,
the orbit of a chaotic run was a polygon, a solver that nobody asked for made a complete answer "not
completed", and a named system was solved with its usual constants instead of those of the question."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tribos.agentic.clarify import missing_initial_conditions
from tribos.agents.deliverables import assess, requested_items
from tribos.axiom.problem import parse_problem
from tribos.axiom.stated_start import stated_start
from tribos.dynamis.stated_ode import stated_ode_system
from tribos.verify.math_claims import audit_answer

LORENZ = "Simulate the Lorenz system x' = 10(y − x), y' = x(28 − z) − y, z' = xy − (8/3)z "
SPRING = "Simulate x'' + 0.5 x' + 4 x = 0 "


# 1. Where a run starts --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("start", [
    "from (1, 1, 1) up to t = 60. Give the fixed points.",
    "starting at (x, y, z) = (1, 1, 1) up to t = 60.",
    "with initial conditions (1, 1, 1).",
    "with the initial state [1, 1, 1] for 40 s.",
    "from x = 1, y = 1 and z = 1 to t = 20.",
])
def test_a_start_written_as_a_point_is_not_asked_for(start):
    assert missing_initial_conditions(LORENZ + start) == []
    given, _ = stated_start(LORENZ + start)
    assert {k: float(v) for k, v in given.items()} == {"x(0)": 1.0, "y(0)": 1.0, "z(0)": 1.0}


@pytest.mark.parametrize("start", ["up to t = 60.", "from (1, 1) up to t = 60.", "for t from 0 to 60."])
def test_a_start_that_is_not_given_is_still_asked_for(start):
    assert missing_initial_conditions(LORENZ + start) == ["x(0)"]


def test_positions_alone_leave_the_velocities_open():
    orbit = "Simulate x'' = x + 2y', y'' = y - 2x' from "
    assert missing_initial_conditions(orbit + "(0.994, 0) up to t = 17.") == ["x'(0)"]
    assert missing_initial_conditions(orbit + "(0.994, 0, 0, -2.0) up to t = 17.") == []


@pytest.mark.parametrize("start, state", [
    ("from (1, 0) for 10 seconds.", {"x": 1.0, "v": 0.0}),
    ("starting from x = 1, x' = -2 for 10 seconds.", {"x": 1.0, "v": -2.0}),
    ("released from rest at x = 1 for 10 s.", {"x": 1.0, "v": 0.0}),
    ("with x(0) = 3, x'(0) = 0 for 10 s.", {"x": 3.0, "v": 0.0}),
    ("from x(0) = 3, x'(0) = 0 up to t = 10.", {"x": 3.0, "v": 0.0}),
    ("starting at x(0) = 3 and x'(0) = 0 for 10 s.", {"x": 3.0, "v": 0.0}),
    ("for x(0) = 3, x'(0) = 0 up to t = 10.", {"x": 3.0, "v": 0.0}),
])
def test_one_equation_is_simulated_from_the_stated_start(start, state):
    spec = parse_problem(SPRING + start)
    system = stated_ode_system(spec.expression, spec.func, spec.ics)
    assert system is not None and system["initial_state"] == state


def test_the_values_of_a_start_are_no_parameters_of_the_equation():
    spec = parse_problem("Simulate dx/dt = 10(y-x), dy/dt = x(28-z)-y, dz/dt = xy - 8z/3 from x = 1, y = 1 and z = 1 to t = 20")
    assert "(1)" not in spec.expression


# 2. "with its place" ----------------------------------------------------------------------------------------------

def test_the_place_of_a_value_is_no_item_of_its_own():
    question = "Give the stress field around the hole and the largest stress with its place."
    assert [i["item"] for i in requested_items(question)] == ["stress field around the hole", "largest stress"]
    answer = "The stress field around the hole is ... The largest stress is 300 MPa, at the edge of the hole at theta = 90 degrees."
    assert not [i for i in assess(question, answer) if i["status"] == "missing"]


def test_a_value_beside_its_place_is_still_missed():
    question = "Give the maximum bending moment with its location, and the deflection at midspan."
    assert [i["item"] for i in requested_items(question)] == ["maximum bending moment", "deflection at midspan"]
    assert any(i["status"] == "missing" for i in assess(question, "The maximum bending moment is 12 kN m."))
    assert "position" in [i["item"] for i in requested_items("Compute the velocity of the particle and its position.")]


# 3. The condition for a fixed point -------------------------------------------------------------------------------

RUN = r"""### 1. Run

$$\frac{dx}{dt}=10(y-x),\quad \frac{dy}{dt}=x(28-z)-y,\quad \frac{dz}{dt}=xy-\frac{8}{3} z$$

At $t=60$: $$x\approx 2.46879849,\quad y\approx -6.45873598,\quad z\approx 31.845076.$$

"""


def _failed(answer: str) -> list[str]:
    return [c.text for c in audit_answer(RUN + answer, LORENZ + "from (1, 1, 1) up to t = 60.").claims if c.status == "failed"]


@pytest.mark.parametrize("answer", [
    "### 2. Fixed points\n\nSetting the right-hand sides to zero,\n\n"
    "$$\\begin{aligned}\n10(y-x) &= 0 \\\\\nx(28-z)-y &= 0 \\\\\nxy-\\frac{8}{3}z &= 0\n\\end{aligned}$$",
    "### 2. Equilibria\n\n$xy-\\frac{8}{3}z = 0$.",
    "At a fixed point the rates are zero: $xy-\\frac{8}{3}z = 0$.",
])
def test_the_condition_for_a_fixed_point_is_not_checked_with_the_end_of_the_run(answer):
    assert _failed(answer) == []


def test_statements_about_the_run_and_numbers_are_still_checked():
    assert _failed("### 2. The end\n\nThere $xy-\\frac{8}{3}z = 5$.")
    assert _failed("### 2. Fixed points\n\n$8\\times 27/3 = 71$.")
    own = "### 2. Steady state\n\n$$x\\approx 8.485,\\quad y\\approx 8.485,\\quad z\\approx 27.$$\n\nThere $x + z = "
    assert _failed(own + "45.5$.") and not _failed(own + "35.485$.")


# 4. Labels on a dark figure ---------------------------------------------------------------------------------------

def _harness_functions() -> dict:
    """The two functions of the sandbox harness, which is a script that runs in a process of its own."""
    import sys

    import matplotlib.colors  # noqa: F401

    text = (Path(__file__).parents[1] / "tribos" / "agentic" / "sandbox" / "runner.py").read_text(encoding="utf-8")
    code = re.search(r"^def _brightness\(.*?(?=^def _figures\()", text, re.S | re.M)
    assert code
    scope = {"_sys": sys}
    exec(compile(code[0], "harness", "exec"), scope)  # noqa: S102 - our own source
    return scope


def _figure(page: str, three: bool = False):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if three:
        import mpl_toolkits.mplot3d  # noqa: F401
    fig = Figure(facecolor=page)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(projection="3d" if three else None)
    ax.set_facecolor(page)
    ax.plot([0, 1], [0, 1], *([[0, 1]] if three else []), label="run")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="Title")
    return fig, ax


@pytest.mark.parametrize("three", [False, True])
def test_labels_on_a_dark_figure_are_light(three):
    harness = _harness_functions()
    fig, ax = _figure("#0c151d", three)
    harness["_readable"](fig)
    fig.canvas.draw()
    for item in (ax.title, ax.xaxis.label, ax.yaxis.label, ax.xaxis.get_ticklabels()[0], ax.yaxis.get_ticklabels()[0]):
        assert harness["_brightness"](item.get_color()) > 0.7
    if not three:
        assert harness["_brightness"](ax.spines["left"].get_edgecolor()) > 0.7


def test_colours_that_can_be_read_stay():
    from matplotlib.colors import to_hex

    harness = _harness_functions()
    fig, ax = _figure("white")
    ax.tick_params(colors="tab:red")
    legend = ax.legend()
    harness["_readable"](fig)
    assert to_hex(ax.title.get_color()) == "#000000" and to_hex(ax.xaxis.get_ticklabels()[0].get_color()) == "#d62728"
    assert to_hex(legend.get_texts()[0].get_color()) == "#000000"
    fig, ax = _figure("#0c151d")
    ax.xaxis.label.set_color("tab:orange")
    legend = ax.legend()  # its own white box: black words stay black
    harness["_readable"](fig)
    assert to_hex(ax.xaxis.label.get_color()) == "#ff7f0e" and to_hex(legend.get_texts()[0].get_color()) == "#000000"


# 5. The orbit of a fast or chaotic run ----------------------------------------------------------------------------

def _run(**more):
    from tribos.dynamis.engine import dynamis_simulate_ode

    return dynamis_simulate_ode(**{"rhs": {"x": "10*(y-x)", "y": "x*(28-z)-y", "z": "x*y-8*z/3"},
                                   "initial_state": {"x": 1.0, "y": 1.0, "z": 1.0}, "t_span": (0.0, 20.0), "num_points": 100, "method": "auto", **more})


def test_a_coarse_orbit_is_drawn_from_more_points_of_the_same_run():
    from tribos.agents.orchestration.simulation_figures import finer

    run = _run()
    fine = finer(run)
    assert len(fine["t"]) > 10 * len(run["t"]) and fine["t"][-1] == run["t"][-1]
    every = (len(fine["t"]) - 1) // (len(run["t"]) - 1)
    for name, values in run["trajectories"].items():
        assert np.allclose(fine["trajectories"][name][::every], values, atol=1e-3 * np.ptp(values))


def test_a_smooth_run_and_a_run_with_fixed_steps_are_drawn_as_they_are():
    from tribos.agents.orchestration.simulation_figures import finer

    smooth = _run(rhs={"x": "-x"}, initial_state={"x": 1.0}, t_span=(0.0, 5.0))
    steps = _run(method="RK4", step_size=0.05, t_span=(0.0, 5.0))
    costly = _run()
    costly["solver"]["function_evaluations"] = 10**6
    for run in (smooth, steps, costly):
        assert finer(run) is run


def test_the_app_asks_for_as_many_points_as_the_api_gives():
    from tribos.dynamis.limits import MAX_NUM_POINTS

    service = (Path(__file__).parents[1] / "web" / "src" / "services" / "simulateService.ts").read_text(encoding="utf-8")
    assert f"EXPLORE_POINTS = {MAX_NUM_POINTS};" in service


# 6. A solver that is not on this computer --------------------------------------------------------------------------

@pytest.mark.parametrize("question, python_ran, settled", [
    ("A plate with a hole is pulled with 100 MPa. Give the largest stress.", True, True),
    ("A plate with a hole is pulled with 100 MPa. Give the largest stress.", False, False),
    ("Give the largest stress and check it with a finite element model.", True, False),
    ("Simulate the plate with a hole and give the largest stress.", True, False),
])
def test_a_second_look_that_nobody_asked_for_leaves_no_gap(question, python_ran, settled):
    from tribos.agents.authoritative_orchestrator import AuthoritativeOrchestrator
    from tribos.agents.orchestration.codeact_stage import settle_failed_steps
    from tribos.tools.registry import ToolResult

    results = {"agent.gaps.3.calcula": ToolResult(tool_name="calcula_run_python", success=python_ran, data={"stdout": "300.0"}),
               "agent.gaps.7.continuum": ToolResult(tool_name="continuum_run_fea", success=False, data={}, metadata={"status": "solver_unavailable"},
                                                    error="solver_unavailable: podman is installed but not running"),
               "agent.gaps.8.papersearch": ToolResult(tool_name="archivon_literature_synthesis", success=True, data={"n": 1})}
    settle_failed_steps(SimpleNamespace(query=question, execution_artifacts={}, agent_state=None, tool_results=results))
    outcome = AuthoritativeOrchestrator._task_outcome(SimpleNamespace(), None, results, None, True)
    assert (outcome.task_status == "completed") == settled
    assert bool(outcome.unresolved_failures) != settled


def test_a_solver_that_ran_and_failed_stays_a_gap():
    from tribos.agents.orchestration.codeact_stage import settle_failed_steps

    failed = SimpleNamespace(tool_name="continuum_run_fea", success=False, metadata={"status": "diverged"})
    results = {"calcula": SimpleNamespace(tool_name="calcula_run_python", success=True, metadata={}), "fea": failed}
    settle_failed_steps(SimpleNamespace(query="Give the largest stress.", execution_artifacts={}, agent_state=None, tool_results=results))
    assert "recovered_by" not in failed.metadata


# 7. A named system with another equation, start or constant ---------------------------------------------------------

VDP = "Simulate the van der Pol oscillator "


@pytest.mark.parametrize("question", [
    VDP + "x'' − 8(1 − x²)x' + x = 0 from x(0) = 2, x'(0) = 0 up to t = 60.",
    VDP + "d²x/dt² − 5(1 − x²)dx/dt + x = 0 with x(0) = 1, x'(0) = 0 up to t = 30.",
    "Simulate the Lorenz system with F = 8 up to t = 10.",
])
def test_the_usual_equations_do_not_stand_in_for_others(question):
    from tribos.writer.system_facts import parse_system

    assert parse_system(question) is None


@pytest.mark.parametrize("question, rate, start", [
    (VDP + "with μ = 5, x(0) = 2, x'(0) = 1 up to t = 60.", ("y", "5.0*y*(1 - x**2) - x"), {"x": 2.0, "y": 1.0}),
    (VDP + "for mu = 3 from (1, 0) for 40 s.", ("y", "3.0*y*(1 - x**2) - x"), {"x": 1.0, "y": 0.0}),
    ("Simulate the Lorenz system with r = 99 starting at (0, 1, 1.05) up to t = 40.", ("y", "x*(99.0 - z) - y"), {"x": 0.0, "y": 1.0, "z": 1.05}),
    (LORENZ + "from (1, 2, 3) up to t = 60.", ("y", "x*(28 - z) - y"), {"x": 1.0, "y": 2.0, "z": 3.0}),
])
def test_a_named_system_takes_the_constants_and_the_start_of_the_question(question, rate, start):
    import sympy as sp

    from tribos.writer.system_facts import parse_system

    system = parse_system(question)
    x, y, z = sp.symbols("x y z")
    assert system["init"] == start
    assert sp.expand(system["rhs"][rate[0]] - eval(rate[1], {"x": x, "y": y, "z": z})) == 0


@pytest.mark.parametrize("answer, missing", [
    ("### 2. Period\n\nNo period value was produced for the requested $\\mu=8$ oscillator.", True),
    ("The period could not be determined from this run.", True),
    ("### 2. Period\n\nThe period was not computed symbolically. Its numerical value is\n\n$$T = 14.38$$", False),
    ("### 2. Period\n\nThe period is 14.38. A closed form of the period is not available.", False),
])
def test_a_value_that_the_answer_only_names_is_missing(answer, missing):
    items = assess("Simulate x'' + x = 0 from (1, 0). Give the period.", answer)
    assert [i["status"] == "missing" for i in items if i["item"] == "period"] == [missing]


# 8. A system that code integrates directly --------------------------------------------------------------------------

def _facts(question: str) -> dict:
    from tribos.writer.system_facts import compute_system_facts

    return compute_system_facts(question)


def test_the_end_of_a_chaotic_run_carries_no_seal():
    from tribos.writer.genui import build_answer_ui

    facts = _facts(LORENZ + "from (1, 1, 1) up to t = 40.")
    assert facts["end_is_open"] and 15 < facts["agree_until"] < 30
    assert "same curve up to t = 2" in facts["checks"][0]["name"] and "they differ by" in facts["checks"][0]["name"]
    stats = build_answer_ui(facts)["blocks"][0]
    ends = [i for i in stats["items"] if i["label"].endswith("(40)")]
    assert len(ends) == 3 and not any(i["verified"] for i in ends) and all(len(i["value"].lstrip("-")) <= 5 for i in ends)


def test_a_run_that_the_methods_share_keeps_its_digits_and_its_seal():
    from tribos.writer.genui import build_answer_ui

    facts = _facts("Simulate the Lorenz system with rho = 10 up to t = 30.")
    assert not facts["chaotic"] and not facts["end_is_open"]
    assert build_answer_ui(facts)["blocks"][0]["items"][0] == {"label": "x(30)", "value": facts["parameters"][0]["value"], "unit": "", "exact_latex": "", "verified": True}


@pytest.mark.asyncio
async def test_its_orbit_is_a_smooth_figure_and_its_points_are_not_stored(monkeypatch):
    from tribos.agents.orchestration import presentation, simulation_figures

    facts = _facts(LORENZ + "from (1, 1, 1) up to t = 40.")

    async def computed(module, question, deadline):
        return facts

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(presentation, "_computed", computed)
    monkeypatch.setattr(presentation, "option_stereo", nothing)
    sent = []

    async def send(event):
        sent.append(event)

    run = SimpleNamespace(query=LORENZ, clean_query=LORENZ, resolved_query=LORENZ, ctx=SimpleNamespace(scope="research", clean_query=LORENZ), tool_results={},
                          execution_artifacts={}, send=send, emit=nothing, scope_notes=[], stated_run=None, answer_outline=[])
    await presentation.compute_results(run)
    assert "figure_run" not in run.execution_artifacts["computed_results"]
    path = np.array(list(run.stated_run["trajectories"].values()))
    steps = np.diff(path / np.ptp(path, axis=1)[:, None], axis=1)
    cosine = (steps[:, 1:] * steps[:, :-1]).sum(axis=0) / np.linalg.norm(steps[:, 1:], axis=0) / np.linalg.norm(steps[:, :-1], axis=0)
    assert np.quantile(np.arccos(np.clip(cosine, -1, 1)), 0.9) < 0.12
    await simulation_figures.run_simulation_figures(run)
    assert [f["name"] for f in run.execution_artifacts["plot"]["figures"]][-1] == "orbit.png"
    kinds = [(b["type"], bool(b.get("parametric"))) for b in sent[-1]["ui"]["blocks"]]
    assert ("chart", False) in kinds and ("chart", True) not in kinds


def test_a_part_that_code_simulated_was_run():
    from tribos.agents.task_plan import close_plan

    plan = [{"id": "step-1", "kind": "simulate", "title": "Simulate the Lorenz system", "tool": "", "status": "planned"}]
    assert close_plan(plan, {"computed_results": {"kind": "dynamical_system"}}, "x")[0]["status"] == "done"
    assert close_plan(plan, {"computed_results": {"kind": "polynomial_roots"}}, "x")[0]["status"] == "not_run"


def test_the_largest_value_of_a_run_is_not_its_steady_peak():
    from tribos.agents.orchestration.simulation_figures import measured

    run = _facts(VDP + "with mu = 5, x(0) = 2, x'(0) = 1 up to t = 60.")["figure_run"]
    line = measured(run).split("\n")[0]
    assert "steady peak = 2.0215" in line and "period = 11.612" in line
    assert "largest value of the run = 2.0465 at t = 0.138" in line  # 2.046465 at 0.13828: Radau at rtol 1e-10 with an event at x' = 0


def test_the_plan_does_not_name_tools_to_the_writer():
    from tribos.agents.task_plan import build_task_plan, writer_note

    note = writer_note(build_task_plan(LORENZ + "from (1, 1, 1) up to t = 60. Give the fixed points and say whether they are stable."))
    assert "1. Simulate the Lorenz system" in note and "SymPy" not in note and "SciPy" not in note
