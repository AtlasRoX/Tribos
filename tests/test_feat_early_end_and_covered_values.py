"""A solver run that stops at an event says so to the model, and the checks judge only what the runs cover (live tank run of
2026-12-27: the level at the event was reported as the level at 3600 s, and right values were marked as wrong)."""

import asyncio

import pytest

from tribos.agentic.codeact import SYSTEM, solve
from tribos.agentic.sandbox.gateway import execute
from tribos.agentic.sandbox.session import PythonSession
from tribos.agents.stem_evidence import render_calcula, render_codeact
from tribos.harness.second_run import session_second_run
from tribos.tools.registry import ToolResult
from tribos.verify.math_claims import audit_answer
from tribos.verify.run_equations import other_equations
from tribos.verify.units_audit import audit_units
from tribos.verify.verifier import TribosVerifier

DECAY = """
from scipy.integrate import solve_ivp
def half(t, y): return y[0] - 0.5
half.terminal = {terminal}
sol = solve_ivp(lambda t, y: -y, (0, 5), [1.0], events=half, rtol=1e-9, atol=1e-11)
print(sol.y[0, -1])
"""


def test_a_run_that_stops_at_an_event_is_noted_beside_the_output():
    report = execute(DECAY.format(terminal=True))
    assert report["status"] == "ok" and float(report["stdout"]) == pytest.approx(0.5)
    [note] = report["notes"]
    assert "stopped at t = 0.6931" in note["text"] and "not at t = 5" in note["text"] and "terminal event" in note["text"]


def test_a_run_to_the_end_of_its_span_has_no_note():
    report = execute(DECAY.format(terminal=False))
    assert report["status"] == "ok" and report["notes"] == []


def test_a_failed_run_is_noted_and_a_loop_gives_one_note():
    report = execute("import scipy.integrate as si\n"
                     "for _ in range(5):\n    sol = si.solve_ivp(lambda t, y: y**2, (0, 5), [1.0])\nprint(sol.status)")
    assert report["stdout"].strip() == "-1" and len(report["notes"]) == 1
    assert "failed before t = 5" in report["notes"][0]["text"]


def test_a_note_belongs_to_the_cell_that_made_the_call():
    session = PythonSession()
    first = session.run(DECAY.format(terminal=True))
    second = session.run("print(sol.t[-1])")
    third = session.run("again = solve_ivp(lambda t, y: -y, (0, 7), [1.0], events=half)")
    assert len(first.notes) == 1 and second.notes == [] and "notes" not in second.to_dict()
    assert len(third.notes) == 1 and "not at t = 7" in third.notes[0]
    assert "__TRIBOS" not in first.stdout and first.stdout.count("\n") == 0


def test_the_model_reads_the_note_with_the_output_and_the_writer_too():
    seen = []

    async def ask(_system, messages):
        seen.append(messages[-1][1])
        return "FINAL ANSWER: 0.5" if len(seen) > 1 else f"```python{DECAY.format(terminal=True)}```"

    data = asyncio.run(solve("How much is left after 5 s?", ask))
    assert "Note on block 1: solve_ivp stopped at t = 0.6931" in seen[1] and "terminal = True" in SYSTEM
    evidence = "\n".join(render_codeact(ToolResult(success=True, tool_name="codeact", data=data)))
    assert '<note from="sandbox">solve_ivp stopped at t = 0.6931' in evidence
    assert "the note is right" in evidence and "checked again" in evidence
    calcula = "\n".join(render_calcula(ToolResult(success=True, tool_name="calcula_run_python", data={"stdout": "0.5", "notes": ["it <stopped>"]})))
    assert '<note from="sandbox">it &lt;stopped&gt;</note>' in calcula


def test_the_second_run_still_compares_what_was_printed():
    session = PythonSession()
    session.run(DECAY.format(terminal=False).replace("1e-9", "1e-10"))
    cells = [c.to_dict() for c in session.history]
    printed = cells[0]["stdout"].strip()
    assert session_second_run(cells, f"FINAL ANSWER: {printed}")["agrees"] is True


# -- The values the answer gives, against the runs ---------------------------------------------------------------------------
QUERY = "A tank starts at a level of 0.40 m. The feed stops at t = 3600 s. When has the level fallen to 0.30 m?"
RUN = {"d": ToolResult(success=True, tool_name="dynamis_simulate_ode", data={
    "summary": {"h": {"initial": 0.4, "final": 1.49932, "min": 0.4, "max": 1.49932, "mean": 1.2077},
                "T": {"initial": 20.0, "final": 26.7411, "min": 20.0, "max": 26.7411, "mean": 26.28}},
    "t_span": [0.0, 3600.0], "units": {"t": "s", "h": "m", "T": "degC"}})}


def _judged(text, query=QUERY):
    return TribosVerifier()._check_simulation_values(text, RUN, [], [], [], query)


@pytest.mark.parametrize("text", [
    r"the temperature at $h=0.30$ m, which barely changes",
    "The drain ends when h = 0.30 m.",
    r"$\int_0^{3600} UA\,[T(t)-20]\,dt$",
    r"starting from $h=1.49932$ m, the state at the failure",
    r"$h(4304.07) = 0.30$ m",
])
def test_what_no_run_covers_is_not_judged(text):
    assert _judged(text) == (0, 0)


@pytest.mark.parametrize("text", [
    r"$h(3600)=1.4807\ \text{m}$",  # the level at the event, 3249 s
    r"$h(3600)=0.30\ \text{m}$",
    "The final level is h = 0.30 m.",
    "The level peaks at h = 0.30 m.",
    "At t = 900 s the level is h = 0.25 m.",
    "Initially h = 0.9 m.",
    "| T | -5 |",
    "T = -20",
])
def test_a_wrong_value_is_still_reported(text):
    assert _judged(text) == (0, 1)


def test_a_right_value_at_the_end_of_the_run_is_supported():
    assert _judged(r"$h(3600)=1.4993\ \text{m}$") == (1, 0) and _judged(r"$h(3600)≈ 1.50$ m") == (1, 0)


def test_without_the_question_a_value_outside_the_run_is_reported():
    assert _judged(r"at $h=0.30$ m", query="") == (0, 1)


# -- Rounding that passes through a formula ----------------------------------------------------------------------------------
LEVEL = r"""The steady level follows from $Q_f = C_d A_o \sqrt{2 g h_{ss}}$ with $Q_f = 1.2\times10^{-3}$, $C_d = 0.62$, $A_o = 3.5\times10^{-4}$ and $g = 9.81$:

$$h_{ss} = \frac{1}{2g}\left(\frac{Q_f}{C_d A_o}\right)^2 = \frac{1}{2(9.81)}\left(\frac{1.2\times10^{-3}}{0.62(3.5\times10^{-4})}\right)^2 = %s\ \text{m}.$$"""


def test_a_rounded_value_that_another_formula_uses_holds():
    assert audit_answer(LEVEL % "1.5586").failed == []


@pytest.mark.parametrize("wrong", ["1.5686", "1.6586", "15.586"])
def test_a_wrong_value_there_does_not_hold(wrong):
    assert audit_answer(LEVEL % wrong).failed


SHARE = r"""With $Q = 3.3927$ and $H = 216.00$ the share is $$\frac{Q}{H}\times100\%% = %s\%%.$$"""


@pytest.mark.parametrize("right", ["1.57", "1.571", "1.6"])
def test_a_rounded_percentage_holds(right):
    assert audit_answer(SHARE % right).failed == []


@pytest.mark.parametrize("wrong", ["1.59", "2.57", "157.07", "0.0157"])
def test_a_wrong_percentage_does_not_hold(wrong):
    assert audit_answer(SHARE % wrong).failed


# -- What the live runs of 2026-12-28 showed ---------------------------------------------------------------------------------
def test_the_note_gives_the_state_at_the_end_of_the_span():
    [note] = execute(DECAY.format(terminal=True))["notes"]
    assert "gives y = [0.006737947] at t = 5." in note["text"]


def test_what_the_equations_print_is_not_printed_twice_and_an_undefined_state_is_left_out():
    code = ("import math\nfrom scipy.integrate import solve_ivp\ncalls = []\n"
            "def drain(t, y):\n    if not calls: print('first'); calls.append(1)\n    return [-0.1 * math.sqrt(y[0])]\n"
            "def low(t, y): return y[0] - 0.3\nlow.terminal = True\n"
            "sol = solve_ivp(drain, (0, 500), [1.0], events=low, max_step=0.5)\nprint(sol.t[-1])")
    report = execute(code)
    assert report["status"] == "ok" and report["stdout"].count("first") == 1
    assert "needs a run without the terminal event." in report["notes"][0]["text"] and "y = [" not in report["notes"][0]["text"].split("needs a run")[1]


def _session(replies, max_steps=6):
    seen = []

    async def ask(_system, messages):
        seen.append(messages[-1][1])
        return replies[min(len(seen), len(replies)) - 1]

    return asyncio.run(solve("How much is left after 5 s?", ask, max_steps=max_steps)), seen


STOPPED = f"```python{DECAY.format(terminal=True)}```"


def test_an_open_note_is_asked_about_once_before_the_final_answer():
    data, seen = _session([STOPPED, "FINAL ANSWER: 0.5", "FINAL ANSWER: 0.0067"])
    assert "Block 1 is the last one that ran without an error, and it has this note" in seen[2] and len(seen) == 3
    assert data["final"] == "0.0067" and data["stopped"] == "final answer"


def test_a_corrected_run_is_not_asked_about():
    data, seen = _session([STOPPED, f"```python{DECAY.format(terminal=False)}```", "FINAL ANSWER: 0.0067"])
    assert len(seen) == 3 and data["final"] == "0.0067"


def test_a_note_leaves_steps_for_the_correction():
    failing = "```python\nraise ValueError('x')\n```"
    data, _seen = _session([STOPPED, failing, f"```python{DECAY.format(terminal=False)}```", "FINAL ANSWER: 0.0067"], max_steps=2)
    assert data["final"] == "0.0067" and data["ok_cells"] == 2
    assert _session([failing], max_steps=2)[0]["steps"] == 2


def test_a_value_after_the_end_of_the_run_is_neither_wrong_nor_confirmed():
    assert _judged(r"$h(5000) = 1.45$ m") == (0, 0) and _judged(r"requiring $h(696.1)=0.30$ m") == (0, 0)


FLOW = {"d": ToolResult(success=True, tool_name="dynamis_simulate_ode", data={
    "spec": {"rhs": {"h": "(Qin - Cd*Ao*sqrt(2*g*h))/A"}, "parameters": {"Qin": 0.0012, "Cd": 0.62, "Ao": 0.00035, "g": 9.81, "A": 0.5}},
    "summary": {"h": {"initial": 0.4, "final": 1.49932, "min": 0.4, "max": 1.49932}}, "t_span": [0.0, 3600.0]})}
FILLING = r"The level obeys $$\frac{\mathrm{d}h}{\mathrm{d}t} = \frac{Q_{\text{in}} - C_d A_o\sqrt{2gh}}{A}.$$" + "\n\n"
DRAINING = "### 5. The drain\nWith the feed stopped, $Q_{\\text{in}}=0$ and\n\n" + r"$$\frac{\mathrm{d}h}{\mathrm{d}t} = -\frac{C_d A_o}{A}\sqrt{2gh}.$$"


def test_the_equation_of_a_later_stage_is_no_wrong_equation():
    assert other_equations(FILLING + DRAINING, FLOW) == []


def test_a_wrong_equation_of_the_simulated_stage_is_still_reported():
    assert len(other_equations(FILLING.replace("- C_d", "+ C_d") + DRAINING, FLOW)) == 1


def test_another_moment_is_no_wrong_time():
    question = "At t = 0 the level is 0.40 m. Find the level at t = 3600 s."
    assert audit_units("At $t = 3600$ s the feed stops. The drain takes $t = 704.07$ s.", question)["inconsistent"] == []
    assert audit_units(r"The drain takes $t = 2\ \text{h} = 704\ \text{s}$.", question)["inconsistent"]


STEADY = {"e": ToolResult(success=True, tool_name="dynamis_equilibrium", data={"fixed_point": {"h": 1.5586}, "units": {"h": "m"}})}


def test_a_steady_state_judges_only_values_called_steady():
    def judged(text):
        return TribosVerifier()._check_simulation_values(text, STEADY, [], [], [], QUERY)

    assert judged(r"$h(3600)=1.4993\ \text{m}$") == (0, 0) and judged("The steady-state level is h = 1.5586 m.") == (1, 0)
    assert judged("The steady-state level is h = 1.32 m.") == (0, 1)


# -- What the audit of 2026-12-28 found in this code -------------------------------------------------------------------------
def test_a_note_reaches_the_analyst_as_text_and_as_a_record():
    from tribos.agentic import analyst

    for notes in (["solve_ivp stopped at t = 1"], [{"line": 2, "text": "solve_ivp stopped at t = 1"}]):
        assert "note: solve_ivp stopped at t = 1" in analyst._observation({"status": "ok", "notes": notes})


def test_a_note_is_shown_when_the_script_printed_nothing():
    shown = "\n".join(render_calcula(ToolResult(success=True, tool_name="calcula_run_python", data={"stdout": "", "notes": ["it stopped"]})))
    assert '<note from="sandbox">it stopped</note>' in shown


def test_a_run_backwards_in_time_names_the_event_that_stopped_it():
    code = DECAY.format(terminal=True).replace("(0, 5), [1.0]", "(2, 0), [0.2]")
    [note] = execute(code)["notes"]
    assert "stopped at t = 1.0837" in note["text"] and "at t = 0." in note["text"]


def test_the_run_for_the_note_leaves_the_state_of_the_script_alone():
    code = ("from scipy.integrate import solve_ivp\nimport numpy as np\ncount = 0\nlog = []\nlast = np.zeros(1)\n"
            "def tally(t):\n    global count\n    count += 1\n    log.append(t)\n    last[0] = t\n"
            "def decay(t, y):\n    tally(t)\n    return -y\n"
            "def half(t, y): return y[0] - 0.5\nhalf.terminal = True\n"
            "sol = solve_ivp(decay, (0, 5), [1.0], events=half)\nprint(count == sol.nfev == len(log), last[0] < 3)")
    report = execute(code)
    assert report["stdout"].strip() == "True True" and "gives y = [" in report["notes"][0]["text"]


def test_a_failed_block_is_not_called_the_last_one_that_ran():
    _data, seen = _session([STOPPED, "```python\nraise ValueError('x')\n```", "FINAL ANSWER: 0.5"])
    assert "Block 1 is the last one that ran without an error" in seen[3]


@pytest.mark.parametrize("lead", ["To prevent failure the level obeys", "With $v_i = 0$ the level obeys", "The net force = 0 here. The level obeys"])
def test_other_words_do_not_excuse_a_wrong_equation(lead):
    wrong = FILLING.replace("- C_d", "+ C_d").replace("The level obeys", lead)
    assert len(other_equations(wrong, FLOW)) == 1


def test_a_start_that_is_the_end_is_wrong_when_there_is_one_stage():
    run = {"d": ToolResult(success=True, tool_name="dynamis_simulate_ode", data={
        "summary": {"x": {"initial": 0.4, "final": 0.9, "min": 0.4, "max": 0.9}}, "t_span": [0.0, 10.0], "units": {"x": "m"}})}
    assert TribosVerifier()._check_simulation_values("Initially x = 0.9 m.", run, [], [], [], "How does x grow?") == (0, 1)


def test_a_number_of_the_question_with_another_unit_excuses_nothing():
    assert _judged("At t = 900 s the level is h = 0.25 m.", query="The opening has an area of 0.25 m².") == (0, 1)
    assert _judged("At t = 900 s the level is h = 0.25 m.", query="Case 0.25 of 3.") == (0, 1)


def test_a_long_line_of_spaces_is_judged_at_once():
    import time

    from tribos.verify.verifier import _is_condition

    started = time.perf_counter()
    assert not _is_condition("when " + " " * 200_000 + "!") and _is_condition(r"until the end, when $\ ")
    assert time.perf_counter() - started < 0.05


def test_one_time_in_the_question_is_the_value_of_t():
    assert audit_units("The pump stops after t = 20 s.", "Find the level at t = 10 s.")["inconsistent"]
