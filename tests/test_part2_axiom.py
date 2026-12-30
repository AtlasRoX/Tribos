"""Symbolic mathematics: the question is read whole, a check is a check, and a call that hangs is ended at its time limit."""

from __future__ import annotations

import asyncio
import math
import threading
import time

import numpy as np
import pytest
import sympy as sp
from pydantic import BaseModel

from tribos.axiom import worker
from tribos.axiom.agent import HybridPolicy, MathAgentConfig, solve_math_problem
from tribos.axiom.analysis import axiom_inequality, axiom_tangent
from tribos.axiom.definitions import in_domain
from tribos.axiom.engine import axiom_calculus, axiom_solve, axiom_verify_identity, safe_parse_expr
from tribos.axiom.problem import parse_problem
from tribos.axiom.verifier import verify
from tribos.tools import registry as registry_module
from tribos.tools.registry import AdapterType, ErrorType, ToolRegistry, ToolUniverseEntry

x = sp.Symbol("x")


def _solved(question: str):
    cfg = MathAgentConfig()
    return asyncio.run(solve_math_problem(question, policy=HybridPolicy(None, cfg), config=cfg))


def _value(text: str) -> float:
    return float(sp.N(safe_parse_expr(text)))


# --- the point of a limit, a series and a tangent -------------------------------------------------------------------

POINTS = {"pi/2": math.pi / 2, "pi/4": math.pi / 4, "2*pi": 2 * math.pi, "-1/2": -0.5, "sqrt(2)": math.sqrt(2), "1e-3": 1e-3,
          "3": 3.0, "0.5": 0.5, "2π": 2 * math.pi, "3 pi / 2": 1.5 * math.pi, "-pi": -math.pi}
SENTENCES = {
    "limit": ["Find the limit of sin(x)/x as x -> {}", "What is the limit of x^2 as x approaches {}?"],
    "series": ["Taylor series of cos(x) about {}, order 3", "Expand sin(x) about x = {} up to order 3"],
    "tangent": ["Find the tangent line to y = sin(x) at x = {}", "Find the derivative of x^2 at x = {}"],
}


@pytest.mark.parametrize("kind", SENTENCES)
@pytest.mark.parametrize("point", POINTS)
def test_the_point_is_read_whole(kind, point):
    for sentence in SENTENCES[kind]:
        spec = parse_problem(sentence.format(point))
        assert (spec.kind, spec.unaccounted) == (kind, []), sentence
        assert _value(spec.point) == pytest.approx(POINTS[point], rel=1e-12), sentence
        assert safe_parse_expr(spec.expression).free_symbols == {x}, sentence


@pytest.mark.parametrize("text", [r"$\lim_{x \to \pi/2} \sin x$", r"Compute \lim_{x \to \frac{\pi}{2}} \sin(x)", "lim x->pi/2 sin(x)"])
def test_the_point_of_a_written_limit(text):
    spec = parse_problem(text)
    assert _value(spec.point) == pytest.approx(math.pi / 2) and str(safe_parse_expr(spec.expression)) == "sin(x)"


@pytest.mark.parametrize(("text", "point"), [
    ("limit of |x|/x as x -> 0+", "0+"), ("limit of |x|/x as x -> 0 from the left", "0-"), (r"\lim_{x\to 0^{-}} \frac{|x|}{x}", "0-"),
    ("limit of 1/(x+1) as x -> -1 from the right", "-1+"), ("lim x->0 sin(x)/x", "0"), ("limit as x approaches infinity of (1+1/x)^x", "oo"),
])
def test_the_side_and_the_plain_points_stay(text, point):
    assert parse_problem(text).point == point


@pytest.mark.parametrize("text", ["limit of sin(x) as x -> 45 degrees", "limit of x^2 as x -> 2 * y", "Taylor series of cos(x) about the point pi/"])
def test_a_point_that_cannot_be_read_is_no_answer(text):
    assert _solved(text).status in ("failed", "unverified")


@pytest.mark.parametrize(("question", "value"), [
    ("Find the limit of sin(x)/x as x -> pi/2", 2 / math.pi),
    ("limit of cos(x)/(x-pi/2) as x -> pi/2", -1),
    ("Find the limit of (x^2-1/4)/(x-1/2) as x -> 1/2", 1),
    ("derivative of sin(x) at x = 2*pi", 1),
    ("Evaluate sin(x) at x = pi/2", 1),
])
def test_the_answer_at_such_a_point(question, value):
    run = _solved(question)
    assert run.status == "verified"
    assert _value(run.answer["text"].split(":")[-1]) == pytest.approx(value)


def test_ranges_with_constants():
    spec = parse_problem("Find the maximum of sin(x) for 0 <= x <= 2*pi")
    assert (spec.kind, _value(spec.lower)) == ("optimize", 0) and _value(spec.upper) == pytest.approx(2 * math.pi)
    assert _solved("Solve sin(x) = 0 for 0 <= x <= 2*pi").answer["text"] == "x = 0; x = pi; x = 2*pi"
    assert _solved("Solve x^2 = 2 for 0 <= x <= 2").answer["text"] == "x = sqrt(2)"
    found = _solved("Solve cos(x) = x for x in [0, pi]")  # no closed form: "no solutions" was the answer
    assert found.status == "partially_verified" and found.answer["text"].startswith("x = 0.739085")


def test_a_value_lies_in_a_stated_interval_or_not():
    assert in_domain(sp.sqrt(2), "[0, 2]") is True and in_domain(-sp.sqrt(2), "[0, 2]") is False
    assert in_domain(2 * sp.pi, "[0, 2*pi)") is False and in_domain(sp.N(2 * sp.pi), "[0, 2*pi]") is True


# --- names of functions and superscripts ------------------------------------------------------------------------------


def test_common_functions_are_functions():
    assert axiom_solve("log10(x)=2", "x")["solutions"] == [{"x": "100"}]
    assert axiom_solve("log2(x)=5", "x")["solutions"] == [{"x": "32"}]
    at = 0.7
    for text, value in {"sech(x)": 1 / math.cosh(at), "csch(x)": 1 / math.sinh(at), "sinc(x)": math.sin(at) / at, "lg(x)": math.log10(at),
                        "log_2(x)": math.log2(at), "arcsinh(x)": math.asinh(at), "sin^2(x)": math.sin(at) ** 2, "heaviside(x)": 1}.items():
        f = safe_parse_expr(text)
        assert float(f.subs(x, at)) == pytest.approx(value), text
        assert np.allclose(sp.lambdify(x, f, "numpy")(np.array([at, at])), value), text


def test_superscripts_are_powers():
    assert safe_parse_expr("x²") == x**2 and safe_parse_expr("x³+2x") == x**3 + 2 * x and safe_parse_expr("x⁻¹") == 1 / x
    assert axiom_calculus("x²", "diff")["result"] == "2*x"
    assert axiom_calculus("x²", "integrate", lower="0", upper="3")["result"] == "9"


@pytest.mark.parametrize("text", ["foo(x)+1", "log7(x)", "besselJ(0,x)", "arcfoo(x)", "J0(x)", "sin^-1(x)"])
def test_an_unknown_function_is_said_and_not_multiplied(text):
    with pytest.raises(ValueError):
        safe_parse_expr(text)


@pytest.mark.parametrize("text", ["omega*(t-1)", "alpha*(1-x)", "I_s*(1+a)", "rho0*(1+a)", "mg*(h+1)", "x*(y+1)"])
def test_products_with_a_bracket_stay_products(text):
    assert safe_parse_expr(text.replace("*", "")) == safe_parse_expr(text)


# --- identities -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("lhs", "rhs"), [
    ("6.674e-11*m1*m2/r^2", "6.674e-11*m1*m2/r"), ("1e-9*x", "2e-9*x"), ("6.62607015e-34*f", "6.6e-34*f"), ("x+1e-9", "x"), ("1+1e-20", "1"),
    ("exp(pi*sqrt(163))", "262537412640768744"), ("sqrt(2)", "1.4142"), ("sqrt(x^2)", "x"),
])
def test_a_small_difference_is_a_difference(lhs, rhs):
    assert axiom_verify_identity(lhs, rhs)["equivalent"] is False


@pytest.mark.parametrize(("lhs", "rhs"), [
    ("sech(x)^2+tanh(x)^2", "1"), ("asinh(x)", "log(x+sqrt(x^2+1))"), ("0.1+0.2", "0.3"), ("1.5*x", "3*x/2"), ("tan(x/2)", "sin(x)/(1+cos(x))"),
    ("1e-34*(a+b)^2", "1e-34*a^2+2e-34*a*b+1e-34*b^2"), ("sqrt(2)", "1.41421356237310"), ("gamma(x+1)", "x*gamma(x)"),
])
def test_a_true_identity_stays_true(lhs, rhs):
    assert axiom_verify_identity(lhs, rhs)["equivalent"] is True


def test_the_agent_refutes_a_law_with_a_small_constant():
    run = _solved("Prove that 6.674e-11/r^2 = 6.674e-11/r")
    assert run.status == "verified" and "NOT an identity" in run.answer["text"]


def test_a_wrong_antiderivative_with_a_small_constant_does_not_pass():
    question = "Find the integral of 6.6e-34*sin(x) dx"
    spec = parse_problem(question)
    args = {"expression": "6.6e-34*sin(x)", "operation": "integrate", "variable": "x"}
    good = axiom_calculus(**args)
    assert good["verified"] and verify(spec, "axiom_calculus", args, good).status == "verified"
    assert verify(spec, "axiom_calculus", args, {**good, "result": "6.6e-34*cos(x)"}).status == "refuted"


# --- inequalities -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("inequality", "words"), [
    ("x^2+1>0", "all real x"), ("x^2<0", "no real solution"), ("x^2+4<=0", "no real solution"), ("(x-1)^2>=0", "all real x"),
    ("exp(x)>0", "all real x"), ("abs(x)>-1", "all real x"), ("x>x+1", "no real solution"), ("x+1>x", "all real x"),
])
def test_always_and_never(inequality, words):
    data = axiom_inequality(inequality)
    assert data["verified"] is True and data["result"] == words
    assert _solved(f"Solve {inequality}").answer["text"] == words


def test_always_where_it_has_a_value():
    assert axiom_inequality("sqrt(x)>-1")["solution_set"] == "Interval(0, oo)"
    assert _solved("Solve x^2 - 4 > 0").answer["text"] == "(-oo, -2) ∪ (2, oo)"


@pytest.mark.parametrize("text", ["Solve 3x + y < 2", "Solve x^2 + y^2 < 1", "Solve 3x - y < 2", "Is 3 > 2?", "sqrt(x) + y > z", "Find the roots of x^2 - 4 for x > 0"])
def test_an_inequality_that_cannot_be_read_is_not_cut_to_one_that_can(text):
    assert _solved(text).status in ("failed", "unverified")


# --- corners ----------------------------------------------------------------------------------------------------------


def test_a_corner_has_two_slopes_and_no_tangent():
    data = axiom_tangent("abs(x)", "0")
    assert data["slope"] is None and data["tangent_line"] is None and data["one_sided_slopes"] == {"left": "-1", "right": "1"}
    for question in ("Find the derivative of |x| at x = 0", "Find the tangent line to y = |x - 1| at x = 1"):
        run = _solved(question)
        assert run.status == "verified" and "corner" in run.answer["text"] and "-1 on the left and 1 on the right" in run.answer["text"]


def test_a_smooth_point_is_no_corner():
    assert (axiom_tangent("x*abs(x)", "0")["slope"], axiom_tangent("abs(x)", "1")["slope"]) == ("0", "1")
    assert axiom_tangent("x*abs(x)", "0")["verified"] is True
    assert "corner" not in str(axiom_tangent("sqrt(x)", "1"))
    try:
        edge = axiom_tangent("sqrt(x)", "0")  # one side only, and no finite slope
    except ValueError:
        return
    assert "one_sided_slopes" not in edge and edge["verified"] is not True


# --- limits with factorials ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("expression", "limit"), [
    ("n!/n^n", "0"), ("n!^(1/n)/n", "exp(-1)"), ("binomial(2*n,n)*sqrt(n)/4^n", "1/sqrt(pi)"), ("n!/2^n", "oo"), ("(n+1)!/(n*n!)", "1"),
    ("binomial(n,3)/n^3", "1/6"),
])
def test_limits_with_factorials_do_not_freeze(expression, limit):
    began = time.perf_counter()
    data = axiom_calculus(expression, "limit", variable="n", point="oo")
    assert time.perf_counter() - began < 5
    assert data["verified"] is True and sp.simplify(safe_parse_expr(data["result"]) - safe_parse_expr(limit)) in (0, sp.nan)


def test_slow_growth_is_growth_and_a_wrong_limit_fails():
    from tribos.axiom.engine import _check_limit

    assert axiom_calculus("log(x)", "limit", point="0+")["verified"] is True
    assert _check_limit(sp.atan(x), x, sp.oo, "+-", sp.oo) is False
    assert _check_limit((-1) ** x * sp.factorial(x), x, sp.oo, "+-", sp.oo) is False  # -oo at the odd numbers
    assert _check_limit((-1) ** x / x, x, sp.oo, "+-", sp.Integer(0)) is True
    assert _check_limit(sp.factorial(x) / x**x, x, sp.oo, "+-", sp.Integer(1)) is False
    assert _check_limit(sp.Float("6.6e-34") * sp.sin(x) / x, x, sp.Integer(0), "+-", sp.Integer(0)) is False


# --- a call that hangs --------------------------------------------------------------------------------------------------


class _Nothing(BaseModel):
    number: int = 0


def _registry(*tools: tuple[str, object, float]) -> ToolRegistry:
    registry = ToolRegistry()
    for name, run, seconds in tools:
        registry.register(ToolUniverseEntry(name=name, description=name, domain="axiom", adapter_type=AdapterType.LOCAL_COMPUTE,
                                            input_schema=_Nothing, timeout_seconds=seconds, is_async=False), executor=run)
    return registry


def test_four_tools_that_never_end_leave_places_for_the_next(monkeypatch):
    monkeypatch.setattr(registry_module, "_NATIVE_CALLS", registry_module._NativeCalls(4))
    end = threading.Event()
    registry = _registry(("hangs", lambda **_: end.wait(60), 1.0), ("trivial", lambda **_: {"value": 1}, 2.0))

    async def scenario():
        stuck = await asyncio.gather(*(registry.execute("hangs", number=i) for i in range(4)))
        return stuck, await registry.execute("trivial")

    try:
        stuck, after = asyncio.run(scenario())
    finally:
        end.set()
    assert [r.error_type for r in stuck] == [ErrorType.TIMEOUT] * 4
    assert after.success and after.data == {"value": 1}


def test_a_cancelled_call_gives_its_place_back_and_a_waiting_one_never_runs(monkeypatch):
    calls = registry_module._NativeCalls(1)
    monkeypatch.setattr(registry_module, "_NATIVE_CALLS", calls)
    end, ran = threading.Event(), []
    registry = _registry(("hangs", lambda **_: end.wait(60), 30.0), ("trivial", lambda **_: ran.append(1) or {"value": 1}, 0.3))

    async def scenario():
        task = asyncio.create_task(registry.execute("hangs"))
        await asyncio.sleep(0.1)
        waiting = await registry.execute("trivial")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return waiting, await registry.execute("trivial")

    try:
        waiting, after = asyncio.run(scenario())
        assert waiting.error_type == ErrorType.TIMEOUT and "did not start" in waiting.error
        assert after.success and ran == [1]
    finally:
        end.set()
    for _ in range(200):
        if calls._free == 1 and calls._given_up == 0:
            break
        time.sleep(0.01)
    assert (calls._free, calls._given_up) == (1, 0)


def test_the_number_of_threads_left_behind_is_bounded():
    calls = registry_module._NativeCalls(1)
    calls.MAX_GIVEN_UP = 2
    end = threading.Event()
    try:
        for _ in range(2):
            assert calls.give_up(calls.submit(lambda: end.wait(60))) is True
        last = calls.submit(lambda: end.wait(60))
        assert calls.give_up(last) is True and calls._free == 0
        assert calls.give_up(calls.submit(lambda: 1)) is False
    finally:
        end.set()


def test_a_symbolic_call_is_ended_at_its_limit_and_the_loop_goes_on():
    """These integrals hold a processor for minutes. They ran in threads that nothing could stop."""
    from tribos.extensions.axiom import register_tools

    registry = ToolRegistry()
    register_tools(registry)
    registry._tools["axiom_calculus"].timeout_seconds = 1.5

    async def scenario():
        await registry.execute("axiom_simplify", expression="x+x")  # the process has loaded its libraries
        gaps, last = [], time.perf_counter()

        async def heartbeat():
            nonlocal last
            while True:
                await asyncio.sleep(0.02)
                now = time.perf_counter()
                gaps.append(now - last)
                last = now

        beat = asyncio.create_task(heartbeat())
        slow = await asyncio.gather(*(registry.execute("axiom_calculus", operation="integrate", variable="x",
                                                       expression=f"sin(x^{k})*exp(cos(x))*log(x+{k})/(x^3+x+1)") for k in range(3, 7)))
        beat.cancel()
        return slow, gaps, await registry.execute("axiom_simplify", expression="sin(x)^2+cos(x)^2")

    slow, gaps, after = asyncio.run(scenario())
    assert [r.error_type for r in slow] == [ErrorType.TIMEOUT] * 4
    assert max(gaps) < 1.0  # an exact factorial(10**9) held the interpreter for its whole duration
    assert after.success and after.data["simplified"] == "1"


def test_the_worker_answers_as_the_functions_do():
    """Every tool of the registry has its function in the worker; results and errors come back as they were."""
    from tribos.extensions.axiom import register_tools

    registry = ToolRegistry()
    register_tools(registry)
    own = {"axiom_solve_problem", "axiom_sagemath", "calcula_run_sagemath", "calcula_cross_validate"}
    assert set(registry._tools) - own == set(worker.TOOLS)

    async def scenario():
        good = await registry.execute("axiom_solve", equations="x^2 = 4", variables="x")
        bad = await registry.execute("axiom_simplify", expression="foo(x)")
        spec = parse_problem("Solve x^2 = 4")
        wrong = await worker.run_verify(spec, "axiom_solve", {"equations": "x^2 = 4", "variables": "x"}, {**good.data, "solutions": [{"x": "3"}]}, 60)
        with pytest.raises(worker.WorkerFailure, match="KeyError"):
            await worker.run_tool("no_such_tool", {}, 60)
        return good, bad, wrong

    good, bad, wrong = asyncio.run(scenario())
    assert good.data == axiom_solve("x^2 = 4", "x") and good.metadata["verified"] is True and good.canonical_ids
    assert bad.error_type == ErrorType.VALIDATION_ERROR and "Unknown function foo" in bad.error
    assert wrong.status == "refuted" and any(c.passed is False for c in wrong.checks)
