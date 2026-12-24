"""Formulas in questions, answers and tool results are read by the allowlist parser, never evaluated as Python.

SymPy's sympify and parse_expr turn text into Python code and run it with the real builtins. Two "computed facts"
modules passed the question's formula to parse_expr, so a question could run code in the server process, outside the
sandbox (audit 2026-12-24, P0-1).
"""

from __future__ import annotations

import ast
import asyncio
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import sympy as sp

REPO = Path(__file__).resolve().parents[1]
MARKER = "code_ran"


def _payloads(folder: Path) -> dict[str, str]:
    """Formulas that would create the folder `folder/code_ran` when evaluated as Python."""
    target = f"{folder.as_posix()}/{MARKER}"
    walk = f'x.subs.__globals__["__builtins__"]["__import__"]("os").mkdir("{target}")'
    return {
        "attribute walk": walk,
        "in a sum": f"x^2+{walk}",
        "direct import": f'__import__("os").mkdir("{target}")',
        "full-width underscores": walk.replace("__globals__", "＿＿globals＿＿"),
    }


CASES = ["attribute walk", "in a sum", "direct import", "full-width underscores"]


def _run_stage(question: str) -> None:
    """The live stage that computes facts from the question before the first draft."""
    from tribos.agents.orchestration import presentation

    async def nothing(*args, **kwargs):
        return None

    run = SimpleNamespace(clean_query=question, resolved_query=question, query=question, answer_outline=None,
                          tool_results={}, execution_artifacts={}, emit=nothing, send=nothing, agent_options={},
                          agent_state=None, run_id="r", user_id="u", synthesis_model="", api_key=None)
    asyncio.run(presentation.compute_results(run))


def _entry_points() -> dict:
    from tribos.agents import deliverables
    from tribos.axiom import certified_critical, correspondence, engine
    from tribos.writer import facts, pde_facts, poly_facts, roots_facts, system_facts

    poly = "Is M(x,y) = {} nonnegative for all real x and y?"
    system = "Simulate x' = y, y' = -x+{} with x(0) = 1, y(0) = 0 until t = 10."
    claims = {"claims": [{"status": "passed", "text": "x = 2", "source_text": "x = 2"}]}
    return {
        "poly_facts": lambda b: poly_facts.compute_poly_facts(poly.format(b)),
        "system_facts": lambda b: system_facts.compute_system_facts(system.format(b)),
        "double pendulum": lambda b: system_facts.compute_system_facts(
            f"Simulate a double pendulum with theta = ({b}, 1) for 1 s"),
        "roots_facts": lambda b: roots_facts.compute_roots_facts(f"Find the real roots of p(x) = x^3+{b} = 0."),
        "ode_facts": lambda b: facts.compute_ode_facts(f"Solve y'' + y = {b}, y(0) = 1, y'(0) = 0."),
        "pde_facts": lambda b: pde_facts.compute_pde_facts(
            f"Solve u_t = u_xx with u(x,0) = {b} on [0,1] by Crank-Nicolson"),
        "critical points": lambda b: certified_critical.extract_problem(
            f"Find all critical points of f(x,y) = x^2+{b} on 0 <= x <= 1, 0 <= y <= 1"),
        "critical point bound": certified_critical._number,
        "deliverables, question": lambda b: deliverables.assess(
            f"Solve {b} = 0 for x", "The roots are x = 2.", math_audit=claims),
        "deliverables, answer": lambda b: deliverables.assess(
            "Solve x^2 - 4 = 0 and give the factorization", f"x = 2, factored: (x - 2)(x + 2) {b}", math_audit=claims),
        "deliverables, formula": deliverables._expression,
        "tool value": correspondence._parse_sympy_value,
        "tool value without a slash": lambda b: correspondence._parse_sympy_value(b.replace("/", "\\\\")),
        "safe_parse_expr": engine.safe_parse_expr,
        "live stage, polynomial": lambda b: _run_stage(poly.format(b)),
        "live stage, system": lambda b: _run_stage(system.format(b)),
    }


@pytest.fixture
def evaluated(monkeypatch) -> list[str]:
    """The strings with the symbol qmark handed to SymPy's own evaluating parser (sympify imports it at each call).
    SymPy also uses it internally, on numbers it printed itself (nsimplify): those pass through."""
    import sympy.parsing.sympy_parser as parser

    seen: list[str] = []
    real = parser.parse_expr

    def record(text, *args, **kwargs):
        if "qmark" in str(text):
            seen.append(str(text))
        return real(text, *args, **kwargs)

    monkeypatch.setattr(parser, "parse_expr", record)
    return seen


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("entry", sorted(_entry_points()))
def test_text_never_runs_as_code(entry, case, tmp_path):
    payload = _payloads(tmp_path)[case]
    try:
        _entry_points()[entry](payload)
    except Exception:  # noqa: BLE001 - refusing the text is fine; running it is not
        pass
    assert not (tmp_path / MARKER).exists()


@pytest.mark.parametrize("entry", sorted(_entry_points()))
def test_no_text_reaches_the_evaluating_parser(entry, evaluated):
    """Also for a harmless formula: the evaluating parser is not used at all, whatever the text says."""
    try:
        _entry_points()[entry]("x^2 + qmark")
    except Exception:  # noqa: BLE001 - some entry points do not read this formula
        pass
    assert evaluated == []


def test_the_payload_does_run_in_the_evaluating_parser(tmp_path):
    """The control: without the allowlist the same text creates the folder, so the tests above can fail."""
    from sympy.parsing.sympy_parser import parse_expr

    try:
        parse_expr(_payloads(tmp_path)["attribute walk"], local_dict={"x": sp.Symbol("x")})
    except Exception:  # noqa: BLE001 - mkdir returns None, which is not an expression
        pass
    assert (tmp_path / MARKER).is_dir()


# -- the same formulas are still read ----------------------------------------------------------------------------------


@pytest.mark.parametrize("body", ["x^4y^2 + x^2y^4 - 3x^2y^2 + 1", "x⁴y² + x²y⁴ − 3x²y² + 1"])
def test_products_of_single_letters_are_still_read(body):
    from tribos.writer.poly_facts import parse_polynomial

    x, y = sp.symbols("x y", real=True)
    _name, syms, expr = parse_polynomial(f"Is M(x,y) = {body} nonnegative?")
    assert syms == [x, y] and sp.expand(expr - (x**4 * y**2 + x**2 * y**4 - 3 * x**2 * y**2 + 1)) == 0
    _name, _syms, square = parse_polynomial("Is q(x,y) = x^2 + 2xy + y^2 nonnegative?")
    assert sp.expand(square - (x + y) ** 2) == 0


def test_a_stated_system_and_the_pendulum_angles_are_still_read():
    from tribos.writer.system_facts import parse_system

    spec = parse_system("Simulate x' = σ(y - x), y' = x(ρ - z) - y, z' = xy - z*β with σ = 10, ρ = 28, β = 8/3, "
                        "x(0) = 1, y(0) = 1, z(0) = 1 until t = 5.")
    x, y, z = sp.symbols("x y z")
    assert sp.simplify(spec["rhs"]["x"] - 10 * (y - x)) == 0 and sp.simplify(spec["rhs"]["y"] - (x * (28 - z) - y)) == 0
    pendulum = parse_system("Simulate a double pendulum with θ = (π/2, π/4) for 1 s")
    assert pendulum["init"]["th1"] == pytest.approx(1.5707963) and pendulum["init"]["th2"] == pytest.approx(0.7853982)


def test_prose_before_a_formula_is_not_a_product_of_symbols():
    from tribos.agents.deliverables import _expression

    x = sp.Symbol("x")
    assert _expression("x**2 - 5*x + 6") == x**2 - 5 * x + 6
    with pytest.raises(ValueError):
        _expression("all real roots of x**2 - 5*x + 6")


def test_tool_values_are_still_read():
    from tribos.axiom.correspondence import _parse_sympy_value

    assert _parse_sympy_value("-1/7") == sp.Rational(-1, 7) and _parse_sympy_value("5") == 5
    assert _parse_sympy_value("sqrt(2)") == sp.sqrt(2) and _parse_sympy_value("1.5") == 1.5
    assert _parse_sympy_value("True") is None and _parse_sympy_value("no value") is None


# -- the guard ---------------------------------------------------------------------------------------------------------

# Functions that evaluate a string as Python. (tribos.verify.latex_math.parse_latex is our own parser and does not.)
EVALUATORS = {"sympify", "parse_expr", "eval_expr", "parse_mathematica", "parse_maxima"}
# file: {function that holds the call: (number of calls, why no untrusted string reaches it)}
REVIEWED = {
    "tribos/axiom/safe_expr.py": {"parse_math": (1, "the allowlist parser itself: validate_code has checked the code")},
    "tribos/axiom/engine.py": {"safe_parse_expr": (1, "int, float or complex, checked on the line above")},
    "tribos/axiom/shapes.py": {"to_sympy_container": (1, "int, float or complex, checked on the line above")},
    "tribos/axiom/analysis.py": {"check_laplace": (1, "the abscissa sp.laplace_transform returned, an object")},
    "tribos/axiom/math_eval.py": {"grade": (3, "developer evaluation: the repository's own gold file")},
}


def evaluator_calls(source: str) -> list[tuple[str, int]]:
    """(enclosing function, line) of each use of an evaluating parser: a call or reference by any receiver, `sp.S(...)`,
    or an import of one under another name."""
    found: list[tuple[str, int]] = []

    def visit(node: ast.AST, function: str) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
        if name in EVALUATORS:
            found.append((function, node.lineno))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) == "S":
            found.append((function, node.lineno))
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("sympy"):
            found.extend((function, node.lineno) for a in node.names if a.name in EVALUATORS and a.asname)
            if (node.module or "").startswith("sympy.parsing.latex"):
                found.append((function, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(ast.parse(source), "<module>")
    return found


def test_only_reviewed_code_uses_an_evaluating_parser():
    problems = []
    for root in ("tribos", "app", "scripts"):
        for path in sorted((REPO / root).rglob("*.py")):
            name = path.relative_to(REPO).as_posix()
            calls = evaluator_calls(path.read_text(encoding="utf-8"))
            allowed = {fn: n for fn, (n, _why) in REVIEWED.get(name, {}).items()}
            if Counter(fn for fn, _ in calls) != Counter(allowed):
                problems.append(f"{name}: found {calls}, reviewed {allowed}")
    assert not problems, (
        "sympify and parse_expr run text as Python. Use tribos.axiom.engine.safe_parse_expr, or list the call in "
        "REVIEWED with the reason no untrusted text reaches it:\n" + "\n".join(problems))


@pytest.mark.parametrize("line", [
    "sp.sympify(text)", "parse_expr(text)", "sympy.parsing.sympy_parser.parse_expr(text)", "sp.S(text)",
    "from sympy import sympify as read", "f = sp.sympify", "from sympy.parsing.latex import parse_latex",
])
def test_the_guard_sees_every_spelling(line):
    assert evaluator_calls(f"def f(text):\n    {line}\n")


@pytest.mark.parametrize("line", ["safe_parse_expr(text)", "sp.S.Reals", "x = 'sympify(text)'", "parse_latex(text)"])
def test_the_guard_leaves_safe_code_alone(line):
    assert evaluator_calls(f"def f(text):\n    {line}\n") == []
