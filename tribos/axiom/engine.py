"""
Axiom symbolic mathematics engine powered by SymPy and mpmath.

Provides deterministic symbolic simplification, equation/system solving with
substitution verification, symbolic & numeric calculus (with mpmath.quad cross-check),
symbolic ODE solving with checkodesol verification, exact linear algebra,
and symbolic + random-point identity verification.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from typing import Any, Literal

import mpmath
import numpy as np
import sympy as sp

from .safe_expr import SAFE_NAMES as _SAFE_LOCALS
from .safe_expr import EXACT_DECIMALS, MAX_EXPRESSION_LENGTH, TRANSFORMATIONS, check_math_text, parse_math, quantity_letters, refuse_glued_variable, refuse_hidden_variable
from .safe_expr import _FUNCTION_LIKE, quantities_note
from .shapes import UnsupportedShapeError, extract_free_symbols, to_sympy_container
from .solve_domain import solve_domain, unknown_domain

_ASSUMPTION_KEYS = frozenset({
    "real",
    "positive",
    "negative",
    "nonnegative",
    "nonpositive",
    "nonzero",
    "integer",
    "even",
    "odd",
    "prime",
    "rational",
    "irrational",
    "finite",
    "complex",
    "commutative",
    "hermitian",
})


def _canonical_id(tool: str, payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"comp:{tool}:{digest}"


def _build_assumption_symbols(assumptions: dict[str, str] | None) -> dict[str, sp.Symbol]:
    out: dict[str, sp.Symbol] = {}
    if not assumptions:
        return out
    for var_name, spec in assumptions.items():
        name = str(var_name).strip()
        if not name or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
            continue
        flags: dict[str, bool] = {}
        for token in re.split(r"[,;\s]+", str(spec or "").strip()):
            tok = token.strip().lower()
            if not tok:
                continue
            if tok.startswith("not_") and tok[4:] in _ASSUMPTION_KEYS:
                flags[tok[4:]] = False
            elif tok in _ASSUMPTION_KEYS:
                flags[tok] = True
        out[name] = sp.Symbol(name, **flags)
    return out


def _check_safe_string(text: str, known: Any = ()) -> str:
    """The NFKC-normalised ASCII text, or ValueError (see safe_expr.check_math_text). LaTeX is rewritten first."""
    if isinstance(text, str) and re.search(r"\\|[_^]\{", text) and len(text) <= MAX_EXPRESSION_LENGTH:
        from .problem import normalize_math_text  # imports this module

        plain = normalize_math_text(text)
        if left := re.search(r"\\[A-Za-z]*", plain):
            raise ValueError(f"The LaTeX command {left[0]} cannot be read; write the expression as plain text, such as x^2/2.")
        text = plain
    return check_math_text(text, known)


def safe_parse_expr(
    expression: Any,
    local_dict: dict[str, Any] | None = None,
    assumptions: dict[str, str] | None = None,
    transformations: tuple[Any, ...] = TRANSFORMATIONS,
) -> sp.Basic:
    """Parse a mathematical expression string into a SymPy expression through the allowlist parser (safe_expr): the
    text is normalised, the generated code is validated (no attribute access, dunders or unlisted calls), and only
    then evaluated without builtins. Supported containers (tuples, lists) are converted to SymPy containers (sp.Tuple).
    `transformations` changes how the text is read (EXPLICIT_PRODUCTS, SPLIT_SYMBOLS), never what may be evaluated."""
    if isinstance(expression, sp.Basic):
        return expression
    if isinstance(expression, (int, float, complex)):
        return sp.sympify(expression)
    if isinstance(expression, (tuple, list)):
        return to_sympy_container([
            safe_parse_expr(x, local_dict=local_dict, assumptions=assumptions, transformations=transformations)
            for x in expression])
    if isinstance(expression, dict):
        raise UnsupportedShapeError(f"Dictionary is not a valid mathematical expression: {expression!r}")

    env = dict(_SAFE_LOCALS)
    if assumptions:
        env.update(_build_assumption_symbols(assumptions))
    if local_dict:
        env.update(local_dict)
    cleaned = _check_safe_string(expression, env)
    try:
        parsed = parse_math(cleaned, env, transformations)
        if isinstance(parsed, (tuple, list)):
            return to_sympy_container(parsed)
        return parsed
    except Exception as exc:
        if isinstance(exc, (ValueError, TypeError, UnsupportedShapeError)):
            raise
        raise ValueError(f"Could not parse mathematical expression {cleaned!r}: {exc}") from exc


def safe_parse_equation(
    equation: str,
    local_dict: dict[str, Any] | None = None,
    assumptions: dict[str, str] | None = None,
) -> tuple[sp.Expr, sp.Expr, sp.Basic]:
    """Parse an equation 'LHS = RHS' or expression 'EXPR' (= 0). Returns (lhs, rhs, Eq(lhs, rhs))."""
    cleaned = _check_safe_string(equation, {**(assumptions or {}), **(local_dict or {})})
    # Normalize '==' to '=' if present
    cleaned_eq = cleaned.replace("==", "=")
    if "=" in cleaned_eq and not cleaned_eq.startswith("Eq("):
        parts = cleaned_eq.split("=")
        if len(parts) != 2:
            raise ValueError(f"Invalid equation format (multiple '=' signs): {equation!r}")
        lhs = safe_parse_expr(parts[0], local_dict=local_dict, assumptions=assumptions)
        rhs = safe_parse_expr(parts[1], local_dict=local_dict, assumptions=assumptions)
        return lhs, rhs, sp.Eq(lhs, rhs)
    parsed = safe_parse_expr(cleaned, local_dict=local_dict, assumptions=assumptions)
    if isinstance(parsed, sp.Equality):
        return parsed.lhs, parsed.rhs, parsed
    if isinstance(parsed, sp.core.relational.Relational):
        # "lhs < rhs" has a solution set, not roots: say which tool solves it instead of failing on lhs - rhs.
        raise ValueError(f"{equation!r} is an inequality, not an equation; solve it with axiom_inequality.")
    return parsed, sp.Integer(0), sp.Eq(parsed, sp.Integer(0))


def axiom_latex(expression: str) -> dict[str, Any]:
    """Parse a mathematical expression or equation and return its canonical SymPy representation, LaTeX, and free symbols."""
    cleaned = _check_safe_string(expression)
    if "=" in cleaned.replace("==", "=") and not cleaned.startswith("Eq("):
        lhs, rhs, eq_obj = safe_parse_equation(cleaned)
        target: sp.Basic = eq_obj
        free_syms = extract_free_symbols(eq_obj)
    else:
        target = safe_parse_expr(cleaned)
        free_syms = extract_free_symbols(target)
    sympy_str = str(target)
    latex_str = sp.latex(target)
    cid = _canonical_id("axiom_latex", {"expression": cleaned, "sympy": sympy_str})
    return {
        "expression": cleaned,
        "sympy": sympy_str,
        "latex": latex_str,
        "free_symbols": free_syms,
        "canonical_id": cid,
    }


def _simplify_scalar_expr(
    expr: sp.Expr,
    assumptions: dict[str, str] | None = None,
) -> dict[str, Any]:
    simplified_expr = sp.simplify(expr)
    try:
        trig_expr = sp.trigsimp(simplified_expr)
        if len(str(trig_expr)) < len(str(simplified_expr)):
            simplified_expr = trig_expr
    except Exception:
        trig_expr = simplified_expr
    try:
        factored_expr = sp.factor(expr)
    except Exception:
        factored_expr = simplified_expr
    try:
        expanded_expr = sp.expand(expr)
    except Exception:
        expanded_expr = simplified_expr
    try:
        canceled_expr = sp.cancel(expr)
    except Exception:
        canceled_expr = simplified_expr

    free_syms = sorted(str(s) for s in getattr(expr, "free_symbols", set()))
    return {
        "expression": str(expr),
        "simplified": str(simplified_expr),
        "latex": sp.latex(simplified_expr),
        "factored": str(factored_expr),
        "expanded": str(expanded_expr),
        "canceled": str(canceled_expr),
        "trig_simplified": str(trig_expr),
        "free_symbols": free_syms,
    }


def axiom_simplify(
    expression: Any,
    assumptions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Simplify, factor, expand, trig-simplify, and cancel a symbolic mathematical expression or collection."""
    expr = safe_parse_expr(expression, assumptions=assumptions)

    if isinstance(expr, (sp.Tuple, tuple, list)):
        if len(expr) == 0:
            raise UnsupportedShapeError("Empty container cannot be simplified")

        items = [_simplify_scalar_expr(item, assumptions=assumptions) for item in expr]
        is_list = isinstance(expression, list) or (isinstance(expression, str) and expression.strip().startswith("["))
        op_bracket = "[" if is_list else "("
        cl_bracket = "]" if is_list else ")"

        def _join_str(key: str) -> str:
            return op_bracket + ", ".join(item[key] for item in items) + cl_bracket

        free_syms = sorted({s for item in items for s in item["free_symbols"]})
        latex_str = sp.latex(sp.Tuple(*(safe_parse_expr(item["simplified"]) for item in items)))
        cid = _canonical_id(
            "axiom_simplify",
            {"expression": str(expression), "assumptions": assumptions or {}, "simplified": _join_str("simplified")},
        )
        return {
            "expression": str(expr),
            "simplified": _join_str("simplified"),
            "latex": latex_str,
            "factored": _join_str("factored"),
            "expanded": _join_str("expanded"),
            "canceled": _join_str("canceled"),
            "trig_simplified": _join_str("trig_simplified"),
            "free_symbols": free_syms,
            "items": items,
            "shape": "list" if is_list else "tuple",
            "canonical_id": cid,
        }

    res = _simplify_scalar_expr(expr, assumptions=assumptions)
    cid = _canonical_id(
        "axiom_simplify",
        {"expression": str(expression), "assumptions": assumptions or {}, "simplified": res["simplified"]},
    )
    res["canonical_id"] = cid
    return res


def _is_real_value(val: sp.Basic) -> bool:
    if getattr(val, "is_real", None) is True:
        return True
    if getattr(val, "is_real", None) is False:
        return False
    try:
        cval = complex(val.evalf(30))
        return abs(cval.imag) < 1e-12
    except Exception:
        # A value that cannot be evaluated is not known to be real (it may be a complex root); a symbol declared real
        # was already accepted above.
        return False


_INTERVAL_DOMAIN_RE = re.compile(r"^\s*([\[(])\s*([^,\[\]()]+(?:\([^()]*\))?[^,\[\]()]*)\s*,\s*([^,\[\]()]+(?:\([^()]*\))?[^,\[\]()]*)\s*([\])])\s*$")


def _parse_interval_domain(domain: str) -> sp.Interval | None:
    """"[0, 2*pi)" -> Interval.Ropen(0, 2*pi); None for a named domain (real, complex, integer, ...)."""
    m = _INTERVAL_DOMAIN_RE.match(domain or "")
    if not m:
        return None
    lo = safe_parse_expr(m.group(2).replace("π", "pi"))
    hi = safe_parse_expr(m.group(3).replace("π", "pi"))
    if lo.free_symbols or hi.free_symbols or not (lo.is_extended_real and hi.is_extended_real) or bool(hi < lo):
        raise ValueError(f"Invalid interval domain {domain!r}")
    return sp.Interval(lo, hi, left_open=m.group(1) == "(", right_open=m.group(4) == ")")


def _solve_on_interval(eq_list: list[str], residual_exprs: list[sp.Expr], target_syms: list[sp.Symbol],
                       interval: sp.Interval, domain_text: str) -> dict[str, Any]:
    """A single equation in one unknown solved over a finite real interval with solveset: a periodic equation then has
    finitely many solutions, all listed, each back-substituted."""
    if len(residual_exprs) != 1 or len(target_syms) != 1:
        raise ValueError("An interval domain applies to one equation in one unknown.")
    sym = target_syms[0]
    real_sym = sp.Symbol(sym.name, real=True)
    expr = residual_exprs[0].subs(sym, real_sym)
    found = sp.solveset(expr, real_sym, domain=interval)
    if found.has(sp.ConditionSet):  # an unsolved rest must not be read as "no solutions"
        raise ValueError(
            f"No closed form was found for the solutions on {domain_text}. Locate them numerically with axiom_nsolve, "
            f"lower={float(max(interval.start, -1000)):g} and upper={float(min(interval.end, 1000)):g}.")
    finite = isinstance(found, sp.FiniteSet)
    values = sorted(found, key=lambda v: float(sp.N(v))) if finite else []
    solutions, latex_parts, residuals, ok = [], [], [], True
    for v in values:
        residual = sp.simplify(expr.subs(real_sym, v))
        zero = residual == 0 or abs(complex(sp.N(expr.subs(real_sym, v), 30))) < 1e-12
        ok = ok and bool(zero)
        solutions.append({sym.name: str(sp.simplify(v))})
        latex_parts.append(f"{sp.latex(sym)} = {sp.latex(sp.simplify(v))}")
        residuals.append(["0" if zero else str(residual)])
    return {
        "equations": eq_list,
        "variables": [sym.name],
        "domain": domain_text,
        "solutions": solutions,
        "latex": ", ".join(latex_parts),
        "verified": bool(solutions) and ok,
        "residuals": residuals,
        "complete": finite,
        "solution_set": str(found),
        "interval": str(interval),
    }


def axiom_solve(
    equations: str | list[str],
    variables: str | list[str] | None = None,
    domain: str = "complex",
) -> dict[str, Any]:
    """Solve algebraic or transcendental equation(s) or systems and verify each solution by back-substitution."""
    eq_list = [equations] if isinstance(equations, str) else list(equations)
    if not eq_list:
        raise ValueError("At least one equation must be provided.")

    parsed_pairs: list[tuple[sp.Expr, sp.Expr]] = []
    residual_exprs: list[sp.Expr] = []
    all_free: list[sp.Symbol] = []
    seen_names: set[str] = set()

    asked = variables.split(",") if isinstance(variables, str) else list(variables or ())
    letters = quantity_letters("", [str(v).strip() for v in asked])
    for eq_str in eq_list:
        letters |= quantity_letters(str(eq_str))
    for eq_str in eq_list:
        lhs, rhs, _ = safe_parse_equation(eq_str, local_dict=letters)
        if isinstance(lhs, (sp.Tuple, tuple, list)) or isinstance(rhs, (sp.Tuple, tuple, list)):
            if not (isinstance(lhs, (sp.Tuple, tuple, list)) and isinstance(rhs, (sp.Tuple, tuple, list))):
                raise UnsupportedShapeError("Shape mismatch in equation: cannot equate container to scalar")
            if len(lhs) != len(rhs):
                raise UnsupportedShapeError(f"Shape length mismatch in equation: {len(lhs)} != {len(rhs)}")
            for l_item, r_item in zip(lhs, rhs, strict=True):
                parsed_pairs.append((l_item, r_item))
                try:
                    res = l_item - r_item
                except TypeError as exc:
                    raise UnsupportedShapeError(f"Cannot equate incompatible types in equation: {exc}") from exc
                residual_exprs.append(res)
                for sym in sorted(res.free_symbols, key=lambda s: s.name):
                    if sym.name not in seen_names:
                        seen_names.add(sym.name)
                        all_free.append(sym)
            continue
        parsed_pairs.append((lhs, rhs))
        try:
            res_expr = lhs - rhs
        except TypeError as exc:
            raise UnsupportedShapeError(f"Cannot equate incompatible types in equation: {exc}") from exc
        residual_exprs.append(res_expr)
        for sym in sorted(res_expr.free_symbols, key=lambda s: s.name):
            if sym.name not in seen_names:
                seen_names.add(sym.name)
                all_free.append(sym)

    def _clean_var(item: str) -> str:
        raw = str(item).strip().strip("$")
        if re.fullmatch(r"\\?[^\W\d][\w{}₀-₉ₐ-ₜᵢ-ᵥ]*", raw) and not raw.isascii() or raw.startswith("\\"):  # θ, \theta
            raw = _check_safe_string(raw)
        raw = re.split(r"\\in|>|<|>=|<=|=", raw)[0].strip()
        m = re.search(r"[A-Za-z_]\w*", raw)
        if not m:
            raise ValueError(f"Invalid variable identifier: {item!r}")
        return m.group(0)

    searched = solve_domain(domain)
    norm_domain = searched.name if searched is not None else str(domain).strip().lower()

    if variables is None:
        target_syms = all_free
    elif isinstance(variables, str):
        names = [_clean_var(v) for v in variables.split(",") if v.strip()]
        target_syms = [sp.Symbol(n) for n in names]
    else:
        target_syms = [sp.Symbol(_clean_var(str(n))) for n in variables if str(n).strip()]

    if not target_syms:
        raise ValueError("No variables found to solve for.")
    whole: list[str] = []
    for sym in target_syms:
        if sym not in all_free:
            refuse_hidden_variable(all_free, sym.name)
        else:
            whole += refuse_glued_variable(all_free, sym.name, " ".join(map(str, eq_list)))

    interval = _parse_interval_domain(norm_domain)
    if interval is not None:
        return _solve_on_interval(eq_list, residual_exprs, target_syms, interval, norm_domain)
    if searched is None:
        raise ValueError(unknown_domain(domain))
    want_real = searched.real
    if want_real:
        # Solve over real symbols, not only filter afterwards: Abs(x - 3) = 5 has no complex-domain method at all.
        real_map = {s: sp.Symbol(s.name, real=True) for s in target_syms if s.is_real is None}
        if real_map:
            residual_exprs = [r.subs(real_map) for r in residual_exprs]
            target_syms = [real_map.get(s, s) for s in target_syms]
    try:
        raw_solutions = None
        if len(residual_exprs) == 1 and len(target_syms) == 1:
            raw_solutions = _roots_of_a_long_polynomial(residual_exprs[0], target_syms[0])
        if raw_solutions is None:
            raw_solutions = sp.solve(residual_exprs, target_syms, dict=True)
    except NotImplementedError as exc:
        if not want_real and "not real or imaginary" in str(exc):  # Abs(x - 3) = 5 has a method for real unknowns only
            return axiom_solve(equations, variables, "real")
        raise NotImplementedError(
            f"could not solve {', '.join(eq_list)[:200]} in closed form. " + (
                "axiom_nsolve finds the real roots of one equation in an interval (equation, variable, lower, upper), when every "
                "other quantity has its number." if len(residual_exprs) == 1 else
                "dynamis_root_find solves a system numerically from an initial_guess, with the numbers in parameters.")) from exc
    if len(residual_exprs) == 1 and len(target_syms) == 1:
        raw_solutions = _complete_polynomial_roots(residual_exprs[0], target_syms[0], want_real, raw_solutions)

    solutions_out: list[dict[str, str]] = []
    numeric_out: list[dict[str, str]] = []
    solutions_latex: list[dict[str, str]] = []
    residuals_out: list[list[str]] = []
    all_verified = True
    found = 0  # solutions over the real or complex numbers, before the ones outside the domain are left out
    undecided: list[dict[str, str]] = []

    for sol in raw_solutions:
        if want_real and not all(_is_real_value(v) for v in sol.values()):
            if any(getattr(v, "free_symbols", None) for v in sol.values()) and not any(v.is_real is False for v in sol.values()):
                undecided.append({str(k): str(sp.simplify(v)) for k, v in sol.items()})
            continue
        found += 1
        inside = [searched.contains(v) for v in sol.values()]
        if False in inside:
            continue
        if None in inside:  # it depends on a parameter: "x = a" is positive for some a
            undecided.append({str(k): str(sp.simplify(v)) for k, v in sol.items()})
            continue
        sol_str = {str(k): str(sp.simplify(v)) for k, v in sol.items()}
        sol_ltx = {str(k): sp.latex(sp.simplify(v)) for k, v in sol.items()}
        sol_residuals: list[str] = []
        sol_ok = True
        for res_expr in residual_exprs:
            if _is_root_of(res_expr, sol):
                sol_residuals.append("0")
                continue
            subbed = res_expr.subs(sol)
            simp = sp.simplify(subbed)
            is_zero = bool(simp == 0)
            if not is_zero:
                try:
                    num_val = complex(subbed.evalf(30))
                    is_zero = abs(num_val) < 1e-10
                except Exception:
                    is_zero = False
            if not is_zero:
                sol_ok = False
                sol_residuals.append(str(simp))
            else:
                sol_residuals.append("0")
        if not sol_ok:
            all_verified = False
        solutions_out.append(sol_str)
        numeric_out.append(_in_numbers(sol))
        solutions_latex.append(sol_ltx)
        residuals_out.append(sol_residuals)

    verified = bool(len(solutions_out) > 0 and all_verified)
    complete, solution_set = _solution_completeness(residual_exprs, target_syms, want_real, found)
    if undecided:
        complete = None  # solutions whose membership depends on a parameter are listed apart
    if len(target_syms) == 1:
        var_key = str(target_syms[0])
        latex_summary = ", ".join(
            f"{sp.latex(target_syms[0])} = {s[var_key]}" for s in solutions_latex if var_key in s
        )
    else:
        latex_summary = "; ".join(
            "(" + ", ".join(f"{k}={v}" for k, v in s.items()) + ")" for s in solutions_latex
        )

    cid = _canonical_id(
        "axiom_solve",
        {"equations": eq_list, "variables": [str(s) for s in target_syms], "domain": norm_domain, "solutions": solutions_out},
    )
    return {
        "equations": eq_list,
        "variables": [str(s) for s in target_syms],
        "domain": norm_domain,
        "solutions": solutions_out,
        **({"numeric_solutions": [n or s for n, s in zip(numeric_out, solutions_out, strict=True)]} if any(numeric_out) else {}),
        "latex": latex_summary,
        "verified": verified,
        "residuals": residuals_out,
        # verified: every listed solution satisfies every equation. complete: the list is the whole solution set
        # (False when solveset finds an infinite family solve truncated, None when it could not decide).
        "complete": complete,
        "solution_set": solution_set,
        **({"domain_undecided": undecided} if undecided else {}),
        **quantities_note(whole),
        "canonical_id": cid,
    }


def _is_root_of(expr: sp.Expr, solution: dict[sp.Basic, sp.Basic]) -> bool:
    """Whether a CRootOf solves the equation, by division: its polynomial divides the numerator. Substituting it and
    simplifying took two and a half minutes for x^5 - x - 1 = 0."""
    if len(solution) != 1:
        return False
    (sym, root), = solution.items()
    if not isinstance(root, sp.CRootOf):
        return False
    try:
        numerator, denominator = sp.fraction(sp.together(expr))
        minimal = sp.Poly(root.poly.as_expr(), root.poly.gen).replace(sym)
        return sp.rem(sp.Poly(numerator, sym), minimal).is_zero and not sp.rem(sp.Poly(denominator, sym), minimal).is_zero
    except (sp.PolynomialError, sp.CoercionFailed, NotImplementedError):
        return False


def _in_numbers(solution: dict[sp.Basic, sp.Basic]) -> dict[str, str]:
    """The decimal value of each solution that is a number written in roots, logarithms or CRootOf; {} for plain ones."""
    out: dict[str, str] = {}
    for name, value in solution.items():
        if value.free_symbols or value.is_Rational or value.is_Float:
            continue
        try:
            number = value.poly.nroots(n=15)[value.index] if isinstance(value, sp.CRootOf) else value.evalf(15)
        except Exception:  # noqa: BLE001 - the exact form stands alone
            continue
        if str(number) != str(value):
            out[str(name)] = str(number)
    return out


def _roots_of_a_long_polynomial(expr: sp.Expr, sym: sp.Symbol) -> list[dict[sp.Basic, sp.Basic]] | None:
    """The roots of a polynomial in one unknown that has a quartic factor without a short form; None for any other equation.
    The formula in radicals fills a page for x^4 + x + 1, and simplifying its residual took more than 90 seconds."""
    try:
        num, den = sp.fraction(sp.together(expr))
        if not num.is_polynomial(sym) or num.free_symbols - {sym} or den.free_symbols - {sym}:
            return None
        decimals = num.has(sp.Float)
        poly = sp.Poly(sp.nsimplify(num, rational=True) if decimals else num, sym)
        if poly.degree() < 4 or not all(c.is_Rational for c in poly.all_coeffs()):
            return None
        factors = [p for p, _ in poly.factor_list()[1]]

        def is_long(p: sp.Poly) -> bool:
            if p.degree() != 4:
                return p.degree() > 4
            shifted = p.compose(sp.Poly(sym - p.all_coeffs()[1] / (4 * p.LC()), sym))
            return shifted.coeff_monomial(sym) != 0  # otherwise a quadratic in (x - a)^2

        if not any(p.degree() == 4 and is_long(p) for p in factors):
            return None
        roots = [r for p in factors for r in (p.all_roots(radicals=False) if is_long(p) else sp.solve(p.as_expr(), sym))]
        return [{sym: r.evalf(15) if decimals else r} for r in roots if den.subs(sym, r) != 0]
    except (sp.PolynomialError, sp.CoercionFailed, NotImplementedError):
        return None


def _complete_polynomial_roots(
    expr: sp.Expr, sym: sp.Symbol, want_real: bool, found: list[dict[sp.Basic, sp.Basic]]
) -> list[dict[sp.Basic, sp.Basic]]:
    """solve() returns nothing (or too little) for polynomials without a radical solution, e.g. x^5 - x - 1. Their
    roots are still exact as CRootOf objects; use those whenever solve() found fewer distinct roots than exist."""
    try:
        num, den = sp.fraction(sp.together(expr))
        if not num.is_polynomial(sym) or num.free_symbols - {sym}:
            return found
        core = sp.Poly(sp.sqf_part(num), sym)
        if core.degree() < 1:
            return found
        expected = core.count_roots() if want_real else core.degree()
        if len(found) >= expected:
            return found
        roots = core.real_roots() if want_real else core.all_roots()
        return [{sym: r} for r in dict.fromkeys(roots) if not den.has(sym) or den.subs(sym, r) != 0]
    except Exception:
        return found


def _solution_completeness(
    residuals: list[sp.Expr], syms: list[sp.Symbol], want_real: bool, n_found: int
) -> tuple[bool | None, str | None]:
    """Whether solve() returned the whole solution set of a single univariate equation.

    Polynomials are complete by construction; other equations are cross-checked with solveset, which returns
    periodic families (ImageSet) that solve() silently truncates, e.g. sin(x) = 0 -> [0, pi].
    """
    if len(residuals) != 1 or len(syms) != 1:
        return None, None
    expr, sym = residuals[0], syms[0]
    try:
        if expr.is_polynomial(sym):
            return True, None
    except Exception:
        pass
    try:
        sset = sp.solveset(expr, sym, domain=sp.S.Reals if want_real else sp.S.Complexes)
    except Exception:
        return None, None
    if isinstance(sset, sp.FiniteSet):
        return len(sset) <= n_found, str(sset)
    if sset is sp.S.EmptySet:
        return n_found == 0, str(sset)
    if isinstance(sset, sp.ConditionSet):
        return None, str(sset)
    return False, str(sset)  # ImageSet / Union / Interval: infinitely many solutions


def _to_mpmath_bound(expr: sp.Expr) -> Any:
    if expr == sp.oo:
        return mpmath.inf
    if expr == -sp.oo:
        return -mpmath.inf
    return float(expr.evalf(30))


# Independent numeric checks ----------------------------------------------------------------------------------------
# A closed form is only reported as verified when a second, numerical method agrees with it. Free parameters are
# pinned to fixed generic values so multivariate results are checked too instead of being waved through.

_PARAM_VALUES = (0.61, 0.83, 1.29, 1.47, 0.37, 1.91, 0.53, 1.13)


def _fix_parameters(syms: set[sp.Basic], var_sym: sp.Symbol | None = None) -> dict[sp.Symbol, sp.Basic]:
    others = sorted((s for s in syms if isinstance(s, sp.Symbol) and s != var_sym), key=lambda s: s.name)
    return {s: sp.Rational(str(_PARAM_VALUES[i % len(_PARAM_VALUES)])) for i, s in enumerate(others)}


def _num(expr: sp.Basic, subs: dict[sp.Symbol, Any]) -> complex | None:
    """expr evaluated to 30 digits (adaptive precision, so cancellation near a limit point is handled); None if
    it is not a finite number."""
    try:
        val = complex(expr.evalf(30, subs=subs) if subs else expr.evalf(30))
    except Exception:
        return None
    return val if math.isfinite(val.real) and math.isfinite(val.imag) else None


# Without a closed form their value comes from a rule with an error of its own, which more digits do not always reduce.
_UNEVALUATED = (sp.Integral, sp.Sum, sp.Product, sp.Limit, sp.Derivative)
_SAME_IN_DECIMALS = 1e-12  # relative: numbers with fifteen digits, computed with


def _what_is_left(expr: sp.Expr, point: dict[sp.Symbol, Any]) -> Any | None:
    """|expr| at a point, or exactly 0 when only rounding is left of it; None when it is not a finite number.

    No fixed limit can tell the two apart: G*m/r^2 - G*m/r is 1e-11 and wrong, exp(pi*sqrt(163)) misses an integer by
    7e-13. A real difference stays what it is with more digits, rounding shrinks with them."""
    previous = None
    for digits in (40, 80, 160):
        try:
            with mpmath.workdps(30):
                value = abs(mpmath.mpmathify(expr.evalf(20, subs=point, maxn=digits)))
        except Exception:  # noqa: BLE001 - no number there
            return None
        if not mpmath.isfinite(value):
            return None
        if previous is not None and value != 0 and abs(value - previous) <= 1e-6 * value:
            return value
        previous = value
    return mpmath.mpf(0)


def _is_zero_at(expr: sp.Expr, point: dict[sp.Symbol, Any], sizes: tuple[sp.Expr, ...] = (), *, rounded: bool | None = None) -> tuple[bool | None, float]:
    """(whether expr is 0 at a point, its size there). `rounded`: its numbers are rounded, so that what is left is compared
    with its terms and with the quantities in `sizes`; by default when it has a decimal or an unevaluated integral."""
    if rounded is None:
        rounded = expr.has(sp.Float)
    left = _what_is_left(expr, point)
    if left is None:
        return None, 0.0
    if left != 0 and (rounded or expr.has(*_UNEVALUATED)):
        terms = [_num(t, point) for t in (*sp.Add.make_args(expr), *(t for s in sizes for t in sp.Add.make_args(s)))]
        return bool(left <= _SAME_IN_DECIMALS * max((abs(t) for t in terms if t is not None), default=0.0)), float(left)
    return left == 0, float(left)


_MOST_JUMPS = 200


def quadrature_points(integrand: sp.Expr, var_sym: sp.Symbol, low: sp.Expr, up: sp.Expr) -> list[sp.Expr]:
    """The bounds, and between them the places a quadrature rule has to know: the kinks of |x - 1|, the poles, the edges
    of a case, the jumps of floor, and a narrow peak with its surroundings, bell-shaped or like 1/(x^2 + 1e-10)."""
    kinks: set[sp.Expr] = {sp.denom(sp.together(integrand))}
    kinks |= {f.args[0] for f in integrand.atoms(sp.Abs, sp.sign, sp.Heaviside)}
    kinks |= {r.lhs - r.rhs for r in integrand.atoms(sp.core.relational.Relational)}
    kinks |= {a - b for f in integrand.atoms(sp.Max, sp.Min) for a in f.args for b in f.args if a != b}
    found: list[sp.Expr] = []

    def zeros(expr: sp.Expr) -> list[sp.Expr]:
        # |x - 1|^(-1/2) has its kink inside a power, and so does the denominator sqrt(|x - 1|)
        for part in sp.Mul.make_args(expr):
            base = part.as_base_exp()[0]
            base = base.args[0] if isinstance(base, sp.Abs) else base
            if base.has(var_sym) and base.is_polynomial(var_sym):
                try:
                    roots = sp.Poly(base, var_sym).nroots(n=30)
                    found.extend(r for r in roots if r.is_real)
                    for r in roots:  # a pole next to the interval is a peak in it, as wide as the pole is far
                        width = abs(sp.im(r))
                        if 0 < width < 1 and (not (low.is_finite and up.is_finite) or width < (up - low) / 20):
                            found.extend(sp.re(r) + step * width for step in (-1000, -10, 0, 10, 1000))
                except (sp.PolynomialError, ValueError, mpmath.NoConvergence):
                    pass
        return found

    for step in integrand.atoms(sp.floor, sp.ceiling, sp.Mod):
        inside = step.args[0] / step.args[1] if isinstance(step, sp.Mod) else step.args[0]
        if inside.is_polynomial(var_sym) and low.is_finite and up.is_finite:
            turns = [low, up, *(r for r in sp.Poly(sp.diff(inside, var_sym), var_sym).nroots(n=30) if r.is_real and low < r < up)]
            reached = [sp.N(inside.subs(var_sym, t), 30) for t in turns]
            first, last = int(sp.ceiling(min(reached))), int(sp.floor(max(reached)))
            if last - first > _MOST_JUMPS:
                raise ValueError(f"{step} jumps more than {_MOST_JUMPS} times between {low} and {up}; integrate over a shorter interval.")
            kinks |= {inside - k for k in range(first, last + 1)}
    for kink in kinks:
        zeros(kink)
    for exponent in [f.args[0] for f in integrand.atoms(sp.exp)]:
        if exponent.is_polynomial(var_sym) and sp.degree(exponent, var_sym) == 2:
            curve = sp.diff(exponent, var_sym, 2)
            if curve.is_number and curve < 0:
                peak, width = -sp.diff(exponent, var_sym).subs(var_sym, 0) / curve, 1 / sp.sqrt(-curve)
                found += [peak - 12 * width, peak, peak + 12 * width]
    between = sorted({sp.N(z, 30) for z in found if z.is_number and z.is_real and bool(z > low) and bool(z < up)})
    return [low, *between[:_MOST_JUMPS + 40], up]


def diverges_at(f_mp: Any, points: list[sp.Expr]) -> sp.Expr | None:
    """The first of the points where the integrand grows like 1/|x - p| or faster, so that no integral across or up to it
    exists. The two halves of 1/x cancel around 0, and both quadrature rules would then agree on a value."""
    with mpmath.workdps(50):
        for k, p in enumerate(points):
            if not p.is_finite:
                continue
            at = mpmath.mpf(str(sp.N(p, 45)))
            for side in ((1,) if k == 0 else (-1,) if k == len(points) - 1 else (-1, 1)):
                try:
                    near, nearer, nearest = (abs(f_mp(at + side * mpmath.mpf(10) ** -n)) * mpmath.mpf(10) ** -n for n in (8, 16, 24))
                except Exception:  # noqa: BLE001 - no value there: the quadrature decides
                    continue
                if not (nearer > 0.4 * near and nearer > 0):
                    continue
                # x^-0.98 loses the same share from step to step and has an integral; 1/(x log x) loses less and less.
                if nearer < 0.9999 * near and abs(nearest / nearer - nearer / near) < 1e-3:
                    continue
                return p
    return None


def quad_from_steep_ends(integrand: sp.Expr, var_sym: sp.Symbol, points: list[sp.Expr], method: str = "tanh-sinh") -> Any:
    """The integral over the pieces between the points when the integrand grows like |x - p|^-a with a from 0.55 to 1 at one
    of them; None when it does not. A rule in x itself never sees the last 1e-30 before p, where x^-0.98 has a quarter of
    its area. With |x - p| = u^k the integrand is smooth in u."""
    pieces: list[tuple[Any, Any, int]] = []
    steep = False
    for low, up in zip(points, points[1:], strict=False):
        if not low.is_finite and not up.is_finite:
            return None
        middle = low + 1 if not up.is_finite else up - 1 if not low.is_finite else (low + up) / 2
        for end, side in ((low, 1), (up, -1)):
            if not end.is_finite:
                f = sp.lambdify(var_sym, integrand, modules="mpmath")
                at = mpmath.mpf(str(sp.N(middle, 30)))
                pieces.append((f, [at, mpmath.inf] if end == sp.oo else [-mpmath.inf, at], 1))
                continue
            f = sp.lambdify(var_sym, integrand.subs(var_sym, end + side * var_sym), modules="mpmath")
            near, nearer = (abs(f(mpmath.mpf(10) ** -n)) * mpmath.mpf(10) ** -n for n in (8, 16))
            left = -mpmath.log10(nearer / near) / 8 if near > 0 and nearer > 0 else mpmath.mpf(1)  # 1 - a
            k = int(mpmath.ceil(2 / left)) if 0 < left < 0.45 else 1
            steep = steep or k > 1
            pieces.append((f, [mpmath.mpf(0), mpmath.mpf(str(sp.N(abs(middle - end), 30))) ** (mpmath.mpf(1) / k)], k))
    if not steep:
        return None
    return mpmath.fsum(mpmath.quad((lambda u, f=f, k=k: f(u ** k) * k * u ** (k - 1)) if k > 1 else f, span, method=method)
                       for f, span, k in pieces)


def _wave_number(integrand: sp.Expr, var_sym: sp.Symbol) -> sp.Expr | None:
    """w of a factor sin(w x + c) or cos(w x + c); None when there is none or more than one."""
    waves = [f for f in integrand.atoms(sp.sin, sp.cos) if f.has(var_sym)]
    if len(waves) != 1 or not waves[0].args[0].is_polynomial(var_sym) or sp.degree(waves[0].args[0], var_sym) != 1:
        return None
    if not sp.simplify(integrand / waves[0]).has(sp.sin, sp.cos, sp.tan):
        return sp.Abs(sp.diff(waves[0].args[0], var_sym))
    return None


def _quad(integrand: sp.Expr, var_sym: sp.Symbol, low: sp.Expr, up: sp.Expr) -> complex | None:
    if integrand.free_symbols - {var_sym} or low.free_symbols or up.free_symbols:
        return None
    try:
        f_mp = sp.lambdify(var_sym, integrand, modules="mpmath")
        with mpmath.workdps(30):
            wave = _wave_number(integrand, var_sym) if up == sp.oo and low.is_finite else None
            if wave is not None and not integrand.has(sp.exp):  # sin(x)/x fades too slowly for a rule on the whole half line
                val = complex(mpmath.quadosc(f_mp, [_to_mpmath_bound(low), mpmath.inf], omega=mpmath.mpf(str(wave.evalf(30)))))
            else:
                try:
                    points = quadrature_points(integrand, var_sym, low, up) if bool(low < up) else [low, up]
                except Exception:  # noqa: BLE001 - then the rule runs over the whole interval
                    points = [low, up]
                if diverges_at(f_mp, points) is not None:
                    return None
                try:
                    steep = quad_from_steep_ends(integrand, var_sym, points)
                except Exception:  # noqa: BLE001 - no value next to an end: the plain rule decides
                    steep = None
                val = complex(mpmath.quad(f_mp, [_to_mpmath_bound(p) for p in points]) if steep is None else steep)
    except Exception:
        return None
    return val if math.isfinite(val.real) and math.isfinite(val.imag) else None


def _zero_check(expr: sp.Expr, what: str, sizes: tuple[sp.Expr, ...] = ()) -> tuple[bool, str]:
    """Is expr identically zero? Cheap symbolic normal forms first, then simplify, then generic sample points. `sizes`: the
    quantities expr is the difference of, for the rounding of decimals."""
    try:
        if sp.expand(expr) == 0 or sp.cancel(expr) == 0 or sp.simplify(expr) == 0 or sp.trigsimp(sp.simplify(expr)) == 0:
            return True, f"symbolic: {what}"
    except Exception:
        pass
    syms = sorted(expr.free_symbols, key=lambda s: s.name)
    evaluated = 0
    for offset in range(4):
        pt = {s: sp.Rational(str(_PARAM_VALUES[(i + offset) % len(_PARAM_VALUES)])) for i, s in enumerate(syms)}
        zero, _ = _is_zero_at(expr, pt, sizes)
        if zero is None:
            continue
        if not zero:
            return False, f"numeric counterexample: {what} fails"
        evaluated += 1
    if evaluated >= 2:
        return True, f"numeric (sample points): {what}"
    return False, "not checked"


def _check_derivative(expr: sp.Expr, result: sp.Expr, var_sym: sp.Symbol, order: int) -> bool:
    if order > 8:
        return False
    params = _fix_parameters(expr.free_symbols, var_sym)
    f_mp = sp.lambdify(var_sym, expr.subs(params), modules="mpmath")
    res = result.subs(params)
    for test_x in ("0.73", "1.37", "2.11", "-0.59"):
        sym_d = _num(res, {var_sym: sp.Rational(test_x)})
        if sym_d is None:
            continue
        try:
            with mpmath.workdps(40):
                num_d = complex(mpmath.diff(f_mp, mpmath.mpf(test_x), n=order))
        except Exception:
            continue
        if not (math.isfinite(num_d.real) and math.isfinite(num_d.imag)):
            continue
        # Against its own size: with a floor of 1 every formula in SI constants passed.
        size = _num(expr.subs(params), {var_sym: sp.Rational(test_x)})
        return abs(num_d - sym_d) <= 1e-6 * abs(sym_d) + 1e-12 * abs(size or 0.0)
    return False


def _far_out(expr: sp.Expr, var_sym: sp.Symbol, at: int) -> Any | None:
    """expr at a very large number, in floating point: factorial(10**9) as an exact integer, which SymPy makes of it, keeps
    the processor busy for minutes and cannot be interrupted. None when two precisions disagree or there is no value."""
    try:
        f_mp = sp.lambdify(var_sym, expr, modules="mpmath")
        values = []
        for digits in (50, 90):
            with mpmath.workdps(digits):
                values.append(mpmath.mpmathify(f_mp(mpmath.mpf(at))))
        rough, fine = values
        return fine if mpmath.isfinite(fine) and abs(fine - rough) <= 1e-9 * max(abs(fine), mpmath.mpf(10) ** -30) else None
    except Exception:  # noqa: BLE001 - a function mpmath does not have, or no value there
        return None


def _grows_as_an_integer(expr: sp.Basic) -> bool:
    """Whether SymPy computes a part of it exactly at an integer, however large: factorial, binomial, fibonacci, gamma."""
    return any(type(f).__module__.startswith("sympy.functions.combinatorial") or isinstance(f, sp.gamma) for f in expr.atoms(sp.Function))


def _in_decimals(result: sp.Expr, source: sp.Expr) -> sp.Expr:
    """sp.limit works with fractions, and hands 6.6e-34 back as a fraction of two 45-digit integers."""
    if not source.has(sp.Float):
        return result
    return result.replace(lambda e: e.is_Rational and max(abs(e.p), e.q) > 10**9, lambda e: sp.Float(e, 15))


def _limit_by_stirling(expr: sp.Expr, var_sym: sp.Symbol) -> sp.Expr | None:
    """The limit at infinity of a product or quotient with factorials: Stirling's formula in place of each gamma function has the
    same limit, and takes a tenth of the time. None when a gamma function is part of a sum, where the errors would count, or its
    argument does not grow. The caller compares the result with the expression itself."""
    n = sp.Symbol(var_sym.name, positive=True)
    try:
        written = expr.subs(var_sym, n).rewrite(sp.gamma)
        if not written.has(sp.gamma) or written.has(sp.Sum, sp.Integral):
            return None
        log = sp.expand_log(sp.log(written), force=True)
        if log.has(sp.I) or log.free_symbols != {n}:  # (-1)^n * n! has no limit, and the sign of another letter is not known
            return None
        gammas = log.atoms(sp.gamma)
        for g in gammas:
            z = g.args[0]
            if z.free_symbols != {n} or not z.is_polynomial(n) or sp.degree(z, n) != 1 or not sp.LC(z, n).is_positive:
                return None
        plain = log.replace(
            lambda e: isinstance(e, sp.log) and e.args[0] in gammas,
            lambda e: (e.args[0].args[0] - sp.Rational(1, 2)) * sp.log(e.args[0].args[0]) - e.args[0].args[0] + sp.log(2 * sp.pi) / 2)
        if plain.has(sp.gamma):
            return None
        found = sp.limit(plain, n, sp.oo)
        return None if found.has(sp.Limit, sp.nan, sp.zoo, sp.AccumBounds) else sp.simplify(sp.exp(found))
    except Exception:  # noqa: BLE001 - the ordinary way is tried next
        return None


def _check_limit(expr: sp.Expr, var_sym: sp.Symbol, point: sp.Expr, direction: str, result: sp.Expr) -> bool:
    """Evaluate expr ever closer to the limit point from each requested side and compare with the result."""
    params = _fix_parameters(expr.free_symbols | result.free_symbols, var_sym)
    f = expr.subs(params)
    infinite = result in (sp.oo, -sp.oo)
    target = None if infinite else _num(result.subs(params), {})
    if not infinite and target is None:
        return False
    if point in (sp.oo, -sp.oo):
        sign = 1 if point == sp.oo else -1
        # (-1)^n * n! grows at the even numbers only, and every power of ten is even.
        alternates = any(p.base.is_negative and p.exp.has(var_sym) for p in f.atoms(sp.Pow))
        values = []
        for shift in (0, 1) if alternates else (0,):
            ends = [_far_out(f, var_sym, sign * 10**k + shift) for k in (6, 9, 12)]
            if None in ends[:2] and not _grows_as_an_integer(f):
                ends = [_num(f, {var_sym: sp.Integer(sign * 10**k + shift)}) for k in (6, 9, 12)]
            values.append(ends)
    else:
        x0 = point.subs(params)
        if x0.free_symbols:
            return False
        sides = {"+": [1], "-": [-1]}.get(direction, [1, -1])
        values = [[_num(f, {var_sym: x0 + s * sp.Rational(1, 10**k)}) for k in (6, 9, 12)] for s in sides]
    for v_far, v_near, v_nearest in values:
        if v_near is None:
            return False
        if infinite:
            sign = 1 if result == sp.oo else -1
            if v_far is None or abs(v_near) < abs(v_far):
                return False
            if sign * v_near.real > 1e3:
                continue
            # ln(x) is only -21 at 1e-9. Growth that slow has to go on at the same pace three decades nearer the point.
            before = sign * (v_near - v_far).real
            if v_nearest is None or sign * v_near.real < 1 or before < 1 or sign * (v_nearest - v_near).real < 0.9 * before:
                return False
            continue
        gap, before = abs(v_near - target), abs(v_far - target) if v_far is not None else math.inf
        # A limit far below 1 (a formula in SI constants) is met relative to its size, or by a value still moving to it.
        if gap > 1e-3 * abs(target) and (gap > 1e-3 * max(1.0, abs(target)) or gap > max(0.5 * before, 1e-60)):
            return False
    return True


def _check_series(expr: sp.Expr, poly: sp.Expr, var_sym: sp.Symbol, point: sp.Expr, n_terms: int) -> bool:
    """A truncated expansion of order n must agree with expr to O(h^n) near the expansion point."""
    if point.free_symbols or point in (sp.oo, -sp.oo):
        return False
    params = _fix_parameters(expr.free_symbols, var_sym)
    f, p = expr.subs(params), poly.subs(params)
    errs = []
    for h in (sp.Rational(1, 100), sp.Rational(1, 1000)):
        fv, pv = _num(f, {var_sym: point + h}), _num(p, {var_sym: point + h})
        if fv is None or pv is None:
            return False
        errs.append((abs(fv - pv), max(1.0, abs(fv)), float(h)))
    if all(err <= 10.0 * scale * h ** (n_terms - 0.5) for err, scale, h in errs):
        return True
    # sqrt(x) about 1/1000: the steps above leave the range where the expansion holds. How fast the error falls says the same.
    near = min(sp.Integer(1), sp.Abs(sp.nsimplify(point, rational=True) if point.has(sp.Float) else point)) or sp.Integer(1)
    left = [_what_is_left(f - p, {var_sym: point + near * h}) for h in (sp.Rational(1, 100), sp.Rational(1, 1000))]
    return None not in left and bool(left[1] * 10 ** (n_terms - 0.5) <= left[0])


def _check_sum(expr: sp.Expr, var_sym: sp.Symbol, low: sp.Expr, up: sp.Expr, result: sp.Expr) -> tuple[bool, str]:
    """Closed form vs direct partial sums (symbolic upper bound), direct summation, or mpmath.nsum (infinite)."""
    try:
        bound_syms = up.free_symbols - {var_sym}
        if low.is_integer and low.is_number and len(bound_syms) == 1:
            n_sym = next(iter(bound_syms))
            params = _fix_parameters(expr.free_symbols | result.free_symbols, var_sym)
            params.pop(n_sym, None)
            term = expr.subs(params)
            lo = int(low)
            if lo > 10**4 and _grows_as_an_integer(term):
                return False, "not checked"
            for big_n in range(lo, lo + 6):
                direct = sp.Add(*[term.subs(var_sym, k) for k in range(lo, big_n + 1)])
                diff_val = _num(result.subs(params).subs(n_sym, big_n) - direct, {})
                if diff_val is None or abs(diff_val) > 1e-9 * max(1.0, abs(_num(direct, {}) or 1.0)):
                    return False, "closed form disagrees with direct partial sums"
            return True, "closed form matches direct partial sums for 6 values of the bound"
        params = _fix_parameters(expr.free_symbols | result.free_symbols, var_sym)
        term = expr.subs(params)
        target = _num(result.subs(params), {})
        if target is None or not (low.is_number and (up.is_number or up == sp.oo)):
            return False, "not checked"
        if up == sp.oo:
            f_mp = sp.lambdify(var_sym, term, modules="mpmath")
            with mpmath.workdps(30):
                approx = complex(mpmath.nsum(f_mp, [int(low), mpmath.inf]))
            ok = abs(approx - target) <= 1e-8 * max(1.0, abs(target))
            return ok, "mpmath.nsum cross-check" if ok else "mpmath.nsum disagrees with the closed form"
        if int(up) > 10**3 and _grows_as_an_integer(term):
            f_mp = sp.lambdify(var_sym, term, modules="mpmath")
            if int(up) - int(low) > 5000:
                return False, "not checked"
            with mpmath.workdps(40):
                gap = abs(mpmath.fsum(f_mp(mpmath.mpf(k)) for k in range(int(low), int(up) + 1)) - target)
            ok = bool(gap <= 1e-9 * max(1.0, abs(target)))
            return ok, "direct summation" if ok else "direct summation disagrees with the closed form"
        if int(up) - int(low) <= 5000:
            direct = _num(sp.Add(*[term.subs(var_sym, k) for k in range(int(low), int(up) + 1)]), {})
            ok = direct is not None and abs(direct - target) <= 1e-9 * max(1.0, abs(target))
            return ok, "direct summation" if ok else "direct summation disagrees with the closed form"
        added = _added_in_floats(term, var_sym, int(low), int(up))
        if added is not None:
            ok = abs(added - target) <= 1e-9 * max(1.0, abs(target))
            return ok, "direct summation in floating point" if ok else "direct summation disagrees with the closed form"
    except Exception:
        pass
    return False, "not checked"


_EXACT_TERMS = 200  # above them the fraction of 1 + 1/2 + 1/3 + ... has more digits than anybody reads
_ELEMENTARY = (sp.exp, sp.log, sp.sin, sp.cos, sp.tan, sp.sinh, sp.cosh, sp.tanh, sp.Abs)


def _long_sum(expr: sp.Expr, var_sym: sp.Symbol, low: sp.Expr, up: sp.Expr) -> tuple[sp.Expr, bool, str] | None:
    """(value, verified, how) of a sum with many terms: exact where a formula for it is elementary, as for n^2, otherwise in
    decimals, by adding the terms in 30 digits and once more in floating point. None when it has to be left to SymPy."""
    if not (low.is_Integer and up.is_Integer) or up - low < _EXACT_TERMS or expr.is_polynomial(var_sym):
        return None
    factor, expr = expr.as_independent(var_sym, as_Add=False)
    if expr.free_symbols - {var_sym}:
        return None
    first, last = int(low), int(up)
    if last <= 1000 and _grows_as_an_integer(expr) and expr.subs(var_sym, last).is_integer:
        return None
    if not _grows_as_an_integer(expr):
        top = sp.Symbol("N_", integer=True, positive=True)
        try:
            closed = sp.summation(expr, (var_sym, low, top))
            plain = not closed.has(sp.Sum, sp.Piecewise) and all(isinstance(f, _ELEMENTARY) for f in closed.atoms(sp.Function))
            size = mpmath.mag(mpmath.mpmathify(closed.subs(top, up).evalf(20))) if plain else None
        except Exception:  # noqa: BLE001 - no formula
            size = None
        if size is not None and size < 10_000:
            return None
    f_mp = sp.lambdify(var_sym, expr, modules="mpmath")
    try:
        with mpmath.workdps(30):
            if last - first < 200_000:
                value = mpmath.fsum(f_mp(mpmath.mpf(k)) for k in range(first, last + 1))
            else:  # the first terms, and the rest by the Euler-Maclaurin formula
                cut = first + 2000
                value = mpmath.fsum(f_mp(mpmath.mpf(k)) for k in range(first, cut)) + mpmath.sumem(f_mp, [cut, last], tol=mpmath.mpf(10) ** -20)
            value = mpmath.mpmathify(value)
    except Exception:  # noqa: BLE001 - a term without a value
        return None
    if mpmath.im(value) or not mpmath.isfinite(value):
        return None
    result, verified, how = factor * sp.Float(value, 15), False, "added up in 30 digits, without a second method"
    again = _added_in_floats(expr, var_sym, first, last)
    if again is not None and abs(again - float(value)) <= 1e-10 * max(abs(float(value)), 1e-300):
        verified, how = True, "the terms added up in 30 digits, and again in floating point"
    return result, verified, how


def _added_in_floats(expr: sp.Expr, var_sym: sp.Symbol, first: int, last: int) -> float | None:
    """The terms from first to last added up in floating point, or None for more than five million of them."""
    if last - first > 5_000_000:
        return None
    try:
        f_np, parts = sp.lambdify(var_sym, expr, modules=["scipy", "numpy"]), []
        with np.errstate(all="ignore"):
            for start in range(first, last + 1, 500_000):
                k = np.arange(start, min(last + 1, start + 500_000), dtype=float)
                parts.append(math.fsum(np.broadcast_to(np.asarray(f_np(k), dtype=float), k.shape)))
        total = math.fsum(parts)
        return total if math.isfinite(total) else None
    except Exception:  # noqa: BLE001 - a function NumPy does not have
        return None


def _sum_in_numbers(expr: sp.Expr, var_sym: sp.Symbol, low: sp.Expr) -> float | None:
    """The value of an infinite sum without a closed form, when mpmath's extrapolation and the partial sums up to 2^20 terms
    agree on it. An extrapolation alone gives a value for a sum that diverges, 320 for log(1 + 1/n)."""
    if not low.is_Integer or expr.free_symbols - {var_sym}:
        return None
    try:
        f_np, n = sp.lambdify(var_sym, expr, modules=["scipy", "numpy"]), 1 << 20
        k = np.arange(int(low), int(low) + n, dtype=float)
        with np.errstate(all="ignore"):
            terms = np.broadcast_to(np.asarray(f_np(k), dtype=float), k.shape)
        quarter, half, whole = (math.fsum(terms[:n // d]) for d in (4, 2, 1))
        before, after = half - quarter, whole - half
        if abs(after) > 1e-12 * max(1.0, abs(whole)):
            shrinks = after / before if before else math.inf
            if not 0 < shrinks < 0.9:
                return None  # it still grows, or swings
            whole += after * shrinks / (1 - shrinks)
        with mpmath.workdps(30):
            value = complex(mpmath.nsum(sp.lambdify(var_sym, expr, modules="mpmath"), [int(low), mpmath.inf]))
    except Exception:  # noqa: BLE001 - no value: say that there is none
        return None
    return value.real if abs(value - whole) <= 1e-7 * max(1.0, abs(whole)) else None


def _integral_in_numbers(expr: sp.Expr, var_sym: sp.Symbol, low: sp.Expr, up: sp.Expr) -> tuple[float | None, str]:
    """The value of an integral without a closed form when two quadrature rules agree on it, and how it was found."""
    from .analysis import axiom_nintegrate  # imports this module

    try:
        found = axiom_nintegrate(str(expr), str(low), str(up), var_sym.name)
    except ValueError as exc:
        return None, f"no closed form, and no value: {exc}"
    except Exception:  # noqa: BLE001 - no value there
        found = {}
    if found.get("verified") and isinstance(found.get("value"), float):
        return found["value"], f"no closed form; the decimal value is from two quadrature rules that agree ({found['verification']})"
    return None, "no closed form, and two quadrature rules do not agree on a value"


def axiom_calculus(
    expression: str,
    operation: Literal["diff", "integrate", "limit", "series", "sum"],
    variable: str | None = None,
    order: int = 1,
    lower: str | None = None,
    upper: str | None = None,
    point: str | None = None,
) -> dict[str, Any]:
    """Perform symbolic calculus (diff, integrate, limit, series, sum) with numerical cross-checking.

    Without a variable it is x, or the only name in the expression: "t^2*sin(t)" was differentiated by x, which gave 0."""
    letters = quantity_letters(str(expression)) if re.search(r"E\s*\*?\s*I", str(expression)) else {}
    if variable is None:
        names = sorted(s.name for s in safe_parse_expr(expression, local_dict=letters).free_symbols)
        if "x" in names or not names:
            variable = "x"
        elif len(names) == 1:
            variable = names[0]
        else:
            raise ValueError(f"Give the variable: {str(expression)[:120]} has {', '.join(names)} and no x.")
    var_sym = sp.Symbol(_check_safe_string(variable))
    expr = safe_parse_expr(expression, local_dict={**letters, variable: var_sym})
    op = str(operation).strip().lower()
    whole: list[str] = []
    if var_sym not in expr.free_symbols:
        refuse_hidden_variable(expr.free_symbols, var_sym.name)
    else:
        whole = refuse_glued_variable(expr.free_symbols, var_sym.name, str(expression))

    if isinstance(expr, (sp.Tuple, tuple, list)):
        if op == "diff":
            items = [
                axiom_calculus(str(item), operation="diff", variable=variable, order=order)
                for item in expr
            ]
            res_tuple = sp.Tuple(*(safe_parse_expr(item["result"]) for item in items))
            return {
                "operation": "diff",
                "variable": variable,
                "order": int(order),
                "result": str(res_tuple),
                "latex": sp.latex(res_tuple),
                "verified": all(item["verified"] for item in items),
                "method": "element-wise derivative check",
                "items": items,
            }
        raise UnsupportedShapeError(f"Operation '{op}' requires a scalar expression, got container {type(expr).__name__}")

    numeric_value: float | None = None
    verified = False
    method = "not checked"
    one_sided: dict[str, str] | None = None
    result_str = ""
    latex_str = ""

    if op == "diff":
        res_expr = sp.diff(expr, var_sym, int(order))
        if res_expr.has(sp.Derivative) and expr.has(sp.Abs, sp.sign):  # |x| of a complex x has no derivative, only unevaluated parts
            real = {s: sp.Symbol(s.name, real=True) for s in expr.free_symbols}
            res_expr = sp.diff(expr.subs(real), real[var_sym], int(order)).subs({r: s for s, r in real.items()})
        result_str = str(res_expr)
        latex_str = sp.latex(res_expr)
        verified = _check_derivative(expr, res_expr, var_sym, int(order))
        method = "mpmath.diff at sample points" if verified else "numeric derivative check failed or not applicable"

    elif op == "integrate":
        if lower is not None and upper is not None:
            low_expr = safe_parse_expr(str(lower), local_dict={variable: var_sym})
            up_expr = safe_parse_expr(str(upper), local_dict={variable: var_sym})
            res_expr = sp.integrate(expr, (var_sym, low_expr, up_expr))
            result_str = str(res_expr)
            latex_str = sp.latex(res_expr)
            diverges = res_expr.has(sp.nan, sp.zoo) or res_expr in (sp.oo, -sp.oo)
            if diverges:
                method = "not checked: the integral does not converge, so it has no finite value"
            # Free parameters (integrand or bounds) are pinned to fixed sample values so the closed form can still be
            # cross-checked against mpmath.quad; numeric_value is only reported for a parameter-free integral.
            params = _fix_parameters(expr.free_symbols | low_expr.free_symbols | up_expr.free_symbols, var_sym)
            pinned = res_expr.subs(params)  # also resolves Piecewise convergence conditions on the parameters
            open_form = pinned.has(sp.Integral)
            sym_val = None if open_form else _num(pinned, {})
            if not params and sym_val is not None and abs(sym_val.imag) < 1e-12:
                numeric_value = float(sym_val.real)
            if open_form and not params and not diverges:
                numeric_value, method = _integral_in_numbers(expr, var_sym, low_expr, up_expr)
            quad_val = None if diverges or open_form else _quad(expr.subs(params), var_sym, low_expr.subs(params), up_expr.subs(params))
            if quad_val is not None:
                if numeric_value is None and not params and abs(quad_val.imag) < 1e-9:
                    numeric_value = float(quad_val.real)
                if sym_val is not None:
                    verified = abs(sym_val - quad_val) <= 1e-5 * max(1.0, abs(quad_val))
                    method = "mpmath.quad cross-check" + (" (parameters pinned)" if params else "")
        else:
            res_expr = sp.integrate(expr, var_sym)
            result_str = str(res_expr)
            latex_str = sp.latex(res_expr)
            # Verify indefinite integral by differentiating back (symbolically, then numerically)
            if not res_expr.has(sp.Integral):
                back = sp.diff(res_expr, var_sym) - expr
                verified, method = _zero_check(back, "d/dx of the antiderivative equals the integrand", (expr,))

    elif op == "limit":
        raw_pt = str(point if point is not None else "0").strip()
        direction = "+-"
        if raw_pt.endswith("+") and len(raw_pt) > 1:
            direction = "+"
            raw_pt = raw_pt[:-1].strip()
        elif raw_pt.endswith("-") and len(raw_pt) > 1:
            direction = "-"
            raw_pt = raw_pt[:-1].strip()
        pt_expr = safe_parse_expr(raw_pt, local_dict={variable: var_sym})
        quick = _limit_by_stirling(expr, var_sym) if pt_expr is sp.oo and _grows_as_an_integer(expr) else None
        try:
            res_expr = quick if quick is not None and _check_limit(expr, var_sym, pt_expr, direction, quick) else _in_decimals(
                sp.limit(expr, var_sym, pt_expr, dir=direction), expr)
        except ValueError as exc:  # sympy: "The limit does not exist since left hand limit = ..."
            if direction != "+-" or "does not exist" not in str(exc):
                raise
            res_expr = sp.zoo
        if direction == "+-" and res_expr is sp.zoo and pt_expr.is_finite:
            # Two different one-sided limits (1/x at 0, sign(x) at 0): the two-sided limit does not exist.
            left = sp.limit(expr, var_sym, pt_expr, dir="-")
            right = sp.limit(expr, var_sym, pt_expr, dir="+")
            if left != right:
                one_sided = {"left": str(left), "right": str(right)}
                result_str = f"does not exist (left limit {left}, right limit {right})"
                latex_str = rf"\text{{does not exist: }} \lim_{{{sp.latex(var_sym)}\to {sp.latex(pt_expr)}^-}} = {sp.latex(left)},\ \lim_{{{sp.latex(var_sym)}\to {sp.latex(pt_expr)}^+}} = {sp.latex(right)}"
                verified = _check_limit(expr, var_sym, pt_expr, "-", left) and _check_limit(expr, var_sym, pt_expr, "+", right)
                method = "both one-sided limits checked numerically; they differ" if verified else "one-sided limits not confirmed"
        if one_sided is None:
            result_str = str(res_expr)
            latex_str = sp.latex(res_expr)
            if not res_expr.free_symbols:
                cval = _num(res_expr, {})
                if cval is not None and abs(cval.imag) < 1e-12:
                    numeric_value = float(cval.real)
            if not isinstance(res_expr, sp.Limit):
                verified = _check_limit(expr, var_sym, pt_expr, direction, res_expr)
                method = "numeric approach from each side" if verified else "numeric approach did not confirm the limit"

    elif op == "series":
        pt_expr = safe_parse_expr(str(point if point is not None else "0"), local_dict={variable: var_sym})
        n_terms = int(order) if int(order) > 1 else 6
        ser = sp.series(expr, var_sym, pt_expr, n=n_terms)
        poly = ser.removeO()
        result_str = str(poly)
        latex_str = sp.latex(ser)
        verified = _check_series(expr, poly, var_sym, pt_expr, n_terms)
        method = "truncation error scales as h^n" if verified else "truncation error check failed or not applicable"

    elif op == "sum":
        low_expr = safe_parse_expr(str(lower if lower is not None else "1"), local_dict={variable: var_sym})
        up_expr = safe_parse_expr(str(upper if upper is not None else "n"), local_dict={variable: var_sym})
        added = _long_sum(expr, var_sym, low_expr, up_expr)
        res_simplified = added[0] if added else sp.simplify(sp.summation(expr, (var_sym, low_expr, up_expr)))
        result_str = str(res_simplified)
        latex_str = sp.latex(res_simplified)
        if res_simplified.has(sp.Sum) and up_expr == sp.oo and not res_simplified.free_symbols:
            numeric_value = _sum_in_numbers(expr, var_sym, low_expr)
            method = ("no closed form, and no value: the sum may not converge, or two methods do not agree on it" if numeric_value is None
                      else "no closed form; the decimal value is from an extrapolation and the partial sums, which agree")
        elif not res_simplified.free_symbols:
            cval = _num(res_simplified, {})
            if cval is not None and abs(cval.imag) < 1e-12:
                numeric_value = float(cval.real)
        if added:
            verified, method = added[1:]
        elif not res_simplified.has(sp.Sum):
            verified, method = _check_sum(expr, var_sym, low_expr, up_expr, res_simplified)
    else:
        raise ValueError(f"Unsupported calculus operation: {operation!r}")

    cid = _canonical_id(
        "axiom_calculus",
        {
            "expression": expression,
            "operation": op,
            "variable": variable,
            "order": order,
            "lower": lower,
            "upper": upper,
            "point": point,
            "result": result_str,
        },
    )
    return {
        "expression": str(expr),
        "operation": op,
        "variable": variable,
        "result": result_str,
        "latex": latex_str,
        "numeric_value": numeric_value,
        "verified": verified,
        "verification": method,
        "one_sided": one_sided,
        **quantities_note(whole),
        "canonical_id": cid,
    }


def axiom_nsolve(
    equation: str,
    variable: str | None = None,
    lower: float = -10.0,
    upper: float = 10.0,
    samples: int = 400,
) -> dict[str, Any]:
    """Real roots of a univariate equation on [lower, upper]: sign-change and |f| local-minimum scan, refined with
    mpmath.findroot, each root kept only if its residual vanishes (which drops poles such as tan(x) = 0 at pi/2).

    The numeric fallback when no closed form exists (x = cos(x), x*exp(x) = 3). A scan cannot prove that it found
    every root, so `complete` is always None."""
    # "lambda" is a keyword of Python and of SymPy's parser, and the usual name of a root: SymPy spells it "lamda".
    equation = re.sub(r"\blambda\b", "lamda", equation)
    variable = "lamda" if variable == "lambda" else variable
    lhs, rhs, _ = safe_parse_equation(equation)
    if isinstance(lhs, (sp.Tuple, tuple, list)) or isinstance(rhs, (sp.Tuple, tuple, list)):
        if not (isinstance(lhs, (sp.Tuple, tuple, list)) and isinstance(rhs, (sp.Tuple, tuple, list))):
            raise UnsupportedShapeError("Shape mismatch in equation: cannot equate container to scalar")
        raise UnsupportedShapeError(f"Operation 'nsolve' requires a scalar equation, got container {type(lhs).__name__}")
    try:
        f_expr = lhs - rhs
    except TypeError as exc:
        raise UnsupportedShapeError(f"Cannot form residual for numeric solve: {exc}") from exc
    if isinstance(f_expr, (sp.Tuple, tuple, list)):
        raise UnsupportedShapeError(f"Operation 'nsolve' requires a scalar equation, got container {type(f_expr).__name__}")
    free = sorted(f_expr.free_symbols, key=lambda s: s.name)
    if variable:
        sym = next((s for s in free if s.name == variable), sp.Symbol(variable))
    elif len(free) == 1:
        sym = free[0]
    else:
        raise ValueError(f"Specify the variable: the equation has free symbols {[s.name for s in free]}.")
    if f_expr.free_symbols - {sym}:
        raise ValueError("Numeric root finding needs every parameter to have a value; only the unknown may be free.")
    lo, hi = float(lower), float(upper)
    if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
        raise ValueError("The search interval needs finite bounds with lower < upper.")
    n = max(20, min(5000, int(samples)))
    f_mp = sp.lambdify(sym, f_expr, modules="mpmath")

    def fval(x: float) -> float | None:
        try:
            v = complex(f_mp(mpmath.mpf(x)))
        except Exception:
            return None
        return v.real if math.isfinite(v.real) and abs(v.imag) <= 1e-9 * max(1.0, abs(v.real)) else None

    xs = [lo + (hi - lo) * i / n for i in range(n + 1)]
    ys = [fval(x) for x in xs]
    seeds: list[tuple[float, float] | float] = []
    for i in range(n):
        a, b = ys[i], ys[i + 1]
        if a is None or b is None:
            continue
        if a == 0:
            seeds.append(xs[i])
        elif a * b < 0:
            seeds.append((xs[i], xs[i + 1]))
        elif 0 < i and ys[i - 1] is not None and abs(a) <= abs(ys[i - 1]) and abs(a) <= abs(b):  # type: ignore[arg-type]
            seeds.append(xs[i])  # local minimum of |f|: a tangent (even-multiplicity) root may sit here
    roots: list[sp.Float] = []
    tol = 1e-9
    with mpmath.workdps(30):
        for seed in seeds:
            try:
                if isinstance(seed, tuple):
                    r = mpmath.findroot(f_mp, seed, solver="illinois")
                else:
                    r = mpmath.findroot(f_mp, mpmath.mpf(seed))
                r = complex(r)
            except Exception:
                continue
            if abs(r.imag) > 1e-12 or not (lo - 1e-9 <= r.real <= hi + 1e-9):
                continue
            res = _num(f_expr, {sym: sp.Float(r.real, 30)})
            if res is None or abs(res) > tol * max(1.0, abs(r.real)):
                continue
            if all(abs(float(r.real) - float(q)) > 1e-7 * max(1.0, abs(r.real)) for q in roots):
                roots.append(sp.Float(r.real, 15))
    roots.sort()
    residuals = [float(abs(_num(f_expr, {sym: q}) or 0.0)) for q in roots]
    cid = _canonical_id("axiom_nsolve", {"equation": equation, "variable": sym.name, "interval": [lo, hi], "roots": [str(r) for r in roots]})
    return {
        "equation": str(sp.Eq(lhs, rhs)),
        "variable": sym.name,
        "roots": [str(r) for r in roots],
        "residuals": residuals,
        "interval": [lo, hi],
        "samples": n,
        "method": "sign-change / |f| minimum scan + mpmath.findroot refinement, residual-checked",
        "verified": bool(roots) and all(r <= tol for r in residuals),
        "complete": None,
        "note": "Real roots only; roots outside the interval or closer together than the grid spacing may be missed.",
        "canonical_id": cid,
    }


_ORDER = r"(?:(?:\^|\*\*)?\s*(?:\(\s*)?([1-9])(?:\s*\))?)?"
_NAME = r"([A-Za-z](?:[a-z]{2,}|_[A-Za-z0-9]+)?)"
_BELOW = rf"d\s*{_NAME}{_ORDER}"
_LEIBNIZ = [re.compile(form) for form in (
    rf"\(\s*\(\s*d{_ORDER}\s*{_NAME}\s*\)\s*/\s*\(\s*{_BELOW}\s*\)\s*\)",  # \frac{dy}{dx} as it is spelled out
    rf"\(\s*d{_ORDER}\s*{_NAME}\s*\)\s*/\s*\(\s*{_BELOW}\s*\)",
    rf"(?<![A-Za-z_])d{_ORDER}\s*{_NAME}(?:\s*\(\s*[A-Za-z]\w*\s*\))?\s*/\s*{_BELOW}(?![A-Za-z_])",
)]
_OPERATOR = re.compile(rf"(?<![A-Za-z_])d{_ORDER}\s*/\s*{_BELOW}\s*(?:\(\s*{_NAME}\s*(?:\(\s*[A-Za-z]\w*\s*\)\s*)?\)|{_NAME}(?:\s*\(\s*[A-Za-z]\w*\s*\))?(?![A-Za-z_]))")


def leibniz_to_primes(text: str, found: list[tuple[str, str]] | None = None) -> str:
    """dy/dx, d^2y/dx^2, (dy)/(dx) and d/dx y as y' and y''. `found` receives the (function, variable) of each."""
    def primes(order: str | None, name: str, var: str, below: str | None, whole: str) -> str:
        if (order or "1") != (below or "1"):
            raise ValueError(f"The orders above and below the line differ in {whole}.")
        if found is not None:
            found.append((name, var))
        return name + "'" * int(order or 1)

    for form in _LEIBNIZ:
        text = form.sub(lambda m: primes(m[1], m[2], m[3], m[4], m[0]), text)
    # d/dx sin(x) and d/dx x^3 are derivatives of a formula, and no equation for a function named sin or x
    return _OPERATOR.sub(lambda m: m[0] if (name := m[4] or m[5]) in ("e", m[2]) or _FUNCTION_LIKE.fullmatch(name) else primes(m[1], name, m[2], m[3], m[0]), text)


def _normalize_ode_primes(text: str, func_name: str, var_name: str) -> str:
    """Convert dy/dx and prime notation like y''(x), y'(x), y'', y' into Derivative(y(x), x, n)."""
    named: list[tuple[str, str]] = []
    text = leibniz_to_primes(text, named)
    for name, var in named:
        if name != func_name:
            raise ValueError(f"d{name}/d{var} is the derivative of {name}, but the equation is solved for {func_name}({var_name}). "
                             f"Give func='{name}({var})', or solve a system of equations with dynamis_simulate_ode.")
        if var != var_name:
            raise ValueError(f"d{name}/d{var} has the variable {var}, but the function is given as {func_name}({var_name}). Give func='{name}({var})'.")
    f_esc = re.escape(func_name)
    v_esc = re.escape(var_name)

    def _repl_with_arg(match: re.Match[str]) -> str:
        primes = len(match.group(1))
        return f"Derivative({func_name}({var_name}), {var_name}, {primes})" if primes > 1 else f"Derivative({func_name}({var_name}), {var_name})"

    # (?<![A-Za-z_]) rather than \b: "2y" and "3y'" have no word boundary between the coefficient and the name
    out = re.sub(rf"(?<![A-Za-z_]){f_esc}('+)+\s*\(\s*{v_esc}\s*\)", _repl_with_arg, text)

    def _repl_bare_prime(match: re.Match[str]) -> str:
        primes = len(match.group(1))
        return f"Derivative({func_name}({var_name}), {var_name}, {primes})" if primes > 1 else f"Derivative({func_name}({var_name}), {var_name})"

    out = re.sub(rf"(?<![A-Za-z_]){f_esc}('+)+", _repl_bare_prime, out)
    # Also replace bare func_name not followed by '(' with func_name(var_name)
    out = re.sub(rf"(?<![A-Za-z_]){f_esc}\b(?!\s*\()", f"{func_name}({var_name})", out)
    return out


def axiom_dsolve(
    equation: str,
    func: str = "y(x)",
    ics: dict[str, float | int | str] | None = None,
) -> dict[str, Any]:
    """Solve an ordinary differential equation symbolically via sympy.dsolve and verify the solution."""
    func_clean = _check_safe_string(func)
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)$", func_clean)
    if m:
        func_name, var_name = m.group(1), m.group(2)
    else:
        func_name, var_name = func_clean, "x"

    equation = _check_safe_string(equation, (func_name, var_name))
    var_sym = sp.Symbol(var_name)
    func_cls = sp.Function(func_name)
    y_of_x = func_cls(var_sym)
    local_env = {**quantity_letters(equation), var_name: var_sym, func_name: func_cls}

    norm_eq = _normalize_ode_primes(equation, func_name, var_name)
    lhs, rhs, eq_obj = safe_parse_equation(norm_eq, local_dict=local_env)
    if isinstance(eq_obj, sp.Eq) and not eq_obj.has(sp.Derivative):
        # "n = 0" with func s(x) once reached sympy.dsolve and crashed with IndexError; say what is wrong instead.
        raise UnsupportedShapeError(
            f"'{equation[:80]}' is not a differential equation in {func_name}({var_name}): it has no derivative")
    if isinstance(lhs, (sp.Tuple, tuple, list)) or isinstance(rhs, (sp.Tuple, tuple, list)):
        raise UnsupportedShapeError(
            f"Operation 'dsolve' requires a scalar ODE, got container {type(lhs if isinstance(lhs, (sp.Tuple, tuple, list)) else rhs).__name__}"
        )

    names = {*map(str, eq_obj.free_symbols), func_name, var_name}
    whole = refuse_glued_variable(names, func_name, equation) + refuse_glued_variable(names, var_name, equation)
    # A decimal in a stated problem ("x(0) = 0.1", "0.3 x'") is exact: solve with rationals so the constants come out
    # as -37/130, not -0.284615384615385.
    if eq_obj.has(sp.Float):
        eq_obj = sp.Eq(sp.nsimplify(eq_obj.lhs, rational=True), sp.nsimplify(eq_obj.rhs, rational=True))
    parsed_ics: dict[Any, Any] | None = None
    if ics:
        parsed_ics = {}
        for k, v in ics.items():
            k_str = str(k).strip()
            v_expr = safe_parse_expr(str(v), local_dict=local_env)
            if v_expr.has(sp.Float):
                v_expr = sp.nsimplify(v_expr, rational=True)
            # Match y(x0), y'(x0), y''(x0)
            m_ic = re.match(rf"^{re.escape(func_name)}('*)\s*\(\s*(.+)\s*\)$", k_str)
            if m_ic:
                primes = len(m_ic.group(1))
                pt_expr = safe_parse_expr(m_ic.group(2), local_dict=local_env)
                if primes == 0:
                    key_expr = func_cls(pt_expr)
                else:
                    key_expr = sp.Derivative(y_of_x, var_sym, primes).subs(var_sym, pt_expr)
                parsed_ics[key_expr] = v_expr
            else:
                key_expr = safe_parse_expr(k_str, local_dict=local_env)
                parsed_ics[key_expr] = v_expr

    try:
        if sp.ode_order(eq_obj, y_of_x) > 1 and any(a.has(y_of_x) for f in eq_obj.atoms(sp.Function) if f.func != func_cls for a in f.args):
            raise NotImplementedError("the pendulum and its like")  # sympy searches for minutes and ends in an unsolved integral
        sol = sp.dsolve(eq_obj, y_of_x, ics=parsed_ics)
    except (NotImplementedError, TypeError, AttributeError, IndexError) as exc:
        raise NotImplementedError(
            f"could not solve {equation[:200]!r} in closed form"
            + (" with these initial conditions" if parsed_ics else "") + ". dynamis_simulate_ode solves it numerically: write it as first-order "
            "equations in rhs (y'' as v' with y' = v) and give every constant its number.") from exc
    verified = False
    try:
        chk = sp.checkodesol(eq_obj, sol, func=y_of_x)
        if isinstance(chk, tuple):
            verified = bool(chk[0])
        elif isinstance(chk, list):
            verified = all(bool(item[0]) for item in chk)
    except Exception:
        verified = False

    if isinstance(sol, list):
        sol_str = [str(s) for s in sol]
        rhs_str = [str(s.rhs) if isinstance(s, sp.Equality) else str(s) for s in sol]
        latex_str = ", ".join(sp.latex(s) for s in sol)
    else:
        sol_str = str(sol)
        rhs_str = str(sol.rhs) if isinstance(sol, sp.Equality) else str(sol)
        latex_str = sp.latex(sol)

    cid = _canonical_id(
        "axiom_dsolve",
        {"equation": equation, "func": func, "ics": ics or {}, "solution": sol_str},
    )
    return {
        "equation": str(eq_obj),
        "func": f"{func_name}({var_name})",
        "solution": sol_str,
        "rhs": rhs_str,
        "latex": latex_str,
        "verified": verified,
        **quantities_note(whole),
        "canonical_id": cid,
    }


def _as_fractions(matrix: sp.Matrix) -> sp.Matrix:
    return matrix.applyfunc(lambda v: sp.nsimplify(v, rational=True) if v.has(sp.Float) else v)


def _needs_decimals(matrix: sp.Matrix) -> bool:
    """Whether the eigenvalues of a matrix of numbers have no short exact form. The roots of a cubic or quartic in radicals
    fill a page, and the eigenvectors of a 4x4 matrix of integers then took minutes."""
    if matrix.rows <= 2:
        return False
    try:
        factors = sp.factor_list(matrix.charpoly(sp.Dummy("s")).as_expr())[1]
        return any(sp.degree(p) > 2 for p, _ in factors)
    except (sp.PolynomialError, NotImplementedError):
        return True


def eigenpair_holds(matrix: sp.Matrix, value: sp.Expr, vector: sp.Matrix) -> bool:
    """Whether M v = lambda v with v != 0: exactly, or to eight digits in every row when a number is a rounded decimal.
    Row by row, because the size of the whole matrix would let any small eigenvalue of a stiff one pass."""
    if vector == sp.zeros(matrix.rows, 1):
        return False
    if not (value.has(sp.Float) or vector.has(sp.Float) or matrix.has(sp.Float)) or matrix.free_symbols:
        return bool(sp.simplify(matrix * vector - value * vector) == sp.zeros(matrix.rows, 1))
    m, v = (np.array(a.evalf(20).tolist(), dtype=complex) for a in (matrix, vector))
    lam = complex(value.evalf(20))
    return bool(np.all(np.abs(m @ v - lam * v) <= 1e-8 * (np.abs(m) @ np.abs(v) + abs(lam) * np.abs(v))))


def _eigenvalues_in_digits(matrix: sp.Matrix) -> list[tuple[Any, int]]:
    """[(eigenvalue, multiplicity)] at the working precision of mpmath. The multiplicity comes from the factors of the
    characteristic polynomial: the distance between two values says nothing about it in a stiff matrix."""
    if all(v.is_Rational for v in matrix):
        polynomial = matrix.charpoly()
        s = polynomial.gen  # SymPy may put its own symbol in the place of the one it is given
        factors = sp.factor_list(polynomial.as_expr(), s)[1]
        return [(mpmath.mpmathify(r), int(count)) for p, count in factors
                for r in sp.Poly(p, s).nroots(n=mpmath.mp.dps - 5, maxsteps=1000)]
    m = mpmath.matrix([[mpmath.mpmathify(v.evalf(mpmath.mp.dps)) for v in matrix.row(i)] for i in range(matrix.rows)])
    left, size, out = list(mpmath.eig(m, left=False, right=False)), mpmath.mnorm(m, 1) or mpmath.mpf(1), []
    while left:
        # entries with roots in them: a k-fold value comes out spread by the k-th root of the precision
        same = [v for v in left if abs(v - left[0]) <= mpmath.mpf(10) ** -12 * size]
        left = [v for v in left if not any(v is w for w in same)]
        out.append((mpmath.fsum(same) / len(same), len(same)))
    return out


def _spectrum_in_decimals(matrix: sp.Matrix) -> tuple[list[tuple[str, int, list[list[str]]]], bool]:
    """([(eigenvalue, multiplicity, eigenvectors)], whether M v = lambda v holds for all) of a matrix of numbers."""
    n = matrix.rows

    def text(z: Any, size: Any) -> str:
        re_part, im_part = (0.0 if abs(p) < mpmath.mpf(10) ** -35 * size else float(p) for p in (mpmath.re(z), mpmath.im(z)))
        if not im_part:
            return f"{re_part:.12g}"
        return f"{re_part:.12g} {'-' if im_part < 0 else '+'} {abs(im_part):.12g}*I" if re_part else f"{im_part:.12g}*I"

    out: list[tuple[str, int, list[list[str]]]] = []
    with mpmath.workdps(60):
        m = mpmath.matrix([[mpmath.mpmathify(v.evalf(60)) for v in matrix.row(i)] for i in range(n)])
        size = mpmath.mnorm(m, 1) or mpmath.mpf(1)
        for value, count in sorted(_eigenvalues_in_digits(matrix), key=lambda r: (float(mpmath.re(r[0])), float(mpmath.im(r[0])))):
            _, stretch, rows = mpmath.svd_c(m - value * mpmath.eye(n))
            basis = []
            for k in range(n - 1, -1, -1):
                if k < n - 1 and stretch[k] > mpmath.mpf(10) ** -25 * size:
                    break
                v = [mpmath.conj(rows[k, j]) for j in range(n)]
                largest = max(v, key=abs)
                basis.append([text(c / largest, 1) for c in v])
            out.append((text(value, size), count, basis))
    held = sum(count for _, count, _ in out) == n and all(basis for _, _, basis in out) and all(
        eigenpair_holds(matrix, safe_parse_expr(value), sp.Matrix([safe_parse_expr(c) for c in v])) for value, _, basis in out for v in basis)
    return out, held


def axiom_linalg(
    matrix: list[list[float | int | str]],
    operation: Literal["eigen", "det", "inv", "rref", "svd", "nullspace", "charpoly", "solve"],
    rhs: list[float | int | str] | None = None,
) -> dict[str, Any]:
    """Perform exact/symbolic linear algebra operations on a matrix with verification."""
    if not matrix or not all(isinstance(row, list) and len(row) == len(matrix[0]) for row in matrix):
        raise ValueError("Matrix must be a non-empty rectangular 2D list.")

    parsed_rows = [[safe_parse_expr(str(cell)) for cell in row] for row in matrix]
    M = sp.Matrix(parsed_rows)
    # 0.1 is meant as 1/10: with floats a right result failed its own check, because M*x - b came out as 1e-17 and not as 0.
    decimals = M.has(sp.Float) or any(isinstance(v, float) for v in rhs or [])
    if decimals:
        M = _as_fractions(M)

    def shown(value: Any) -> Any:
        return value.evalf(15) if decimals else value

    rows, cols = M.rows, M.cols
    is_square = rows == cols

    op = str(operation).strip().lower()
    numeric = not M.free_symbols
    det_val: sp.Expr | None = sp.simplify(M.det()) if is_square else None
    det_str: str | None = str(shown(det_val)) if det_val is not None else None
    trace_str: str | None = str(shown(sp.simplify(M.trace()))) if is_square else None
    rank_val: int = int(M.rank())
    eigen_dict: dict[str, int] | None = None
    hard = is_square and numeric and _needs_decimals(M)
    # Eigenvalues are a side summary: computed for numeric matrices up to 4x4 or when asked for. A symbolic 4x4
    # goes through the quartic formula and can stall a tool call that only wanted a determinant.
    if is_square and (op in ("eigen", "charpoly") or (numeric and rows <= 4)):
        try:
            if hard:
                eigen_dict = {}
                for v, n, _ in _spectrum_in_decimals(M)[0]:
                    eigen_dict[v] = eigen_dict.get(v, 0) + n
            else:
                eigen_dict = {str(shown(sp.simplify(k))): int(v) for k, v in M.eigenvals().items()}
        except Exception:
            eigen_dict = None

    verified = False
    result_out: Any = None
    latex_out = ""
    free_params: list[str] = []

    if op == "det":
        if not is_square:
            raise ValueError("Determinant requires a square matrix.")
        d = det_val
        result_out = str(shown(d))
        latex_out = sp.latex(shown(d))
        # Independent second algorithm (Berkowitz vs the default Bareiss elimination)
        verified = bool(sp.simplify(M.det(method="berkowitz") - d) == 0)

    elif op == "inv":
        if not is_square:
            raise ValueError("Matrix inverse requires a square matrix.")
        if det_val == 0:
            raise ValueError("Matrix is singular (determinant is 0) and cannot be inverted.")
        inv_M = sp.simplify(M.inv())
        prod = sp.simplify(M * inv_M - sp.eye(rows))
        verified = bool(prod == sp.zeros(rows, cols))
        result_out = [[str(shown(inv_M[i, j])) for j in range(cols)] for i in range(rows)]
        latex_out = sp.latex(shown(inv_M))

    elif op == "eigen":
        if not is_square:
            raise ValueError("Eigenvalue/eigenvector decomposition requires a square matrix.")
        spectrum, all_ok = _spectrum_in_decimals(M) if hard else ([], True)
        evects = [] if hard else M.eigenvects()
        eig_list: list[dict[str, Any]] = []
        for value, count, vectors in spectrum:
            eig_list.append({"eigenvalue": value, "multiplicity": count, "eigenvectors": vectors})
        for val, mult, basis in evects:
            val_simp = sp.simplify(val)
            vecs_str = []
            for v in basis:
                v_simp = sp.simplify(v)
                vecs_str.append([str(shown(v_simp[i, 0])) for i in range(rows)])
                diff_v = sp.simplify(M * v_simp - val_simp * v_simp)
                if diff_v != sp.zeros(rows, 1):
                    all_ok = False
            eig_list.append({
                "eigenvalue": str(shown(val_simp)),
                "multiplicity": int(mult),
                "eigenvectors": vecs_str,
            })
        verified = all_ok
        result_out = eig_list
        latex_out = ", ".join(f"\\lambda = {v} \\text{{ (mult. {m})}}" for v, m in
                              ([(v, m) for v, m, _ in spectrum] if hard else [(sp.latex(shown(v)), m) for v, m, _ in evects]))

    elif op == "rref":
        rref_M, pivots = M.rref()
        result_out = {
            "rref": [[str(shown(sp.simplify(rref_M[i, j]))) for j in range(cols)] for i in range(rows)],
            "pivots": [int(p) for p in pivots],
        }
        latex_out = sp.latex(rref_M)
        verified = len(pivots) == rank_val

    elif op == "svd":
        gram = M.H * M
        # sum(sigma_i^2) equals the squared Frobenius norm, trace(M^H M)
        frob = gram.trace()
        if numeric and _needs_decimals(gram):
            sizes = np.linalg.svd(np.array(M.evalf(20).tolist(), dtype=complex), compute_uv=False)
            sizes = np.concatenate([sizes, np.zeros(cols - len(sizes))])
            svals = [sp.Float(float(s), 15) for s in sizes]
            verified = bool(abs(float(np.sum(sizes**2)) - float(sp.re(frob))) <= 1e-9 * abs(float(sp.re(frob))))
        else:
            svals = [sp.simplify(s) for s in M.singular_values()]
            verified = bool(sp.simplify(sp.Add(*[s**2 for s in svals]) - frob) == 0)
        result_out = {"singular_values": [str(shown(s)) for s in svals]}
        latex_out = sp.latex([shown(s) for s in svals])

    elif op == "nullspace":
        ns = M.nullspace()
        basis_out = []
        all_ok = True
        for v in ns:
            v_simp = sp.simplify(v)
            basis_out.append([str(shown(v_simp[i, 0])) for i in range(cols)])
            if sp.simplify(M * v_simp) != sp.zeros(rows, 1):
                all_ok = False
        result_out = basis_out
        latex_out = sp.latex(ns)
        verified = all_ok

    elif op == "charpoly":
        if not is_square:
            raise ValueError("Characteristic polynomial requires a square matrix.")
        lam = sp.Symbol("lambda")
        cp = M.charpoly(lam)
        cp_expr = sp.expand(cp.as_expr())
        result_out = str(shown(cp_expr))
        latex_out = sp.latex(shown(cp_expr))
        # Cayley-Hamilton: p(M) = 0, plus the trace and determinant coefficients
        coeffs = cp.all_coeffs()
        p_of_m = sp.zeros(rows, rows)
        for c in coeffs:
            p_of_m = p_of_m * M + c * sp.eye(rows)
        verified = bool(
            sp.simplify(p_of_m) == sp.zeros(rows, rows)
            and sp.simplify(coeffs[1] + M.trace()) == 0
            and sp.simplify(coeffs[-1] - (-1) ** rows * det_val) == 0
        )

    elif op == "solve":
        if rhs is None:
            raise ValueError("operation='solve' requires the 'rhs' vector parameter.")
        if len(rhs) != rows:
            raise ValueError(f"RHS vector length ({len(rhs)}) must match matrix row count ({rows}).")
        b_vec = _as_fractions(sp.Matrix([safe_parse_expr(str(x)) for x in rhs]))
        # Gauss-Jordan handles singular and non-square systems: a unique solution, a parametric family, or none.
        try:
            x_sol, params = M.gauss_jordan_solve(b_vec)
        except ValueError as exc:
            raise ValueError(f"Linear system is inconsistent (no solution): {exc}") from exc
        x_sol = sp.simplify(x_sol)
        residual = sp.simplify(M * x_sol - b_vec)
        verified = bool(residual == sp.zeros(rows, 1))
        result_out = [str(shown(x_sol[i, 0])) for i in range(cols)]
        latex_out = sp.latex(shown(x_sol))
        free_params = [str(t) for t in params]

    else:
        raise ValueError(f"Unsupported linear algebra operation: {operation!r}")

    cid = _canonical_id("axiom_linalg", {"matrix": matrix, "operation": op, "rhs": rhs, "result": result_out})
    return {
        "operation": op,
        "shape": [rows, cols],
        "result": result_out,
        "latex": latex_out,
        "eigenvalues": eigen_dict,
        "determinant": det_str,
        "trace": trace_str,
        "rank": rank_val,
        "verified": verified,
        "free_parameters": free_params,
        "canonical_id": cid,
    }


def _sample_value(sym: sp.Symbol, regime: int, rng: random.Random) -> sp.Basic:
    """A random test value for sym that respects its assumptions. Unconstrained symbols rotate through positive
    reals, negative reals and complex values: an identity that only holds for positive reals (sqrt(x^2) = x,
    log(x*y) = log(x) + log(y)) is not a general identity, and positive-only sampling would wrongly accept it."""
    def r(lo: float, hi: float) -> sp.Rational:
        return sp.Rational(str(round(rng.uniform(lo, hi), 6)))

    if sym.is_integer:
        lo = 1 if sym.is_positive else (0 if sym.is_nonnegative else -6)
        hi = -1 if sym.is_negative else 9
        return sp.Integer(rng.randint(min(lo, hi), max(lo, hi)))
    if sym.is_positive:
        return r(0.25, 2.75)
    if sym.is_nonnegative:
        return r(0.0, 2.75)
    if sym.is_negative:
        return -r(0.25, 2.75)
    if sym.is_real or regime < 2:
        return r(0.25, 2.75) if regime % 2 == 0 else -r(0.25, 2.75)
    return r(-2.0, 2.0) + sp.I * r(-1.5, 1.5)


def _is_symbolic_zero(diff_expr: sp.Expr) -> bool:
    try:
        if sp.expand(diff_expr) == 0 or sp.cancel(diff_expr) == 0:
            return True
        if sp.simplify(diff_expr) == 0:
            return True
        return bool(sp.simplify(sp.trigsimp(sp.expand_trig(diff_expr))) == 0)
    except Exception:
        return False


def exact_decimals(text: Any, assumptions: dict[str, str] | None = None, local_dict: dict[str, Any] | None = None) -> tuple[sp.Basic, bool]:
    """(the expression with its decimals as fractions, whether one of them looks rounded: twelve digits or more, as in a
    computed 0.333333333333333). As a float "1 + 1e-20" is 1 before anything could be compared."""
    if isinstance(text, sp.Basic):
        floats = {f: sp.Rational(str(f)) for f in text.atoms(sp.Float) if f.is_finite and abs(int(sp.log(abs(f), 10)) if f else 0) < 400}
        return text.xreplace(floats), bool(text.atoms(sp.Float))
    decimals = re.findall(r"(?<![\w.])(\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][-+]?\d+)?", str(text))
    rounded = any(len(d.replace(".", "").strip("0")) >= 12 for d in decimals)
    try:
        return safe_parse_expr(text, local_dict, assumptions, EXACT_DECIMALS), rounded
    except Exception:  # noqa: BLE001 - too large as a fraction (1.01^100000): the parser that takes it as a float decides
        return safe_parse_expr(text, local_dict, assumptions), True


def axiom_verify_identity(
    lhs: str,
    rhs: str,
    variables: list[str] | None = None,
    num_points: int = 8,
    assumptions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Verify whether lhs == rhs symbolically and at random points (positive, negative and complex values unless
    assumptions restrict a symbol's domain)."""
    lhs_expr = safe_parse_expr(lhs, assumptions=assumptions)
    rhs_expr = safe_parse_expr(rhs, assumptions=assumptions)

    lhs_is_container = isinstance(lhs_expr, (sp.Tuple, tuple, list))
    rhs_is_container = isinstance(rhs_expr, (sp.Tuple, tuple, list))

    if lhs_is_container or rhs_is_container:
        if not (lhs_is_container and rhs_is_container):
            return {
                "equivalent": False,
                "evidence": "refuted",
                "evidence_detail": "shape mismatch: cannot equate scalar and collection",
                "counterexample": {"error": "shape mismatch: container vs scalar"},
                "counterexample_regime": None,
                "max_numeric_error": float("inf"),
                "points_tested": 0,
                "holds_on_positive_reals": False,
                "canonical_id": _canonical_id("axiom_verify_identity", {"lhs": str(lhs), "rhs": str(rhs)}),
            }
        if len(lhs_expr) != len(rhs_expr):
            return {
                "equivalent": False,
                "evidence": "refuted",
                "evidence_detail": f"shape length mismatch: {len(lhs_expr)} != {len(rhs_expr)}",
                "counterexample": {"error": f"shape length mismatch: {len(lhs_expr)} != {len(rhs_expr)}"},
                "counterexample_regime": None,
                "max_numeric_error": float("inf"),
                "points_tested": 0,
                "holds_on_positive_reals": False,
                "canonical_id": _canonical_id("axiom_verify_identity", {"lhs": str(lhs), "rhs": str(rhs)}),
            }
        for left_item, right_item in zip(lhs_expr, rhs_expr, strict=True):
            sub_res = axiom_verify_identity(str(left_item), str(right_item), assumptions=assumptions, num_points=num_points, variables=variables)
            if not sub_res["equivalent"]:
                return sub_res
        return {
            "equivalent": True,
            "evidence": "symbolic",
            "evidence_detail": "element-wise symbolic equivalence across all container components",
            "counterexample": None,
            "counterexample_regime": None,
            "max_numeric_error": 0.0,
            "points_tested": len(lhs_expr),
            "holds_on_positive_reals": True,
            "canonical_id": _canonical_id("axiom_verify_identity", {"lhs": str(lhs), "rhs": str(rhs)}),
        }

    (lhs_exact, lhs_rounded), (rhs_exact, rhs_rounded) = exact_decimals(lhs, assumptions), exact_decimals(rhs, assumptions)
    rounded = lhs_rounded or rhs_rounded
    diff_expr = lhs_exact - rhs_exact
    symbolic_zero = _is_symbolic_zero(diff_expr)

    def differs(pt: dict[sp.Symbol, Any]) -> tuple[bool | None, float]:
        """(whether the sides differ at a point, by how much); None when one of them has no value there."""
        if _num(lhs_exact, pt) is None or _num(rhs_exact, pt) is None:
            return None, 0.0
        zero, gap = _is_zero_at(diff_expr, pt, (lhs_exact, rhs_exact), rounded=rounded)
        return None if zero is None else not zero, gap

    by_name = {s.name: s for s in (lhs_expr.free_symbols | rhs_expr.free_symbols) if isinstance(s, sp.Symbol)}
    if variables:
        syms = [by_name.get(str(v).strip(), sp.Symbol(str(v).strip())) for v in variables if str(v).strip()]
    else:
        syms = sorted(by_name.values(), key=lambda s: s.name)

    seed_bytes = hashlib.sha256(f"{lhs}=={rhs}".encode()).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))

    max_numeric_error = 0.0
    counterexample: dict[str, Any] | None = None
    counterexample_regime: str | None = None
    positive_failure = False
    tested = 0
    attempts = 0
    target_points = max(3, int(num_points))
    regimes = ("positive reals", "negative reals", "complex")

    if not syms:
        apart, err = differs({})
        if apart is not None:
            max_numeric_error = err
            tested = 1
            if apart:
                counterexample = {}
                positive_failure = True
    else:
        while tested < target_points and attempts < target_points * 6:
            regime = attempts % 3
            attempts += 1
            pt = {sym: _sample_value(sym, regime, rng) for sym in syms}
            apart, err = differs(pt)
            if apart is None:
                continue
            tested += 1
            max_numeric_error = max(max_numeric_error, err)
            if apart:
                if all(bool(v.is_real) and v > 0 for v in pt.values()):
                    positive_failure = True
                if counterexample is None:
                    counterexample = {
                        s.name: (float(v) if v.is_real else str(sp.nsimplify(v))) for s, v in pt.items()
                    }
                    counterexample_regime = regimes[regime]

    if counterexample is not None:
        equivalent = False
        evidence = "refuted"
    elif symbolic_zero:
        equivalent = True
        evidence = "symbolic"
    else:
        equivalent = tested > 0
        evidence = "numerical" if equivalent else "inconclusive"

    relation = "=" if equivalent else r"\neq"
    latex_str = f"{sp.latex(lhs_expr)} {relation} {sp.latex(rhs_expr)}"
    cid = _canonical_id(
        "axiom_verify_identity",
        {"lhs": lhs, "rhs": rhs, "assumptions": assumptions or {}, "equivalent": equivalent, "symbolic_zero": symbolic_zero},
    )
    return {
        "lhs": str(lhs_expr),
        "rhs": str(rhs_expr),
        "equivalent": equivalent,
        "symbolic_zero": symbolic_zero,
        # symbolic: exact proof by simplification; numerical: agreement at every sample point only (evidence, not a
        # proof); refuted: a counterexample was found; inconclusive: no sample point could be evaluated.
        "evidence": evidence,
        "holds_on_positive_reals": (not positive_failure) if counterexample is not None else None,
        "max_numeric_error": max_numeric_error,
        "counterexample": counterexample,
        "counterexample_domain": counterexample_regime,
        "points_tested": tested,
        "latex": latex_str,
        "canonical_id": cid,
    }


class AxiomEngine:
    """Object-oriented facade over Axiom symbolic mathematics functions."""

    simplify = staticmethod(axiom_simplify)
    solve = staticmethod(axiom_solve)
    calculus = staticmethod(axiom_calculus)
    dsolve = staticmethod(axiom_dsolve)
    linalg = staticmethod(axiom_linalg)
    nsolve = staticmethod(axiom_nsolve)
    verify_identity = staticmethod(axiom_verify_identity)
    latex = staticmethod(axiom_latex)


AxiomSymbolicEngine = AxiomEngine

__all__ = [
    "AxiomEngine",
    "AxiomSymbolicEngine",
    "TRANSFORMATIONS",
    "axiom_calculus",
    "axiom_dsolve",
    "axiom_latex",
    "axiom_linalg",
    "axiom_nsolve",
    "axiom_simplify",
    "axiom_solve",
    "axiom_verify_identity",
    "safe_parse_equation",
    "safe_parse_expr",
]
