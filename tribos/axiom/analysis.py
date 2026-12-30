"""
Axiom analysis tools: optimization, inequalities, tangent lines, vector calculus, integral transforms and numerical
quadrature.

Same contract as engine.py: safe parsing (no eval of arbitrary code), a canonical id, and a `verified` flag that is
only True when a second, independent method agrees with the result (dense sampling, finite differences, a numerical
transform integral, a second quadrature rule). Each `check_*` function re-derives that check from the original
problem's inputs, so the verifier can call it with the problem statement instead of the tool's own arguments.
"""

from __future__ import annotations

import cmath
import math
import re
import warnings
from typing import Any, Literal

import mpmath
import numpy as np
import sympy as sp

from .engine import (
    _in_decimals,
    _canonical_id,
    _fix_parameters,
    _check_safe_string,
    _num,
    _quad,
    _wave_number,
    diverges_at,
    quad_from_steep_ends,
    quadrature_points,
    safe_parse_expr,
)

_REL_RE = re.compile(r"(<=|>=|!=|≤|≥|≠|<|>)")
_REL = {"<": sp.StrictLessThan, ">": sp.StrictGreaterThan, "<=": sp.LessThan, ">=": sp.GreaterThan, "≤": sp.LessThan,
        "≥": sp.GreaterThan, "!=": sp.Ne, "≠": sp.Ne}


def _real_var(name: str) -> sp.Symbol:
    return sp.Symbol(_check_safe_string(name), real=True)


def _parse_in(expression: str, var: sp.Symbol) -> sp.Expr:
    expr = safe_parse_expr(expression, local_dict={var.name: var})
    extra = expr.free_symbols - {var}
    if extra:
        raise ValueError(f"Give numeric values for the parameters {sorted(str(s) for s in extra)}.")
    return expr


def _bound(text: str | float | None, default: sp.Expr) -> sp.Expr:
    if text is None or str(text).strip() == "":
        return default
    return safe_parse_expr(str(text))


def _f(expr: sp.Expr, var: sp.Symbol, x: sp.Expr | float) -> complex | None:
    return _num(expr, {var: x})


def _sample_points(lo: sp.Expr, hi: sp.Expr, n: int = 2001) -> list[sp.Rational]:
    """Grid over [lo, hi]; infinite ends are reached through x = tan(u)."""
    if lo.is_finite and hi.is_finite:
        a, b = float(lo), float(hi)
        return [sp.Rational(str(a + (b - a) * i / (n - 1))) for i in range(n)]
    ua = -math.pi / 2 + 1e-6 if not lo.is_finite else math.atan(float(lo))
    ub = math.pi / 2 - 1e-6 if not hi.is_finite else math.atan(float(hi))
    return [sp.Rational(str(round(math.tan(ua + (ub - ua) * i / (n - 1)), 9))) for i in range(n)]


# Optimization -------------------------------------------------------------------------------------------------------

def axiom_optimize(
    expression: str,
    variable: str = "x",
    lower: str | None = None,
    upper: str | None = None,
    lower_open: bool = False,
    upper_open: bool = False,
) -> dict[str, Any]:
    """Global maximum and minimum of f(x) on an interval: critical points (f' = 0 or undefined), endpoints and the
    limits at open / infinite ends and at poles, each classified; checked by dense sampling of f."""
    x = _real_var(variable)
    f = _parse_in(expression, x)
    lo, hi = _bound(lower, -sp.oo), _bound(upper, sp.oo)
    if (lo >= hi) is sp.true:
        raise ValueError("The interval needs lower < upper.")
    domain = sp.Interval(lo, hi, lower_open or not lo.is_finite, upper_open or not hi.is_finite)
    df = sp.diff(f, x)
    crit_set = sp.solveset(df, x, domain)
    complete = isinstance(crit_set, sp.FiniteSet) or crit_set is sp.S.EmptySet
    crit = sorted(crit_set, key=lambda v: float(v.evalf())) if complete else []
    if not complete:  # no closed form for f' = 0: locate its zeros numerically
        from .engine import axiom_nsolve

        a = float(lo) if lo.is_finite else -50.0
        b = float(hi) if hi.is_finite else 50.0
        crit = [sp.Float(r, 15) for r in axiom_nsolve(f"{df}", variable, a, b, 4000)["roots"]]
    singular = [s for s in sp.singularities(df, x, domain) if _f(f, x, s) is not None] if hasattr(sp, "singularities") else []
    poles = list(sp.singularities(f, x, domain)) if hasattr(sp, "singularities") else []

    def classify(c: sp.Expr) -> str:
        d2 = sp.diff(f, x, 2).subs(x, c)
        v = _num(d2, {})
        if v is None or abs(v) < 1e-12:
            left, right = _f(df, x, c - sp.Rational(1, 10**6)), _f(df, x, c + sp.Rational(1, 10**6))
            if left is not None and right is not None:
                if left.real > 0 > right.real:
                    return "local maximum"
                if left.real < 0 < right.real:
                    return "local minimum"
            return "stationary (neither)"
        return "local minimum" if v.real > 0 else "local maximum"

    candidates: list[tuple[sp.Expr, sp.Expr, bool, str]] = []  # (x, value, attained, kind)
    for c in crit:
        candidates.append((c, sp.simplify(f.subs(x, c)), True, classify(c)))
    for s in singular:
        candidates.append((s, sp.simplify(f.subs(x, s)), True, "non-differentiable point"))
    for end, is_open, side in ((lo, domain.left_open, "+"), (hi, domain.right_open, "-")):
        if end.is_finite and not is_open and end not in poles and _f(f, x, end) is not None:
            candidates.append((end, sp.simplify(f.subs(x, end)), True, "endpoint"))
        else:
            lim = sp.limit(f, x, end, dir=side) if end.is_finite else sp.limit(f, x, end)
            candidates.append((end, lim, False, "limit at the boundary"))
    for p in poles:
        for side in ("+", "-"):
            if p == (lo if side == "-" else hi):  # the far side of an end is not in the interval: x + 1/x has no -oo on [0, oo)
                continue
            candidates.append((p, sp.limit(f, x, p, dir=side), False, "limit at a pole"))

    def extreme(sign: int) -> dict[str, Any]:
        # is_extended_real, not is_real: sympy's oo is not "real", and an infinite boundary limit means unbounded
        vals = [(c, v, att, kind) for c, v, att, kind in candidates if v.is_extended_real is not False and not v.has(sp.AccumBounds, sp.nan, sp.zoo)]
        if not vals:
            return {"value": None, "at": [], "attained": False}
        blowups = [c for c, v, _, _ in vals if v == sign * sp.oo]
        if blowups:
            return {"value": str(sign * sp.oo), "at": [], "attained": False, "unbounded": True, "approached_at": list(dict.fromkeys(str(c) for c in blowups))}
        best = max(vals, key=lambda t: sign * float(t[1].evalf()))
        bv = float(best[1].evalf())
        ats = [c for c, v, att, _ in vals if att and abs(float(v.evalf()) - bv) <= 1e-12 * max(1.0, abs(bv))]
        attained = bool(ats)
        return {"value": str(best[1]), "numeric": bv, "at": [str(a) for a in dict.fromkeys(ats)], "attained": attained}

    maximum, minimum = extreme(1), extreme(-1)
    verified = check_optimize(f, x, domain, maximum, minimum)
    cid = _canonical_id("axiom_optimize", {"f": expression, "domain": str(domain), "max": maximum.get("value"), "min": minimum.get("value")})
    return {
        "expression": str(f),
        "variable": variable,
        "interval": str(domain),
        "maximum": maximum,
        "minimum": minimum,
        "critical_points": [{"x": str(c), "value": str(v), "type": kind} for c, v, _, kind in candidates if kind not in ("endpoint", "limit at the boundary", "limit at a pole")],
        "critical_points_exact": complete,
        "verified": verified,
        "verification": "dense sampling of f over the interval agrees with the extrema" if verified else "sampling disagrees or could not run",
        "canonical_id": cid,
    }


def check_optimize(f: sp.Expr, x: sp.Symbol, domain: sp.Interval, maximum: dict[str, Any], minimum: dict[str, Any]) -> bool:
    """Independent check: sample f densely; no sample may beat a claimed extremum, and a claimed attained extremum
    must equal f at its argument. Unbounded claims are checked by growth of the samples near the boundary."""
    pts = _sample_points(domain.start, domain.end)
    vals = [v.real for v in (_f(f, x, p) for p in pts) if v is not None and abs(v.imag) < 1e-9]
    if len(vals) < 50:
        return False
    for ext, sign in ((maximum, 1), (minimum, -1)):
        if ext.get("value") is None:
            return False
        if ext.get("unbounded"):
            # Approach each claimed blow-up point from inside the interval: sign * f must grow past 1e6.
            for where in ext.get("approached_at") or []:
                c = safe_parse_expr(where)
                if c in (sp.oo, -sp.oo):
                    seq = [sp.Integer(int(math.copysign(10**k, float(c == sp.oo) - 0.5))) for k in (3, 6, 9)]
                else:
                    inside = 1 if (domain.contains(c + sp.Rational(1, 10**9)) is sp.true) else -1
                    seq = [c + inside * sp.Rational(1, 10**k) for k in (3, 6, 9)]
                got = [_f(f, x, p) for p in seq]
                if any(g is None for g in got):
                    return False
                reals = [sign * g.real for g in got]  # type: ignore[union-attr]
                if not (reals[-1] > 1e6 and reals[0] < reals[1] < reals[2]):
                    return False
            continue
        claimed = float(ext["numeric"])
        tol = 1e-7 * max(1.0, abs(claimed))
        if any(sign * (v - claimed) > tol for v in vals):
            return False
        for a in ext.get("at") or []:
            v = _f(f, x, safe_parse_expr(a))
            if v is None or abs(v.real - claimed) > tol:
                return False
    return True


# Inequalities -------------------------------------------------------------------------------------------------------

def parse_inequality(text: str, var_name: str | None = None) -> tuple[sp.Basic, sp.Symbol]:
    cleaned = _check_safe_string(text)
    parts = _REL_RE.split(cleaned)
    if len(parts) != 3:
        raise ValueError("Give one inequality 'lhs < rhs' (operators <, >, <=, >=, !=).")
    names = sorted({s.name for part in (parts[0], parts[2]) for s in safe_parse_expr(part).free_symbols})
    name = var_name or (names[0] if len(names) == 1 else None)
    if name is None:
        raise ValueError(f"Specify the variable: the inequality has free symbols {names}.")
    x = _real_var(name)
    lhs, rhs = _parse_in(parts[0], x), _parse_in(parts[2], x)
    # Not evaluated: SymPy makes True of x^2 + 1 > 0 for a real x, and then there are no sides left to solve or check.
    return _REL[parts[1]](lhs, rhs, evaluate=False), x


def set_in_words(sol: sp.Set, name: str) -> str | None:
    """"all real x" or "no real solution" for the two sets that say nothing as intervals; None for any other."""
    return "no real solution" if sol is sp.S.EmptySet else f"all real {name}" if sol == sp.S.Reals else None


def axiom_inequality(inequality: str, variable: str | None = None) -> dict[str, Any]:
    """Real solution set of a univariate inequality as intervals, checked by sampling points inside and outside."""
    rel, x = parse_inequality(inequality, variable)
    sol = sp.solveset(rel, x, sp.S.Reals)
    if isinstance(sol, sp.ConditionSet):
        raise ValueError("NotImplementedError: no exact method for this inequality")
    intervals = []
    for piece in (sol.args if isinstance(sol, sp.Union) else (sol,)):
        if isinstance(piece, sp.Interval):
            intervals.append({"lower": str(piece.start), "upper": str(piece.end), "lower_closed": not piece.left_open, "upper_closed": not piece.right_open})
        elif isinstance(piece, sp.FiniteSet):
            intervals.extend({"lower": str(p), "upper": str(p), "lower_closed": True, "upper_closed": True} for p in piece)
    verified = check_inequality(rel, x, sol)
    return {
        "inequality": str(rel),
        "variable": x.name,
        "solution_set": str(sol),
        **({"result": words} if (words := set_in_words(sol, x.name)) else {}),
        "intervals": intervals,
        "latex": sp.latex(sol),
        "verified": verified,
        "verification": "membership agrees with the inequality at sampled points" if verified else "sampling disagrees",
        "canonical_id": _canonical_id("axiom_inequality", {"rel": str(rel), "sol": str(sol)}),
    }


def check_inequality(rel: sp.Basic, x: sp.Symbol, sol: sp.Set) -> bool:
    """Sample a grid plus points just around every boundary; set membership must match the inequality's truth."""
    bounds = [float(b) for b in sol.boundary if b.is_finite] if sol not in (sp.S.EmptySet, sp.S.Reals) else []
    pts = [sp.Rational(str(round(-50 + i * 0.37, 4))) for i in range(271)]
    for b in bounds:
        pts += [sp.Rational(str(b)) + d for d in (sp.Rational(-1, 10**5), sp.Rational(1, 10**5))]
    checked = 0
    for p in pts:
        lhs, rhs = _num(rel.lhs.subs(x, p), {}), _num(rel.rhs.subs(x, p), {})
        if lhs is None or rhs is None:
            continue
        if abs(lhs.imag) > 1e-12 or abs(rhs.imag) > 1e-12:
            if bool(sol.contains(p)):  # sqrt(x) has no real value there, so the inequality does not hold there
                return False
            continue
        holds = bool(rel.func(sp.Float(lhs.real, 30), sp.Float(rhs.real, 30)))
        if holds != bool(sol.contains(p)):
            return False
        checked += 1
    return checked >= 50


# Tangent line -------------------------------------------------------------------------------------------------------

def axiom_tangent(expression: str, point: str, variable: str = "x") -> dict[str, Any]:
    """Value, slope f'(a), tangent line and normal line of y = f(x) at x = a; the slope is checked from both sides. At a
    corner both one-sided slopes are given and no tangent."""
    x = _real_var(variable)
    f = _parse_in(expression, x)
    a = safe_parse_expr(str(point))
    fa, slope = sp.simplify(f.subs(x, a)), sp.simplify(sp.diff(f, x).subs(x, a))
    if not fa.has(sp.zoo, sp.nan, sp.oo) and (sides := corner_slopes(f, x, a)) is not None:
        return _corner(expression, f, x, a, fa, sides)
    if fa.has(sp.zoo, sp.nan) or slope.has(sp.zoo, sp.nan, sp.DiracDelta, sp.Subs, sp.Derivative):
        raise ValueError(f"f or f' is undefined at {variable} = {a}.")
    if fa.is_real is False or slope.is_real is False:
        raise ValueError(f"f has no real value or slope at {variable} = {a}, so its graph has no tangent there.")
    tangent = sp.expand(fa + slope * (x - a))
    normal = sp.expand(fa - (x - a) / slope) if slope != 0 else None
    verified = check_tangent(f, x, a, slope)
    one_side = None in one_sided_slopes(f, x, a) and not verified
    return {
        "expression": str(f),
        "point": str(a),
        "value": str(fa),
        "slope": str(slope),
        "tangent_line": f"y = {tangent}",
        "normal_line": f"y = {normal}" if normal is not None else f"{variable} = {a}",
        "latex": f"y = {sp.latex(tangent)}",
        "verified": verified,
        "verification": "the slope matches the numerical slopes on both sides of the point" if verified else
        "f has a finite real slope on one side of the point only, so the slope could not be confirmed" if one_side else
        "numerical derivative disagrees",
        "canonical_id": _canonical_id("axiom_tangent", {"f": expression, "a": str(a), "slope": str(slope)}),
    }


def _corner(expression: str, f: sp.Expr, x: sp.Symbol, a: sp.Expr, fa: sp.Expr, sides: tuple[Any, Any]) -> dict[str, Any]:
    """The result at a corner: the slope on each side, and no derivative and no tangent line."""
    shown: list[str] = []
    for side, number in zip("-+", sides, strict=True):
        try:
            exact = _in_decimals(sp.simplify(sp.limit((f - fa) / (x - a), x, a, dir=side)), f)
            shown.append(str(exact) if abs(complex(sp.N(exact)) - complex(number)) <= 1e-6 * max(abs(complex(number)), 1e-9) else mpmath.nstr(number, 8))
        except Exception:  # noqa: BLE001 - the numerical slope is as good an answer
            shown.append(mpmath.nstr(number, 8))
    left, right = shown
    return {
        "expression": str(f),
        "point": str(a),
        "value": str(fa),
        "result": f"no derivative: the graph has a corner at {x.name} = {a}, with slope {left} on the left and {right} on the right, "
                  "so it has no tangent line there",
        "slope": None,
        "tangent_line": None,
        "normal_line": None,
        "one_sided_slopes": {"left": left, "right": right},
        "latex": "",
        "verified": True,
        "verification": "the numerical slopes on the two sides of the point differ",
        "canonical_id": _canonical_id("axiom_tangent", {"f": expression, "a": str(a), "slope": [left, right]}),
    }


def _quotients(f: sp.Expr, x: sp.Symbol, a: sp.Expr) -> tuple[Any, list[tuple[Any, Any] | None]]:
    """(f(a), [the difference quotients at 1e-12 and 1e-16 on the left, and on the right]) in 60 digits; None for a side
    where f has no real value."""
    f_mp = sp.lambdify(x, f, modules="mpmath")
    out: list[tuple[Any, Any] | None] = []
    with mpmath.workdps(60):
        at = mpmath.mpmathify(sp.N(a, 60))
        here = mpmath.mpmathify(f_mp(at))
        for side in (-1, 1):
            steps = []
            for n in (12, 16):
                h = side * mpmath.mpf(10) ** -n
                try:
                    q = (mpmath.mpmathify(f_mp(at + h)) - here) / h
                except Exception:  # noqa: BLE001 - no value there
                    break
                if not mpmath.isfinite(q) or abs(mpmath.im(q)) > mpmath.mpf(10) ** -30 * abs(q):
                    break
                steps.append(mpmath.re(q))
            out.append((steps[0], steps[1]) if len(steps) == 2 else None)
    return here, out


def one_sided_slopes(f: sp.Expr, x: sp.Symbol, a: sp.Expr) -> tuple[Any | None, Any | None]:
    """The numerical slope of f on the left and on the right of a; None where f has no real value or no finite slope."""
    try:
        _, sides = _quotients(f, x, a)
    except Exception:  # noqa: BLE001 - a function mpmath does not have
        return None, None
    slopes: list[Any | None] = []
    for pair in sides:
        if pair is None:
            slopes.append(None)
        elif abs(pair[1]) <= abs(pair[0]) / 100:  # x^2 at 0: the slope goes to 0 with the step
            slopes.append(mpmath.mpf(0))
        else:
            slopes.append(pair[1] if abs(pair[1] - pair[0]) <= 1e-3 * abs(pair[1]) else None)
    return slopes[0], slopes[1]


def corner_slopes(f: sp.Expr, x: sp.Symbol, a: sp.Expr) -> tuple[Any, Any] | None:
    """The slopes on the two sides of a when both are finite and differ; None when there is no corner, or none was found."""
    left, right = one_sided_slopes(f, x, a)
    if left is None or right is None or abs(left - right) <= 1e-6 * max(abs(left), abs(right)):
        return None
    return left, right


def check_tangent(f: sp.Expr, x: sp.Symbol, a: sp.Expr, slope: sp.Expr) -> bool:
    """Whether the difference quotients go to the slope on both sides. A symmetric derivative is 0 at the corner of |x|."""
    try:
        here, sides = _quotients(f, x, a)
        with mpmath.workdps(60):
            s = mpmath.mpmathify(sp.N(slope, 60))
            floor = mpmath.mpf(10) ** -35 * (abs(here) + abs(s))
            return all(pair is not None and abs(pair[1] - s) <= max(1e-8 * abs(s), 1e-3 * abs(pair[0] - s), floor) for pair in sides)
    except Exception:  # noqa: BLE001
        return False


# Vector calculus ----------------------------------------------------------------------------------------------------

_ANGLES = ("theta", "phi", "varphi")


def coordinate_system(names: list[str]) -> str:
    """"cartesian", or the curvilinear system that names such as r, theta, z stand for. ValueError when they leave it open:
    the formulas for x, y, z are wrong for r and an angle."""
    low = [n.lower() for n in names]
    radial = low and low[0] in ("r", "rho", "s")
    if radial and len(low) in (2, 3) and low[1] in _ANGLES and low[2:] in ([], ["z"]):
        return "cylindrical" if len(low) == 3 else "polar"
    if low == ["r", "theta", "phi"] or low == ["r", "theta", "varphi"]:
        return "spherical"
    if any(n in _ANGLES for n in low) or low[:1] in (["r"], ["rho"]) and set(low[1:]) <= {"z"}:
        raise ValueError(f"The coordinates {', '.join(names)} are not clear. Give x, y, z, or r, theta for the plane, or r, theta, z for a cylinder, "
                         "or r, theta, phi for a sphere with theta measured from the z axis.")
    return "cartesian"


def _scale_factors(system: str, syms: list[sp.Symbol]) -> list[sp.Expr]:
    """The length of a small step along each coordinate, divided by the step."""
    if system == "spherical":
        return [sp.S.One, syms[0], syms[0] * sp.sin(syms[1])]
    return [sp.S.One, syms[0], sp.S.One][: len(syms)] if system != "cartesian" else [sp.S.One] * len(syms)


VectorOp = Literal["gradient", "divergence", "curl", "laplacian", "hessian", "jacobian"]


def axiom_vector_calculus(
    operation: VectorOp,
    expression: str | None = None,
    components: list[str] | None = None,
    variables: list[str] | None = None,
) -> dict[str, Any]:
    """Gradient / Laplacian / Hessian of a scalar field, divergence / curl / Jacobian of a vector field, in Cartesian, polar
    (r, theta), cylindrical (r, theta, z) or spherical coordinates (r, theta, phi with theta from the z axis); components are
    along the unit vectors. Checked by finite differences at sample points, in Cartesian coordinates for the curved ones."""
    names = [_check_safe_string(n) for n in variables or ["x", "y", "z"]]
    syms = [sp.Symbol(n) for n in names]
    local = {s.name: s for s in syms}
    op = str(operation).lower()
    system = coordinate_system(names) if op not in ("hessian", "jacobian") else "cartesian"  # these are plain partial derivatives
    if op in ("gradient", "laplacian", "hessian"):
        if not expression:
            raise ValueError(f"{op} needs a scalar 'expression'.")
        phi = safe_parse_expr(expression, local_dict=local)
        if op == "gradient":
            res: Any = sp.Matrix([sp.diff(phi, s) / h for s, h in zip(syms, _scale_factors(system, syms), strict=True)])
        elif op == "laplacian":
            H = sp.prod(hs := _scale_factors(system, syms))
            res = sp.simplify(sum(sp.diff(H / h**2 * sp.diff(phi, s), s) for s, h in zip(syms, hs, strict=True)) / H)
        else:
            res = sp.hessian(phi, syms)
        field_in: Any = phi
    else:
        if not components:
            raise ValueError(f"{op} needs the vector field 'components'.")
        F = [safe_parse_expr(c, local_dict=local) for c in components]
        if op == "curl" and len(F) == 2 and len(syms) in (2, 3):  # a plane field: its curl points out of the plane
            F.append(sp.S.Zero)
            if len(syms) == 2:
                names.append("z" if "z" not in names else "z_")
                syms.append(sp.Symbol(names[-1]))
                system = "cylindrical" if system == "polar" else system
        if op == "divergence":
            if len(F) != len(syms):
                raise ValueError("divergence needs as many components as variables.")
            H = sp.prod(hs := _scale_factors(system, syms))
            res = sp.simplify(sum(sp.diff(H / h * Fi, s) for Fi, s, h in zip(F, syms, hs, strict=True)) / H)
        elif op == "curl":
            if len(F) != 3 or len(syms) != 3:
                raise ValueError(f"curl needs a field of 3 components (or 2 in a plane) in as many variables, not {len(F)} component(s) in {len(syms)}.")
            h = _scale_factors(system, syms)
            (P, Q, R), (u, v, w) = (Fi * hi for Fi, hi in zip(F, h, strict=True)), syms
            res = sp.Matrix([(sp.diff(R, v) - sp.diff(Q, w)) / (h[1] * h[2]), (sp.diff(P, w) - sp.diff(R, u)) / (h[2] * h[0]),
                             (sp.diff(Q, u) - sp.diff(P, v)) / (h[0] * h[1])])
        elif op == "jacobian":
            res = sp.Matrix(F).jacobian(syms)
        else:
            raise ValueError(f"Unsupported vector calculus operation {operation!r}.")
        field_in = F
    verified = check_vector_calculus(op, field_in, syms, res)
    result = [[str(sp.simplify(c)) for c in res.row(i)] for i in range(res.rows)] if isinstance(res, sp.MatrixBase) else str(res)
    if isinstance(res, sp.MatrixBase) and res.cols == 1:
        result = [r[0] for r in result]
    return {
        "operation": op,
        "variables": names,
        "coordinates": system if op not in ("hessian", "jacobian") else None,
        "result": result,
        "latex": sp.latex(res),
        "verified": verified,
        "verification": ("finite-difference partial derivatives at sample points" + ("" if system == "cartesian" else " of the field in x, y, z")
                         if verified else "finite differences disagree") + (
                             "; matrix of partial derivatives, without the scale factors of curved coordinates"
                             if op in ("hessian", "jacobian") and any(n.lower() in _ANGLES for n in names) else ""),
        "canonical_id": _canonical_id("axiom_vector_calculus", {"op": op, "in": str(field_in), "res": str(res)}),
    }


def _fd_partial(expr: sp.Expr, syms: list[sp.Symbol], pt: list[float], idx: tuple[int, ...]) -> complex | None:
    """mpmath partial derivative of expr at pt; idx lists the variable index of each differentiation."""
    try:
        f = sp.lambdify(syms, expr, modules="mpmath")
        orders = tuple(idx.count(i) for i in range(len(syms)))
        with mpmath.workdps(30):
            return complex(mpmath.diff(f, tuple(mpmath.mpf(p) for p in pt), orders))
    except Exception:
        return None


def _check_curvilinear(system: str, op: str, field_in: Any, syms: list[sp.Symbol], res: Any) -> bool:
    """The result against finite differences of the same field written in x, y, z."""
    params = _fix_parameters(set().union(*(e.free_symbols for e in (field_in if isinstance(field_in, list) else [field_in]))) - set(syms))
    scalar = op in ("gradient", "laplacian")
    f = sp.lambdify(syms, [e.subs(params) for e in ([field_in] if scalar else field_in)], modules="mpmath")

    def units(q: list[Any]) -> list[list[Any]]:
        a, c, s = q[1], mpmath.cos(q[1]), mpmath.sin(q[1])
        if system == "spherical":
            cp, sq = mpmath.cos(q[2]), mpmath.sin(q[2])
            return [[s * cp, s * sq, c], [c * cp, c * sq, -s], [-sq, cp, 0]]
        return [[c, mpmath.sin(a), 0], [-s, c, 0], [0, 0, 1]][: len(q)]

    def place(q: list[Any]) -> list[Any]:
        if system == "spherical":
            return [q[0] * u for u in units(q)[0]]
        return [q[0] * mpmath.cos(q[1]), q[0] * mpmath.sin(q[1]), *q[2:]]

    def coordinates(p: list[Any]) -> list[Any]:
        if system == "spherical":
            r = mpmath.sqrt(sum(v * v for v in p))
            return [r, mpmath.acos(p[2] / r), mpmath.atan2(p[1], p[0])]
        return [mpmath.hypot(p[0], p[1]), mpmath.atan2(p[1], p[0]), *p[2:]]

    size = len(syms)

    def cartesian(i: int) -> Any:
        def value(*p: Any) -> Any:
            q = coordinates(list(p))
            v = f(*q)
            return v[0] if scalar else sum(v[k] * units(q)[k][i] for k in range(size))
        return value

    def d(i: int, j: int, order: int, p: list[Any]) -> Any:
        return mpmath.diff(cartesian(i), tuple(p), tuple(order if k == j else 0 for k in range(size)))

    try:
        for point in ((0.83, 0.71, 0.47), (1.37, 1.19, 0.92)):
            with mpmath.workdps(30):
                q = [mpmath.mpf(str(v)) for v in point[:size]]
                p, e = place(q), units(q)
                if op == "laplacian":
                    want = [sum(d(0, j, 2, p) for j in range(size))]
                elif op == "divergence":
                    want = [sum(d(j, j, 1, p) for j in range(size))]
                else:
                    if op == "gradient":
                        vector = [d(0, j, 1, p) for j in range(size)]
                    else:
                        vector = [d(2, 1, 1, p) - d(1, 2, 1, p), d(0, 2, 1, p) - d(2, 0, 1, p), d(1, 0, 1, p) - d(0, 1, 1, p)]
                    want = [sum(vector[k] * e[i][k] for k in range(size)) for i in range(size)]
            at = {**params, **dict(zip(syms, [sp.Rational(str(v)) for v in point], strict=False))}
            for expr, number in zip(res if isinstance(res, sp.MatrixBase) else [res], want, strict=True):
                got = _num(expr.subs(params), at)
                if got is None or abs(got - complex(number)) > 1e-6 * max(1.0, abs(got)):
                    return False
    except Exception:  # noqa: BLE001 - no value there
        return False
    return True


def check_vector_calculus(op: str, field_in: Any, syms: list[sp.Symbol], res: Any) -> bool:
    n = len(syms)
    if op not in ("hessian", "jacobian") and (system := coordinate_system([s.name for s in syms])) != "cartesian":
        return _check_curvilinear(system, op, field_in, syms, res)
    for start, step in ((0.71, 0.37), (1.37, 0.23)):
        pt = [round(0.4 + (start + step * i) % 1.6, 2) for i in range(n)]  # as many coordinates as there are variables
        subs = dict(zip(syms, [sp.Rational(str(p)) for p in pt], strict=True))

        def same(sym_expr: sp.Expr, fd: complex | None, subs: dict = subs) -> bool:
            v = _num(sym_expr, subs)
            return fd is not None and v is not None and abs(v - fd) <= 1e-6 * max(1.0, abs(v))

        if op == "gradient":
            ok = all(same(res[i], _fd_partial(field_in, syms, pt, (i,))) for i in range(n))
        elif op == "laplacian":
            fd = [_fd_partial(field_in, syms, pt, (i, i)) for i in range(n)]
            ok = None not in fd and same(res, sum(fd))  # type: ignore[arg-type]
        elif op == "hessian":
            ok = all(same(res[i, j], _fd_partial(field_in, syms, pt, (i, j))) for i in range(n) for j in range(n))
        elif op == "divergence":
            fd = [_fd_partial(field_in[i], syms, pt, (i,)) for i in range(n)]
            ok = None not in fd and same(res, sum(fd))  # type: ignore[arg-type]
        elif op == "jacobian":
            ok = all(same(res[i, j], _fd_partial(field_in[i], syms, pt, (j,))) for i in range(len(field_in)) for j in range(n))
        elif op == "curl":
            P, Q, R = field_in

            def d(e: sp.Expr, j: int, pt: list[float] = pt) -> complex:
                v = _fd_partial(e, syms, pt, (j,))
                return complex("nan") if v is None else v  # a zero partial is a valid (falsy) value

            expect = [d(R, 1) - d(Q, 2), d(P, 2) - d(R, 0), d(Q, 0) - d(P, 1)]
            ok = all(same(res[i], expect[i]) for i in range(3))
        else:
            return False
        if not ok:
            return False
    return True


# Integral transforms ----------------------------------------------------------------------------------------------

TransformKind = Literal["laplace", "inverse_laplace", "fourier"]


def axiom_transform(
    expression: str,
    transform: TransformKind,
    variable: str | None = None,
    transform_variable: str | None = None,
) -> dict[str, Any]:
    """Laplace transform F(s) = int_0^oo f(t) e^{-st} dt, its inverse, or the Fourier transform
    F(k) = int f(x) e^{-2 pi i k x} dx (SymPy's convention); checked numerically against the defining integral."""
    kind = str(transform).lower()
    written, note = read_unit_step(expression, variable or ("x" if kind == "fourier" else "t")) if kind != "inverse_laplace" else (expression, "")
    if kind == "laplace":
        # A symbol that is positive makes 0 of an impulse at t = 0.
        t, s = sp.Symbol(variable or "t", real=True) if "Dirac" in written else sp.Symbol(variable or "t", positive=True), sp.Symbol(transform_variable or "s")
        f = safe_parse_expr(written, local_dict={t.name: t})
        F, abscissa, _cond = sp.laplace_transform(f, t, s)
        F = sp.simplify(F)
        verified = check_laplace(f, t, F, s, abscissa)
        out, inp = F, f
    elif kind == "inverse_laplace":
        # With a positive t the impulse DiracDelta(t) of s/(s + 1) became 0. The result holds from t = 0 on, so its step at 0 is 1.
        s, t = sp.Symbol(variable or "s"), sp.Symbol(transform_variable or "t", real=True)
        F = safe_parse_expr(expression, local_dict={s.name: s})
        f = sp.simplify(sp.inverse_laplace_transform(F, s, t).subs(sp.Heaviside(t), 1))
        verified = check_laplace(f, t, F, s, None)
        out, inp = f, F
    elif kind == "fourier":
        x, k = sp.Symbol(variable or "x", real=True), sp.Symbol(transform_variable or "k", real=True)
        f = safe_parse_expr(written, local_dict={x.name: x})
        out = sp.simplify(sp.fourier_transform(f, x, k))
        verified = check_fourier(f, x, out, k)
        inp = f
    else:
        raise ValueError(f"Unsupported transform {transform!r}.")
    if out.has(sp.LaplaceTransform, sp.InverseLaplaceTransform, sp.FourierTransform):
        raise ValueError("NotImplementedError: no closed-form transform found")
    return {
        "transform": kind,
        "input": str(inp),
        "result": str(out),
        "latex": sp.latex(out),
        "verified": verified,
        "verification": ("matches the defining integral evaluated numerically" if verified else "numerical check failed or not applicable") + note,
        "canonical_id": _canonical_id("axiom_transform", {"kind": kind, "in": expression, "out": str(out)}),
    }


def read_unit_step(expression: str, variable: str) -> tuple[str, str]:
    """u(t - 2) and H(t) in a signal as the unit step, and a note that says so."""
    written = re.sub(rf"(?<![\w.])[uUH]\s*(?=\(\s*{re.escape(variable)}\b)", "Heaviside", expression)
    return written, "" if written == expression else f"; u({variable}) was read as the unit step"


def _impulses(f: sp.Expr, t: sp.Symbol, s: sp.Symbol) -> tuple[sp.Expr, sp.Expr] | None:
    """(f without its impulses, the transform of them by their sifting property), or None when one has another form."""
    rest, transform = [], sp.S.Zero
    for term in sp.Add.make_args(sp.expand(f)):
        found = term.atoms(sp.DiracDelta)
        if not found:
            rest.append(term)
            continue
        delta = next(iter(found))
        order = int(delta.args[1]) if len(delta.args) > 1 else 0
        at = t - delta.args[0]
        factor = term / delta
        if len(found) > 1 or at.has(t) or at.is_negative is not False or factor.has(sp.DiracDelta) or (order and factor.has(t)):
            return None
        transform += factor.subs(t, at) * s**order * sp.exp(-at * s)
    return sp.Add(*rest), transform


def check_laplace(f: sp.Expr, t: sp.Symbol, F: sp.Expr, s: sp.Symbol, abscissa: Any) -> bool:
    """int_0^oo f(t) e^{-s t} dt by quadrature at two s values right of the convergence abscissa must equal F(s). Other
    quantities get sample values."""
    params = _fix_parameters((f.free_symbols | F.free_symbols) - {t, s})
    parts = _impulses(f.subs(params), t, s)
    if parts is None:
        return False
    f, F = parts[0], F.subs(params) - parts[1]
    try:
        base = float(abscissa) if abscissa is not None and sp.sympify(abscissa).is_finite else None
    except Exception:
        base = None
    if base is None:
        # Convergence half-plane from F itself: the defining integral converges right of F's rightmost pole.
        base = 0.0
        try:
            den = sp.denom(sp.together(F))
            if den.has(s):
                reals = [complex(r.evalf()).real for r in sp.Poly(den, s).all_roots()] if den.is_polynomial(s) else []
                base = max([0.0, *reals])
        except Exception:
            base = 0.0
    f_clean = f.subs(sp.Heaviside(t), 1)
    ok_points = 0
    if f_clean == 0:
        return sp.simplify(F) == 0
    for sv in (max(base, 0.0) + 1.3, max(base, 0.0) + 2.9):
        integrand = f_clean * sp.exp(-sp.Rational(str(sv)) * t)
        q = _quad(integrand, t, sp.Integer(0), sp.oo)
        v = _num(F.subs(s, sp.Rational(str(sv))), {})
        if q is None or v is None:
            return False
        if abs(q - v) > 1e-6 * max(1.0, abs(v)):
            return False
        ok_points += 1
    return ok_points == 2


def check_fourier(f: sp.Expr, x: sp.Symbol, F: sp.Expr, k: sp.Symbol) -> bool:
    for kv in (sp.Rational(3, 10), sp.Rational(7, 10)):
        integrand = f * sp.exp(-2 * sp.pi * sp.I * kv * x)
        q = _quad(integrand, x, -sp.oo, sp.oo)
        v = _num(F.subs(k, kv), {})
        if q is None or v is None or abs(q - v) > 1e-6 * max(1.0, abs(v)):
            return False
    return True


# Numerical quadrature ---------------------------------------------------------------------------------------------

def _adaptive(f: sp.Expr, x: sp.Symbol, points: list[sp.Expr]) -> float | None:
    """QUADPACK over each piece: adaptive Gauss-Kronrod with extrapolation, which copes with a singular end."""
    from scipy import integrate

    try:
        g = sp.lambdify(x, f, modules=["scipy", "numpy"])
        ends = [float(p) for p in points]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parts = [integrate.quad(g, lo, hi, epsabs=0.0, epsrel=1e-11, limit=400) for lo, hi in zip(ends, ends[1:], strict=False)]
    except Exception:  # noqa: BLE001 - complex values, a function without a NumPy form
        return None
    total, error = sum(p[0] for p in parts), sum(p[1] for p in parts)
    return total if math.isfinite(total) and error <= 1e-6 * max(abs(total), 1e-300) else None


def _oscillating(f: sp.Expr, x: sp.Symbol, low: sp.Expr, wave: sp.Expr) -> tuple[Any, float | None]:
    """An integral of a sine or cosine that fades slowly, to infinity: by extrapolation over its half periods (mpmath), and by
    QUADPACK's rule for Fourier integrals."""
    from scipy import integrate

    v1 = mpmath.quadosc(sp.lambdify(x, f, modules="mpmath"), [mpmath.mpf(str(sp.N(low, 30))), mpmath.inf], omega=mpmath.mpf(str(sp.N(wave, 30))))
    try:
        factor = next(w for w in f.atoms(sp.sin, sp.cos) if w.has(x))
        shift = factor.args[0].subs(x, 0)
        slope = sp.diff(factor.args[0], x)
        rest = sp.lambdify(x, sp.simplify(f / factor), modules=["scipy", "numpy"])
        middle = float(low) + float(sp.pi / wave)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start = _adaptive(f, x, [low, sp.Float(middle)])
            s, c = (integrate.quad(rest, middle, math.inf, weight=kind, wvar=float(slope))[0] for kind in ("sin", "cos"))
        turn = float(shift)
        tail = (s * math.cos(turn) + c * math.sin(turn)) if isinstance(factor, sp.sin) else (c * math.cos(turn) - s * math.sin(turn))
        return v1, None if start is None else start + tail
    except Exception:  # noqa: BLE001 - then the first value stands unchecked
        return v1, None


def axiom_nintegrate(expression: str, lower: str, upper: str, variable: str = "x") -> dict[str, Any]:
    """Definite integral without a closed form (exp(-x^4), sin(x)/log(x), ...) by two independent quadrature rules
    (tanh-sinh and Gauss-Legendre, or QUADPACK where an end is singular or the integrand oscillates to infinity); the value
    counts as verified when they agree."""
    x = sp.Symbol(_check_safe_string(variable))
    f = _parse_in(expression, x)
    a, b = safe_parse_expr(str(lower)), safe_parse_expr(str(upper))
    f_mp = sp.lambdify(x, f, modules="mpmath")

    def bound(v: sp.Expr) -> Any:
        return mpmath.inf if v == sp.oo else (-mpmath.inf if v == -sp.oo else mpmath.mpf(str(sp.N(v, 30))))

    try:
        points = quadrature_points(f, x, a, b) if bool(a < b) else [a, b]
        wave = _wave_number(f, x) if b == sp.oo and a.is_finite and not f.has(sp.exp) else None
    except Exception:  # noqa: BLE001 - then the rules run over the whole interval
        points, wave = [a, b], None
    if (pole := diverges_at(f_mp, points)) is not None:
        raise ValueError(f"The integral of {f} from {a} to {b} does not converge: near {x} = {sp.N(pole, 6)} the integrand grows like "
                         f"1/|{x} - {sp.N(pole, 6)}| or faster, so it has no value. Integrate up to a point next to it, if that is meant.")
    names, tolerance = "tanh-sinh and Gauss-Legendre", 1e-10
    with mpmath.workdps(30):
        if wave is not None:
            v1, v2 = _oscillating(f, x, a, wave)
            err1, names, tolerance = abs(v1 - v2) if v2 is not None else mpmath.inf, "extrapolation over half periods and QUADPACK's Fourier rule", 1e-8
        else:
            try:
                v1, v2 = (quad_from_steep_ends(f, x, points, method) for method in ("tanh-sinh", "gauss-legendre"))
            except Exception:  # noqa: BLE001 - no value next to an end: the plain rules decide
                v1 = v2 = None
            if v1 is not None and v2 is not None:
                err1 = abs(v1 - v2)
            else:
                v1, err1 = mpmath.quad(f_mp, [bound(p) for p in points], method="tanh-sinh", error=True)
                try:
                    v2 = mpmath.quad(f_mp, [bound(p) for p in points], method="gauss-legendre")
                except Exception:
                    v2 = None
            if v2 is None or abs(complex(v1) - complex(v2)) > tolerance * max(1.0, abs(complex(v1))):
                other = _adaptive(f, x, points)
                if other is not None:
                    v2, names, tolerance = other, "tanh-sinh and QUADPACK (adaptive Gauss-Kronrod)", 1e-8
    c1 = complex(v1)
    c2 = complex(v2) if v2 is not None else None
    agree = c2 is not None and abs(c1 - c2) <= tolerance * max(1.0 if tolerance < 1e-9 else abs(c1), abs(c1))
    value = c1.real if abs(c1.imag) < 1e-14 else c1
    return {
        "expression": str(f),
        "lower": str(a),
        "upper": str(b),
        "value": value,
        "result": f"{value:.15g}" if isinstance(value, float) else str(value),
        "error_estimate": float(err1),
        "second_method": (c2.real if c2 is not None and abs(c2.imag) < 1e-14 else (str(c2) if c2 is not None else None)),
        "verified": bool(agree and cmath.isfinite(c1)),
        "verification": f"{names} agree" if agree else "the two quadrature rules disagree, so this value is not reliable: the integral may "
                        "not converge (a pole such as 1/x), or the integrand needs the interval split at its peaks",
        "canonical_id": _canonical_id("axiom_nintegrate", {"f": expression, "a": str(a), "b": str(b)}),
    }


__all__ = [
    "axiom_inequality",
    "axiom_nintegrate",
    "axiom_optimize",
    "axiom_tangent",
    "axiom_transform",
    "axiom_vector_calculus",
    "coordinate_system",
    "read_unit_step",
    "check_inequality",
    "check_optimize",
    "check_tangent",
    "corner_slopes",
    "one_sided_slopes",
    "check_vector_calculus",
    "parse_inequality",
    "set_in_words",
]
