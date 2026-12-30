"""
Finding a root, and saying so only where there is one.

An absolute limit on the residual cannot do that: an equation in amperes or moles is below 1e-8 everywhere, so the start value
itself was reported as the root. Here a point counts when Newton's method, with the residuals worked out to 50 digits, settles
on it, and when the residual there is nothing beside the terms of its equation. A solver's own "success" is never enough.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from typing import Any

import mpmath
import numpy as np
import sympy as sp
from scipy import optimize

from tribos.dynamis.limits import ARRAY_MODULES

_DIGITS = 50
_STEP = 1e-13
_ROUNDS = 100  # a double root halves the error in each round
_PATIENCE = 8  # rounds in which the step does not shrink
_ROUNDED = (sp.exp, sp.tanh, sp.coth, sp.sech, sp.csch, sp.erf, sp.erfc, sp.atan, sp.gamma, sp.log)  # reach a value only in the limit
_STARTS = 24
SEARCH_SECONDS = 10.0


def _size(expr: sp.Expr) -> sp.Expr:
    """How large the terms of the expression are: 2 for x - 1 at x = 1, where the expression itself is 0."""
    if isinstance(expr, sp.Add):
        return sp.Add(*map(_size, expr.args))
    if isinstance(expr, sp.Mul):
        return sp.Mul(*map(_size, expr.args))
    if isinstance(expr, sp.Pow) and expr.exp.is_number and expr.exp.is_positive:
        return _size(expr.base) ** expr.exp
    return sp.Abs(expr)


def term_sizes(rows: Sequence[Sequence[sp.Expr]], symbols: Sequence[sp.Symbol], values: Sequence[Any]) -> list[list[Any]]:
    """The size of the terms of each expression at the given values."""
    reals = [sp.Dummy(s.name, real=True) for s in symbols]
    sizes = [[_size(e.xreplace(dict(zip(symbols, reals, strict=True)))) for e in row] for row in rows]
    with mpmath.workdps(_DIGITS):
        return [[abs(_real(v)) for v in row] for row in sp.lambdify(reals, sizes, modules="mpmath")(*values)]


def _as_typed(number: sp.Float) -> sp.Rational:
    """The decimal number that was meant: 3/10 for 0.3 and for 0.1 + 0.2. One with more than 15 digits is kept as it is."""
    text, value = str(number), float(number)
    exact = np.isfinite(value) and value != 0 and abs(float(text) - value) > 4 * np.spacing(abs(value))
    return sp.Rational(repr(value) if exact else text)


def _real(value: Any) -> Any:
    number = mpmath.mpmathify(value)
    if isinstance(number, mpmath.mpc):
        if number.imag != 0:
            raise ValueError("not a real number")
        number = number.real
    if not mpmath.isfinite(number):
        raise ValueError("not a finite number")
    return number


def _floats(values: Any) -> np.ndarray:
    """As real floats; the square root of a negative number is no value, not its real part."""
    out = np.asarray(values)
    if np.iscomplexobj(out):
        out = np.where(out.imag == 0, out.real, np.nan)
    return np.asarray(out, dtype=float)


class _System:
    """The equations at double precision for the search, and at 50 digits for the check."""

    def __init__(self, exprs: Sequence[sp.Expr], symbols: Sequence[sp.Symbol]) -> None:
        # Unknowns are real numbers; without that the derivative of |x| is an expression that no library can evaluate.
        reals = [sp.Dummy(s.name, real=True) for s in symbols]
        exprs = [e.xreplace(dict(zip(symbols, reals, strict=True))) for e in exprs]
        self.limits_only = [e.has(*_ROUNDED) for e in exprs]
        self.n = len(reals)
        self.square = len(exprs) == self.n
        self._f = sp.lambdify(reals, exprs, modules=ARRAY_MODULES)
        # 0.6 means six tenths. The nearest binary number is another one, for which x^2 - 0.6*x + 0.09 has no root at all.
        typed = [e.xreplace({f: _as_typed(f) for f in e.atoms(sp.Float) if f.is_finite}) for e in exprs]
        self._f_exact = sp.lambdify(reals, typed, modules="mpmath")
        self._j = self._j_exact = None
        try:
            self._j, self._j_exact = (sp.lambdify(reals, [[sp.diff(e, s) for s in reals] for e in given], modules=m)
                                      for given, m in ((exprs, ARRAY_MODULES), (typed, "mpmath")))
        except (NotImplementedError, TypeError, ValueError):
            pass  # floor(x) has no derivative that can be written down: differences are taken
        self._sizes = sp.lambdify(reals, [_size(e) for e in typed], modules="mpmath")

    def residual(self, x: np.ndarray) -> np.ndarray:
        return _floats(self._f(*x)).ravel()

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        if self._j is not None:
            return _floats(self._j(*x))
        widths = 1e-6 * np.where(x == 0, 1.0, np.abs(x))
        return np.column_stack([(self.residual(x + w) - self.residual(x - w)) / (2 * w[k]) for k, w in enumerate(np.diag(widths))])

    def jacobian_exact(self, x: Sequence[Any]) -> list[list[Any]]:
        try:
            return [[_real(v) for v in row] for row in self._j_exact(*x)]  # type: ignore[misc]
        except Exception:  # noqa: BLE001 - a derivative without a value or a printer: take differences instead
            columns = []
            for k in range(self.n):
                h = mpmath.mpf(10) ** -20 * (abs(x[k]) or 1)
                ends = [[_real(v) for v in self._f_exact(*[*x[:k], x[k] + side * h, *x[k + 1:]])] for side in (1, -1)]
                columns.append([(a - b) / (2 * h) for a, b in zip(*ends, strict=True)])
            return [list(row) for row in zip(*columns, strict=True)]

    def jacobian_at(self, x: Sequence[Any]) -> list[list[Any]]:
        with mpmath.workdps(_DIGITS):
            return self.jacobian_exact(x)

    def _check_flat(self, x: Sequence[Any], r: Sequence[Any]) -> None:
        """tanh(1000) - 1 is zero to 50 digits, and not zero: such an equation is zero all around the point as well."""
        for i in (i for i, limit in enumerate(self.limits_only) if limit and r[i] == 0):
            for side in (0.999, 1.001):
                try:
                    if _real(self._f_exact(*[v * side or side - 1 for v in x])[i]) != 0:
                        break
                except (ValueError, ArithmeticError, TypeError):
                    break
            else:
                raise ValueError("cannot be decided at this precision")

    def step(self, x: Sequence[Any], reach: Sequence[Any]) -> tuple[list[Any], bool]:
        """(Newton step from x, whether the residual is nothing beside the terms of the equations)."""
        r = [_real(v) for v in self._f_exact(*x)]
        self._check_flat(x, r)
        if not any(r):
            return [mpmath.mpf(0)] * self.n, True
        j = self.jacobian_exact(x)
        terms = [_real(v) for v in self._sizes(*x)]
        width = [abs(v) or w for v, w in zip(x, reach, strict=True)]
        scale = [t + sum(abs(d * v) for d, v in zip(row, x, strict=True)) for t, row in zip(terms, j, strict=True)]
        limit = 1e-15 if self.square else 1e-8  # more equations than unknowns agree only to the digits they were given with
        small = all(ri == 0 or abs(ri) <= limit * s for ri, s in zip(r, scale, strict=True))
        # Rows and columns are scaled before they become floats: 1e-400 is not zero.
        a, b = np.zeros((len(r), self.n)), np.zeros(len(r))
        for i, row in enumerate(j):
            entries = [d * w for d, w in zip(row, width, strict=True)]
            if largest := max([abs(e) for e in entries], default=0) or abs(r[i]):
                a[i], b[i] = [float(e / largest) for e in entries], float(mpmath.sign(r[i]) * min(abs(r[i]) / largest, 1e300))
        s, *_ = np.linalg.lstsq(a, b, rcond=1e-13)
        return [mpmath.mpf(float(v)) * w for v, w in zip(s, width, strict=True)], small


def _settle(system: _System, start: np.ndarray) -> list[Any] | None:
    """The root that Newton's method settles on from here, to about 13 digits, or None."""
    if not np.isfinite(start).all():
        return None
    with mpmath.workdps(_DIGITS):
        x = [mpmath.mpf(float(v)) for v in start]
        reach = [abs(v) or mpmath.mpf(1) for v in x]
        before, stuck, settled = None, 0, 0
        try:
            for _ in range(_ROUNDS):
                s, small = system.step(x, reach)
                if not any(s):
                    return x if small else None
                # Far out on exp(x) every step is as long as the last one and still nothing beside x, so the steps must go on shrinking.
                length = max(abs(d) / w for d, w in zip(s, reach, strict=True))
                shrinks = before is not None and length <= 0.9 * before
                still = [shrinks and abs(d) <= _STEP * abs(v) for d, v in zip(s, x, strict=True)]
                settled = settled + 1 if small and all(still) else 0
                if settled == 2:
                    return x
                stuck, before = 0 if shrinks else stuck + 1, length
                if stuck > _PATIENCE:
                    return None
                # A root at zero is only approached: 1e-20, 5e-21, ... It counts when the equations hold at zero itself.
                near = [mpmath.mpf(0) if abs(v) <= 1e-12 * w else v for v, w in zip(x, reach, strict=True)]
                if any(v == 0 for v in near) and all(ok or v == 0 for ok, v in zip(still, near, strict=True)):
                    try:
                        s_zero, small = system.step(near, reach)
                        if small and all(abs(d) <= _STEP * abs(v) for d, v in zip(s_zero, near, strict=True)):
                            return near
                    except (ValueError, ArithmeticError, TypeError):
                        pass  # no value at zero, as for 1/x
                x = [v - d for v, d in zip(x, s, strict=True)]
                reach = [max(w, abs(v)) for w, v in zip(reach, x, strict=True)]
        except (ValueError, ArithmeticError, TypeError, np.linalg.LinAlgError):
            return None
    return None


def _downhill(system: _System, start: np.ndarray) -> np.ndarray:
    """Newton's method with shortened steps. A full step on the flat side of a diode's curve overshoots by thousands of volts."""
    x = start
    r = system.residual(x)
    for _ in range(200):
        j = system.jacobian(x)
        width = np.where(x == 0, 1.0, np.abs(x))
        rows = np.max(np.abs(j * width), axis=1, initial=0.0)
        rows = np.where(rows == 0, 1.0, rows)
        if not (np.isfinite(j).all() and np.isfinite(r).all()):
            return x
        s = np.linalg.lstsq(j * width / rows[:, None], r / rows, rcond=1e-13)[0] * width
        size = np.where(np.abs(r) == 0, 1.0, np.abs(r))
        here = float(np.sum(np.minimum(1.0, np.abs(r) / size)))
        for halvings in range(60):
            there = x - s * 0.5**halvings
            r_there = system.residual(there)
            if np.isfinite(r_there).all() and np.sum(np.abs(r_there) / size) < here * (1 - 1e-4 * 0.5**halvings):
                break
        else:
            return x
        moved, x, r = np.abs(there - x), there, r_there
        if np.all(moved <= 1e-14 * np.abs(x)):
            break
    return x


def _between_signs(system: _System, first: float) -> Iterator[np.ndarray]:
    """Points where the one equation changes sign, the nearest to the start value first."""
    size = max(1.0, abs(first))
    decades = np.logspace(-15, 8, 24 * 12) * size
    grid = np.unique(np.concatenate([first + decades, first - decades, decades, -decades, [first, 0.0],
                                     np.linspace(first - 10 * size, first + 10 * size, 801)]))
    values = []
    for v in grid:
        try:
            values.append(float(system.residual(np.array([v]))[0]))
        except (ValueError, ArithmeticError, TypeError):
            values.append(np.nan)
    known = [(x, y) for x, y in zip(grid, values, strict=True) if np.isfinite(y)]
    pairs = [(a, b) for (a, fa), (b, fb) in zip(known, known[1:], strict=False) if np.sign(fa) != np.sign(fb)]
    for a, b in sorted(pairs, key=lambda p: min(abs(p[0] - first), abs(p[1] - first)))[:20]:
        try:
            yield np.array([optimize.brentq(lambda v: float(system.residual(np.array([v]))[0]), a, b, xtol=1e-300, rtol=1e-14, maxiter=500)])
        except (ValueError, ArithmeticError, TypeError, RuntimeError):
            continue


def _starts(first: np.ndarray) -> Iterator[np.ndarray]:
    rng = np.random.default_rng(0)
    width = np.where(first == 0, 1.0, np.abs(first))
    for k in range(_STARTS):
        spread = 10.0 ** (rng.uniform(-1, 1, len(first)) * (k % 4))
        yield first + width * rng.normal(size=len(first)) if k % 2 else width * spread * rng.choice([1.0, -1.0], len(first), p=[0.8, 0.2])


def _candidates(system: _System, first: np.ndarray) -> Iterator[tuple[np.ndarray, bool]]:
    """(point to check, whether it was reached from the start value)."""
    method = "hybr" if system.square else "lm"

    def solve(start: np.ndarray) -> Iterator[np.ndarray]:
        for run in (lambda: optimize.root(system.residual, start, jac=system.jacobian, method=method, tol=1e-11).x, lambda: _downhill(system, start)):
            try:
                yield np.asarray(run(), dtype=float)
            except (ValueError, ArithmeticError, TypeError, np.linalg.LinAlgError):
                continue

    for x in solve(first):
        yield x, True
    if system.n == 1 and system.square:
        for x in _between_signs(system, float(first[0])):
            yield x, False
    for start in _starts(first):
        for x in solve(start):
            yield x, False


def find_root(exprs: Sequence[sp.Expr], symbols: Sequence[sp.Symbol], first: np.ndarray) -> dict[str, Any]:
    """{"x", "exact" (50 digits), "found", "residuals", "note", "system"}: a point where every expression is zero, or the last
    point of the solver with "found" false."""
    system = _System(exprs, symbols)
    system.residual(first)  # an expression that cannot be evaluated at all is an error, not a missing root
    last: np.ndarray | None = None
    deadline = time.monotonic() + SEARCH_SECONDS
    with np.errstate(all="ignore"):
        for x, from_first in _candidates(system, first):
            last = x if last is None else last
            root = _settle(system, x)
            if root is not None:
                point = np.array([float(v) for v in root])
                note = "" if from_first else ("The solver found no root from the given start value. This one was found from another start, "
                                              "so check that it is the one you want.")
                return {"x": point, "exact": root, "found": True, "residuals": system.residual(point), "note": note, "system": system}
            if time.monotonic() > deadline:
                break
        point = first if last is None or not np.isfinite(last).all() else last
        note = ("No root was found, neither from the given start value nor from others. The point is only where the solver stopped. "
                "Check whether the equations have a real solution, or give a start value closer to it.")
        return {"x": point, "exact": [mpmath.mpf(float(v)) for v in point], "found": False, "residuals": system.residual(point),
                "note": note, "system": system}


def with_the_same_totals(system: _System, jacobian: Sequence[Sequence[Any]], first: np.ndarray, zeros: int) -> list[Any] | None:
    """The equilibrium of a linear system that has the conserved quantities of `first`: a + b + c in A <-> B <-> C. `zeros` is
    how many eigenvalues are zero. The movement J*w leaves these quantities alone; None when no such equilibrium exists."""
    with mpmath.workdps(_DIGITS):
        start = [mpmath.mpf(float(v)) for v in first]
        try:
            j, pull = mpmath.matrix(jacobian), mpmath.matrix([_real(v) for v in system._f_exact(*start)])
            left, sizes, right = mpmath.svd_r(j * j)
            along = left.T * pull
            move = j * (right.T * mpmath.matrix([-along[k] / sizes[k] if k < system.n - zeros else 0 for k in range(system.n)]))
            point = [v + d for v, d in zip(start, move, strict=True)]
            noise = max(abs(v) for v in [*start, *point]) * mpmath.mpf(10) ** -20
            point = [v if abs(v) > noise else mpmath.mpf(0) for v in point]
            return point if system.step(point, [abs(v) or mpmath.mpf(1) for v in point])[1] else None
        except (ValueError, ArithmeticError, TypeError, np.linalg.LinAlgError):
            return None


__all__ = ["find_root", "term_sizes", "with_the_same_totals"]
