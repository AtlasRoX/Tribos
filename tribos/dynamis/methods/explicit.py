"""Explicit Runge-Kutta methods: embedded pairs that choose their own step, and fixed-step methods.

A pair is given by exact numbers (fractions, or decimals with 30 digits) and turned into floats here. The step control is that
of SciPy: a pair is SciPy's RK45 with other coefficients and its own dense output, so events, t_eval, max_step, a tolerance per
state and backward time work in the same way. Every tableau below is proved in tests/test_feat_methods_explicit.py: the order
conditions from the numbers, and the order that is measured on an equation with a known solution."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy import integrate

from ..fixed_step import fixed_grid, rk4_integrate
from .base import Method
from .explicit_tableaus import TSITOURAS_5, VERNER_6, VERNER_7, VERNER_8, VERNER_9

Row = tuple[Fraction, ...]


def _rows(text: str) -> tuple[Row, ...]:
    """The rows of a tableau: "1/5; 3/40 9/40"."""
    return tuple(tuple(map(Fraction, line.split())) for line in text.split(";"))


@dataclass(frozen=True)
class Pair:
    """An embedded pair in exact numbers. Row i of `a` has the i coefficients of stage i + 1, so the first row is empty. The rows
    are the s stages, then the solution at the end of the step (its slope is the first stage of the next step), then the
    stages that only the dense output needs. The nodes c are the sums of the rows."""

    a: tuple[Row, ...]
    stages: int
    error: Row  # the weights of the solution minus those of the embedded one, for the stages and the slope at the end
    dense: tuple[Row, ...]  # [stage][p]: the coefficient of theta^(p + 1) in its weight
    order: int
    error_order: int  # of the less accurate solution of the two
    dense_order: int

    @property
    def weights(self) -> Row:
        return self.a[self.stages]


def _hermite_dense(a: list[Row], weights: Row, *, quartic: bool) -> tuple[tuple[Row, ...], tuple[Row, ...]]:
    """(all rows, dense weights) of a pair that was published without a dense output.

    The cubic through the values and slopes at both ends of the step has order 3 and costs nothing. Its slope at theta = 1/5 is
    right to one order more, and the quartic that also has this slope is of order 4, for one evaluation. It costs that only
    where a value inside the step is asked for. (At theta = 1/2 every such quartic has the slope of the cubic.)"""
    count = len(weights) + 1
    b, start = (*weights, Fraction(0)), [Fraction(0)] * count
    start[0] = Fraction(1)
    end = [Fraction(0)] * count
    end[-1] = Fraction(1)
    # theta^2 (3 - 2 theta) b + theta (1 - theta)^2 at the start - theta^2 (1 - theta) at the end
    cubic = [[s, 3 * w - 2 * s - e, -2 * w + s + e, Fraction(0)] for w, s, e in zip(b, start, end, strict=True)]
    rows = [*a, weights]
    if not quartic:
        return tuple(rows), tuple(tuple(row[:3]) for row in cubic)
    at = Fraction(1, 5)
    rows.append(tuple(sum(k * at**p for p, k in enumerate(row, 1)) for row in cubic))
    slopes = [sum(p * k * at ** (p - 1) for p, k in enumerate(row, 1)) for row in cubic]
    scale = 1 / (2 * at * (1 - at) * (1 - 2 * at))
    bump = (0, 1, -2, 1)  # theta^2 (1 - theta)^2: zero with its slope at both ends
    dense = [tuple(k - scale * slope * x for k, x in zip(row, bump, strict=True)) for row, slope in zip(cubic, slopes, strict=True)]
    return tuple(rows), (*dense, tuple(scale * x for x in bump))


def _pair(a: str, weights: str, embedded: str, *, order: int, error_order: int) -> Pair:
    rows = [(), *_rows(a)]
    (b,), (other,) = _rows(weights), _rows(embedded)
    all_rows, dense = _hermite_dense(rows, b, quartic=order >= 4)
    error = (*(x - y for x, y in zip(b, other, strict=True)), Fraction(0))
    return Pair(all_rows, len(b), error, dense, order, error_order, 4 if order >= 4 else 3)


def _published(table: Mapping[str, str], *, stages: int, order: int, dense_order: int) -> Pair:
    """A pair of explicit_tableaus.py, which come with a dense output of their own."""
    def read(name: str) -> dict[tuple[int, ...], Fraction]:
        entries = (entry.split("=") for entry in table.get(name, "").split())
        return {tuple(map(int, place.split("."))): Fraction(value) for place, value in entries}

    coefficients = read("stages") | read("extra") | {(stages + 1, j): value for (j,), value in read("weights").items()}
    count = max(i for i, _ in coefficients)
    error, dense, zero = read("error"), read("dense"), Fraction(0)
    powers = max(p for _, p in dense)
    return Pair(
        a=tuple(tuple(coefficients.get((i, j), zero) for j in range(1, i)) for i in range(1, count + 1)),
        stages=stages, error=tuple(error.get((i,), zero) for i in range(1, stages + 2)),
        dense=tuple(tuple(dense.get((i, p), zero) for p in range(1, powers + 1)) for i in range(1, count + 1)),
        order=order, error_order=order - 1, dense_order=dense_order,
    )


def _chebyshev(powers: Sequence[Fraction]) -> list[float]:
    """The coefficients of T_n(2 theta - 1) for a polynomial that is given by those of theta^k, worked out exactly."""
    total = [Fraction(0)]
    for value in reversed(powers):  # Horner, with theta T_0 = (T_0 + T_1) / 2 and theta T_n = (T_(n-1) + 2 T_n + T_(n+1)) / 4
        shifted = [Fraction(0)] * (len(total) + 1)
        for n, x in enumerate(total):
            shifted[n] += x / 2
            shifted[n + 1] += x / (4 if n else 2)
            if n:
                shifted[n - 1] += x / 4
        shifted[0] += value
        total = shifted
    return [float(x) for x in total[:len(powers)]]


class _Dense(integrate.DenseOutput):
    """The polynomial over one step, y_old + h theta first(theta) = y + h (theta - 1) second(theta), used from the nearer end so that
    it meets the states at both ends exactly. In powers of theta the high orders have coefficients up to 1e6 that nearly cancel,
    which costs six digits in the middle of a step; in Chebyshev polynomials nothing cancels."""

    def __init__(self, t_old: float, t: float, y_old: np.ndarray, y: np.ndarray, first: np.ndarray, second: np.ndarray) -> None:
        super().__init__(t_old, t)
        self.y_old, self.y, self.first, self.second = y_old, y, first, second

    def _call_impl(self, t: np.ndarray) -> np.ndarray:
        h = self.t - self.t_old
        since, until = np.atleast_1d((t - self.t_old) / h), np.atleast_1d((t - self.t) / h)
        early = since < 0.5
        waves = chebvander(2 * since - 1, self.first.shape[1] - 1).T
        values = np.where(early, self.y_old[:, None] + h * since * (self.first @ waves),
                          self.y[:, None] + h * until * (self.second @ waves))
        return values[:, 0] if t.ndim == 0 else values


_COARSE = 1e-11  # distance between two numbers near t, against the step: beyond it the rounding of the times is looked at


class EmbeddedPair(integrate.RK45):
    """SciPy's step control with the coefficients of `pair`, and an estimate of the error that knows how exactly the times of the
    stages can be written. At t = 1e9, a time in seconds since 1970, two numbers are 1.2e-7 apart. Each stage is then evaluated
    a little beside its time, the weights of the high orders enlarge that, and the estimate is noise: Vern8 took 700,000
    evaluations where 6,000 do, and no smaller step made it better."""

    pair: Pair
    time_noise: Any = 0.0  # per state, the change of the slope that the rounding of a time makes; the largest of late
    A_extra: np.ndarray
    noise_weight: float
    P_first: np.ndarray
    P_second: np.ndarray

    def __init_subclass__(cls, *, pair: Pair, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        s, count = pair.stages, len(pair.a)
        full = np.zeros((count, count))
        for i, row in enumerate(pair.a):
            full[i, :i] = [float(x) for x in row]
        cls.pair, cls.n_stages, cls.order, cls.error_estimator_order = pair, s, pair.order, pair.error_order
        cls.A, cls.A_extra, cls.B = full[:s, :s], full[s + 1:], full[s, :s]
        cls.C = np.array([float(sum(row, Fraction(0))) for row in pair.a])
        cls.E = np.array([float(x) for x in pair.error])
        # Errors of up to half a distance that have nothing to do with each other: twice their standard deviation.
        cls.noise_weight = 2 * float(np.linalg.norm(cls.E)) / 12**0.5
        cls.P = np.array([[float(x) for x in row] for row in pair.dense])
        # The weights w(theta) as theta first(theta) and as w(1) + (theta - 1) second(theta).
        cls.P_first = np.array([_chebyshev(row) for row in pair.dense])
        cls.P_second = np.array([_chebyshev([sum(row[k:], Fraction(0)) for k in range(len(row))]) for row in pair.dense])

    def _estimate_error_norm(self, K: np.ndarray, h: float, scale: np.ndarray) -> float:
        error, apart = np.abs(self._estimate_error(K, h)), float(np.spacing(abs(self.t) + abs(h)))
        if apart > _COARSE * abs(h):
            # Over 64 numbers, so that the rounding of f itself does not count. No change at all where f is without t.
            shift = 64 * apart * self.direction
            now = np.abs(self.fun(self.t + shift, self.y) - self.f) / 64
            self.time_noise = np.fmax(np.where(np.isfinite(now), now, 0.0), 0.8 * self.time_noise)
            error = np.maximum(error - abs(h) * self.noise_weight * self.time_noise, 0.0)
        return float(np.linalg.norm(error / scale) / error.size**0.5)

    def _dense_output_impl(self) -> _Dense:
        h, done = self.h_previous, self.n_stages + 1
        slopes = np.empty((len(self.P), self.n), dtype=self.K.dtype)
        slopes[:done] = self.K
        for i, row in enumerate(self.A_extra, start=done):
            slopes[i] = self.fun(self.t_old + self.C[i] * h, self.y_old + h * (slopes[:i].T @ row[:i]))
        if not np.isfinite(slopes).all():  # the ends of the step are fine, and an exponential overflows between them
            raise RuntimeError(f"{type(self).__name__} finds no finite values between t = {self.t_old:.6g} and {self.t:.6g}.")
        return _Dense(self.t_old, self.t, self.y_old, self.y, slopes.T @ self.P_first, slopes.T @ self.P_second)


class Tsit5(EmbeddedPair, pair=_published(TSITOURAS_5, stages=6, order=5, dense_order=4)):
    """Tsitouras 5(4)."""


class CashKarp(EmbeddedPair, pair=_pair(
        "1/5; 3/40 9/40; 3/10 -9/10 6/5; -11/54 5/2 -70/27 35/27; 1631/55296 175/512 575/13824 44275/110592 253/4096",
        "37/378 0 250/621 125/594 0 512/1771", "2825/27648 0 18575/48384 13525/55296 277/14336 1/4", order=5, error_order=4)):
    """Cash-Karp 5(4)."""


class Fehlberg45(EmbeddedPair, pair=_pair(
        "1/4; 3/32 9/32; 1932/2197 -7200/2197 7296/2197; 439/216 -8 3680/513 -845/4104; -8/27 2 -3544/2565 1859/4104 -11/40",
        "25/216 0 1408/2565 2197/4104 -1/5 0", "16/135 0 6656/12825 28561/56430 -9/50 2/55", order=4, error_order=4)):
    """Fehlberg 4(5). As Fehlberg meant it, the solution of order 4 is carried on and the one of order 5 only measures its error."""


class Vern6(EmbeddedPair, pair=_published(VERNER_6, stages=8, order=6, dense_order=6)):
    """Verner 6(5)."""


class Vern7(EmbeddedPair, pair=_published(VERNER_7, stages=10, order=7, dense_order=6)):
    """Verner 7(6)."""


class Vern8(EmbeddedPair, pair=_published(VERNER_8, stages=13, order=8, dense_order=8)):
    """Verner 8(7)."""


class Vern9(EmbeddedPair, pair=_published(VERNER_9, stages=16, order=9, dense_order=9)):
    """Verner 9(8)."""


class SSP43(EmbeddedPair, pair=_pair("1/2; 1/2 1/2; 1/6 1/6 1/6", "1/6 1/6 1/6 1/2", "1/4 1/4 1/4 1/4", order=3, error_order=2)):
    """Strong-stability-preserving, 4 stages, order 3(2)."""


@dataclass(frozen=True)
class Tableau:
    """A fixed-step method in exact numbers, with the rows of `a` as in Pair."""

    name: str
    a: tuple[Row, ...]
    weights: Row
    order: int


def _fixed(name: str, order: int, a: str, weights: str) -> Tableau:
    return Tableau(name, ((), *(_rows(a) if a else ())), _rows(weights)[0], order)


TABLEAUS = {tableau.name: tableau for tableau in (
    _fixed("Euler", 1, "", "1"),
    _fixed("Midpoint", 2, "1/2", "0 1"),
    _fixed("Heun", 2, "1", "1/2 1/2"),
    _fixed("Ralston2", 2, "2/3", "1/4 3/4"),
    _fixed("Ralston3", 3, "1/2; 0 3/4", "2/9 1/3 4/9"),
    _fixed("Kutta3", 3, "1/2; -1 2", "1/6 2/3 1/6"),
    _fixed("SSP33", 3, "1; 1/4 1/4", "1/6 1/6 2/3"),
    _fixed("RK4", 4, "1/2; 0 1/2; 0 0 1", "1/6 1/3 1/3 1/6"),  # only for the check: rk4_integrate is written out
    _fixed("Kutta38", 4, "1/3; -1/3 1; 1 -1 1", "1/8 3/8 3/8 1/8"),
    _fixed("Butcher5", 5, "1/4; 1/8 1/8; 0 -1/2 1; 3/16 0 0 9/16; -3/7 2/7 12/7 -12/7 8/7", "7/90 0 32/90 12/90 32/90 7/90"),
    _fixed("Butcher6", 6, "1/3; 0 2/3; 1/12 1/3 -1/12; -1/16 9/8 -3/16 -3/8; 0 9/8 -3/8 -3/4 1/2; 9/44 -9/11 63/44 18/11 0 -16/11",
           "11/120 0 27/40 27/40 -4/15 -4/15 11/120"),
)}


def fixed_step_method(tableau: Tableau) -> Callable[..., Any]:
    """The method as a function with the arguments and the result of rk4_integrate."""
    a = [np.array([float(x) for x in row]) for row in tableau.a]
    b = np.array([float(x) for x in tableau.weights])
    c = [float(sum(row, Fraction(0))) for row in tableau.a]
    stages, name = len(b), tableau.name

    def integrate_fixed(rhs: Callable[[float, np.ndarray], np.ndarray], initial: Sequence[float], t_span: tuple[float, float], *,
                        step_size: float | None = None, num_steps: int | None = None) -> Any:
        h, steps, times, values = fixed_grid(name, initial, t_span, step_size, num_steps)
        slopes = np.empty((stages, len(values)))
        for i in range(steps):
            t, y = float(times[i]), values[:, i]
            for s in range(stages):
                slopes[s] = rhs(t + c[s] * h, y + h * (a[s] @ slopes[:s]))
            values[:, i + 1] = y + h * (b @ slopes)
            if not np.isfinite(values[:, i + 1]).all():
                raise RuntimeError(f"{name} produced a non-finite state at step {i + 1}.")
        return SimpleNamespace(t=times, y=values, sol=None, success=True, nfev=stages * steps,
                               message=f"Completed the requested fixed-step {name} grid.")

    integrate_fixed.__name__ = integrate_fixed.__qualname__ = f"{name.lower()}_integrate"
    return integrate_fixed


def _adaptive(name: str, title: str, solver: type[EmbeddedPair], use: str, source: str, *aliases: str) -> Method:
    return Method(name, title, "explicit", solver.pair.order, solver.pair.stages, solver, aliases=aliases, use=use, source=source)


def _stepped(name: str, title: str, use: str, source: str, *aliases: str) -> Method:
    tableau = TABLEAUS[name]
    function = rk4_integrate if name == "RK4" else fixed_step_method(tableau)
    return Method(name, title, "explicit", tableau.order, len(tableau.weights), fixed=function, aliases=aliases, use=use, source=source)


_VERNER = "J. H. Verner, Numer. Algorithms 53 (2010) 383-396; coefficients of his pairs \"most efficient\""
_HNW = "Hairer, Norsett and Wanner, Solving Ordinary Differential Equations I, section II.1"
_BUTCHER = "J. C. Butcher, Numerical Methods for Ordinary Differential Equations, chapter 3"
METHODS = (
    _adaptive("Tsit5", "Tsitouras 5(4)", Tsit5, "Ordinary smooth equations, with a smaller error constant than Dormand-Prince 5(4).",
              "Ch. Tsitouras, Comput. Math. Appl. 62 (2011) 770-775", "tsitouras", "tsitouras5", "tsitouras54"),
    _adaptive("CashKarp", "Cash-Karp 5(4)", CashKarp, "Comparison with results that were calculated with Cash-Karp.",
              "J. R. Cash and A. H. Karp, ACM Trans. Math. Softw. 16 (1990) 201-222", "ck45", "ck54", "rkck", "cashkarp45", "cashkarp54"),
    _adaptive("Fehlberg45", "Runge-Kutta-Fehlberg 4(5)", Fehlberg45, "Comparison with results that were calculated with RKF45.",
              "E. Fehlberg, NASA TR R-315 (1969)", "rkf45", "fehlberg", "rungekuttafehlberg", "rungekuttafehlberg45"),
    _adaptive("Vern6", "Verner 6(5)", Vern6, "Smooth equations with a relative tolerance of about 1e-6 to 1e-9.", _VERNER, "verner6", "verner65"),
    _adaptive("Vern7", "Verner 7(6)", Vern7, "Smooth equations with a relative tolerance of about 1e-8 to 1e-11.", _VERNER, "verner7", "verner76"),
    _adaptive("Vern8", "Verner 8(7)", Vern8, "Smooth equations with a relative tolerance of about 1e-9 to 1e-12.", _VERNER, "verner8", "verner87"),
    _adaptive("Vern9", "Verner 9(8)", Vern9, "Smooth equations as exactly as double precision allows, such as orbits.", _VERNER, "verner9", "verner98"),
    _adaptive("SSP43", "Strong-stability-preserving 3(2) with 4 stages", SSP43,
              "Flow equations with shocks on a grid, with max_step at most twice the step that is stable for Euler.",
              "J. F. B. M. Kraaijevanger, BIT 31 (1991) 482-528; the embedded solution of order 2 has the weight 1/4 for every stage", "ssprk43", "ssprk432"),
    _stepped("Euler", "Explicit Euler", "Teaching, and to show what a method of order 1 loses.", _HNW, "forwardeuler", "expliciteuler"),
    _stepped("Midpoint", "Explicit midpoint rule", "Teaching, or a required method of order 2.", _HNW, "explicitmidpoint", "rk2", "modifiedeuler"),
    _stepped("Heun", "Heun's method of order 2", "Teaching, or a required method of order 2.", _HNW, "heun2", "improvedeuler", "explicittrapezoid"),
    _stepped("Ralston2", "Ralston's method of order 2", "The method of order 2 with the smallest error bound.",
             "A. Ralston, Math. Comp. 16 (1962) 431-437", "ralston"),
    _stepped("Ralston3", "Ralston's method of order 3", "The method of order 3 with the smallest error bound.",
             "A. Ralston, Math. Comp. 16 (1962) 431-437"),
    _stepped("Kutta3", "Kutta's method of order 3", "Teaching, or a required method of order 3.", _HNW, "rk3"),
    _stepped("SSP33", "Strong-stability-preserving, 3 stages of order 3", "Flow equations with shocks on a grid, at a given step.",
             "C.-W. Shu and S. Osher, J. Comput. Phys. 77 (1988) 439-471", "ssprk33", "ssprk3", "shuosher"),
    _stepped("RK4", "Classical Runge-Kutta, order 4", "The method of the textbooks, at a given step.", _HNW, "classicalrungekutta", "classicrk4"),
    _stepped("Kutta38", "Kutta's 3/8 rule, order 4", "A given step, with slightly smaller errors than RK4.", _HNW, "38rule", "threeeighths", "rk438"),
    _stepped("Butcher5", "Butcher's method of order 5", "A given step with order 5.", _BUTCHER, "rk5"),
    _stepped("Butcher6", "Butcher's method of order 6", "A given step with high accuracy.", _BUTCHER, "rk6"),
)

__all__ = ["METHODS", "TABLEAUS", "EmbeddedPair", "Pair", "Tableau", "fixed_step_method"]
