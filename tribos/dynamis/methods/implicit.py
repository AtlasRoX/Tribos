"""
Methods for stiff equations: diagonally implicit Runge-Kutta methods, Rosenbrock-Wanner methods and the backward Euler method.

Equations are stiff when they hold a decay that is much faster than what is of interest: an explicit method then has to follow
the fast decay with tiny steps although nothing is left of it. The methods here may take the steps that the answer needs.

- TR-BDF2 and ESDIRK43 solve an equation for each stage with Newton's iteration. A step whose iteration does not converge is
  never accepted: it is repeated with a new Jacobian and then with a smaller step.
- Rosenbrock23, RODAS4 and Rodas5P only solve linear systems, with the Jacobian and the time derivative at the start of the
  step. Without a given Jacobian both are found by differences. A given Jacobian has to be right: with a wrong one these three
  can return a wrong result without a message, while the two above only get slow.

Like Radau and BDF, all of them can step over a jump of the equations that depends on a state.

A very stiff equation x' = -L (x - g(t)) lets all of them take steps that are far too long for g: at the end of a step x is
right whatever its length, and the usual estimate sees only the end. The curve between the ends was then wrong by up to 1 %,
and with it every value, plot and extreme that is read from it. So a stiff step also has to be right between its ends
(_StiffSolver._inner_error; the same for SciPy's Radau in scipy_methods). ESDIRK43 and Rosenbrock23 do without: their usual
estimate grows with L, so that their steps are never too long there.

The coefficients are data, and the tests prove them: the order conditions, the dense output, and A- and L-stability from the
stability function. All matrices are dense; for large sparse systems SciPy's BDF is the right method.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction as F
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.integrate import DenseOutput, OdeSolver
from scipy.integrate._ivp.common import (
    norm,
    select_initial_step,
    validate_first_step,
    validate_max_step,
    validate_tol,
    warn_extraneous,
)
from scipy.linalg.lapack import dgetrf, dgetrs

from ..fixed_step import fixed_grid
from .base import Method
from .stages import follow_root

Rows = tuple[tuple[Any, ...], ...]

_EPS = float(np.finfo(float).eps)
_SAFETY, _SMALLEST_FACTOR, _LARGEST_FACTOR = 0.9, 0.2, 8.0
_AFTER_FAILURE = 0.3  # the step after an iteration that did not converge, or a stage without a finite value
_NEWTON_STEPS = 7
INNER_PLACES = (0.25, 0.75)  # of a step, where its dense output is looked at
_SLOW = 0.1  # an iteration that converges slower than this asks for a new Jacobian at the next step


def _matrix(rows: Rows, columns: int) -> np.ndarray:
    return np.array([[float(v) for v in row] + [0.0] * (columns - len(row)) for row in rows])


# --- Coefficients ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DirkTableau:
    """A diagonally implicit method with an explicit first stage; its last stage is the new state (stiffly accurate)."""

    a: Rows  # all rows in full; the last one holds the weights
    c: tuple[Any, ...]
    b_hat: tuple[Any, ...]  # the weights of the embedded method
    dense: Rows  # for each stage the coefficients of theta, theta^2, ... in b_i(theta)


@dataclass(frozen=True)
class RosenbrockTableau:
    """In the variables u = Gamma k of Hairer and Wanner (IV.7), which need no product with the Jacobian:

        (I - h gamma J) u_i = gamma [h f(t + alpha_i h, y + sum a_ij u_j) + sum c_ij u_j + d_i h^2 df/dt],  y_new = y + sum m_i u_i"""

    gamma: float
    a: Rows
    c: Rows
    alpha: tuple[float, ...]
    d: tuple[float, ...]
    m: tuple[float, ...]
    m_hat: tuple[float, ...]
    dense: Rows  # as in DirkTableau, for the u_i

    def standard(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """alpha_ij, alpha_ij + gamma_ij, b, b_hat and the dense output for the k_i, the form of the order conditions."""
        s = len(self.m)
        gammas = np.linalg.inv(np.eye(s) / self.gamma - _matrix(self.c, s))
        alphas = _matrix(self.a, s) @ gammas
        return alphas, alphas + gammas, np.array(self.m) @ gammas, np.array(self.m_hat) @ gammas, gammas.T @ np.array(self.dense)


def _tr_bdf2() -> DirkTableau:
    root = math.sqrt(2.0)
    d, w = 1 - root / 2, root / 4
    b = (w, w, d)
    # The cubic with the values and slopes of both ends of the step.
    dense = tuple((first, 3 * b[i] - 2 * first - last, first + last - 2 * b[i]) for i, (first, last) in enumerate(((1.0, 0.0), (0.0, 0.0), (0.0, 1.0))))
    return DirkTableau(((0.0, 0.0, 0.0), (d, d, 0.0), b), (0.0, 2 * d, 1.0), ((1 - w) / 3, (3 * w + 1) / 3, d / 3), dense)


def _esdirk43() -> DirkTableau:
    g, o = F(1, 4), F(0)
    b = (F(82889, 524892), o, F(15625, 83664), F(69875, 102672), F(-2260, 8211), g)
    a = ((o,) * 6,
         (g, g, o, o, o, o),
         (F(8611, 62500), F(-1743, 31250), g, o, o, o),
         (F(5012029, 34652500), F(-654441, 2922500), F(174375, 388108), g, o, o),
         (F(15267082809, 155376265600), F(-71443401, 120774400), F(730878875, 902184768), F(2285395, 8070912), g, o),
         b)
    b_hat = (F(4586570599, 29645900160), o, F(178811875, 945068544), F(814220225, 1159782912), F(-3700637, 11593932), F(61727, 225920))
    # The dense output of the paper has order 3. The conditions of order 4 with the slopes of both ends leave one number open, the
    # coefficient of theta^4 in b_1. With -3/2 the error inside the step is no larger than that at its end. These weights were
    # worked out from the conditions, exactly; the test proves them again.
    dense = ((F(1), F(-529485, 174964), F(966895, 262446), F(-3, 2)),
             (o, F(-89863363, 89358003), F(179726726, 89358003), F(-89863363, 89358003)),
             (o, F(52623106484375, 8493197345712), F(-346155217859375, 29726190709992), F(2018385265625, 358146876024)),
             (o, F(-1602730751875, 436884042096), F(2197386986125, 218442021048), F(-40237340375, 7046516808)),
             (o, F(7356808500, 3882108797), F(-56963015240, 11646326391), F(88759240, 32622763)),
             (o, F(-370000737, 947478508), F(370000737, 473739254), F(-66565555, 473739254)))
    return DirkTableau(a, (o, F(1, 2), F(83, 250), F(31, 50), F(17, 20), F(1)), b_hat, dense)


def _rosenbrock23() -> RosenbrockTableau:
    """Shampine and Reichelt give it with the matrix W = I - h d J; these are the same three stages in the general form."""
    d, e = 1 / (2 + math.sqrt(2.0)), 6 + math.sqrt(2.0)
    alphas = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]])
    inverse = np.linalg.inv(np.array([[d, 0.0, 0.0], [-d, d, 0.0], [d * (e - 2), -d * e, d]]))
    b, error, p = np.array([0.0, 1.0, 0.0]), np.array([1.0, -2.0, 1.0]) / 6, 1 / (1 - 2 * d)
    dense = np.array([[p, -p], [-2 * d * p, p], [0.0, 0.0]])

    def rows(matrix: np.ndarray) -> Rows:
        return tuple(tuple(float(v) for v in row[:i]) for i, row in enumerate(matrix))

    return RosenbrockTableau(d, rows(alphas @ inverse), rows(-inverse), (0.0, 0.5, 1.0), (d, 0.0, -d), tuple(b @ inverse),
                             tuple((b + error) @ inverse), tuple(map(tuple, inverse.T @ dense)))


def _rodas(gamma: float, a: Rows, c: Rows, alpha: tuple[float, ...], d: tuple[float, ...], h: Rows) -> RosenbrockTableau:
    """The methods of the RODAS family end with the embedded method (the argument of the last stage) and add u_s to it. Their
    dense output is y + theta [m u + (1 - theta)(h_1 u + theta h_2 u + theta^2 h_3 u)]."""
    m = (*a[-1], 1.0)
    powers = [np.array(m), *(np.array(row) for row in h), np.zeros(len(m))]
    dense = np.array([powers[0] + powers[1], *(powers[k + 1] - powers[k] for k in range(1, len(powers) - 1))]).T
    return RosenbrockTableau(gamma, a, c, alpha, d, m, (*a[-1], 0.0), tuple(map(tuple, dense)))


_RODAS4_A = (1.221224509226641, 6.019134481288629, 12.53708332932087, -0.687886036105895)
_RODAS5P_A = (-7.502846399306121, 2.561846144803919, -11.627539656261098, -0.18268767659942256, 0.030198172008377946)

TR_BDF2 = _tr_bdf2()
ESDIRK43 = _esdirk43()
ROSENBROCK23 = _rosenbrock23()
RODAS4 = _rodas(
    0.25,
    ((), (1.544,), (0.9466785280815826, 0.2557011698983284), (3.314825187068521, 2.896124015972201, 0.9986419139977817), _RODAS4_A, (*_RODAS4_A, 1.0)),
    ((), (-5.6688,), (-2.430093356833875, -0.2063599157091915), (-0.1073529058151375, -9.594562251023355, -20.47028614809616),
     (7.496443313967647, -10.24680431464352, -33.99990352819905, 11.7089089320616),
     (8.083246795921522, -7.981132988064893, -31.52159432874371, 16.31930543123136, -6.058818238834054)),
    (0.0, 0.386, 0.21, 0.63, 1.0, 1.0),
    (0.25, -0.1043, 0.1035, -0.0362, 0.0, 0.0),
    ((10.12623508344586, -7.487995877610167, -34.80091861555747, -7.992771707568823, 1.025137723295662, 0.0),
     (-0.6762803392801253, 6.087714651680015, 16.43084320892478, 24.76722511418386, -6.594389125716872, 0.0)))
RODAS5P = _rodas(
    0.21193756319429014,
    ((), (3.0,), (2.849394379747939, 0.45842242204463923), (-6.954028509809101, 2.489845061869568, -10.358996098473584),
     (2.8029986275628964, 0.5072464736228206, -0.3988312541770524, -0.04721187230404641), _RODAS5P_A, (*_RODAS5P_A, 1.0), (*_RODAS5P_A, 1.0, 1.0)),
    ((), (-14.155112264123755,), (-17.97296035885952, -2.859693295451294), (147.12150275711716, -1.41221402718213, 71.68940251302358),
     (165.43517024871676, -0.4592823456491126, 42.90938336958603, -5.961986721573306),
     (24.854864614690072, -3.0009227002832186, 47.4931110020768, 5.5814197821558125, -0.6610691825249471),
     (30.91273214028599, -3.1208243349937974, 77.79954646070892, 34.28646028294783, -19.097331116725623, -28.087943162872662),
     (37.80277123390563, -3.2571969029072276, 112.26918849496327, 66.9347231244047, -40.06618937091002, -54.66780262877968, -9.48861652309627)),
    (0.0, 0.6358126895828704, 0.4095798393397535, 0.9769306725060716, 0.4288403609558664, 1.0, 1.0, 1.0),
    (0.21193756319429014, -0.42387512638858027, -0.3384627126235924, 1.8046452872882734, 2.325825639765069, 0.0, 0.0, 0.0),
    ((25.948786856663858, -2.5579724845846235, 10.433815404888879, -2.3679251022685204, 0.524948541321073, 1.1241088310450404,
      0.4272876194431874, -0.17202221070155493),
     (-9.91568850695171, -0.9689944594115154, 3.0438037242978453, -24.495224566215796, 20.176138334709044, 15.98066361424651,
      -6.789040303419874, -6.710236069923372),
     (11.419903575922262, 2.8879645146136994, 72.92137995996029, 80.12511834622643, -52.072871366152654, -59.78993625266729,
      -0.15582684282751913, 4.883087185713722)))


# --- Linear algebra and derivatives ---------------------------------------------------------------------------------------


def _solver(matrix: np.ndarray) -> Callable[[np.ndarray], np.ndarray] | None:
    """Solves matrix x = b for many b. None when the matrix is singular or not finite; LAPACK says so without a warning."""
    if not np.isfinite(matrix).all():
        return None
    factors, pivots, info = dgetrf(matrix)
    if info != 0:
        return None
    return lambda b: dgetrs(factors, pivots, b)[0]


def _jacobian_by_differences(fun: Callable[[float, np.ndarray], np.ndarray], t: float, y: np.ndarray, f: np.ndarray, h: float,
                             rtol: float, atol: np.ndarray) -> np.ndarray:
    """df/dy at (t, y), one more value of f for each state. A Rosenbrock method has its order only with a good Jacobian, so each
    increment fits the state: its size, or the distance it moves in a step when it starts from zero. A state below its absolute
    tolerance is zero for the user, and is moved by about that tolerance."""
    root = math.sqrt(_EPS)
    size = np.maximum(np.abs(y), np.abs(h * f))
    increment = root * size
    small = size < atol
    increment[small] = np.maximum(increment, np.minimum(root * atol / rtol, atol))[small]
    increment[increment == 0] = root * (float(size.max()) or 1.0)
    increment = np.where(h * f < 0, -increment, increment)  # to where the state goes: sqrt(y) has no value on the other side of 0
    out = np.empty((len(y), len(y)))
    for j in range(len(y)):
        for way in (1.0, -1.0):
            moved = y.copy()
            moved[j] += way * increment[j]
            out[:, j] = (fun(t, moved) - f) / (moved[j] - y[j])
            if np.isfinite(out[:, j]).all():
                break
    return out


def _time_derivative(fun: Callable[[float, np.ndarray], np.ndarray], t: float, y: np.ndarray, f: np.ndarray, h: float) -> np.ndarray:
    """df/dt at (t, y), from times inside the step: before it or after it other equations may hold. The difference is of second
    order, because the rounding error of a stiff f, divided by a very small time, would show in the result."""
    delta = math.copysign(min(max(_EPS * h * h * max(abs(t), abs(h)), 0.0) ** (1 / 3), abs(h) / 2), h)
    first = t + delta
    if first == t:
        return np.zeros_like(y)
    delta = first - t
    one = fun(first, y)
    if np.array_equal(one, f):
        return np.zeros_like(y)  # nearly always equations without t
    two = t + 2 * delta
    return (4 * one - 3 * f - fun(two, y)) / (two - t)


# --- Solvers --------------------------------------------------------------------------------------------------------------


class _StagePolynomial(DenseOutput):
    """y(t_old + theta h) = y_old + sum over the stages of z_i times a polynomial in theta."""

    def __init__(self, t_old: float, t: float, y_old: np.ndarray, coefficients: np.ndarray) -> None:
        super().__init__(t_old, t)
        self.h, self.y_old, self.coefficients = t - t_old, y_old, coefficients

    def _call_impl(self, t: Any) -> np.ndarray:
        theta = (np.asarray(t) - self.t_old) / self.h
        value = np.zeros((len(self.y_old), *theta.shape))
        for column in self.coefficients.T[::-1]:
            value = (value + (column if theta.ndim == 0 else column[:, None])) * theta
        return value + (self.y_old if theta.ndim == 0 else self.y_old[:, None])


class _StiffSolver(OdeSolver):
    """What the one-step methods here share: the options of SciPy's implicit solvers, the control of the step, the dense output."""

    error_order: int  # of the embedded method, or of the method itself when that is lower
    dense: np.ndarray  # stages x powers of theta
    gamma: float
    solve_step: Callable[[np.ndarray], np.ndarray] | None = None  # with the matrix I - h gamma J of the last attempt
    looks_inside = True  # whether a stiff step is checked between its ends as well

    def __init__(self, fun: Any, t0: float, y0: Any, t_bound: float, max_step: float = np.inf, rtol: Any = 1e-3, atol: Any = 1e-6,
                 jac: Any = None, vectorized: bool = False, first_step: float | None = None, **extraneous: Any) -> None:
        warn_extraneous(extraneous)
        super().__init__(fun, t0, y0, t_bound, vectorized)
        self.max_step = validate_max_step(max_step)
        self.rtol, self.atol = validate_tol(rtol, atol, self.n)
        self.least_rtol = float(np.min(self.rtol))
        self.atol_of_states = np.broadcast_to(np.asarray(self.atol, dtype=float), (self.n,))
        self.f = self.fun(self.t, self.y)
        self.h_abs = (validate_first_step(first_step, t0, t_bound) if first_step is not None else
                      select_initial_step(self.fun, self.t, self.y, t_bound, max_step, self.f, self.direction, self.error_order, self.rtol, self.atol))
        self.jac = jac if callable(jac) else None
        self.constant: np.ndarray | None = None
        if jac is not None and self.jac is None:
            self.constant = self._checked(jac)
        self.J: np.ndarray | None = self.constant
        self.z = np.zeros((len(self.dense), self.n))
        self.y_old: np.ndarray | None = None
        self.last: tuple[float, float] | None = None  # size and error of the last accepted step

    def _checked(self, jac: Any) -> np.ndarray:
        matrix = np.array(jac.toarray() if hasattr(jac, "toarray") else jac, dtype=float)
        if matrix.shape != (self.n, self.n):
            raise ValueError(f"`jac` is expected to have shape {(self.n, self.n)}, but actually has {matrix.shape}.")
        return matrix

    def _jacobian(self, f: np.ndarray, h: float) -> np.ndarray:
        if self.constant is not None:
            return self.constant
        self.njev += 1
        if self.jac is not None:
            return self._checked(self.jac(self.t, self.y))
        return _jacobian_by_differences(self.fun, self.t, self.y, f, h, self.least_rtol, self.atol_of_states)

    def _attempt(self, h: float, t_new: float) -> tuple[np.ndarray, np.ndarray] | None:
        """The new state and its error, or None when the equations of the step could not be solved."""
        raise NotImplementedError

    def _accepted(self, h: float) -> None:
        """Called when a step of the size h is taken, before t and y move on."""

    def _inner_error(self, h: float, scale: np.ndarray) -> float:
        """The error of the dense output within a stiff step, 0 for a step that is not stiff: there it follows from the order.
        What the curve u lacks to fulfil the equation at some time, h f(u) - h u', is h L (g - u) for the equation above; the
        matrix of the step takes h L out again and leaves g - u. Two places, since the error of RODAS4 is zero in the middle."""
        if self.J is None or self.solve_step is None or abs(h) * self.gamma * float(np.max(np.abs(self.J).sum(axis=1))) < 1:
            return 0.0
        coefficients, powers, worst = self.z.T @ self.dense, np.arange(1, self.dense.shape[1] + 1), 0.0
        for share in INNER_PLACES:
            lacking = h * self.fun(self.t + share * h, self.y + coefficients @ share**powers) - coefficients @ (powers * share ** (powers - 1))
            if not np.isfinite(lacking).all():
                return math.inf
            worst = max(worst, float(norm(self.gamma * self.solve_step(lacking) / scale)))
        return worst

    def _step_impl(self) -> tuple[bool, str | None]:
        t, y = self.t, self.y
        floor = 10 * abs(float(np.nextafter(t, self.direction * np.inf)) - t)
        h_abs, rejected = float(self.h_abs), False
        if h_abs < floor:
            h_abs = floor
        h_abs = min(h_abs, self.max_step)
        while True:
            if not h_abs >= floor:  # also when it is not a number
                return False, self.TOO_SMALL_STEP
            t_new = t + h_abs * self.direction
            if self.direction * (t_new - self.t_bound) > 0:
                t_new = self.t_bound
            h = t_new - t
            h_abs = abs(h)
            found = self._attempt(h, t_new)
            if found is not None:
                y_new, error = found
                scale = self.atol + self.rtol * np.maximum(np.abs(y), np.abs(y_new))
                size = float(norm(error / scale))
                if size <= 1 and self.looks_inside:
                    size = max(size, self._inner_error(h, scale))
                if math.isfinite(size) and np.isfinite(y_new).all():
                    factor = _SAFETY * size ** (-1 / (self.error_order + 1)) if size > 0 else _LARGEST_FACTOR
                    if size <= 1:
                        break
                    h_abs, rejected = h_abs * max(_SMALLEST_FACTOR, factor), True
                    continue
            h_abs, rejected = h_abs * _AFTER_FAILURE, True
        if self.last is not None and size > 0:  # the error grew from the last step to this one: it will go on growing (Gustafsson)
            h_last, size_last = self.last
            factor *= min(1.0, h_abs / h_last * (size_last / size) ** (1 / (self.error_order + 1)))
        self.last = (h_abs, max(size, 1e-4))
        self.h_abs = h_abs * min(1.0 if rejected else _LARGEST_FACTOR, max(_SMALLEST_FACTOR, factor))
        self._accepted(h)
        self.y_old, self.t, self.y = y, t_new, y_new
        return True, None

    def _dense_output_impl(self) -> DenseOutput:
        return _StagePolynomial(self.t_old, self.t, self.y_old, self.z.T @ self.dense)


class _Dirk(_StiffSolver):
    """An explicit first stage, then implicit stages with one and the same matrix I - h gamma J."""

    tableau: DirkTableau
    smooth_error = False  # solve once more with the matrix: for an embedded method that is not bounded for very stiff equations

    def __init_subclass__(cls) -> None:
        table, s = cls.tableau, len(cls.tableau.c)
        cls.a, cls.c, cls.dense = _matrix(table.a, s), np.array(table.c, dtype=float), _matrix(table.dense, len(table.dense[0]))
        cls.gamma = float(table.a[-1][-1])
        cls.error_weights = np.array([float(x - y) for x, y in zip(table.a[-1], table.b_hat, strict=True)])
        # The first guess of a stage: the polynomial through the slopes of up to three stages before it.
        cls.guess = np.zeros((s, s))
        for i in range(1, s):
            known = range(max(0, i - 3), i)
            for j in known:
                cls.guess[i, j] = math.prod((cls.c[i] - cls.c[k]) / (cls.c[j] - cls.c[k]) for k in known if k != j)

    a: np.ndarray
    c: np.ndarray
    gamma: float
    error_weights: np.ndarray
    guess: np.ndarray

    def __init__(self, *args: Any, **options: Any) -> None:
        super().__init__(*args, **options)
        # Radau of SciPy allows 0.03. Here that is too much: at rtol 1e-3 ESDIRK43 then ended on the wrong branch of the Van der
        # Pol equation with mu = 1000, because the errors of six iterations are not seen by the estimate of the step.
        self.newton_tol = max(10 * _EPS / self.least_rtol, min(1e-3, self.least_rtol**0.5))
        self.jacobian_is_new = False
        self.converges_slowly = False
        self.factored: tuple[float, Any] | None = None  # the step it is for, and the solver

    def _attempt(self, h: float, t_new: float) -> tuple[np.ndarray, np.ndarray] | None:
        if self.J is None:
            self._renew(h)
        while True:
            if self.factored is None or self.factored[0] != h:
                self.nlu += 1
                self.factored = (h, _solver(np.eye(self.n) - h * self.gamma * self.J))
            self.solve_step = self.factored[1]
            if self.factored[1] is not None and (found := self._stages(h, t_new, self.factored[1])) is not None:
                return found
            if self.jacobian_is_new or self.constant is not None:
                return None
            self._renew(h)

    def _renew(self, h: float) -> None:
        # Not self.f: that is the slope of the last stage, which the iteration knows only to its tolerance.
        self.J = self._jacobian(self.fun(self.t, self.y) if self.jac is None else self.f, h)
        self.jacobian_is_new, self.converges_slowly, self.factored = True, False, None

    def _stages(self, h: float, t_new: float, solve: Callable[[np.ndarray], np.ndarray]) -> tuple[np.ndarray, np.ndarray] | None:
        z, scale = self.z, self.atol + self.rtol * np.abs(self.y)
        z[0] = h * self.f
        state = self.y
        for i in range(1, len(z)):
            base = self.y + self.a[i, :i] @ z[:i]
            stage = self._stage(h, t_new if self.c[i] == 1 else self.t + self.c[i] * h, base, self.guess[i, :i] @ z[:i], solve, scale)
            if stage is None:
                return None
            z[i] = stage
            state = base + self.gamma * stage
        error = self.error_weights @ z
        return state, solve(error) if self.smooth_error else error

    def _stage(self, h: float, t: float, base: np.ndarray, z: np.ndarray, solve: Callable[[np.ndarray], np.ndarray],
               scale: np.ndarray) -> np.ndarray | None:
        """z = h f(t, base + gamma z) by Newton's iteration with a fixed matrix, or None when it does not converge."""
        before: float | None = None
        for k in range(_NEWTON_STEPS):
            y = base + self.gamma * z
            slope = h * self.fun(t, y)
            if not np.isfinite(slope).all():
                return None
            step = solve(slope - z)
            size = float(norm(self.gamma * step / scale))
            if not math.isfinite(size):
                return None
            if size == 0:
                return z
            if before is not None:
                rate = size / before
                if rate >= 1 or rate ** (_NEWTON_STEPS - k) / (1 - rate) * size > self.newton_tol:
                    # Where only rounding is left the changes no longer shrink. That is as good as numbers can be.
                    rounding = 8 * _EPS * (np.abs(slope) + np.abs(z) + abs(h) * (np.abs(self.J) @ np.abs(y)))
                    return z if (np.abs(slope - z) <= rounding).all() else None
                self.converges_slowly |= rate > _SLOW
                if rate / (1 - rate) * size < self.newton_tol:
                    return z + step
            z, before = z + step, size
        return None

    def _accepted(self, h: float) -> None:
        # The slope at the end is that of the last stage, never a new value of f: for a very stiff equation f multiplies the
        # error of the state by its fast rate, while the stage has it divided out. The dense output needs this slope.
        self.f = self.z[-1] / h
        self.jacobian_is_new = False
        if self.converges_slowly and self.constant is None:
            self.J = None


class TRBDF2(_Dirk):
    """The trapezoidal rule and the second backward differentiation formula in one step (Bank and others 1985; the pair and the
    smoothed error of Hosea and Shampine 1996)."""

    tableau = TR_BDF2
    error_order = 2
    smooth_error = True


class KennedyCarpenter43(_Dirk):
    """ESDIRK4(3)6L[2]SA of Kennedy and Carpenter (2003), the implicit part of their ARK4(3)6L[2]SA."""

    tableau = ESDIRK43
    error_order = 3
    looks_inside = False


class _Rosenbrock(_StiffSolver):
    """One linear system for each stage, all with the same matrix. The Jacobian and df/dt are of the start of the step."""

    tableau: RosenbrockTableau
    last_slope_is_next = False  # the last stage is at the new state: its value of f is the first one of the next step

    def __init_subclass__(cls) -> None:
        table, s = cls.tableau, len(cls.tableau.m)
        cls.a, cls.c, cls.dense = _matrix(table.a, s), _matrix(table.c, s), np.array(table.dense)
        cls.gamma = table.gamma
        cls.m, cls.error_weights = np.array(table.m), np.array(table.m) - np.array(table.m_hat)

    a: np.ndarray
    c: np.ndarray
    m: np.ndarray
    error_weights: np.ndarray

    def __init__(self, *args: Any, **options: Any) -> None:
        super().__init__(*args, **options)
        self.f_t: np.ndarray | None = None
        self.slope_is_old = False
        self.last_slope = self.f
        self.J = None

    def _attempt(self, h: float, t_new: float) -> tuple[np.ndarray, np.ndarray] | None:
        if self.slope_is_old:
            self.f, self.slope_is_old = self.fun(self.t, self.y), False
        if self.J is None or self.f_t is None:  # both stay when the step is only repeated with another size
            self.J = self._jacobian(self.f, h)
            self.f_t = _time_derivative(self.fun, self.t, self.y, self.f, h)
        table, u, gamma = self.tableau, self.z, self.tableau.gamma
        self.nlu += 1
        solve = _solver(np.eye(self.n) - h * gamma * self.J)
        if solve is None or not np.isfinite(self.f_t).all():
            return None
        self.solve_step = solve
        for i, alpha in enumerate(table.alpha):
            if i == 0:
                f = self.f
            else:
                f = self.fun(t_new if alpha == 1 else self.t + alpha * h, self.y + self.a[i, :i] @ u[:i])
                if not np.isfinite(f).all():
                    return None
            u[i] = solve(gamma * (h * f + self.c[i, :i] @ u[:i] + table.d[i] * h * h * self.f_t))
        self.last_slope = f
        return self.y + self.m @ u, self.error_weights @ u

    def _accepted(self, h: float) -> None:
        self.J = self.f_t = None
        if self.last_slope_is_next:
            self.f = self.last_slope
        else:
            self.slope_is_old = True


class Rosenbrock23(_Rosenbrock):
    """The method of MATLAB's ode23s (Shampine and Reichelt 1997). It is meant for rough tolerances. At 1e-8 it is right but slow:
    x' = -1e5 (x - cos(t)) over 10 units of time takes 290,000 evaluations, Rodas5P 2,300. Smoothing the estimate of the error,
    as TR-BDF2 does, was tried and saves only a fifth of them."""

    tableau = ROSENBROCK23
    error_order = 2
    looks_inside = False
    last_slope_is_next = True


class Rodas4(_Rosenbrock):
    """RODAS of Hairer and Wanner (Solving Ordinary Differential Equations II, IV.7 and IV.10)."""

    tableau = RODAS4
    error_order = 3


class Rodas5P(_Rosenbrock):
    """Steinebach's method of order 5 with a dense output of order 4 (BIT Numerical Mathematics 63, 2023)."""

    tableau = RODAS5P
    error_order = 4


# --- Fixed steps ----------------------------------------------------------------------------------------------------------


def backward_euler(rhs: Callable[[float, np.ndarray], np.ndarray], initial: Any, t_span: tuple[float, float], *,
                   step_size: float | None = None, num_steps: int | None = None) -> Any:
    """y_new = y + h f(t_new, y_new) on a grid of equal steps, as a textbook asks for it. The equation of each step is solved by
    Newton's method to the last digits, on the root that belongs to the method (stages.follow_root); a step where that fails is
    an error, because the grid was asked for as it is."""
    h, count, times, values = fixed_grid("Backward Euler", initial, t_span, step_size, num_steps)
    calls = 0

    def fun(t: float, state: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.array(rhs(t, state), dtype=float).ravel()

    node, weight = np.ones(1), np.ones((1, 1))
    for i in range(count):
        found = follow_root(fun, float(times[i]), values[:, i].copy(), h, node, weight, moves=False)
        if found is None:
            raise RuntimeError(f"The equation of backward Euler could not be solved at step {i + 1} (t = {times[i + 1]:.6g}). Use more steps.")
        values[:, i + 1] = found[0]
    return SimpleNamespace(t=times, y=values, sol=None, success=True, nfev=calls,
                           message="Completed the requested fixed-step backward Euler grid.")


_KC = "Kennedy and Carpenter, Applied Numerical Mathematics 44 (2003); dense output of order 4 from the order conditions"
METHODS = (
    Method("TR-BDF2", "Trapezoidal rule and BDF2 in one step", "implicit", 2, 3, TRBDF2, stiff=True, l_stable=True, aliases=("ode23tb",),
           use="Stiff equations with rough accuracy, such as switched circuits.", source="Hosea and Shampine, Applied Numerical Mathematics 20 (1996)"),
    Method("ESDIRK43", "Kennedy-Carpenter ESDIRK4(3)6L[2]SA", "implicit", 4, 6, KennedyCarpenter43, stiff=True, l_stable=True,
           aliases=("kencarp4", "esdirk4", "esdirk436l2sa"), use="Stiff equations with medium accuracy.", source=_KC),
    Method("Rosenbrock23", "Rosenbrock 2(3) of Shampine and Reichelt", "rosenbrock", 2, 3, Rosenbrock23, stiff=True, l_stable=True,
           aliases=("ode23s", "ros23"), use="When this method is asked for. At the tolerance of 1e-8 used here it takes 10 to 100 times the work of Rodas5P or Radau.", source="Shampine and Reichelt, SIAM J. Sci. Comput. 18 (1997)"),
    Method("RODAS4", "RODAS 4(3) of Hairer and Wanner", "rosenbrock", 4, 6, Rodas4, stiff=True, l_stable=True, aliases=("rodas", "rodas43"),
           use="Small stiff systems with medium accuracy.", source="Hairer and Wanner, Solving Ordinary Differential Equations II, IV.10"),
    Method("Rodas5P", "Steinebach's Rosenbrock-Wanner method 5(4)", "rosenbrock", 5, 8, Rodas5P, stiff=True, l_stable=True, aliases=("rodas5p54",),
           use="Small stiff systems with high accuracy.", source="Steinebach, BIT Numerical Mathematics 63 (2023)"),
    Method("BackwardEuler", "Backward (implicit) Euler", "implicit", 1, 1, fixed=backward_euler, stiff=True, l_stable=True,
           aliases=("implicit-euler", "euler-implicit", "euler-backward"), use="When a task asks for this method with a given number of steps.",
           source="Hairer and Wanner, Solving Ordinary Differential Equations II, IV.3"),
)

__all__ = ["METHODS", "KennedyCarpenter43", "Rodas4", "Rodas5P", "Rosenbrock23", "TRBDF2", "backward_euler"]
