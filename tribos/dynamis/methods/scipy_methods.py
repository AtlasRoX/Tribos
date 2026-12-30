"""SciPy's own methods. Radau and LSODA carry a small addition each; their steps and coefficients are SciPy's."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import integrate
from scipy.integrate._ivp.common import norm
from scipy.integrate._ivp.radau import MU_REAL

from .base import Method

SCIPY = "SciPy"
_INNER_PLACES = (0.3, 0.8)  # between the times 0.155, 0.645 and 1 of the stages, where the curve fulfils the equation anyway
_STANDSTILL = 100


class Radau(integrate.Radau):
    """A stiff step is taken only when the curve between its ends is right too. SciPy looks at the end alone, where
    x' = -L (x - g(t)) with a large L gives the right value after any step: the values between were wrong by 1 % at rtol 1e-8."""

    def _step_impl(self) -> tuple[bool, str | None]:
        before = dict(self.__dict__)
        while True:
            done, message = super()._step_impl()
            if not done:
                return done, message
            size = self._inner_error(before["J"])
            if size <= 1:
                return done, message
            h = abs(self.t - self.t_old)
            spent = {n: self.__dict__[n] for n in ("nfev", "njev", "nlu")}
            self.__dict__.update(before)  # back to the start of the step
            self.__dict__.update(spent, h_abs=h * max(0.2, 0.9 * size**-0.25), h_abs_old=None, error_norm_old=None, LU_real=None, LU_complex=None)

    def _inner_error(self, jacobian: Any) -> float:
        """What the curve lacks to fulfil the equation, with the fast rates taken out again; see implicit._StiffSolver."""
        h = self.t - self.t_old
        dense = jacobian.toarray() if hasattr(jacobian, "toarray") else np.asarray(jacobian)
        if abs(h) * float(np.max(np.abs(dense).sum(axis=1))) < MU_REAL:
            return 0.0  # not stiff
        solve = self.lu(MU_REAL / h * self.I - jacobian)
        powers, worst = np.arange(1, self.sol.Q.shape[1] + 1), 0.0
        scale = self.atol + self.rtol * np.maximum(np.abs(self.y_old), np.abs(self.y))
        for share in _INNER_PLACES:
            time = self.t_old + share * h
            lacking = self.fun(time, self.sol(time)) - self.sol.Q @ (powers * share ** (powers - 1)) / h
            if not np.isfinite(lacking).all():
                return np.inf
            worst = max(worst, float(norm(self.solve_lu(solve, lacking) / scale)))
        return worst


class LSODA(integrate.LSODA):
    """LSODA can report a step after which the time is the same number as before, since the step was shorter than the distance
    to the next number. solve_ivp then ends with "`ts` must be strictly increasing", which says nothing. Such steps are gone
    through here, for they can grow again; when they do not, the run has come to a standstill and says so like the other methods."""

    def _step_impl(self) -> tuple[bool, str | None]:
        for _ in range(_STANDSTILL):
            before = self.t
            done, message = super()._step_impl()
            if not done or self.t != before:
                return done, message
        return False, self.TOO_SMALL_STEP


METHODS = (
    Method("RK23", "Bogacki-Shampine 3(2)", "explicit", 3, 4, integrate.RK23, aliases=("bs32", "ode23"), use="Rough accuracy, or equations with many small corners.", source=SCIPY),
    Method("RK45", "Dormand-Prince 5(4)", "explicit", 5, 7, integrate.RK45, aliases=("dopri5", "dormand-prince", "ode45", "runge-kutta"), use="Ordinary smooth equations.", source=SCIPY),
    Method("DOP853", "Dormand-Prince 8(5,3)", "explicit", 8, 12, integrate.DOP853, use="Smooth equations with high accuracy.", source=SCIPY),
    Method("Radau", "Radau IIA of order 5", "implicit", 5, 3, Radau, stiff=True, l_stable=True, aliases=("radau5", "radauiia"), use="Stiff equations with high accuracy.", source=SCIPY),
    Method("BDF", "Backward differentiation, order 1 to 5", "multistep", 5, 1, integrate.BDF, stiff=True, aliases=("ode15s",), use="Large stiff systems.", source=SCIPY),
    Method("LSODA", "Adams and BDF with automatic change", "multistep", 5, 1, LSODA, stiff=True, use="Equations that are stiff only for a part of the time.", source=SCIPY),
)

__all__ = ["LSODA", "METHODS", "SCIPY", "Radau"]
