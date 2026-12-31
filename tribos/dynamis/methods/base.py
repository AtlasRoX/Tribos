"""What every integration method of Tribos states about itself. The families live in modules of their own (explicit, implicit,
structure); each lists its methods in METHODS, and tribos.dynamis.methods collects them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Method:
    """One integration method.

    Adaptive methods give `solver`, a subclass of scipy.integrate.OdeSolver with a dense output, which solve_ivp takes as its
    `method`. Fixed-step methods give `fixed`, called as fixed(rhs, initial, t_span, num_steps=n) like
    tribos.dynamis.fixed_step.rk4_integrate and with the same fields in its result."""

    name: str  # as it is asked for, "Tsit5"
    title: str  # in words, "Tsitouras 5(4)"
    family: str  # "explicit", "implicit", "rosenbrock", "multistep" or "structure"
    order: int  # of the solution that is carried on
    stages: int
    solver: type[Any] | None = None
    fixed: Callable[..., Any] | None = None
    stiff: bool = False  # made for stiff equations: at least A(alpha)-stable
    l_stable: bool = False
    symplectic: bool = False
    needs: str = ""  # "separable" when the equations must be x' = v, v' = f(x)
    aliases: tuple[str, ...] = ()
    use: str = ""  # one plain sentence: when this is the right method
    source: str = ""  # the paper or book the coefficients are from

    @property
    def adaptive(self) -> bool:
        return self.solver is not None


__all__ = ["Method"]
