"""The integration methods of Tribos by name."""

from __future__ import annotations

import importlib
import re
from functools import lru_cache
from typing import Any

from .base import Method
from .scipy_methods import SCIPY

FAMILIES = ("scipy_methods", "explicit", "implicit", "structure")


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


@lru_cache(maxsize=1)
def all_methods() -> dict[str, Method]:
    """{name: method}. Two methods with one name or alias are a mistake of the lists, not a choice."""
    found: dict[str, Method] = {}
    taken: dict[str, str] = {}
    for family in FAMILIES:
        for method in importlib.import_module(f"{__name__}.{family}").METHODS:
            for word in {_key(method.name), *map(_key, method.aliases)}:
                if word in taken:
                    raise ValueError(f"{method.name} and {taken[word]} share the name {word!r}")
                taken[word] = method.name
            found[method.name] = method
    return found


@lru_cache(maxsize=1)
def _names() -> dict[str, str]:
    return {_key(word): m.name for m in all_methods().values() for word in (m.name, *m.aliases)}


def method_of(name: str) -> Method:
    """The method with this name or alias, in any spelling ("dormand-prince 45", "tsit5"). ValueError when there is none."""
    if (found := _names().get(_key(name))) is None:
        raise ValueError(f"There is no integration method {name!r}. Available: {', '.join(all_methods())}.")
    return all_methods()[found]


def solver_of(name: str) -> type[Any]:
    """The class that solve_ivp and stepping.run_until take. ValueError for an unknown name and for a method with fixed steps."""
    found = method_of(name)
    if found.solver is None:
        raise ValueError(f"{found.name} takes fixed steps; an adaptive method such as DOP853 is needed here.")
    return found.solver


def scipy_method(name: str) -> str:
    """The method for a script that has to run with SciPy alone: this one, or the one of SciPy for the same kind of equations."""
    try:
        found = method_of(name)
    except ValueError:
        return "RK45"
    if found.source == SCIPY:
        return found.name
    return "LSODA" if found.stiff else "RK45" if found.order <= 5 and found.adaptive else "DOP853"


__all__ = ["FAMILIES", "Method", "all_methods", "method_of", "scipy_method", "solver_of"]
