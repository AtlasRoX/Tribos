"""Bounds and errors of the interactive simulation (tribos/dynamis/interactive.py), kept apart from it so that the API
can validate requests without loading NumPy, SciPy and SymPy."""

from __future__ import annotations

# For lambdify on arrays. NumPy has no erf, gamma or Bessel function: SymPy then calls the scalar ones of `math`, which
# fail on an array.
ARRAY_MODULES = ("scipy", "numpy")

MAX_NUM_POINTS = 2000
MAX_BIFURCATION_STEPS = 200
MAX_VECTOR_FIELD_N = 25


class SpecError(ValueError):
    """The spec or request is invalid; the message is safe to show to the user."""


class DeadlineExceeded(RuntimeError):
    """The computation passed its deadline."""
