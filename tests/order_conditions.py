"""The order conditions of Runge-Kutta methods, from the tableau alone (Butcher; Hairer, Norsett and Wanner, II.2).

A method with the coefficients A, b has order p exactly when, for every rooted tree t with at most p nodes,

    sum_i b_i * Phi_i(t) = 1 / gamma(t).

A tree is the sorted tuple of the subtrees at its root, so () is the single node. The coefficients may be Fraction, float or
mpmath numbers: the sums are done in the numbers that are given, so an exact tableau is proved exactly. (Fractions of 30-digit
decimals get very long; mpmath with 60 digits is much faster for them.) Nothing here knows a
method by name, and A may be full, so the implicit methods are checked with the same functions."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

Tree = tuple[Any, ...]
TREES_PER_ORDER = (1, 1, 2, 4, 9, 20, 48, 115, 286, 719)  # orders 1 to 10, OEIS A000081


def nodes(tree: Tree) -> int:
    return 1 + sum(nodes(child) for child in tree)


def density(tree: Tree) -> int:
    """gamma(t): the number of nodes times the densities of the subtrees."""
    product = nodes(tree)
    for child in tree:
        product *= density(child)
    return product


@lru_cache(maxsize=None)
def rooted_trees(order: int) -> tuple[Tree, ...]:
    """All rooted trees with exactly `order` nodes, each once."""
    if order < 1:
        raise ValueError("A rooted tree has at least one node.")
    return tuple(sorted(_forests(order - 1, order - 1)))


@lru_cache(maxsize=None)
def _forests(total: int, largest: int) -> frozenset[Tree]:
    """All multisets of trees with `total` nodes together and at most `largest` nodes in each."""
    if total == 0:
        return frozenset({()})
    return frozenset(tuple(sorted((tree, *rest)))
                     for size in range(1, min(total, largest) + 1)
                     for tree in rooted_trees(size)
                     for rest in _forests(total - size, size))


def stage_weights(a: Sequence[Sequence[Any]], tree: Tree, single: Sequence[Sequence[Any]] | None = None,
                  known: dict[Tree, list[Any]] | None = None) -> list[Any]:
    """Phi_i(t) for every stage i. `a` may leave out the zeros at the end of a row.

    `single` is only for Rosenbrock methods: the matrix alpha + gamma, which takes the place of alpha at every node with
    exactly one child (Hairer and Wanner, IV.7). `known` keeps the results of the subtrees for the next
    tree of the same tableau."""
    known = {} if known is None else known

    def weights(t: Tree) -> list[Any]:
        if t not in known:
            matrix = single if single is not None and len(t) == 1 else a
            values: list[Any] = [1] * len(a)
            for child in t:
                below = weights(child)
                values = [value * sum((x * y for x, y in zip(row, below)), 0) for value, row in zip(values, matrix, strict=True)]
            known[t] = values
        return known[t]

    return weights(tree)


def residuals(a: Sequence[Sequence[Any]], b: Sequence[Any], order: int, *, single: Sequence[Sequence[Any]] | None = None,
              theta: Any = None, known: dict[Tree, list[Any]] | None = None) -> dict[Tree, Any]:
    """{tree: sum b_i Phi_i(t) - 1/gamma(t)} for every tree with at most `order` nodes.

    With `theta`, b are the weights b_i(theta) of a dense output (y(t + theta h) = y + h sum b_i(theta) k_i), and the right
    side is theta^nodes / gamma. For a Fraction tableau the results are exact. `known` is that of stage_weights: with one dict
    for all theta, the stages are worked out only once."""
    if len(b) != len(a):
        raise ValueError("A tableau needs one weight for every stage.")
    left: dict[Tree, Any] = {}
    known = {} if known is None else known
    for size in range(1, order + 1):
        for tree in rooted_trees(size):
            total = sum((x * y for x, y in zip(b, stage_weights(a, tree, single, known), strict=True)), 0)
            # Multiplied out, so that no float quotient enters an exact sum.
            left[tree] = (total * density(tree) - (1 if theta is None else theta**size)) / density(tree)
    return left


def largest_residual(a: Sequence[Sequence[Any]], b: Sequence[Any], order: int, *,
                     single: Sequence[Sequence[Any]] | None = None, theta: Any = None) -> float:
    return max(abs(float(x)) for x in residuals(a, b, order, single=single, theta=theta).values())


def order_of(a: Sequence[Sequence[Any]], b: Sequence[Any], *, tol: float = 1e-13, highest: int = 9,
             single: Sequence[Sequence[Any]] | None = None) -> int:
    """The largest order whose conditions all hold within `tol` (0 when not even sum b = 1 holds), at most `highest`."""
    known: dict[Tree, list[Any]] = {}
    for order in range(1, highest + 1):
        for tree in rooted_trees(order):
            total = sum((x * y for x, y in zip(b, stage_weights(a, tree, single, known), strict=True)), 0)
            if abs(float(total * density(tree) - 1)) / density(tree) > tol:
                return order - 1
    return highest


def largest_row_error(a: Sequence[Sequence[Any]], c: Sequence[Any]) -> float:
    """max |sum_j a_ij - c_i|. The tree conditions hold for y' = f(t, y) only when this is zero too."""
    return max(abs(float(sum(row, 0) - ci)) for row, ci in zip(a, c, strict=True))
