"""The names of the sets axiom_solve can search, and the test of a solution against one.

An unknown name used to fall through to the complex numbers while the result repeated it: x + 2 = 0 over the
"nonnegative_integer" numbers returned x = -2, verified and complete."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import sympy as sp


@dataclass(frozen=True)
class SolveDomain:
    name: str
    real: bool = False
    kind: str = ""  # "integer" | "rational" | ""
    sign: str = ""  # "positive" | "nonnegative" | "negative" | "nonpositive" | ""

    def contains(self, value: Any) -> bool | None:
        """Whether an exact value lies in the domain; None when it has free symbols that leave it open."""
        value = sp.simplify(value)
        tests = [f"is_{part}" for part in (self.kind, self.sign) if part]
        found = [getattr(value, test, None) for test in tests]
        if False in found:
            return False
        if None not in found:
            return True
        if getattr(value, "free_symbols", None):
            return None
        try:  # an exact number SymPy cannot classify by itself, for example a nested root
            number = complex(sp.N(value, 30))
        except (TypeError, ValueError):
            return None
        x = number.real
        holds = {"": True, "positive": x > 1e-12, "nonnegative": x >= -1e-12, "negative": x < -1e-12, "nonpositive": x <= 1e-12}[self.sign]
        if self.kind == "integer":
            holds = holds and abs(x - round(x)) < 1e-12
        return holds if self.kind != "rational" else None


_SIGNS = ("positive", "nonnegative", "negative", "nonpositive")
_DOMAINS = {d.name: d for d in (
    SolveDomain("complex"), SolveDomain("real", True), SolveDomain("integer", True, "integer"), SolveDomain("rational", True, "rational"),
    *(SolveDomain(f"{sign}_integer", True, "integer", sign) for sign in _SIGNS),
    *(SolveDomain(f"{sign}_real", True, "", sign) for sign in _SIGNS),
)}
_ALIASES = {
    "c": "complex", "r": "real", "z": "integer", "q": "rational", "n": "positive_integer", "natural": "positive_integer",
    "n+": "positive_integer", "z+": "positive_integer", "n0": "nonnegative_integer", "z>=0": "nonnegative_integer",
    "whole": "nonnegative_integer", "z-": "negative_integer", "r+": "positive_real", "r-": "negative_real", "r>=0": "nonnegative_real",
    **{sign: f"{sign}_real" for sign in _SIGNS},
}
_LETTERS = str.maketrans({"ℂ": "c", "ℝ": "r", "ℤ": "z", "ℚ": "q", "ℕ": "n", "₀": "0", "⁺": "+", "⁻": "-", "≥": ">="})


def solve_domain(text: str | None) -> SolveDomain | None:
    """The domain a name stands for ("Z+", "non-negative integers", "real_positive"), or None for an unknown name."""
    raw = str(text or "complex").translate(_LETTERS).strip().lower()
    short = re.sub(r"[\s_^{}]+", "", raw)
    if short in _ALIASES:
        return _DOMAINS[_ALIASES[short]]
    words = re.sub(r"\bnon[\s_-]+", "non", raw.replace("_", " "))
    parts = [re.sub(r"s$", "", w) for w in re.split(r"[\s-]+", words) if w not in ("number", "numbers", "the", "all")]
    if len(parts) == 2 and parts[1] in _SIGNS:
        parts.reverse()
    name = "_".join(parts)
    return _DOMAINS.get(_ALIASES.get(name, name))


def unknown_domain(text: str) -> str:
    return (f"Unknown domain {str(text)[:60]!r}; nothing was solved. Use one of {', '.join(_DOMAINS)}, or an interval such as "
            "'[0, 2*pi)'.")


__all__ = ["SolveDomain", "solve_domain", "unknown_domain"]
