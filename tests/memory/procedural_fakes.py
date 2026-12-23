"""Findings, proposals and runners for the procedural-memory tests. Nothing here runs code or reaches a network."""

from __future__ import annotations

import copy
from typing import Any

STIFF_CODE = """import numpy as np
from scipy.integrate import solve_ivp

def rhs(t, y):
    return [-0.04 * y[0] + 1e4 * y[1] * y[2], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2, 3e7 * y[1] ** 2]

sol = solve_ivp(rhs, (0, 40.0), [1.0, 0.0, 0.0], method='Radau', rtol=1e-8, atol=1e-10)
result = {'y1': float(sol.y[0, -1]), 'drift': float(np.abs(sol.y.sum(axis=0) - 1).max())}
"""

STIFF_TEMPLATE = """import numpy as np
from scipy.integrate import solve_ivp


def solve_stiff(rhs, span, start, rtol=1e-8, atol=1e-10):
    sol = solve_ivp(rhs, span, start, method='Radau', rtol=rtol, atol=atol)
    if not sol.success:
        raise ValueError(sol.message)
    return sol


def invariant_drift(sol):
    return float(np.abs(sol.y.sum(axis=0) - sol.y[:, 0].sum()).max())
"""

STIFF_SMOKE = """sol = solve_stiff(lambda t, y: [-50 * y[0], 50 * y[0]], (0, 1), [1.0, 0.0])
assert invariant_drift(sol) < 1e-6
"""

LEAN_CODE = (
    "theorem add_zero_left (n : Nat) : 0 + n = n := by\n  induction n with\n  | zero => rfl\n  | succ k ih => omega\n"
)


def draft(**changes: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "skill_id": "dynamis.stiff_ode_radau_conservation",
        "kind": "atomic_skill",
        "engines": ["dynamis", "calcula"],
        "domain_tags": ["ode", "stiff", "chemical kinetics"],
        "summary": "Solve a stiff initial value problem with Radau and check a conserved sum",
        "preconditions": ["the system is an initial value problem", "a linear invariant of the state is known"],
        "validity_envelope": {
            "not_applicable_when": ["the right-hand side is discontinuous in time"],
            "regimes": [{"group": "stiffness ratio", "low": 1e3}],
            "units": {"time": "s"},
            "assumptions": ["the right-hand side is smooth"],
        },
        "procedure_steps": ["Write the right-hand side", "Integrate with an implicit method", "Check the invariant"],
        "executable_template": STIFF_TEMPLATE,
        "smoke_test": STIFF_SMOKE,
    }
    out.update(changes)
    return out


def replicated_finding(**changes: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": "F3",
        "test_id": "T1",
        "kind": "simulate",
        "status": "passed",
        "tier": "replicated",
        "summary": "The Robertson system was integrated to t = 40.",
        "quantities": [{"name": "y1", "value": 0.7158}],
        "cells": [{"code": STIFF_CODE, "stdout": "", "status": "ok", "error": ""}],
        "checks": [{"name": "separate re-implementation", "passed": True, "detail": "1 of 1 agree"}],
        "replication": {
            "status": "agree",
            "agree": 1,
            "disagree": 0,
            "missing": 0,
            "conflicts": 0,
            "rows": [{"name": "y1", "a": 0.7158, "b": 0.7158}],
        },
    }
    out.update(changes)
    return copy.deepcopy(out)


def certified_finding(**changes: Any) -> dict[str, Any]:
    out = replicated_finding(tier="certified")
    out["replication"]["rows"] = [{"name": "count", "a": 25, "b": 25}]
    out["checks"].append({"name": "exact arithmetic", "passed": True, "detail": ""})
    out.update(changes)
    return out


def lean_finding(**changes: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": "F7",
        "test_id": "T4",
        "kind": "prove",
        "status": "passed",
        "tier": "formal",
        "cells": [],
        "checks": [{"name": "Lean 4 formal proof", "passed": True, "detail": ""}],
        "proof": {"lean_status": "verified", "lean_code": LEAN_CODE, "lean_statement": "0 + n = n"},
    }
    out.update(changes)
    return copy.deepcopy(out)


def simulation_finding(**changes: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": "run1:dynamis_solve_pde",
        "kind": "simulation",
        "status": "passed",
        "run_verification": "verified",
        "tool": "dynamis_solve_pde",
        "arguments": {"equation": "heat", "n": 41, "periodic": True},
        "warnings": [],
        "convergence": {
            "converged": True,
            "relative_error": 2e-4,
            "order": 1.98,
            "levels": [{"n": 11}, {"n": 21}, {"n": 41}],
        },
    }
    out.update(changes)
    return copy.deepcopy(out)


class FakeSandbox:
    """Answers like the sandbox: the code's own result token on success, or the report it was given."""

    def __init__(self, report: dict[str, Any] | None = None) -> None:
        self.report = report
        self.calls: list[tuple[str, float]] = []

    def __call__(self, code: str, timeout_s: float) -> dict[str, Any]:
        self.calls.append((code, timeout_s))
        if self.report is not None:
            return self.report
        token = code.rsplit("'smoke_test': '", 1)[1].split("'", 1)[0]
        return {"status": "ok", "result": {"smoke_test": token}, "seconds": 0.1}
