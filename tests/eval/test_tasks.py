"""The pinned tasks: their hash, their shape, and every computed reference worked out again by another route."""

from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sympy as sp
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, curve_fit

from tribos.eval.ablation.config import (
    BUCKETS,
    CORE,
    TASKS_DIR,
    AblationTask,
    ModelTier,
    load_tasks,
)
from tribos.eval.ablation.runner import Cell, Limits, request_for
from tribos.evolve.benchmark import RawRollout, grade

TASKS = load_tasks()
BY_ID = {t.id: t for t in TASKS.tasks}


# -- the file ----------------------------------------------------------------------------------------------------------


def _copy(tmp_path: Path) -> Path:
    folder = tmp_path / "v1"
    shutil.copytree(TASKS_DIR / "v1", folder)
    return folder


def test_the_suite_has_the_planned_size_and_buckets():
    buckets = [b for b in BUCKETS if any(t.bucket == b for t in TASKS.tasks)]
    counts = {b: sum(t.bucket == b for t in TASKS.tasks) for b in buckets}
    assert counts == {"analytical": 8, "numerical": 8, "literature": 8, "formal": 6, "open_ended": 6}
    smoke = TASKS.select(smoke=True)
    assert len(smoke) == 10 and {t.bucket for t in smoke} == set(buckets)
    assert [t.bucket for t in smoke[:5]] == buckets  # a run that a cap ends early has seen every bucket


def test_the_hash_is_the_same_with_windows_line_ends(tmp_path):
    folder = _copy(tmp_path)
    file = folder / "tasks.jsonl"
    raw = file.read_bytes().replace(b"\r\n", b"\n")
    file.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert load_tasks("v1", folder).sha256 == TASKS.sha256


def test_a_changed_task_file_is_refused(tmp_path):
    folder = _copy(tmp_path)
    file = folder / "tasks.jsonl"
    file.write_bytes(file.read_bytes().replace(b"spans 5 m", b"spans 6 m"))
    with pytest.raises(ValueError, match="add a new version"):
        load_tasks("v1", folder)


def test_the_tasks_are_told_apart_and_unknown_ids_are_refused():
    assert len({t.case.query for t in TASKS.tasks}) == len(TASKS.tasks)
    with pytest.raises(ValueError, match="no such task: nope"):
        TASKS.select(ids=["nope"])


def test_a_task_without_a_reference_or_with_a_mode_of_its_own_is_refused():
    good = BY_ID["abl_a01"].model_dump(mode="json")
    for change in ({"reference": ""}, {"framework": "multi-agent-debate"}):
        with pytest.raises(ValueError, match="abl_a01"):
            AblationTask.model_validate({**good, "case": {**good["case"], **change}})
    with pytest.raises(ValueError, match="settled by Lean"):
        AblationTask.model_validate({**good, "lean_required": True})


def test_a_worker_is_never_told_the_answer():
    limits = Limits()
    tier = ModelTier(model_id="m")
    for task in TASKS.tasks:
        for offline in (False, True):
            request = request_for(Cell(tier, CORE, task, 0), limits.spec(tier, offline=offline), "u")
            assert set(request) == {"run", "question", "web", "config", "spec", "user_id", "offline"}
            text = json.dumps(request)
            assert task.bucket not in json.dumps(request["spec"])
            assert task.case.reference not in text
            value = task.case.answer.numeric_answer if task.case.answer else None
            if value:  # not the 0.0 that stands for "no"
                assert not any(
                    math.isclose(float(n), value, rel_tol=1e-4)
                    for n in re.findall(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?", json.dumps(request["offline"]))
                )


# -- the references ----------------------------------------------------------------------------------------------------


def _colebrook(e: float, re_: float) -> float:
    return float(
        brentq(
            lambda f: 1 / math.sqrt(f) + 2 * math.log10(e / 3.7 + 2.51 / (re_ * math.sqrt(f))), 1e-3, 0.2, xtol=1e-15
        )
    )


def _robertson() -> float:
    def rhs(_t: float, y: Any) -> list[float]:
        a, b = 0.04 * y[0] - 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
        return [-a, a - b, b]

    return float(solve_ivp(rhs, (0, 40), [1, 0, 0], method="Radau", rtol=1e-9, atol=1e-13).y[0, -1])


def _pendulum() -> float:
    """The elliptic-function solution, not an integration of the equation."""
    from scipy.special import ellipj, ellipk

    m = math.sin(1.0) ** 2
    sn = ellipj(ellipk(m) - 2.0, m)[0]
    return 2 * math.asin(math.sin(1.0) * sn)


def _fit() -> float:
    y = np.array([5.00, 3.52, 2.45, 1.74, 1.21, 0.85])
    return float(curve_fit(lambda t, a, k: a * np.exp(-k * t), np.arange(6.0), y, p0=(5, 0.3), xtol=1e-13)[0][1])


def _propagate(f: Any, values: list[float], sigmas: list[float]) -> float:
    """First-order propagation with derivatives taken by sympy rather than the closed form of the reference."""
    names = sp.symbols(f"x0:{len(values)}", positive=True)
    at = dict(zip(names, values, strict=True))
    return math.sqrt(sum((float(sp.diff(f(*names), n).subs(at)) * s) ** 2 for n, s in zip(names, sigmas, strict=True)))


def _pump() -> float:
    v = 0.01 / (math.pi * 0.1**2 / 4)
    f = _colebrook(0.045e-3 / 0.1, 998 * v * 0.1 / 1.002e-3)
    return f * (50 / 0.1) * 998 * v**2 / 2 * 0.01 / 0.7


def _fin() -> float:
    """The fin equation by finite differences; the reference uses the closed form with tanh."""
    k, d, length, h, theta = 200.0, 5e-3, 0.04, 50.0, 60.0
    m2, area, n = 4 * h / (k * d), math.pi * d**2 / 4, 2000
    dx = length / n
    main, off = np.full(n, -(2 + m2 * dx**2)), np.ones(n - 1)
    matrix = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
    matrix[-1, -2] = 2  # mirror at the insulated tip
    right = np.zeros(n)
    right[0] = -theta
    t = np.concatenate([[theta], np.linalg.solve(matrix, right)])
    return float(k * area * (3 * t[0] - 4 * t[1] + t[2]) / (2 * dx))


def _damping() -> float:
    """The coefficient whose simulated overshoot is 5 percent; the reference inverts the formula."""

    def overshoot(c: float) -> float:
        z = c / (2 * math.sqrt(800 * 2))
        return math.exp(-z * math.pi / math.sqrt(1 - z * z)) - 0.05

    return float(brentq(overshoot, 1, 79))


COMPUTED: dict[str, Any] = {
    "abl_a01": lambda: 1.8 * 0.7 / (137.9 * 0.85 - 0.6 * 1.8),
    "abl_a02": lambda: 6400 * 5**2 / 8 * 0.12 / 4.5e-5,
    "abl_a03": lambda: 3000 * 0.04 / (math.pi / 32 * (0.08**4 - 0.05**4)),
    "abl_a04": lambda: (100 - 30) / math.log(100 / 30),
    "abl_a05": lambda: 25 / (0.1 / 0.8 + 0.05 / 0.04 + 0.012 / 0.16),
    "abl_a06": lambda: 12 * 1055.05585262 / 3600 / 0.3048 * 1.8,
    "abl_a08": lambda: quad(lambda x: x * x / (x + 1), 0, 2)[0],
    "abl_n01": _robertson,
    "abl_n02": lambda: math.cos(1),
    "abl_n03": lambda: math.exp(-9 * math.pi**2 * 0.25 * 0.02) * math.sin(math.pi / 2),
    "abl_n04": _pendulum,
    "abl_n05": _fit,
    "abl_n06": lambda: _propagate(lambda v, i: v / i, [12, 2], [0.1, 0.03]),
    "abl_n07": lambda: _colebrook(0.001, 1e5),
    "abl_n08": lambda: _propagate(
        lambda m, d, h: 4 * m / (sp.pi * d**2 * h), [0.5, 0.04, 0.05], [0.002, 0.0002, 0.0002]
    ),
    "abl_o01": lambda: brentq(
        lambda d: math.pi**2 * 200e9 * math.pi * d**4 / 64 / 2.5**2 - 250e6 * math.pi * d**2 / 4, 0.01, 1
    ),
    "abl_o03": _damping,
    "abl_o04": _pump,
    "abl_o05": _fin,
    "abl_o06": lambda: np.polyfit([0, 10, 20, 30, 40], 1 / np.array([1.0, 0.8333, 0.7143, 0.6250, 0.5556]), 1)[0],
}


@pytest.mark.parametrize("task_id", COMPUTED)
def test_a_computed_reference_is_right(task_id):
    answer = BY_ID[task_id].case.answer
    assert answer is not None and answer.numeric_answer is not None
    # Far inside the tolerance of the grader: a tenth of it.
    assert COMPUTED[task_id]() == pytest.approx(answer.numeric_answer, rel=answer.numeric_rel_tol / 10)


def test_every_computed_task_is_worked_out_again():
    special = {"abl_a07", "abl_o02"}  # the two tests below
    assert {t.id for t in TASKS.tasks if t.reference_kind == "computed"} == set(COMPUTED) | special


def test_the_symbolic_reference_is_right():
    x = sp.symbols("x", positive=True)
    answer = BY_ID["abl_a07"].case.answer
    assert sp.simplify(sp.diff(x**3 * sp.log(x), x) - sp.sympify(answer.symbolic_answer, locals={"x": x})) == 0


def test_the_stability_limit_is_right():
    k, omega = BY_ID["abl_o02"].case.answer.numeric_list
    roots = sorted(np.roots([1, 6, 5, k]), key=lambda r: abs(r.real))
    assert abs(roots[0].real) < 1e-9 and abs(roots[0].imag) == pytest.approx(omega, rel=1e-6)
    assert max(np.roots([1, 6, 5, k - 0.1]).real) < 0 < max(np.roots([1, 6, 5, k + 0.1]).real)


def test_only_the_second_order_fits_the_kinetics_task():
    t, c = np.array([0, 10, 20, 30, 40.0]), np.array([1.0, 0.8333, 0.7143, 0.6250, 0.5556])
    first = curve_fit(lambda t, c0, k: c0 * np.exp(-k * t), t, c, p0=(1, 0.015))[0]
    second = curve_fit(lambda t, c0, k: c0 / (1 + k * c0 * t), t, c, p0=(1, 0.015))[0]
    assert np.abs(first[0] * np.exp(-first[1] * t) - c).max() > 100 * 5e-5  # the data are rounded to 5e-5
    assert np.abs(second[0] / (1 + second[1] * second[0] * t) - c).max() < 2 * 5e-5


FORMAL: dict[str, Any] = {
    "abl_f01": lambda a, b, c: abs(a) < 2 ** abs(a),
    "abl_f02": lambda a, b, c: ((2 * a + 1) * (2 * b + 1)) % 2 == 1,
    "abl_f03": lambda a, b, c: abs(a) * (abs(a) + 1) % 2 == 0,
    "abl_f04": lambda a, b, c: not (a and b and b % a == 0 and c % b == 0) or c % a == 0,
    "abl_f05": lambda a, b, c: (a + b) * (a - b) == a * a - b * b,
    "abl_f06": lambda a, b, c: abs(a) > abs(b) or abs(a) * abs(c) <= abs(b) * abs(c),
}


@pytest.mark.parametrize("task_id", FORMAL)
def test_a_formal_statement_has_no_small_counterexample_and_fits_core_lean(task_id):
    from tribos.agentic.formal_proof import FORMAL_REQUEST_RE
    from tribos.verify.formal.correspondence import needs_library

    question = BY_ID[task_id].case.query
    assert FORMAL_REQUEST_RE.search(question)  # otherwise the pipeline would not start Lean
    assert needs_library(question) is None  # otherwise only an installation with Mathlib could pass
    assert all(FORMAL[task_id](a, b, c) for a in range(-9, 10) for b in range(-9, 10) for c in range(-9, 10))


def test_a_literature_task_names_its_sources():
    for task in (t for t in TASKS.tasks if t.bucket == "literature"):
        gold = task.case.retrieval
        ids = [*gold.gold_arxiv_ids, *gold.gold_dois]
        assert ids and task.case.enable_web_search
        assert all(re.fullmatch(r"\d{4}\.\d{4,5}|10\.\d{4,9}/\S+", i) for i in ids)
        assert all(i in task.case.reference for i in ids)  # the reference text cites what the grader looks for


# -- what counts as a pass ---------------------------------------------------------------------------------------------


def _answered(task_id: str, answer: str) -> Any:
    """Grade an answer with the report that the real verifier writes about it."""
    from tribos.verify.verifier import TribosVerifier

    task = BY_ID[task_id].bench()
    report = TribosVerifier().verify_response(
        query=task.case.query, response_markdown=answer, tool_results={}, query_context=None
    )
    return grade(
        task,
        RawRollout(
            task_id=task.id, payload={"response": answer, "verification_report": report.model_dump(mode="json")}
        ),
    )


def test_an_answer_with_its_equations_can_pass():
    beam = _answered(
        "abl_a02",
        r"""The maximum bending moment of a simply supported beam under a uniform load is at midspan.

$$M = \frac{6400 \cdot 5^2}{8} = 20000$$

$$\sigma = \frac{20000 \cdot 0.12}{4.5 \times 10^{-5}} = 5.333 \times 10^{7}$$

\boxed{5.333 \times 10^{7}}""",
    )
    assert (beam.outcome, beam.truth) == ("verified", True), beam
    integral = _answered("abl_a08", r"$$\int_{0}^{2}\frac{x^{2}}{x+1}\,dx = \ln(3)$$ \boxed{\ln 3}")
    assert (integral.outcome, integral.truth) == ("verified", True), integral


def test_a_wrong_equation_cannot_pass():
    beam = _answered(
        "abl_a02",
        r"""The maximum bending moment of a simply supported beam under a uniform load is at midspan.

$$M = \frac{6400 \cdot 5^2}{8} = 21000$$

\boxed{5.333 \times 10^{7}}""",
    )
    assert beam.outcome == "failed" and beam.verifier_status != "verified", beam


def test_the_right_answer_alone_is_not_a_pass():
    task = BY_ID["abl_a05"].bench()
    payload = {
        "response": r"The heat flux is \boxed{17.241} W/m^2.",
        "verification_report": {"status": "not_evaluated", "passed": True},
    }
    assert grade(task, RawRollout(task_id=task.id, payload=payload)).outcome == "not_evaluated"
    payload["verification_report"] = {"status": "verified", "passed": True}
    assert grade(task, RawRollout(task_id=task.id, payload=payload)).outcome == "verified"
    payload["response"] = r"The heat flux is \boxed{18.9} W/m^2."
    assert grade(task, RawRollout(task_id=task.id, payload=payload)).outcome == "failed"  # verified, and still wrong


# -- the rehearsal scripts ---------------------------------------------------------------------------------------------


def _numbers(value: Any) -> list[float]:
    """Every number in a tool result; of a series only its last, the state at the end."""
    if isinstance(value, dict):
        return [n for v in value.values() for n in _numbers(v)]
    if isinstance(value, (list, tuple)):
        return (
            _numbers(value[-1])
            if value and isinstance(value[-1], (int, float))
            else [n for v in value for n in _numbers(v)]
        )
    return [float(value)] if isinstance(value, (int, float)) and not isinstance(value, bool) else []


@pytest.mark.parametrize("task_id", [t.id for t in TASKS.tasks if t.offline.plan_nodes])
def test_a_planned_tool_gives_the_reference(task_id, monkeypatch, tmp_path):
    """The rehearsal plans real calls of real tools, and those agree with the reference."""
    monkeypatch.setenv("TRIBOS_DATA_DIR", str(tmp_path))
    from tribos.agents.authoritative_orchestrator import AuthoritativeOrchestrator

    task = BY_ID[task_id]
    registry = AuthoritativeOrchestrator().registry
    found: list[float] = []
    for node in task.offline.plan_nodes:
        result = asyncio.run(registry.execute(node["tool"], **node["args"]))
        assert result.success, result.error
        found += _numbers(result.data)
    answer = task.case.answer
    assert any(math.isclose(n, answer.numeric_answer, rel_tol=min(1e-2, answer.numeric_rel_tol)) for n in found), found[
        :20
    ]


def test_the_dev_split_of_v2_loads_without_the_sealed_file_which_is_held_back(tmp_path):
    folder = tmp_path / "v2"
    folder.mkdir()
    for name in ("manifest.json", "dev.jsonl"):
        shutil.copy(TASKS_DIR / "v2" / name, folder / name)
    dev = load_tasks("v2", folder)
    assert (dev.split, len(dev.tasks)) == ("dev", 60)
    with pytest.raises(ValueError, match="held back"):
        load_tasks("v2", folder, split="sealed_test")
