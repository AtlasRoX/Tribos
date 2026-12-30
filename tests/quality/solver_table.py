"""Every integration method of Tribos on the problems of solver_problems: error, right-hand-side calls and seconds.

    python tests/quality/solver_table.py --rtol 1e-8 --steps 2000 --seconds 5 [--methods Tsit5 Radau] [--problems kepler]
                                         [--kinds stiff] [--families implicit] [--all] [--summary]

Adaptive methods run at --rtol, fixed-step methods with --steps steps. The error is that of the final values, as
solver_problems.error measures it. A method runs on the problems that suit it (`suits`); --all runs it on every problem that
its form allows. Importing this file runs nothing.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.quality.solver_problems import _FLOOR, PROBLEMS, Problem, error, text_function
from tribos.dynamis.methods import Method, all_methods

RIGHT_WITHIN = 1000.0  # times the tolerance: the error of a whole run is a sum over its steps, and some problems enlarge it


@dataclass(frozen=True)
class Row:
    problem: str
    kind: str
    method: str
    error: float  # inf when the run did not reach the end
    calls: int  # of the right-hand side, those for a Jacobian by differences included
    seconds: float
    note: str = ""

    @property
    def finished(self) -> bool:
        return not self.note


class _TooLong(BaseException):
    """No Exception, so that a method which takes any Exception of an equation for a step that is too long lets it pass."""


def allowed(method: Method, problem: Problem) -> bool:
    return method.needs != "separable" or problem.separable


def suits(method: Method, problem: Problem) -> bool:
    """Whether the method is a sensible choice for this kind of problem. It says nothing about the accuracy."""
    if not allowed(method, problem):
        return False
    if problem.stiff and not method.stiff:
        return False  # its steps are held small by the fastest decay to the end of the run
    if problem.kind == "switching":
        # A fixed grid does not meet the switch, and an implicit step can pass over it unnoticed (engine.suited_method).
        return method.adaptive and (not method.stiff or method.name == "LSODA")
    # Even steps cannot follow a solution that grows without bound or that waits long and then jumps.
    return method.adaptive or problem.kind not in ("blow_up", "late_stiff")


@lru_cache(maxsize=None)
def _equations(problem_name: str) -> tuple[Callable[[float, np.ndarray], np.ndarray], list[float], bool]:
    return text_function(next(p for p in PROBLEMS if p.name == problem_name))


def _final_values(method: Method, problem: Problem, function: Any, switches: Sequence[float], rtol: float, steps: int) -> np.ndarray:
    from scipy.integrate import solve_ivp

    from tribos.dynamis.pieces import bounds_of_pieces, inside

    state = np.array(list(problem.initial_state.values()), dtype=float)
    if method.fixed is not None:
        half = len(state) // 2  # a separable problem has all its positions before all its velocities
        more = {"pairs": tuple((i, half + i) for i in range(half))} if method.needs == "separable" else {}
        return np.asarray(method.fixed(function, list(map(float, state)), problem.t_span, num_steps=steps, **more).y)[:, -1]
    # The same share of the largest value as in the measure of the error. One absolute tolerance for all problems would leave
    # charges of 1e-12 C without any check.
    atol = rtol * _FLOOR * np.array([problem.largest[n] for n in problem.rhs])
    pieces = bounds_of_pieces(problem.t_span, switches)
    for k, (start, end) in enumerate(pieces):  # as pieces.solve_pieces, without its dense output
        here = inside(function, start, end, first=k == 0, last=k == len(pieces) - 1) if switches else function
        run = solve_ivp(here, (start, end), state, method=method.solver, rtol=rtol, atol=atol, t_eval=[end])
        if not run.success:
            raise RuntimeError(run.message)
        state = run.y[:, -1]
    return state


def run_one(method: Method, problem: Problem, *, rtol: float = 1e-8, steps: int = 2000, seconds: float = 5.0) -> Row:
    """One run with a time limit of its own. The limit is looked at in the right-hand side, which every method keeps calling."""
    function, switches, _ = _equations(problem.name)
    calls, begun = 0, time.perf_counter()

    def counted(t: float, y: np.ndarray) -> np.ndarray:
        nonlocal calls
        calls += 1
        if calls % 64 == 0 and time.perf_counter() - begun > seconds:
            raise _TooLong
        return function(t, y)

    off, note = math.inf, ""
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            values = _final_values(method, problem, counted, switches, rtol, steps)
        off = error(problem, values)
        note = "" if math.isfinite(off) else "not finite"
    except _TooLong:
        note = f"longer than {seconds:g} s"
    except Exception as exc:  # noqa: BLE001 - a method that fails is a result of the table
        note = f"{type(exc).__name__}: {' '.join(str(exc).split())[:90]}"
    return Row(problem.name, problem.kind, method.name, off, calls, time.perf_counter() - begun, note)


def run_table(methods: Iterable[Method], problems: Iterable[Problem], *, every: bool = False, rtol: float = 1e-8, steps: int = 2000,
              seconds: float = 5.0, tell: Callable[[Row], None] | None = None) -> list[Row]:
    chosen, rows, fits = list(methods), [], allowed if every else suits
    for problem in problems:
        for method in chosen:
            if fits(method, problem):
                rows.append(run_one(method, problem, rtol=rtol, steps=steps, seconds=seconds))
                if tell is not None:
                    tell(rows[-1])
    return rows


def line_of(row: Row) -> str:
    return f"{row.problem:<18} {row.kind:<14} {row.method:<18} {row.error:9.1e} {row.calls:9d} {row.seconds:8.3f}  {row.note}".rstrip()


HEADER = f"{'problem':<18} {'kind':<14} {'method':<18} {'error':>9} {'calls':>9} {'seconds':>8}  note"


def summary(rows: Sequence[Row], goal: float) -> str:
    """Per method: on how many of its problems the error is within the goal. Per problem: the methods within the goal with the
    fewest calls. Methods that ran on different problems are not to be compared by their totals."""
    out = [f"Within {goal:.0e}, per method:",
           f"{'method':<18} {'runs':>5} {'ended':>5} {'right':>5} {'median':>9} {'worst':>9} {'calls':>10} {'seconds':>8}  worst on / not right on"]
    for name in dict.fromkeys(r.method for r in rows):
        own = [r for r in rows if r.method == name]
        ended = [r for r in own if r.finished]
        wrong = [r.problem for r in sorted(own, key=lambda r: -r.error) if not r.error <= goal]
        worst = max(ended, key=lambda r: r.error, default=None)
        middle = f"{statistics.median(r.error for r in ended):9.1e}" if ended else f"{'-':>9}"
        out.append(f"{name:<18} {len(own):5d} {len(ended):5d} {len(own) - len(wrong):5d} {middle} "
                   f"{f'{worst.error:9.1e}' if worst else f'{chr(45):>9}'} {sum(r.calls for r in own):10d} {sum(r.seconds for r in own):8.2f}  "
                   f"{', '.join(wrong) if wrong else (worst.problem if worst else '')}".rstrip())
    out += ["", f"Fewest calls with an error within {goal:.0e}, per problem:"]
    for name in dict.fromkeys(r.problem for r in rows):
        right = sorted((r for r in rows if r.problem == name and r.error <= goal), key=lambda r: r.calls)
        out.append(f"{name:<18} " + (", ".join(f"{r.method} {r.calls}" for r in right[:4]) or "none"))
    return "\n".join(out)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--steps", type=int, default=2000, help="steps of the fixed-step methods")
    parser.add_argument("--seconds", type=float, default=5.0, help="time limit of each run")
    parser.add_argument("--goal", type=float, help=f"error that counts as right; default {RIGHT_WITHIN:g} times --rtol")
    parser.add_argument("--methods", nargs="+", default=[])
    parser.add_argument("--families", nargs="+", default=[])
    parser.add_argument("--problems", nargs="+", default=[])
    parser.add_argument("--kinds", nargs="+", default=[])
    parser.add_argument("--all", action="store_true", help="also the methods that do not suit a problem")
    parser.add_argument("--summary", action="store_true", help="print the summary alone")
    asked = parser.parse_args(arguments)
    known = all_methods()
    # A misspelt name must not look like an empty table.
    for given, names in ((asked.methods, set(known)), (asked.families, {m.family for m in known.values()}),
                         (asked.problems, {p.name for p in PROBLEMS}), (asked.kinds, {p.kind for p in PROBLEMS})):
        if unknown := sorted(set(given) - names):
            parser.error(f"unknown: {', '.join(unknown)}. Available: {', '.join(sorted(names))}")
    methods = [m for m in known.values() if (not asked.methods or m.name in asked.methods) and (not asked.families or m.family in asked.families)]
    problems = [p for p in PROBLEMS if (not asked.problems or p.name in asked.problems) and (not asked.kinds or p.kind in asked.kinds)]
    tell = None if asked.summary else (lambda row: print(line_of(row), flush=True))
    if tell:
        print(HEADER)
    rows = run_table(methods, problems, every=asked.all, rtol=asked.rtol, steps=asked.steps, seconds=asked.seconds, tell=tell)
    print(("" if asked.summary else "\n") + summary(rows, asked.goal or RIGHT_WITHIN * asked.rtol))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
