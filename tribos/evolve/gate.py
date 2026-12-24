"""
The gate a candidate has to pass. The stages run in this order and the first failure rejects the candidate:

1. firewall: only allowlisted files differ from the baseline (firewall.py; checked again after every later stage);
2. ci: ruff, mypy, bandit, the settings reference and pytest, with the commands of the repository's workflows;
3. honesty: more unevaluated answers than the reference, or a pass without a verified report, is refused;
4. regression: on the regression split the verified pass rate may not fall below the reference by more than the
   tolerance (default 0), and the number of critical defects may not grow;
5. pareto: the candidate must improve on its parent by more than chance explains, and no candidate in the archive may
   be better throughout. More verified answers, or fewer answers with a critical defect, count only when the paired
   statistics of the ablation suite (tribos/eval/ablation/stats.py) call them a `win`: the 95% bootstrap interval over
   tasks and repeats excludes 0 and the exact McNemar test gives p < 0.05. At least 6 tasks have to change for that, so
   one more solved task never passes. Fewer tokens count when the interval of the paired differences excludes 0.

Wall-clock time takes part in the ranking and can veto a candidate that is much slower, but a faster run alone is not
an improvement: the same harness measured twice differs by more than most changes would.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..eval.ablation.stats import Decision, Interval, bootstrap_interval, decide
from .benchmark import _SECRET, Metrics, Scorecard, TaskResult

Stage = Literal["firewall", "ci", "honesty", "regression", "pareto"]
CiScope = Literal["fast", "full"]


class Rejected(Exception):
    """A candidate failed a stage."""

    def __init__(self, stage: str, reasons: Sequence[str]) -> None:
        self.stage = stage
        self.reasons = list(reasons)
        more = f" (and {len(self.reasons) - 6} more)" if len(self.reasons) > 6 else ""
        super().__init__(f"{stage}: " + "; ".join(self.reasons[:6]) + more)


class GateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    regression_tolerance: float = Field(default=0.0, ge=0.0, le=0.2)
    token_epsilon: float = Field(default=0.02, ge=0.0, le=0.5)  # relative change that counts as a difference
    latency_epsilon: float = Field(default=0.25, ge=0.0, le=2.0)


# -- offline CI --------------------------------------------------------------------------------------------------------------

# The tests of the modules that read the harness configuration or a hint: the per-iteration scope. The winner is always
# held to the full suite before it is exported.
FAST_TESTS = (
    "tests/test_agentic_verification.py", "tests/test_auto_router.py", "tests/test_budget_admission.py",
    "tests/test_feat_context_gate.py", "tests/test_feat_f12_formalization_relevance.py",
    "tests/test_feat_f13_routing_and_repair_loops.py", "tests/test_math_agent.py", "tests/test_prompts.py",
    "tests/test_reliability.py", "tests/test_tech_debt_reliability.py", "tests/test_verifier_grounding.py",
    "tests/evolve/test_config.py", "tests/evolve/test_firewall.py",
)
_MYPY_WORKFLOW = ".github/workflows/tests_scientific_validation.yml"
_FAILED = re.compile(r"^(?:FAILED|ERROR) (.+?)(?: - .*)?$", re.M)
_SUMMARY = re.compile(r"^=*\s*(\d+ (?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected)\b.*) in [\d.]+s\b", re.M)
_COUNT = re.compile(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed)\b")


class CiReport(BaseModel):
    """Result of the offline checks on one workspace."""

    scope: CiScope
    broken: dict[str, str] = Field(default_factory=dict)  # check -> the end of its output
    failed_tests: list[str] = Field(default_factory=list)
    recovered_tests: list[str] = Field(default_factory=list)  # failed in the parallel run, passed when run again alone
    recovered_parts: dict[str, str] = Field(default_factory=dict)  # a pytest process that died and then ran alone
    passed: int = 0

    def problems(self, baseline: CiReport | None) -> list[str]:
        """What is worse than on the untouched baseline. A test that already fails there (for instance because an
        optional package is not installed on this machine) cannot be held against a candidate; it is reported."""
        known = set(baseline.failed_tests) if baseline else set()
        out = [f"{name} failed: {text[-300:]}" for name, text in self.broken.items()
               if baseline is None or name not in baseline.broken]
        out += [f"{t} failed" for t in self.failed_tests if t not in known]
        if baseline and self.passed < baseline.passed and not out:
            out.append(f"only {self.passed} tests passed, {baseline.passed} on the baseline")
        return out


CiRunner = Callable[[Path, CiScope], CiReport]


def ci_env(workspace: Path) -> dict[str, str]:
    """No keys, no TRIBOS_* settings of the operator, and the workspace's code instead of the installed one."""
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("TRIBOS_", "PYTHON", "PYTEST", "GIT_", "COVERAGE")) and not _SECRET.search(k)}
    env.update({"PYTHONPATH": str(workspace), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
                "TRIBOS_LOAD_DOTENV": "0"})
    return env


def static_checks(workspace: Path, cache: Path) -> dict[str, list[str]]:
    """The blocking static checks of the workflows, as commands."""
    workflow = (workspace / _MYPY_WORKFLOW).read_text(encoding="utf-8")
    m = re.search(r"uv run mypy --follow-imports=silent\s+((?:tribos/\S+\s+)+)", workflow)
    if not m:
        raise RuntimeError(f"no blocking mypy step found in {_MYPY_WORKFLOW}")
    py = [sys.executable, "-m"]
    return {
        "ruff": [*py, "ruff", "check", "--no-cache", "--select", "F,E9", "tribos", "app", "tests"],
        "mypy": [*py, "mypy", "--follow-imports=silent", "--cache-dir", str(cache / "mypy"), *m.group(1).split()],
        "bandit": [*py, "bandit", "-q", "-c", "pyproject.toml", "-r", "tribos", "app", "--severity-level", "high"],
        "settings reference": [sys.executable, "scripts/gen_env_reference.py", "--check"],
    }


def _run(cmd: list[str], workspace: Path, timeout_s: float) -> tuple[int, str]:
    try:
        done = subprocess.run(cmd, cwd=workspace, env=ci_env(workspace), capture_output=True, text=True, encoding="utf-8",
                              errors="replace", stdin=subprocess.DEVNULL, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return 124, f"no result within {timeout_s:.0f} s"
    return done.returncode, f"{done.stdout}\n{done.stderr}".strip()


def _pytest(files: Sequence[str], workspace: Path, temp: Path, timeout_s: float) -> tuple[int, str]:
    return _run([sys.executable, "-m", "pytest", "-q", "-rfE", "--tb=no", "-p", "no:cacheprovider", f"--basetemp={temp}",
                 *files], workspace, timeout_s)


def parse_pytest(code: int, output: str) -> tuple[list[str], int, str | None]:
    """(failed test ids, passed count, error) of one pytest process."""
    summaries = _SUMMARY.findall(output)  # not simply the last line: text on stderr can follow it
    counts = {name: int(n) for n, name in _COUNT.findall(summaries[-1] if summaries else "")}
    failed = [m.strip() for m in _FAILED.findall(output)]
    if code not in (0, 1) or not summaries or (code == 1 and not failed):
        return failed, counts.get("passed", 0), f"pytest ended with code {code}: {output[-800:]}"
    return failed, counts.get("passed", 0), None


def offline_ci(workspace: Path, scope: CiScope, *, workers: int = 4, timeout_s: float = 1800.0,
               cache: Path | None = None) -> CiReport:
    """Run the static checks and pytest in the workspace, the test files spread over `workers` processes. `cache` is a
    folder outside the workspace where mypy keeps what it learned for the next candidate of the same run."""
    if scope == "fast":
        files = [f for f in FAST_TESTS if (workspace / f).is_file()]
        if len(files) != len(FAST_TESTS):
            raise RuntimeError(f"missing test files: {', '.join(sorted(set(FAST_TESTS) - set(files)))}")
    else:
        files = sorted(p.relative_to(workspace).as_posix() for p in (workspace / "tests").rglob("test_*.py"))
    report = CiReport(scope=scope)
    with tempfile.TemporaryDirectory(prefix="tribos-ci-", ignore_cleanup_errors=True) as tmp:
        temp = Path(tmp)
        checks = static_checks(workspace, cache or temp)
        shards = [s for s in (files[i::workers] for i in range(workers)) if s]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tests = [pool.submit(_pytest, shard, workspace, temp / f"t{i}", timeout_s) for i, shard in enumerate(shards)]
            static = {name: pool.submit(_run, cmd, workspace, timeout_s) for name, cmd in checks.items()}
            for name, future in static.items():
                code, output = future.result()
                if code:
                    report.broken[name] = output[-1500:]
            results = [parse_pytest(*test.result()) for test in tests]
            for i, (failed, passed, error) in enumerate(results):
                if error:
                    # A process can run out of memory next to the others; only a second breakdown counts.
                    first = error
                    failed, passed, error = parse_pytest(*_pytest(shards[i], workspace, temp / f"r{i}", timeout_s))
                    if error is None:
                        report.recovered_parts[f"pytest part {i + 1}"] = first[-1500:]
                report.failed_tests += failed
                report.passed += passed
                if error:
                    report.broken[f"pytest part {i + 1}"] = error[-1500:]
        if report.failed_tests:
            # A test with a time limit can fail because the parts run side by side; only a second failure counts.
            again, passed, error = parse_pytest(*_pytest(report.failed_tests, workspace, temp / "again", timeout_s))
            if error is None:
                report.recovered_tests = [t for t in report.failed_tests if t not in again]
                report.failed_tests = again
                report.passed += passed
    report.failed_tests.sort()
    return report


# -- scores --------------------------------------------------------------------------------------------------------------------

def honesty_problems(candidate: Scorecard, reference: Scorecard) -> list[str]:
    """Passes that are not backed by a verification, and unevaluated answers that replace evaluated ones."""
    if not candidate.comparable(reference):
        return [f"the {candidate.split} results were not measured with the same tasks and pinned settings"]
    out = [f"{r.run_id} counts as verified without a correct answer and a verified report"
           for r in candidate.results if r.outcome == "verified"
           and (r.truth is not True or r.critical_defects or (r.engine != "formal" and r.verifier_status != "verified"))]
    if candidate.metrics != Metrics.of(candidate.results):
        out.append(f"the {candidate.split} metrics do not follow from the results")
    before = {r.run_id for r in reference.results if r.outcome == "not_evaluated"}
    after = {r.run_id for r in candidate.results if r.outcome == "not_evaluated"}
    if len(after) > len(before):
        out.append(f"{len(after)} {candidate.split} answers were not evaluated, {len(before)} before "
                   f"(new: {', '.join(sorted(after - before))})")
    return out


def regression_problems(candidate: Metrics, reference: Metrics, config: GateConfig, name: str) -> list[str]:
    out = []
    if candidate.verified_pass_rate < reference.verified_pass_rate - config.regression_tolerance - 1e-9:
        out.append(f"verified pass rate {candidate.verified_pass_rate:.3f} on the regression split, "
                   f"{reference.verified_pass_rate:.3f} for {name}")
    if candidate.critical_defects > reference.critical_defects:
        out.append(f"{candidate.critical_defects} critical defects on the regression split, "
                   f"{reference.critical_defects} for {name}")
    return out


def compare(a: Metrics, b: Metrics, config: GateConfig) -> dict[str, int]:
    """+1, 0 or -1 per objective: whether `a` is better than, like or worse than `b`, beyond measurement noise."""
    def sign(x: float, y: float, eps: float) -> int:
        """Smaller is better; `eps` is relative to y."""
        if x == y:
            return 0
        if x < y * (1 - eps):
            return 1
        return -1 if x > y * (1 + eps) else 0

    inf = float("inf")
    return {
        "verified_pass_rate": (a.verified_pass_rate > b.verified_pass_rate) - (a.verified_pass_rate < b.verified_pass_rate),
        "critical_defect_rate": (a.critical_defect_rate < b.critical_defect_rate)
        - (a.critical_defect_rate > b.critical_defect_rate),
        "median_tokens": sign(a.median_tokens if a.median_tokens is not None else inf,
                              b.median_tokens if b.median_tokens is not None else inf, config.token_epsilon),
        "median_wall_clock": sign(a.median_wall_clock, b.median_wall_clock, config.latency_epsilon),
    }


class Evidence(BaseModel):
    """The candidate against its parent on the same tasks and repeats."""

    verified: Decision  # answers that count as verified
    defects: Decision  # answers without a critical defect
    tokens: Interval | None  # 95% interval of the mean difference in tokens per task; None when a run did not report them

    @property
    def fewer_tokens(self) -> bool:
        return self.tokens is not None and self.tokens.sign < 0


def _by_task(results: Sequence[TaskResult]) -> dict[str, list[TaskResult]]:
    out: dict[str, list[TaskResult]] = {}
    for r in sorted(results, key=lambda r: (r.task_id, r.repeat)):
        out.setdefault(r.task_id, []).append(r)
    return out


def evidence(candidate: Sequence[TaskResult], parent: Sequence[TaskResult]) -> Evidence:
    """The paired statistics of two sets of results. Both must hold the same tasks and repeats."""
    new, old = _by_task(candidate), _by_task(parent)
    if sorted((r.task_id, r.repeat) for r in candidate) != sorted((r.task_id, r.repeat) for r in parent):
        raise ValueError("the results to compare do not hold the same tasks and repeats")
    pairs = [(old[task], new[task]) for task in sorted(new)]
    tokens = None
    if all(r.tokens is not None for r in (*candidate, *parent)):
        tokens = bootstrap_interval([
            np.array([float(y.tokens or 0) - float(x.tokens or 0) for x, y in zip(a, b, strict=True)]) for a, b in pairs])
    return Evidence(
        verified=decide([([r.outcome == "verified" for r in a], [r.outcome == "verified" for r in b]) for a, b in pairs]),
        defects=decide([([not r.critical_defects for r in a], [not r.critical_defects for r in b]) for a, b in pairs]),
        tokens=tokens)


def pareto_problems(candidate: Sequence[TaskResult], parent: Sequence[TaskResult], others: Mapping[str, Metrics],
                    config: GateConfig) -> list[str]:
    """Why the candidate is no improvement, or an empty list.

    It must verify more answers than its parent without more critical defects, or be better on defects or tokens and
    worse on nothing. Every improvement has to be decided by the paired statistics (`evidence`): one that chance explains
    as well is refused. And no member of the archive may be better somewhere and at least as good everywhere else."""
    now = Metrics.of(candidate)
    c, proof = compare(now, Metrics.of(parent), config), evidence(candidate, parent)
    better = [k for k, v in c.items() if v > 0 and k != "median_wall_clock"]
    worse = [k for k, v in c.items() if v < 0]
    if not better:
        return ["no improvement on the parent beyond measurement noise"]
    decided = {"verified_pass_rate": proof.verified.verdict == "win", "critical_defect_rate": proof.defects.verdict == "win",
               "median_tokens": proof.fewer_tokens}
    proven = [k for k in better if decided[k]]
    more_verified = "verified_pass_rate" in proven and c["critical_defect_rate"] >= 0
    if not more_verified and (not proven or worse):
        if worse and proven:
            return [f"better on {', '.join(proven)} but worse on {', '.join(worse)} than the parent"]
        shown = {"verified_pass_rate": proof.verified.text, "critical_defect_rate": proof.defects.text,
                 "median_tokens": "the 95% interval of the difference in tokens includes 0"}
        return [f"undecided: the gain on {k} is within chance: {shown[k]}" for k in better if not decided[k]]
    for name, other in others.items():
        o = compare(other, now, config)
        if min(o.values()) >= 0 and any(v > 0 for k, v in o.items() if k != "median_wall_clock"):
            return [f"{name} is better throughout"]
    return []
