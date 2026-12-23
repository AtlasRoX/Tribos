"""
Turning a sealed finding into a proposal for procedural memory.

Runs in the background after a finding is stored, and only when `check_seal` finds a seal: an unsealed finding costs no
model call. The model rewrites the verified code as a general method. When failed attempts preceded the success it may
also write a pitfall card. What it writes is checked by code before admission sees it:

- nothing specific to the task is left (paths, addresses, the finding's own results, unnamed problem constants);
- a pitfall card names a failure that was really recorded.

One round of corrections is allowed. The result then goes through `AdmissionGate` like any other proposal.
"""

from __future__ import annotations

import ast
import asyncio
import logging
import re
from collections.abc import Coroutine, Iterable
from typing import Any, Protocol

from .admission import AdmissionGate, AdmissionResult, SealCheck, check_seal
from .models import ENGINES, SkillDraft

logger = logging.getLogger(__name__)

MAX_SOURCE_CHARS = 12000
MAX_FAILURES = 4

SYSTEM = """You turn one verified piece of scientific code into a reusable method for later, different problems.

Reply with one JSON object: {"skill": {...} or null, "pitfall": {...} or null}. Use null when there is nothing general to keep; most one-off computations hold nothing worth keeping.

Each object has these keys:
- "skill_id": engine.short_name, lower case with underscores
- "kind": "atomic_skill" or "workflow_dag" for "skill"; "pitfall_card" for "pitfall"
- "engines": from @ENGINES@
- "domain_tags": the words a person would use for this kind of problem
- "summary": one sentence: what the method does
- "preconditions": what must hold before it is used
- "validity_envelope": {"not_applicable_when": [at least one], "regimes": [{"group", "low", "high"}] for dimensionless groups only, "units": {"name": "unit"}, "assumptions": [...]}
- "procedure_steps": [{"id", "action", "depends_on": [...]}]
- "template_language": "@LANGUAGE@"
- "executable_template": functions built from the given code, with the same library calls. Every value of the problem (sizes, constants, spans, initial values) is a function argument. Solver settings may be default arguments.
- "smoke_test": a few lines that call the template on a small example that is not the original problem and check a known property with assert. It runs in under 3 seconds.
- "failure_signature" (pitfall only): the recorded error message, shortened, in its own words

Never include file paths, web addresses, names of people or projects, or numbers that were results. State limits honestly: a limit you are unsure about belongs in "not_applicable_when".

@SPOTLIGHT_RULE@"""


class DistillerModel(Protocol):
    async def json(self, system: str, user: str, *, effort: str = "medium", max_tokens: int = 32000) -> Any: ...


# -- what failed before --------------------------------------------------------------------------------------------------


def recorded_failures(finding: dict[str, Any], earlier: Iterable[dict[str, Any]] = ()) -> list[dict[str, str]]:
    """The failures that preceded this success: failed earlier attempts at the same test, failed cells and rejected
    Lean code. Each is {"code", "error"}; a failure without an error message is left out."""
    out: list[dict[str, str]] = []
    for f in earlier:
        if f.get("test_id") != finding.get("test_id") or f.get("status") != "failed":
            continue
        cells = [c for c in f.get("cells") or [] if c.get("status") != "ok"]
        out += [{"code": str(c.get("code") or ""), "error": str(c.get("error") or "")} for c in cells]
        if not cells:
            out.append({"code": "", "error": str(f.get("error") or "")})
    out += [
        {"code": str(c.get("code") or ""), "error": str(c.get("error") or "")}
        for c in finding.get("cells") or []
        if c.get("status") != "ok"
    ]
    out += [
        {"code": str(a.get("code") or ""), "error": str(a.get("error") or "")}
        for a in finding.get("lean_failures") or []
    ]
    return [f for f in out if f["error"].strip()][-MAX_FAILURES:]


# -- what must not be left in a proposal ---------------------------------------------------------------------------------

_LOCAL = re.compile(
    r"(?<![A-Za-z])[A-Za-z]:[\\/][^\s'\"]+|(?<![\w.:/])(?:~|/(?:home|Users|tmp|var|mnt|data|root|opt|etc|srv))/[^\s'\"]*"
    r"|https?://\S+|\b[\w.+-]+@[\w-]+\.[\w.]+\b",
    re.I,
)
_PLAIN_NUMBERS = frozenset({0.0, 1.0, 2.0, 3.0, 4.0, 10.0, 0.5, 100.0})


def scrub(text: str) -> str:
    """Paths, web addresses and e-mail addresses replaced, before the text reaches a model."""
    return _LOCAL.sub("<removed>", text)


def _numbers(value: Any) -> set[float]:
    if isinstance(value, bool):
        return set()
    if isinstance(value, (int, float)):
        return {float(value)}
    if isinstance(value, (list, tuple)):
        return {n for v in value for n in _numbers(v)}
    if isinstance(value, dict):
        return {n for v in value.values() for n in _numbers(v)}
    return set()


def _strings(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (str(k), *_strings(v))]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return [] if value is None else [str(value)]


def _literals(tree: ast.AST) -> list[float]:
    return [
        float(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)
    ]


def _problem_constants(template: str, source: str) -> list[float]:
    """Numbers of the original problem written into the template's body. Default arguments are named, so they may stay."""
    try:
        tree, original = ast.parse(template), ast.parse(source)
    except SyntaxError:
        return []
    named = [
        n
        for f in ast.walk(tree)
        if isinstance(f, ast.FunctionDef)
        for d in (*f.args.defaults, *f.args.kw_defaults)
        if d is not None
        for n in _literals(d)
    ]
    rest = _literals(tree)
    for n in named:
        rest.remove(n)
    return sorted((set(rest) & set(_literals(original))) - _PLAIN_NUMBERS)


def task_specifics(draft: SkillDraft, finding: dict[str, Any], source: str) -> list[str]:
    """What ties the proposal to the task it came from; empty when it is general."""
    text = "\n".join(_strings(draft.model_dump()))
    problems = [f"it contains {found[:60]!r}" for found in dict.fromkeys(_LOCAL.findall(text))]
    results = {n for q in finding.get("quantities") or [] for n in _numbers(q.get("value"))} - _PLAIN_NUMBERS
    written = {float(m) for m in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)}
    # A small whole number is as likely a count of steps as a result.
    problems += [f"it contains the result {n:g}" for n in sorted(results & written) if n != int(n) or abs(n) > 100]
    if draft.template_language == "python":
        problems += [
            f"the constant {n:g} of the original problem is not an argument"
            for n in _problem_constants(draft.executable_template, source)
        ]
    return problems[:8]


def _names_a_recorded_failure(signature: str, failures: list[dict[str, str]]) -> bool:
    from tribos.agents.context_gate import tokens

    words = set(tokens(signature))
    return bool(words) and any(len(words & set(tokens(f["error"]))) / len(words) >= 0.6 for f in failures)


# -- distillation --------------------------------------------------------------------------------------------------------


def _request(finding: dict[str, Any], seal: SealCheck, failures: list[dict[str, str]]) -> str:
    from tribos.agentic.guardrails import spotlight

    parts = [
        f"Verification: {seal.seal} ({seal.reason}).",
        "The verified code:",
        spotlight(scrub(seal.code), "verified_code", MAX_SOURCE_CHARS),
    ]
    if failures:
        parts.append(
            "Attempts that failed before it. Write a pitfall card only if the change that fixed one would help "
            "with other problems:"
        )
        for f in failures:
            parts.append(spotlight(scrub(f"{f['code'][:3000]}\n\nError: {f['error'][:800]}"), "failed_attempt", 4000))
    else:
        parts.append('No attempt failed before it, so "pitfall" is null.')
    return "\n\n".join(parts)


def _review(
    raw: Any, key: str, finding: dict[str, Any], seal: SealCheck, failures: list[dict[str, str]]
) -> tuple[SkillDraft | None, list[str]]:
    """(the proposal, what is wrong with it); (None, []) when the model proposed nothing."""
    body = raw.get(key) if isinstance(raw, dict) else None
    if not isinstance(body, dict):
        return None, []
    try:
        draft = SkillDraft.model_validate(body)
    except ValueError as exc:
        return None, [f"{key}: {str(exc)[:600]}"]
    problems = task_specifics(draft, finding, seal.code)
    if (draft.kind == "pitfall_card") != (key == "pitfall"):
        problems.append(f"kind {draft.kind} does not belong under {key!r}")
    if key == "pitfall" and not _names_a_recorded_failure(draft.failure_signature, failures):
        problems.append("failure_signature does not match a recorded error")
    return draft, [f"{key}: {p}" for p in problems]


async def distill(
    finding: dict[str, Any],
    *,
    model: DistillerModel,
    gate: AdmissionGate,
    scope: str,
    run_id: str = "",
    earlier: Iterable[dict[str, Any]] = (),
) -> list[AdmissionResult]:
    """Propose what a sealed finding teaches and take it through admission."""
    from tribos.agentic.guardrails import SPOTLIGHT_RULE

    seal = check_seal(finding)
    if seal.seal is None:
        return []
    failures = recorded_failures(finding, earlier)
    system = (
        SYSTEM.replace("@ENGINES@", ", ".join(ENGINES))
        .replace("@LANGUAGE@", seal.language)
        .replace("@SPOTLIGHT_RULE@", SPOTLIGHT_RULE)
    )
    request = _request(finding, seal, failures)
    accepted: dict[str, SkillDraft] = {}
    prompt = request
    for _ in range(2):
        raw = await model.json(system, prompt, effort="low", max_tokens=12000)
        problems: list[str] = []
        for key in ("skill", "pitfall"):
            draft, found = _review(raw, key, finding, seal, failures)
            problems += found
            if draft is not None and not found:
                accepted[key] = draft
        if not problems:
            break
        logger.info("distiller: %s", "; ".join(problems)[:400])
        prompt = (
            f"{request}\n\nYour previous reply had these problems:\n- "
            + "\n- ".join(problems)
            + "\nReply again with the whole JSON object, corrected."
        )
    return [
        await asyncio.to_thread(gate.admit, draft, finding, scope=scope, run_id=run_id) for draft in accepted.values()
    ]


# -- background work -----------------------------------------------------------------------------------------------------

_TASKS: set[asyncio.Task[Any]] = set()


def in_background(work: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
    """Run `work` after the caller goes on. A failure is logged and never reaches the run that started it."""

    async def guarded() -> Any:
        try:
            return await work
        except Exception as exc:  # noqa: BLE001 - memory is an aid
            logger.warning("Procedural memory update failed: %s: %s", type(exc).__name__, exc)
            return None

    task = asyncio.get_running_loop().create_task(guarded(), name="procedural-memory")
    _TASKS.add(task)  # the event loop keeps only a weak reference
    task.add_done_callback(_TASKS.discard)
    return task


async def drain() -> None:
    """Wait for the background work that has started (tests, shutdown)."""
    while _TASKS:
        await asyncio.gather(*list(_TASKS), return_exceptions=True)


__all__ = ["DistillerModel", "distill", "drain", "in_background", "recorded_failures", "scrub", "task_specifics"]
