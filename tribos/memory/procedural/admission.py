"""
The only way into procedural memory.

A proposal passes four gates, in this order:

1. Seal. The verification seal is worked out again from the finding's own record (the replication rows, the Lean
   status and code, the convergence table). The finding's label is compared with it, never trusted. Prose, hedged
   answers, single computations and runs that were not evaluated have no seal and are refused.
2. Lineage. The template must be built from the code that earned the seal: every module it imports and most of the
   routines it calls appear there. A sealed finding cannot vouch for unrelated code.
3. Duplicates. A procedure that is already stored is merged, a close variant becomes a new version of it.
4. Smoke test. Template and test run in the sandbox (no network, at most 5 s). Lean templates go to the Lean checker.

A project skill then waits for an owner or editor (`review.py`). Everything here is deterministic.
"""

from __future__ import annotations

import ast
import functools
import json
import logging
import math
import re
import secrets
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import ValidationError

from .models import Provenance, Regime, Seal, Skill, SkillDraft, SourceRef, TemplateLanguage
from .store import SkillStore

logger = logging.getLogger(__name__)

SMOKE_TIMEOUT_S = 5.0
SMOKE_FAILED = "smoke test failed"  # how the reason of such a quarantine starts
DUPLICATE_THRESHOLD = 0.85
LINEAGE_THRESHOLD = 0.6
SIMULATION_TOOLS = frozenset({"dynamis_solve_pde"})

# (code, timeout) -> the sandbox report, or the Lean checker's. Tests inject both.
Runner = Callable[[str, float], dict[str, Any]]
Decision = Literal["verified", "pending_review", "merged", "rejected", "smoke_test_unavailable"]


# -- 1. seal -----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SealCheck:
    seal: Seal | None
    reason: str
    code: str = ""  # the code that earned the seal
    language: TemplateLanguage = "python"


def check_seal(finding: Any) -> SealCheck:
    """The seal a finding has earned, worked out from its record; `seal` is None when it has none."""
    if not isinstance(finding, dict):
        return SealCheck(None, "the source is not a finding")
    if finding.get("status") != "passed":
        return SealCheck(None, f"the finding did not pass (status: {finding.get('status') or 'none'})")
    if "run_verification" in finding and finding["run_verification"] not in ("verified", "checked"):
        return SealCheck(None, f"the run's answer was not verified ({finding['run_verification'] or 'not_evaluated'})")
    failed = [
        str(c.get("name")) for c in finding.get("checks") or [] if isinstance(c, dict) and c.get("passed") is not True
    ]
    if failed:
        return SealCheck(None, f"a check of the finding did not pass: {', '.join(failed)[:200]}")
    tier = finding.get("tier")
    if tier == "formal":
        return _lean_seal(finding)
    if tier in ("certified", "replicated"):
        return _replication_seal(finding, certified=tier == "certified")
    if finding.get("kind") == "simulation" and "convergence" in finding:
        return _convergence_seal(finding)
    return SealCheck(None, f"the finding has no verification seal (level: {tier or 'none'})")


def _passed_check(finding: dict[str, Any], name: str) -> bool:
    return any(
        isinstance(c, dict) and c.get("name") == name and c.get("passed") is True for c in finding.get("checks") or []
    )


def _lean_seal(finding: dict[str, Any]) -> SealCheck:
    from tribos.verify.formal.runner import uses_unproved

    proof = finding.get("proof") or {}
    code = str(proof.get("lean_code") or "")
    if proof.get("lean_status") != "verified" or not code.strip() or not _passed_check(finding, "Lean 4 formal proof"):
        return SealCheck(None, "Lean did not verify this proof")
    unproved = uses_unproved(code)
    if unproved:
        return SealCheck(None, f"the Lean code is not a complete proof: it uses {', '.join(unproved)}")
    return SealCheck("Lean-verified", "the proof compiled in Lean without sorry or new axioms", code, "lean")


def _replication_seal(finding: dict[str, Any], *, certified: bool) -> SealCheck:
    replication = finding.get("replication") or {}
    rows = [r for r in replication.get("rows") or [] if isinstance(r, dict)]
    if replication.get("status") != "agree" or replication.get("disagree") or replication.get("conflicts") or not rows:
        return SealCheck(None, "no second implementation reproduced this result")
    if not _passed_check(finding, "separate re-implementation"):
        return SealCheck(None, "the finding has no passing replication check")
    code = "\n\n".join(
        str(c.get("code") or "") for c in finding.get("cells") or [] if isinstance(c, dict) and c.get("status") == "ok"
    )
    if not code.strip():
        return SealCheck(None, "the finding holds no code that ran")
    if not certified:
        return SealCheck("replicated", f"{len(rows)} quantities reproduced by a second implementation", code)
    exact = all(_is_int(r.get("a")) and _is_int(r.get("b")) and r["a"] == r["b"] for r in rows)
    if not exact or not _passed_check(finding, "exact arithmetic"):
        return SealCheck(None, "the finding is labelled certified, but its quantities are not equal exact integers")
    return SealCheck("certified_exact", f"{len(rows)} exact integers reproduced exactly", code)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _convergence_seal(finding: dict[str, Any]) -> SealCheck:
    from tribos.dynamis.pde.verification import CONVERGED_RELATIVE_ERROR

    if "run_verification" not in finding:
        return SealCheck(None, "the finding does not say whether the run's answer was verified")
    if finding.get("tool") not in SIMULATION_TOOLS or not isinstance(finding.get("arguments"), dict):
        return SealCheck(None, "the finding does not record which simulation ran")
    study = finding.get("convergence")
    study = study if isinstance(study, dict) else {}
    raw = study.get("relative_error")
    error = abs(float(raw)) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else math.inf
    if (
        study.get("converged") is not True
        or len(study.get("levels") or []) < 2
        or not error <= CONVERGED_RELATIVE_ERROR
    ):
        return SealCheck(None, "the mesh-convergence study does not show a converged solution")
    if finding.get("warnings"):
        return SealCheck(None, "the simulation finished with warnings")
    return SealCheck(
        "converged_simulation",
        f"mesh-converged, relative error {error:.2g}",
        simulation_code(str(finding["tool"]), finding["arguments"]),
    )


def simulation_code(tool: str, arguments: dict[str, Any]) -> str:
    """A tool call written as Python data: the form in which a converged simulation can be a template."""
    body = json.dumps(arguments, indent=4, sort_keys=True, default=str)
    return f'tool = "{tool}"\narguments = {_as_python(body)}\n'


def _as_python(text: str) -> str:
    return repr(json.loads(text))


# -- 2. lineage and similarity -----------------------------------------------------------------------------------------

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_']*")
_LEAN_COMMENT = re.compile(r"/-.*?-/|--[^\n]*", re.S)


@dataclass(frozen=True)
class CodeShape:
    """What a piece of code uses, without its numbers and its own variable names."""

    modules: frozenset[str] = frozenset()
    features: frozenset[str] = field(default_factory=frozenset)


def code_shape(code: str, language: TemplateLanguage = "python") -> CodeShape:
    if language == "lean":
        words = _WORD.findall(_LEAN_COMMENT.sub(" ", code))
        imports = re.findall(r"(?m)^\s*import\s+(\S+)", code)
        return CodeShape(frozenset(imports), frozenset(w for w in words if len(w) > 2))
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return CodeShape()
    modules: set[str] = set()
    features: set[str] = set()
    own = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add((node.module or "").split(".")[0])
            features |= {a.name for a in node.names}
        elif isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name and name not in own:
                features.add(name)
            features |= {f"{k.arg}=" for k in node.keywords if k.arg}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and 0 < len(node.value) <= 40:
            features.add(f"'{node.value}'")
    return CodeShape(frozenset(modules), frozenset(features))


# Plain language built-ins say nothing about where a procedure came from.
_COMMON = frozenset(
    {
        "print",
        "len",
        "range",
        "float",
        "int",
        "str",
        "abs",
        "max",
        "min",
        "sum",
        "list",
        "dict",
        "tuple",
        "set",
        "zip",
        "enumerate",
        "sorted",
        "isinstance",
        "round",
        "all",
        "any",
        "ValueError",
    }
)


def lineage_problem(template: str, source: str, language: TemplateLanguage) -> str | None:
    """Why the template cannot be said to come from the sealed code, or None when it can."""
    mine, theirs = code_shape(template, language), code_shape(source, language)
    foreign = sorted(mine.modules - theirs.modules)
    if foreign:
        return f"the template imports {', '.join(foreign)}, which the verified code did not use"
    wanted = mine.features - _COMMON
    if not wanted:
        return "the template uses nothing from the verified code"
    share = len(wanted & theirs.features) / len(wanted)
    if share < LINEAGE_THRESHOLD:
        return f"only {share:.0%} of what the template uses appears in the verified code"
    return None


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    dot = sum(n * b[t] for t, n in a.items())
    size = math.sqrt(sum(n * n for n in a.values())) * math.sqrt(sum(n * n for n in b.values()))
    return dot / size if size else 0.0


def similarity(a: SkillDraft, b: SkillDraft) -> float:
    """Mean of the word cosine of the descriptions and the overlap of what the templates use; 0 across kinds."""
    from tribos.agents.context_gate import tokens

    if a.kind != b.kind or a.template_language != b.template_language:
        return 0.0
    words = [
        Counter(tokens(" ".join([d.summary, *d.preconditions, *(s.action for s in d.procedure_steps)]))) for d in (a, b)
    ]
    fa, fb = (code_shape(d.executable_template, d.template_language) for d in (a, b))
    left, right = fa.features | fa.modules, fb.features | fb.modules
    overlap = len(left & right) / len(left | right) if left | right else 0.0
    return (_cosine(*words) + overlap) / 2


# -- 4. smoke test -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SmokeResult:
    status: Literal["passed", "failed", "unavailable"]
    detail: str = ""


# Commands that run code while Lean elaborates a file. A tactic repair needs none of them.
_LEAN_RUNS_CODE = re.compile(
    r"#eval|#exec|\brun_cmd\b|\brun_tac\b|\brun_meta\b|\binitialize\b|\bbuiltin_initialize\b"
    r"|\bIO\b|\belab(?:_rules)?\b|\bmacro(?:_rules)?\b|\bby_elab\b|\bsyntax\b|\bunsafe\b|\bopaque\b"
    r"|\bextern\b|\bimplemented_by\b|\bset_option\b|\binclude_str\b|\bimport\s+Lean\b"
    r"|\bd?simproc\b|\brun_elab\b|\bdeclare_syntax_cat\b"
)
_UNAVAILABLE = frozenset({"disabled", "forbidden", "busy", "failed"})  # the sandbox could not run anything


@functools.lru_cache(maxsize=1)
def environment() -> str:
    """The library versions a smoke test depends on; an upgrade changes the text and so calls for a new test."""
    from importlib.metadata import PackageNotFoundError, version

    found = []
    for name in ("numpy", "scipy", "sympy", "Pint"):
        try:
            found.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            continue
    return ", ".join(found)


def sandbox_runner(code: str, timeout_s: float) -> dict[str, Any]:
    from tribos.agentic.sandbox.gateway import execute

    return execute(code, timeout_s=timeout_s, max_processes=1, max_figures=0)


def lean_runner(code: str, timeout_s: float) -> dict[str, Any]:
    from tribos.verify.formal.runner import check_lean

    return check_lean(code, timeout_s=timeout_s)


def smoke_problem(draft: SkillDraft) -> str | None:
    """Why the smoke test proves nothing or may not run, or None."""
    if draft.template_language == "lean":
        found = _LEAN_RUNS_CODE.search(_LEAN_COMMENT.sub(" ", f"{draft.executable_template}\n{draft.smoke_test}"))
        return f"the Lean code uses {found.group(0)}, which is not allowed in a skill" if found else None
    try:
        template, test = ast.parse(draft.executable_template), ast.parse(draft.smoke_test)
    except SyntaxError as exc:
        return f"the code does not parse: {exc.msg}"
    defined = {n.name for n in template.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    defined |= {t.id for n in template.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
    if not defined:
        return "the template defines nothing that could be reused"
    asserts = [n for n in ast.walk(test) if isinstance(n, ast.Assert) and not isinstance(n.test, ast.Constant)]
    if not asserts:
        return "the smoke test asserts nothing"
    if not defined & {n.id for n in ast.walk(test) if isinstance(n, ast.Name)}:
        return "the smoke test does not use the template"
    return None


def run_smoke_test(draft: SkillDraft, *, sandbox: Runner = sandbox_runner, lean: Runner = lean_runner) -> SmokeResult:
    """Run template and smoke test once. "unavailable" means that nothing was tested, never that it passed."""
    problem = smoke_problem(draft)
    if problem:
        return SmokeResult("failed", problem)
    code = f"{draft.executable_template.rstrip()}\n\n{draft.smoke_test.rstrip()}\n"
    if draft.template_language == "lean":
        report = lean(code, SMOKE_TIMEOUT_S)
        status = report.get("status")
        if status == "verified":
            return SmokeResult("passed", "Lean accepted the template and its test")
        return SmokeResult(
            "unavailable" if status == "unavailable" else "failed",
            str(report.get("error") or status or "no result")[:400],
        )
    # The last line runs only when every assertion held; the value is new each time, so the code cannot print it itself.
    token = secrets.token_hex(8)
    report = sandbox(f"{code}\nresult = {{'smoke_test': '{token}'}}\n", SMOKE_TIMEOUT_S)
    status = str(report.get("status") or "")
    if status == "ok" and report.get("result") == {"smoke_test": token}:
        return SmokeResult("passed", f"passed in {float(report.get('seconds') or 0):.1f} s")
    detail = str(report.get("error") or status or "no result").strip()[-400:]
    return SmokeResult("unavailable" if status in _UNAVAILABLE else "failed", f"{status}: {detail}")


# -- admission ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AdmissionResult:
    decision: Decision
    reason: str
    skill: Skill | None = None


def _narrowed(new: list[Regime], old: list[Regime]) -> list[Regime]:
    """The ranges both versions state. Raises ValueError (from Regime) when they do not overlap."""
    ranges = {r.group.lower(): r for r in old}
    for r in new:
        before = ranges.get(r.group.lower())
        if before is not None:
            low = max((b for b in (r.low, before.low) if b is not None), default=None)
            high = min((b for b in (r.high, before.high) if b is not None), default=None)
            r = Regime(group=before.group, low=low, high=high)
        ranges[r.group.lower()] = r
    return list(ranges.values())


def _merge_limits(new: SkillDraft, old: SkillDraft) -> SkillDraft:
    """The new version keeps every limit of the version it replaces: a rewrite never widens where a skill applies."""

    def joined(a: list[str], b: list[str], cap: int = 20) -> list[str]:
        out = list(dict.fromkeys([*a, *b]))
        if len(out) > cap:
            raise ValueError("the merged version would drop a stated limit")
        return out

    envelope = new.validity_envelope.model_copy(
        update={
            "not_applicable_when": joined(
                new.validity_envelope.not_applicable_when, old.validity_envelope.not_applicable_when
            ),
            "assumptions": joined(new.validity_envelope.assumptions, old.validity_envelope.assumptions),
            "regimes": _narrowed(new.validity_envelope.regimes, old.validity_envelope.regimes),
            "units": {**old.validity_envelope.units, **new.validity_envelope.units},
        }
    )
    return new.model_copy(
        update={
            "skill_id": old.skill_id,
            "validity_envelope": envelope,
            "preconditions": joined(new.preconditions, old.preconditions),
        }
    )


def _unit_problem(draft: SkillDraft) -> str | None:
    if not draft.validity_envelope.units:
        return None
    from tribos.physis.units import get_unit_registry

    registry = get_unit_registry()
    for name, unit in draft.validity_envelope.units.items():
        try:
            registry.parse_units(unit)
        except Exception:  # noqa: BLE001 - pint raises several types for an unknown or malformed unit
            return f"'{unit[:40]}' (unit of {name[:40]}) is not a known unit"
    return None


def _injected(draft: SkillDraft) -> list[str]:
    from tribos.agentic.guardrails import screen_payload

    return sorted({name for names in screen_payload(draft.model_dump()).values() for name in names})


def _newest(stored: list[Skill]) -> list[Skill]:
    """The newest version of each skill, whatever its status: a variant of a quarantined skill is its repair."""
    latest: dict[str, Skill] = {}
    for skill in stored:
        if skill.skill_id not in latest or latest[skill.skill_id].version < skill.version:
            latest[skill.skill_id] = skill
    return list(latest.values())


_ADMIT = threading.Lock()


class AdmissionGate:
    def __init__(self, store: SkillStore, *, sandbox: Runner = sandbox_runner, lean: Runner = lean_runner) -> None:
        self.store = store
        self._sandbox = sandbox
        self._lean = lean

    def admit(
        self, proposal: SkillDraft | dict[str, Any], finding: dict[str, Any], *, scope: str, run_id: str = ""
    ) -> AdmissionResult:
        """Take a proposal through all four gates. Only this method creates skills."""
        seal = check_seal(finding)
        if seal.seal is None:
            return self._refuse(scope, proposal, seal.reason)
        try:
            draft = proposal if isinstance(proposal, SkillDraft) else SkillDraft.model_validate(proposal)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"])
            return self._refuse(scope, proposal, f"invalid record: {where + ': ' if where else ''}{first['msg']}")
        if draft.template_language != seal.language:
            return self._refuse(scope, draft, f"a {seal.seal} finding cannot vouch for {draft.template_language} code")
        injected = _injected(draft)
        if injected:
            return self._refuse(scope, draft, f"the text contains instructions to the model ({', '.join(injected)})")
        problem = lineage_problem(draft.executable_template, seal.code, draft.template_language) or _unit_problem(draft)
        if problem:
            return self._refuse(scope, draft, problem)

        source = SourceRef(
            source_finding_id=str(finding.get("id") or "unknown"),
            verification_seal=seal.seal,
            run_id=run_id,
            created_at=time.time(),
        )
        with _ADMIT:
            placed = self._place(draft, source, seal, scope)
        return placed if isinstance(placed, AdmissionResult) else self.promote(placed)

    def _place(self, draft: SkillDraft, source: SourceRef, seal: SealCheck, scope: str) -> AdmissionResult | Skill:
        """Merge the proposal into a stored skill, or store it as a candidate. Runs under _ADMIT: two findings admitted
        at once must not take the same identifier."""
        stored = self.store.list_skills([scope])
        known = self._known(stored, draft, source)
        if known is not None:
            return known
        current = _newest(stored)
        close = max(current, key=lambda s: similarity(draft, s), default=None)
        if close is not None and similarity(draft, close) >= DUPLICATE_THRESHOLD:
            try:
                draft = SkillDraft.model_validate(_merge_limits(draft, close.draft()).model_dump())
            except ValueError as exc:
                return self._refuse(scope, draft, str(exc)[:300])
            known = self._known(stored, draft, source)
            if known is not None:
                return known
        else:
            draft = draft.model_copy(update={"skill_id": self._free_id(scope, draft.skill_id)})

        review = scope.startswith("project:")
        provenance = Provenance(**source.model_dump(), seal_detail=seal.reason)
        return self.store.add_candidate(scope, draft, provenance, review_status="pending" if review else "not_required")

    def smoke_test(self, skill: SkillDraft) -> SmokeResult:
        return run_smoke_test(skill, sandbox=self._sandbox, lean=self._lean)

    def promote(self, skill: Skill, actor: str = "") -> AdmissionResult:
        """Smoke-test a candidate and, unless it waits for review, make it verified."""
        smoke = self.smoke_test(skill)
        key = (skill.scope, skill.skill_id, skill.version)
        self.store.log_event(*key, f"smoke_test.{smoke.status}", f"{smoke.detail} [{environment()}]", actor)
        if smoke.status == "unavailable":
            return AdmissionResult("smoke_test_unavailable", smoke.detail, self.store.require(*key))
        if smoke.status == "failed":
            out = self.store.set_status(*key, "quarantined", f"{SMOKE_FAILED}: {smoke.detail}", actor)
            return AdmissionResult("rejected", out.status_reason, out)
        if skill.review_status == "pending":
            return AdmissionResult("pending_review", "waits for a project owner or editor", self.store.require(*key))
        out = self.store.set_status(*key, "verified", smoke.detail, actor)
        return AdmissionResult("verified", smoke.detail, out)

    def _known(self, stored: list[Skill], draft: SkillDraft, source: SourceRef) -> AdmissionResult | None:
        """The result for a procedure that is stored word for word. One that was quarantined, rejected or replaced
        does not come back by being proposed again."""
        same = [s for s in stored if s.content_hash() == draft.content_hash()]
        if not same:
            return None
        live = next((s for s in same if s.status in ("candidate", "verified")), None)
        if live is None:
            return self._refuse(same[0].scope, draft, f"{same[0].ref} holds this procedure and is {same[0].status}")
        merged = self.store.merge_source(live.scope, live.skill_id, live.version, source)
        return AdmissionResult("merged", f"{live.ref} already holds this procedure", merged)

    def _free_id(self, scope: str, wanted: str) -> str:
        """An identifier no other procedure uses, so a new procedure never replaces an unrelated one by its name."""
        name, n = wanted, 1
        while self.store.get(scope, name) is not None:
            n += 1
            name = f"{wanted[:95]}_{n}"
        return name

    def _refuse(self, scope: str, proposal: SkillDraft | dict[str, Any], reason: str) -> AdmissionResult:
        name = proposal.skill_id if isinstance(proposal, SkillDraft) else str(proposal.get("skill_id") or "unnamed")
        self.store.log_event(scope, name[:100], None, "refused", reason)
        logger.info("procedural memory refused %s: %s", name[:100], reason)
        return AdmissionResult("rejected", reason)


__all__ = [
    "DUPLICATE_THRESHOLD",
    "LINEAGE_THRESHOLD",
    "SMOKE_FAILED",
    "SMOKE_TIMEOUT_S",
    "AdmissionGate",
    "AdmissionResult",
    "Runner",
    "SealCheck",
    "SmokeResult",
    "check_seal",
    "code_shape",
    "environment",
    "lineage_problem",
    "run_smoke_test",
    "similarity",
    "simulation_code",
]
