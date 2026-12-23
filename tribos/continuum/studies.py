"""The four studies behind one door: read a spec, run it, and say briefly what came out."""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import ValidationError

from tribos.verify.physical import (
    PhysicalReport,
    circuit_passes,
    meets_seal,
    read_report,
    unavailable,
)

from . import cad, store
from .circuits import CircuitSpec
from .fea_calculix import run_fea
from .models import ContinuumResult, FeaSpec, FlowSpec, GeometrySpec, Requirement, Spec
from .ngspice import run_circuit
from .openfoam import run_flow
from .runner import SolverRunner, default_runner
from .study import conclude

StudyKind = Literal["geometry", "structural", "circuit", "flow"]


def run_geometry(spec: GeometrySpec, runner: SolverRunner | None = None, *, title: str = "") -> ContinuumResult:
    """Build a part or an assembly and check it (L0 and L1)."""
    runner = runner if runner is not None else default_runner()
    run_id, keep = store.new_run()
    (keep / "spec.json").write_text(spec.model_dump_json(indent=1), encoding="utf-8")
    base: dict[str, Any] = {"kind": "geometry", "run_id": run_id, "title": title, "wanted_seal": "geometry_valid"}
    geometry = cad.build_geometry(spec, runner, keep)
    if geometry.run.status == "solver_unavailable":
        return conclude(base, unavailable("solid", geometry.run.error or ""), geometry.run, keep)
    report = PhysicalReport(domain="solid", checks=geometry.checks)
    return conclude(base, report, geometry.run, keep, geometry=cad.summarise(geometry))


SPECS: dict[StudyKind, type[Spec]] = {
    "geometry": GeometrySpec, "structural": FeaSpec, "circuit": CircuitSpec, "flow": FlowSpec,
}
_RUN: dict[StudyKind, Callable[..., ContinuumResult]] = {
    "geometry": run_geometry, "structural": run_fea, "circuit": run_circuit, "flow": run_flow,
}
# The seal a study is after unless its spec asks for less.
FULL_SEAL: dict[StudyKind, str] = {
    "geometry": "geometry_valid", "structural": "mesh_independent", "circuit": "solver_converged", "flow": "mesh_independent",
}
# What states the problem, not how it is solved. After a study has run, its answer may not be improved by changing these.
# Paths into the spec; "*" stands for every item of a list.
FIXED: dict[StudyKind, tuple[str, ...]] = {
    "geometry": ("parts.*.name", "parts.*.material", "clearances", "interference_tolerance", "dfm"),
    "structural": ("geometry.parts.*.material", "geometry.dfm", "conditions", "quantities", "support_distance",
                   "residual_tolerance", "balance_tolerance", "refinement.tolerance_pct", "mesh.limits"),
    "circuit": ("requirements", "temperature_c", "balance_tolerance"),
    "flow": ("fluid", "conditions", "turbulence", "quantities", "residual_tolerance", "balance_tolerance",
             "refinement.tolerance_pct", "mesh.limits", "geometry.dfm"),
}


def parse_spec(kind: StudyKind, spec: Any) -> Spec:
    """The typed spec. Raises pydantic's ValidationError."""
    return SPECS[kind].model_validate(spec)


def spec_problems(exc: ValidationError) -> list[str]:
    """What is wrong with a spec, one line per fault, without echoing the whole input."""
    return [
        f"{'.'.join(str(p) for p in e['loc']) or 'the spec'}: {e['msg'].removeprefix('Value error, ')}"[:300]
        for e in exc.errors(include_url=False, include_input=False, include_context=False)[:12]
    ]


def run_study(kind: StudyKind, spec: Any, runner: SolverRunner | None = None, *, title: str = "") -> ContinuumResult:
    """Run one study from a spec (typed, or plain data to validate)."""
    typed = spec if isinstance(spec, SPECS[kind]) else parse_spec(kind, spec)
    return _RUN[kind](typed, runner, title=title[:200])


def solvers_missing() -> str | None:
    """Why no study can run here, or None. It does not look at each program: the image has all of them."""
    runner = default_runner()
    if hasattr(runner, "reason"):
        return str(runner.reason)
    probe = getattr(runner, "unavailable", None)
    return cast("str | None", probe()) if callable(probe) else None


# =============================================================================
# Changes between two specs


def _picked(value: Any, path: tuple[str, ...]) -> Any:
    if not path:
        return value
    head, rest = path[0], path[1:]
    if head == "*":
        return [_picked(v, rest) for v in value] if isinstance(value, list) else None
    return _picked(value.get(head), rest) if isinstance(value, dict) else None


def moved_goalposts(kind: StudyKind, before: Spec, after: Spec) -> list[str]:
    """The parts of the problem statement that a corrected spec changed. They must stay as they were."""
    a, b = before.model_dump(mode="json"), after.model_dump(mode="json")
    return [path for path in FIXED[kind] if _picked(a, tuple(path.split("."))) != _picked(b, tuple(path.split(".")))]


def changes(before: Spec, after: Spec) -> list[str]:
    """Every value that differs between two specs, as "path: old -> new"."""
    a, b = (dict(_leaves(s.model_dump(mode="json"))) for s in (before, after))
    return [f"{k}: {a.get(k, '(none)')} -> {b.get(k, '(none)')}"[:200] for k in sorted({*a, *b}) if a.get(k) != b.get(k)]


def _leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(value, (dict, list)) and value:
        for key, item in value.items() if isinstance(value, dict) else enumerate(value):
            yield from _leaves(item, f"{path}.{key}" if path else str(key))
    else:
        yield path, value


# =============================================================================
# The compact form


def holds(record: Mapping[str, Any], seal: str | None = None) -> tuple[bool, str]:
    """Whether a stored or compact result earned a seal (by default the one its study was after), worked out again from
    its checks. For a circuit every requirement has to hold as well. Never trusts the record's own verdict."""
    wanted = seal or str(record.get("wanted_seal") or "")
    report = read_report(record.get("report"))
    if report is None:
        return False, "there is no physical verification report"
    earned, reason = meets_seal(report, wanted)
    if earned and report.domain == "circuit":
        try:
            requirements = [Requirement.model_validate(r) for r in record.get("requirements") or []]
        except ValidationError:
            return False, "its requirements cannot be read"
        return circuit_passes(report, requirements)
    return earned, reason


def compact(result: ContinuumResult) -> dict[str, Any]:
    """What travels into a prompt, a ledger or a result card: the summaries, the checks as numbers, and the names of the
    files. The files themselves stay in the run's directory."""
    data = result.model_dump(mode="json", exclude_none=True)
    report = data.pop("report")
    data["solution"] = data.pop("solver", None)
    keep = {"name", "level", "value", "relation", "limit", "passed"}
    data["report"] = {
        "domain": report["domain"], "status": report["status"], "reason": report.get("reason", ""),
        "visual_objection": report.get("visual_objection"),
        "checks": [{k: v for k, v in c.items() if k in keep or (k == "detail" and not c["passed"])}
                   for c in report["checks"]],
    }
    data["artifacts"] = [{"name": a["name"], "bytes": a["bytes"], "sha256": a["sha256"]} for a in data["artifacts"]
                         if a["name"].endswith((".step", ".stl", ".svg", ".png", ".frd", ".raw", ".cir", ".json"))][:40]
    return data


def quantities(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The numbers of a compact result as named quantities with their unit in the name."""
    out: list[dict[str, Any]] = []
    for group in ("geometry", "mesh", "solution"):
        for name, value in (record.get(group) or {}).items():
            if isinstance(value, bool) or value in (None, [], {}):
                continue
            if isinstance(value, dict):
                out += [{"name": f"{name}: {k}", "value": v} for k, v in value.items()]
            else:
                out.append({"name": name, "value": value})
    for r in record.get("requirements") or []:
        if r.get("value") is not None:
            unit = f"[{r['unit']}]" if r.get("unit") else ""
            out.append({"name": f"{r['name']}{unit}", "value": r["value"]})
    return out


def outline(record: Mapping[str, Any]) -> str:
    """A few lines of text: the verdict, why, and the main numbers."""
    earned, reason = holds(record)
    lines = [
        f"{record.get('kind')} study {record.get('run_id')}: {record.get('status')}"
        + (f"; seal {record.get('wanted_seal')}" if earned else f"; the seal {record.get('wanted_seal')} is missing: {reason}")
    ]
    failed = [c for c in (record.get("report") or {}).get("checks") or [] if c.get("passed") is False]
    lines += [f"- failed check {c['level']} {c['name']}: {c.get('detail') or c.get('value')}"[:300] for c in failed[:8]]
    lines += [f"- requirement {r['name']}: {'met' if r.get('passed') else 'NOT met'} "
              f"({json.dumps({k: r.get(k) for k in ('value', 'minimum', 'maximum', 'unit')})})"
              for r in record.get("requirements") or []]
    shown = [q for q in quantities(record) if isinstance(q["value"], (int, float))]
    lines += ["- " + "; ".join(f"{q['name']} = {q['value']:.6g}" for q in shown[:30])] if shown else []
    return "\n".join([*lines, *(f"- note: {n}" for n in record.get("notes") or [])])


# =============================================================================
# The spec language, short enough for a prompt


@functools.cache
def spec_card(kind: StudyKind) -> str:
    """The spec's grammar, generated from the models: one line per object. A field with "?" may be left out."""
    schema = SPECS[kind].model_json_schema()
    lines = [
        "dim = a length with its unit (\"12 mm\") or a formula of the parameters with + - * / (\"width/2 - wall\")",
        "<unit> = text with a number and any unit convertible to it: \"5 kN\", \"250 MPa\"",
    ]
    for name, body in [(SPECS[kind].__name__, schema), *sorted((schema.get("$defs") or {}).items())]:
        doc = " ".join(str(body.get("description") or "").split())
        lines.append(f"{name} {_object(body)}" + (f"  // {doc}" if doc and not doc.startswith("Unknown fields") else ""))
    return "\n".join(lines)


def _object(body: dict[str, Any]) -> str:
    needed = set(body.get("required") or [])
    fields = []
    for key, field in (body.get("properties") or {}).items():
        default = field.get("default")
        shown = f"={json.dumps(default)}" if key not in needed and default not in (None, [], {}) and not isinstance(
            default, (dict, list)) else ""
        fields.append(f"{key}{'' if key in needed else '?'}: {_type(field)}{shown}")
    return "{" + ", ".join(fields) + "}"


def _type(field: dict[str, Any]) -> str:
    if "$ref" in field:
        return str(field["$ref"]).rsplit("/", 1)[-1]
    if "const" in field:
        return json.dumps(field["const"])
    if "enum" in field:
        return "|".join(json.dumps(v) for v in field["enum"])
    options = field.get("anyOf") or field.get("oneOf")
    if options:
        return " | ".join(dict.fromkeys(_type(o) for o in options if o.get("type") != "null"))
    kind = field.get("type")
    if kind == "array":
        if "prefixItems" in field:
            return "[" + ", ".join(_type(i) for i in field["prefixItems"]) + "]"
        return f"[{_type(field.get('items') or {})}, ...]"
    if kind == "object":
        inner: Any = field.get("additionalProperties") or next(iter((field.get("patternProperties") or {}).values()), {})
        return "{name: " + _type(inner if isinstance(inner, dict) else {}) + "}"
    if kind == "string":
        text = str(field.get("description") or "")
        if text.startswith("A length with its unit"):
            return "dim"
        if "convertible to " in text:
            return f"<{text.split('convertible to ')[1].split(',')[0]}>"
        return "text"
    low = field.get("minimum", field.get("exclusiveMinimum"))
    high = field.get("maximum", field.get("exclusiveMaximum"))
    return (kind or "any") + (f"({'' if low is None else low}..{'' if high is None else high})"
                              if low is not None or high is not None else "")


def picture(run_id: str) -> Path | None:
    """The picture that best shows a run: the stress if there is one, else the shape."""
    return next((p for name in ("stress.png", "views.png") if (p := store.artifact_path(run_id, name))), None)


__all__ = ["FIXED", "FULL_SEAL", "SPECS", "StudyKind", "changes", "compact", "holds", "moved_goalposts", "outline",
           "parse_spec", "picture", "quantities", "run_geometry", "run_study", "solvers_missing", "spec_card", "spec_problems"]
