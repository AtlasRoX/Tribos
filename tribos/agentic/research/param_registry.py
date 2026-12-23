"""Which configurations a project has already run, so that none is run twice.

A test may state its configuration: a solver, physical parameters, boundary conditions and a mesh level. Every quantity
is brought to SI base units (Pint, through tribos.physis), so "4.2 mm" and "0.0042 m" are one value, and the whole is
hashed. A new test is a duplicate when

- its hash equals that of a run that passed, was disputed or failed for good; or
- its numbers lie closer than `epsilon` to such a run of the same engine, with the same names and the same words
  (materials, types). The distance is the largest difference over the dimensions, each scaled to the charter's bounds.
  Euclidean distance would let a step in one parameter disappear among ten that did not change.

`method_changed` lets a test through the second rule only when its solver or its mesh level really differs. It never
passes the first: with the same hash nothing has changed, whatever the flag says.

A run that says nothing about the configuration is not remembered: the model service was down, the server stopped, or
the solver is not installed. A passed run answers a new test only if it reported what the new test asks for, and was
checked as strictly. The registry is rebuilt from the ledger each time, so it needs no file of its own and a resumed
project knows exactly what the interrupted one knew.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ...physis.units import get_unit_registry

Outcome = str  # "verified" | "disputed" | "failed"

EPSILON = 0.01
MAX_ENTRIES = 40
_DIGITS = 5  # significant digits kept in the hash: a relative tolerance of 1e-4 or finer
_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_QUANTITY_RE = re.compile(rf"\s*({_NUMBER})\s*([A-Za-zµμΩ°%][\w\s*/^.µμΩ°%()-]*)?\s*")
_GRADE_RE = re.compile(r"\d{3}(?:L|LN|H)")  # stainless steels: "316L" is not 316 litres
_UNIT_RE = re.compile(r"[A-Za-zµμΩ°%][\w\s*/^.µμΩ°%()-]{0,39}")
# Units recognised at the end of a name ("spacing_mm", "heat_rejection_W"). Case matters: mm is not MM.
_SUFFIXES = {u.lower(): u for u in (
    "mm", "cm", "km", "um", "nm", "m", "kg", "g", "mg", "s", "ms", "us", "min", "K", "degC", "Pa", "kPa", "MPa", "GPa",
    "bar", "N", "kN", "W", "kW", "J", "kJ", "V", "mV", "A", "mA", "Hz", "kHz", "MHz", "deg", "rad", "rpm")}
_AMBIGUOUS = {"mpa": "MPa", "ms": "ms"}
_ENGINES = {"geometry": "cadquery", "structural": "calculix", "circuit": "ngspice", "flow": "openfoam"}
_SAID_NOTHING = ("running", "interrupted", "duplicate")


# =============================================================================
# Quantities


def _snake(name: Any) -> str:
    return re.sub(r"[^a-z0-9_.]+", "_", str(name).strip().lower()).strip("_.")[:80]


def split_unit(name: str) -> tuple[str, str]:
    """A name and the unit written at its end: ("spacing", "mm") for "spacing_mm" or "spacing[mm]"; ("T", "") for "T"."""
    text = str(name).strip()
    bracket = re.fullmatch(r"(.+?)\s*[\[(]([^\[\]()]+)[\])]", text)
    if bracket and is_unit(bracket.group(2)):
        return _snake(bracket.group(1)), bracket.group(2).strip()
    head, _, tail = text.rpartition("_")
    if head and tail:
        if tail in _SUFFIXES.values():
            return _snake(head), tail
        if tail.lower() in _SUFFIXES and tail == tail.lower() and len(tail) > 1:
            # Names are often forced to lower case; "mpa" then means MPa, not millipascal.
            return _snake(head), _AMBIGUOUS.get(tail, _SUFFIXES[tail])
    return _snake(text), ""


def is_unit(text: Any) -> bool:
    if not isinstance(text, str) or not _UNIT_RE.fullmatch(text.strip()):
        return False
    try:
        get_unit_registry().Unit(text.strip())
    except Exception:  # noqa: BLE001 - Pint raises several types for text it cannot read
        return False
    return True


def to_base(number: float, unit: str) -> tuple[float, str]:
    """A quantity in SI base units: (0.0042, "m") for 4.2 mm. Raises ValueError when it cannot be read."""
    if not unit:
        value, base = float(number), ""
    else:
        try:
            quantity = get_unit_registry().Quantity(float(number), unit.strip()).to_base_units()
        except Exception as exc:  # noqa: BLE001 - as above
            raise ValueError(f"{unit!r} is not a unit") from exc
        value, base = float(quantity.magnitude), f"{quantity.units:~}".replace(" ** ", "^").replace(" * ", "*").replace(" / ", "/")
    if not math.isfinite(value):
        raise ValueError("the value must be finite")
    return value + 0.0, base  # + 0.0 turns -0.0 into 0.0


def _read(value: Any, default_unit: str) -> tuple[float, str] | str:
    """A value as a base quantity, or as a word when it is not a number."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, Mapping) and set(value) == {"value", "unit"}:
        value = f"{value['value']} {value['unit']}"
    try:
        if isinstance(value, (int, float)):
            return to_base(value, default_unit)
        match = _QUANTITY_RE.fullmatch(str(value)[:200])
        if match and not _GRADE_RE.fullmatch(str(value).strip()):
            return to_base(float(match.group(1)), match.group(2) or default_unit)
    except (ValueError, OverflowError):
        pass  # "6061-T6" starts like a number and is none
    return re.sub(r"\s+", " ", str(value)).strip().casefold()[:200]


def quantise(value: float, unit: str) -> str:
    """The value as it enters the hash. A whole number without a unit is a count and stays exact."""
    if not unit and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.{_DIGITS - 1}e}".strip() + (f" {unit}" if unit else "")


# =============================================================================
# Bounds and configurations


@dataclass(frozen=True)
class Bound:
    """The range of a parameter in SI base units, from the charter."""

    low: float
    high: float
    unit: str = ""
    source_unit: str = ""
    weight: float = 1.0

    def distance(self, a: float, b: float) -> float:
        """The difference of two values as a fraction of the range. A positive range over two decades or more is
        measured in decades, and one that starts at zero also relative to the value: Re = 10 and Re = 100 are not
        neighbours because the range ends at a million."""
        if a == b:
            return 0.0
        if self.low > 0 and self.high / self.low >= 100 and min(a, b) > 0:
            return self.weight * abs(math.log(a / b)) / math.log(self.high / self.low)
        scaled = abs(a - b) / (self.high - self.low)
        return self.weight * (max(scaled, _relative(a, b)) if self.low >= 0 else scaled)


def _relative(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b)) if a != b else 0.0


def clean_parameters(raw: Any) -> list[dict[str, Any]]:
    """The charter's parameter table: name, unit, min and max. Rows that make no sense are dropped."""
    out: list[dict[str, Any]] = []
    for row in raw if isinstance(raw, list) else []:
        if not isinstance(row, Mapping):
            continue
        name, suffix = split_unit(str(row.get("name") or ""))
        unit = str(row.get("unit") or suffix).strip()
        unit = "" if unit.lower() in ("-", "1", "none", "dimensionless") else unit
        try:
            low, high = float(row["min"]), float(row["max"])
            to_base(low, unit), to_base(high, unit)
        except (KeyError, TypeError, ValueError):
            continue
        if name and low < high and name not in {p["name"] for p in out}:
            out.append({"name": name, "unit": unit, "min": low, "max": high})
    return out[:MAX_ENTRIES]


def bounds_of(charter: Mapping[str, Any]) -> dict[str, Bound]:
    out = {}
    for row in charter.get("parameters") or []:
        low, unit = to_base(row["min"], row["unit"])
        high, _ = to_base(row["max"], row["unit"])
        out[row["name"]] = Bound(min(low, high), max(low, high), unit, row["unit"])
    return out


def clean_run(raw: Any) -> dict[str, Any] | None:
    """The configuration a test states, bounded in size; None when it states none."""
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, Any] = {}
    for key in ("solver", "mesh_level"):
        text = re.sub(r"\s+", " ", str(raw.get(key) or "")).strip()[:120]
        if text:
            out[key] = text
    for key in ("params", "boundary_conditions"):
        flat = dict(list(_flat(raw.get(key)).items())[:MAX_ENTRIES])
        if flat:
            out[key] = flat
    if not out.get("params") and not out.get("boundary_conditions"):
        return None  # nothing physical is stated
    if raw.get("method_changed") is True:
        out["method_changed"] = True
    return out


def _flat(value: Any, path: str = "", depth: int = 0) -> dict[str, Any]:
    if isinstance(value, Mapping) and set(value) != {"value", "unit"} and depth < 5:
        rows = [(f"{path}.{k}" if path else str(k), v) for k, v in value.items()]
    elif isinstance(value, (list, tuple)) and depth < 5:
        rows = [(f"{path}.{i}" if path else str(i), v) for i, v in enumerate(value)]
    else:
        plain = value if isinstance(value, (int, float, bool)) else (
            f"{value['value']} {value['unit']}" if isinstance(value, Mapping) else str(value)[:200])
        return {path[:120]: plain} if path and value is not None else {}
    out: dict[str, Any] = {}
    for name, item in rows:
        out.update(_flat(item, name, depth + 1))
    return out


@dataclass(frozen=True)
class CanonicalRun:
    """One configuration in SI base units. `comparable` is False for a test that states none: such a test is known by
    its text alone and has no neighbours."""

    engine: str
    solver: str
    mesh_level: str
    numbers: Mapping[str, tuple[float, str]] = field(default_factory=dict)
    words: Mapping[str, str] = field(default_factory=dict)
    comparable: bool = True

    @property
    def payload(self) -> dict[str, Any]:
        def part(prefix: str) -> dict[str, str]:
            rows = {k[len(prefix):]: quantise(*v) for k, v in self.numbers.items() if k.startswith(prefix)}
            rows.update({k[len(prefix):]: v for k, v in self.words.items() if k.startswith(prefix)})
            return dict(sorted(rows.items()))

        return {"engine": self.engine, "model_or_solver": self.solver, "params_si_quantized": part("p:"),
                "boundary_conditions_si_quantized": part("b:"), "mesh_level": self.mesh_level}

    @property
    def key(self) -> str:
        text = json.dumps(self.payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()

    @property
    def method(self) -> tuple[str, str]:
        return self.solver, self.mesh_level

    def shown(self) -> dict[str, str]:
        """The parameters for a reader: {"spacing": "0.0042 m"}."""
        rows = {k[2:]: f"{v:.6g}" + (f" {u}" if u else "") for k, (v, u) in self.numbers.items()}
        rows.update({k[2:]: v for k, v in self.words.items()})
        return dict(sorted(rows.items()))

    def to_json(self) -> dict[str, Any]:
        return {"engine": self.engine, "solver": self.solver, "mesh_level": self.mesh_level,
                "numbers": {k: [v, u] for k, (v, u) in sorted(self.numbers.items())}, "words": dict(sorted(self.words.items())),
                "comparable": self.comparable, "hash": self.key}

    @classmethod
    def from_json(cls, raw: Any) -> CanonicalRun | None:
        try:
            return cls(str(raw["engine"]), str(raw["solver"]), str(raw["mesh_level"]),
                       {str(k): (float(v[0]), str(v[1])) for k, v in raw["numbers"].items()},
                       {str(k): str(v) for k, v in raw["words"].items()}, raw.get("comparable") is not False)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            return None


def canonical(engine: str, solver: Any, params: Mapping[str, Any], conditions: Mapping[str, Any], mesh_level: Any,
              bounds: Mapping[str, Bound] | None = None) -> CanonicalRun:
    """A configuration in SI base units with normal names and words."""
    numbers: dict[str, tuple[float, str]] = {}
    words: dict[str, str] = {}
    for prefix, group in (("p:", params), ("b:", conditions)):
        flat = _flat(group)
        split = {name: split_unit(name) for name in flat}
        taken = [base for base, _ in split.values()]
        for name, value in flat.items():
            base, unit = split[name]
            if taken.count(base) > 1:  # "T_s" and "T_m" are two parameters, not one in two units
                base, unit = _snake(name), ""
            bound = (bounds or {}).get(base)
            read = _read(value, unit or (bound.source_unit if bound else ""))
            if isinstance(read, str):
                words[prefix + base] = read
            else:
                numbers[prefix + base] = read
    return CanonicalRun(_word(engine), _word(solver), _word(mesh_level), numbers, words)


def _word(value: Any) -> str:
    return re.sub(r"[\s_-]+", " ", str(value or "")).strip().casefold()[:200]


def run_of_test(test: Mapping[str, Any], charter: Mapping[str, Any] | None = None) -> CanonicalRun:
    """The configuration of a research test. The engine follows from the kind of the test, never from what the planner
    says it is. A test that states no configuration is known by its text."""
    kind = str(test.get("kind") or "compute")
    engine = {"continuum": _ENGINES.get(str(test.get("study")), "continuum"), "prove": "lean",
              "literature": "literature"}.get(kind, "python")
    # Mesh independence needs a refinement study, so a single converged mesh does not answer it.
    seal = str(test.get("seal") or "") if kind == "continuum" else ""
    run = test.get("run") or {}
    if run:
        return canonical(engine, run.get("solver"), run.get("params") or {}, run.get("boundary_conditions") or {},
                         f"{run.get('mesh_level') or ''} {seal}".strip(), bounds_of(charter or {}))
    text = {f"p:{k}": _word(test.get(k)) if k != "objective" else re.sub(r"\s+", " ", str(test.get(k) or "")).strip().casefold()
            for k in ("objective", "acceptance")}
    return CanonicalRun(engine, _word(test.get("method")), seal, {}, text, comparable=False)


# What says how a solver study is solved, not what is studied.
_METHOD_PATHS = ("mesh.element_size", "mesh.order", "mesh.limits", "refinement", "residual_tolerance", "balance_tolerance",
                 "max_iterations", "interference_tolerance")


def run_of_spec(kind: str, spec: Mapping[str, Any], seal: str) -> CanonicalRun:
    """The configuration of a solver study, read from its typed spec: what is about to be launched, whatever the test
    that led to it said."""
    flat = {k: v for k, v in _flat(spec).items() if v != "None"}
    method = {k: v for k, v in flat.items() if k.startswith(_METHOD_PATHS)}
    problem = {k: v for k, v in flat.items() if k not in method}
    levels = canonical("", "", method, {}, "").shown()
    solver = "spec " + str((spec.get("turbulence") or {}).get("model", "") if isinstance(spec.get("turbulence"), Mapping) else "")
    conditions = {k: v for k, v in problem.items() if k.startswith("conditions")}
    return canonical(_ENGINES.get(kind, kind) + " spec", solver, {k: v for k, v in problem.items() if k not in conditions},
                     conditions, f"{seal} " + "; ".join(f"{k}={v}" for k, v in levels.items()))


# =============================================================================
# The registry


@dataclass(frozen=True)
class RunRecord:
    run: CanonicalRun
    finding_id: str
    test_id: str
    outcome: Outcome
    detail: str = ""
    artifact_ref: str = ""
    reported: frozenset[str] = frozenset()
    answers: Callable[[Mapping[str, Any]], bool] = lambda test: True


@dataclass(frozen=True)
class Duplicate:
    """The earlier run that answers a new test."""

    record: RunRecord
    distance: float
    exact: bool

    @property
    def message(self) -> str:
        r = self.record
        how = "the same configuration as" if self.exact else f"within {self.distance:.2g} of the configuration of"
        end = {"verified": "which passed", "disputed": "which is disputed"}.get(r.outcome, "which failed")
        text = f"{how} {r.finding_id} ({r.test_id}), {end}" + (f": {r.detail}" if r.outcome == "failed" and r.detail else "")
        return text[:400] + (f" [{r.artifact_ref}]" if r.artifact_ref else "")


def distance(a: CanonicalRun, b: CanonicalRun, bounds: Mapping[str, Bound]) -> float:
    """The largest scaled difference between two configurations; infinite when they cannot be compared."""
    if not (a.comparable and b.comparable) or a.engine != b.engine or a.words != b.words or set(a.numbers) != set(b.numbers):
        return math.inf
    worst = 0.0
    for name, (x, unit) in a.numbers.items():
        y, other = b.numbers[name]
        if unit != other:
            return math.inf
        bound = bounds.get(name[2:])
        if bound is not None and bound.unit == unit:
            worst = max(worst, bound.distance(x, y))
        elif not unit and x.is_integer() and y.is_integer():
            worst = max(worst, 0.0 if x == y else math.inf)  # a count: 837,799 and 837,800 are two problems
        else:
            worst = max(worst, _relative(x, y))
    return worst


class ParamRegistry:
    def __init__(self, records: Iterable[RunRecord] = (), *, bounds: Mapping[str, Bound] | None = None,
                 epsilon: float = EPSILON) -> None:
        self.records = list(records)
        self.bounds = dict(bounds or {})
        self.epsilon = epsilon

    def check(self, run: CanonicalRun, test: Mapping[str, Any] | None = None, *, method_changed: bool = False) -> Duplicate | None:
        """The earlier run that makes this one unnecessary, or None. Runs of the same test do not count: a retry is a
        decision already taken."""
        asked = test or {}
        near: list[Duplicate] = []
        for record in self.records:
            if asked.get("id") and record.test_id == asked["id"]:
                continue
            if record.outcome == "verified" and not record.answers(asked):
                continue
            if record.run.key == run.key:
                return Duplicate(record, 0.0, True)
            gap = distance(run, record.run, self.bounds)
            if gap < self.epsilon * (1 - 1e-9) and not (method_changed and record.run.method != run.method):
                near.append(Duplicate(record, gap, False))
        return min(near, key=lambda d: d.distance, default=None)

    @classmethod
    def from_campaign(cls, campaign: Mapping[str, Any], *, epsilon: float = EPSILON,
                      ref: Callable[[Mapping[str, Any]], str] = lambda finding: "") -> ParamRegistry:
        """Every configuration the ledger has an answer for."""
        charter = campaign.get("charter") or {}
        tests = {t["id"]: t for t in charter.get("tests") or []}
        last: dict[str, Mapping[str, Any]] = {}
        records: list[RunRecord] = []
        for finding in campaign.get("ledger") or []:
            if finding.get("status") in _SAID_NOTHING or says_nothing(finding):
                continue
            last[str(finding.get("test_id"))] = finding
            records += _study_records(finding, tests.get(str(finding.get("test_id"))) or {}, ref(finding))
        for test_id, finding in last.items():
            test = tests.get(test_id)
            outcome = _OUTCOMES.get(str(finding.get("status")))
            # A failed attempt is final only when the test is given up: until then it is tried again.
            if test is None or outcome is None or (outcome == "failed" and test.get("status") != "blocked"):
                continue
            run = CanonicalRun.from_json(finding.get("config")) or run_of_test(test, charter)
            records.append(RunRecord(run, str(finding["id"]), test_id, outcome, _why(finding), ref(finding),
                                     _reported(finding, test), _answers(finding, test)))
        return cls(records, bounds=bounds_of(charter), epsilon=epsilon)


@dataclass
class _Claim:
    runs: list[CanonicalRun] = field(default_factory=list)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    waiting: bool = False


class RunClaims:
    """The guard in front of every run of one project. Tests run in parallel, so a configuration that is being run right
    now counts too: the second test waits for the first and takes its result."""

    def __init__(self, known: Callable[[], ParamRegistry]) -> None:
        self._known = known
        self._held: dict[str, _Claim] = {}

    async def claim(self, test: Mapping[str, Any], run: CanonicalRun) -> Duplicate | None:
        """None when the test may run this configuration (it then holds it until `release`), else the earlier run."""
        mine = self._held.setdefault(str(test["id"]), _Claim())
        changed = bool((test.get("run") or {}).get("method_changed"))
        while True:
            registry = self._known()
            hit = registry.check(run, test, method_changed=changed)
            if hit is not None:
                return hit
            running = [RunRecord(r, "", tid, "disputed") for tid, c in self._held.items() if not c.waiting for r in c.runs]
            twin = ParamRegistry(running, bounds=registry.bounds, epsilon=registry.epsilon).check(run, test, method_changed=changed)
            if twin is None:
                mine.runs.append(run)
                return None
            # A test that itself waits is not waited for, so two tests cannot hold each other up.
            mine.waiting = True
            try:
                await self._held[twin.record.test_id].done.wait()
            finally:
                mine.waiting = False

    def release(self, test_id: str) -> None:
        claim = self._held.pop(test_id, None)
        if claim is not None:
            claim.done.set()


_OUTCOMES = {"passed": "verified", "refuted": "verified", "disputed": "disputed", "failed": "failed"}


def says_nothing(finding: Mapping[str, Any]) -> bool:
    """A failure of the service or the computer, not of the configuration."""
    from .outage import is_provider_outage

    return is_provider_outage(finding.get("error")) or (finding.get("physics") or {}).get("status") == "solver_unavailable"


def _why(finding: Mapping[str, Any]) -> str:
    return re.sub(r"\s+", " ", str(finding.get("error") or "")).strip()[:240]


def _reported(finding: Mapping[str, Any], test: Mapping[str, Any]) -> frozenset[str]:
    names = [q.get("name") for q in finding.get("quantities") or []] + list(test.get("quantities") or [])
    return frozenset(split_unit(str(n))[0] for n in names if n)


def _answers(finding: Mapping[str, Any], test: Mapping[str, Any]) -> Callable[[Mapping[str, Any]], bool]:
    """Whether a passed run answers a later test: it reported what that test asks for, and was verified at the level
    that test needs, or tried to be (trying the same again would end the same way)."""
    from .ledger import meets

    reported = _reported(finding, test)

    def answers(asked: Mapping[str, Any]) -> bool:
        wanted = {split_unit(str(q))[0] for q in asked.get("quantities") or []}
        # A solver study reports what its spec says, whatever names a test uses for it.
        known = not wanted or not reported or wanted <= reported or finding.get("kind") == "continuum"
        level = asked.get("tier")
        return known and (not level or meets(finding.get("tier"), level) or meets(test.get("tier"), level))

    return answers


def _study_records(finding: Mapping[str, Any], test: Mapping[str, Any], ref: str) -> list[RunRecord]:
    """The solver runs inside one finding, each with the spec it launched."""
    out = []
    for row in finding.get("studies") or []:
        run = CanonicalRun.from_json(row.get("config"))
        outcome = _OUTCOMES.get(str(row.get("status")))
        if run is not None and outcome is not None:
            out.append(RunRecord(run, str(finding["id"]), str(finding.get("test_id")), outcome, str(row.get("reason") or "")[:240], ref))
    return out


__all__ = ["EPSILON", "Bound", "CanonicalRun", "Duplicate", "ParamRegistry", "RunClaims", "RunRecord", "bounds_of", "canonical",
           "clean_parameters", "clean_run", "distance", "is_unit", "quantise", "run_of_spec", "run_of_test", "split_unit",
           "to_base"]
