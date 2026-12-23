"""From a task in words to a verified study: a model writes the spec, code checks and runs it, and the model corrects it.

The loop is that of Foam-Agent: run, read what failed, change as little as possible, run again. Two rules keep it honest.
The statement of the problem (loads, materials, requirements, tolerances; `studies.FIXED`) is settled by the first run and
cannot be corrected afterwards, and neither can the shape once it was found valid in a stress or flow study. So a failed
gate can be met by a better mesh or a repaired part, never by an easier problem. And every change is recorded.

The model only sees the compact outline of a run, never its files or logs.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import ValidationError

from .models import ContinuumResult, Spec
from .runner import SolverRunner
from .studies import (
    FIXED,
    FULL_SEAL,
    StudyKind,
    changes,
    compact,
    holds,
    moved_goalposts,
    outline,
    parse_spec,
    run_study,
    spec_card,
    spec_problems,
)

MAX_RUNS = 3
_MAX_REPLIES = 8

SYSTEM = """You are a simulation engineer. You describe one study as a typed JSON spec; programs build, mesh, solve and check it. You never write scripts, solver decks or netlists.

Reply with ONE JSON object: {{"spec": {{...}}, "assumptions": ["each value or simplification the task does not state"]}}
or, when the study cannot represent the task, {{"cannot": "the reason in one sentence"}}. Say so rather than simulate something else.

The study is "{kind}": {about}

The grammar of the spec ("?" marks a field that may be left out):
{card}

Rules:
- Take every number from the task and write it with its unit. What the task does not state is an assumption: list it.
- Use named `parameters` for the main dimensions and formulas for the rest, so that the part still builds when one of them changes by 5%.
- Reply with the JSON object only."""

ABOUT: dict[StudyKind, str] = {
    "geometry": "a part or an assembly built from features, checked for a closed solid, collisions, clearances and simple "
                "manufacturing rules.",
    "structural": "linear static stress in one part: small displacements, linear elastic, no contact, no buckling, no "
                  "plasticity. Every patch needs a condition, and the supports must hold the part in x, y and z. Start with "
                  "an element_size near a quarter of the thickness that carries the load. The peak stress at an ideally "
                  "rigid support or a sharp inner corner is infinite and never converges: put a fillet there if the part "
                  "has one, or ask for max_von_mises_away_from_supports with a support_distance.",
    "circuit": "an analog circuit simulated in ngspice. It passes only when every requirement holds, so state one for each "
               "thing the task asks the circuit to do. Every node needs two connections, and one node is ground (\"0\").",
    "flow": "steady incompressible flow with constant properties. The geometry is the volume the fluid fills, not the solid "
            "around it. Faces without a patch are adiabatic walls. State a turbulence model when the Reynolds number is "
            "above the transition (about 2300 in a pipe); temperature is solved in laminar flow only.",
}


class SpecModel(Protocol):
    async def json(self, system: str, user: str, *, effort: str = "medium", max_tokens: int = 32000) -> Any: ...


@dataclass
class Settled:
    """The last run of the loop, whether it earned the seal asked for, and everything that was tried."""

    kind: StudyKind
    seal: str
    record: dict[str, Any] | None = None
    passed: bool = False
    error: str = ""
    assumptions: list[str] = field(default_factory=list)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    already_run: bool = False  # the guard refused the last spec; nothing was launched for it

    @property
    def unavailable(self) -> bool:
        return self.record is not None and self.record["status"] == "solver_unavailable"


_CUES: tuple[tuple[StudyKind, str], ...] = (
    ("circuit", r"circuit|netlist|spice|amplifier|transistor|mosfet|op-?amp|resistor|capacitor|filter|voltage|oscillator"),
    ("flow", r"\bflow|fluid|cfd|navier|pressure drop|laminar|turbul|duct|pipe|velocity|heat sink|cooling channel"),
    ("structural", r"stress|strain|\bfea\b|finite element|deflection|load|force|stiffness|safety factor|von mises|yield"),
)


def study_of(text: str) -> StudyKind:
    """The study a task in words is about, when nothing says so."""
    return next((kind for kind, cues in _CUES if re.search(cues, text, re.IGNORECASE)), "geometry")


async def settle(
    model: SpecModel,
    kind: StudyKind,
    task: str,
    *,
    seal: str | None = None,
    runner: SolverRunner | None = None,
    runs: int = MAX_RUNS,
    effort: str = "medium",
    title: str = "",
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    guard: Callable[[Spec], Awaitable[str | None]] | None = None,
) -> Settled:
    """Run a study until it earns `seal`, at most `runs` times. `guard` sees each spec just before the solver starts;
    when it returns a reason, the solver does not start."""
    done = Settled(kind, seal or FULL_SEAL[kind])
    system = SYSTEM.format(kind=kind, about=ABOUT[kind], card=spec_card(kind))
    previous: Spec | None = None
    ask = f"The task:\n{task}"
    for _ in range(_MAX_REPLIES):
        reply = await model.json(system, ask, effort=effort)
        reply = reply if isinstance(reply, dict) else {}
        if reply.get("cannot"):
            done.error = f"the study cannot represent this task: {str(reply['cannot'])[:400]}"
            return done
        spec, faults = _read(kind, reply, previous, done.record)
        if spec is None:
            done.attempts.append({"run_id": None, "status": "refused", "reason": "; ".join(faults)[:600], "changes": []})
            ask = _correct(task, reply.get("spec"), "This spec was not run:\n- " + "\n- ".join(faults))
            continue
        changed = changes(previous, spec) if previous is not None else []
        if previous is not None and not changed:
            done.error = "the corrected spec is the same as the one that failed"
            return done
        done.assumptions = [str(a)[:300] for a in reply.get("assumptions") or [] if str(a).strip()][:20] or done.assumptions
        refusal = await guard(spec) if guard is not None else None
        if refusal:
            done.error, done.passed, done.already_run = refusal, False, True
            return done
        if on_progress is not None:
            await on_progress(f"{kind} study, run {_runs(done) + 1}")
        result: ContinuumResult = await asyncio.to_thread(run_study, kind, spec, runner, title=title)
        done.record = compact(result)
        done.passed, reason = holds(done.record, done.seal)
        done.attempts.append({"run_id": result.run_id, "status": result.status, "reason": reason, "changes": changed[:20]})
        done.error = "" if done.passed else result.message or reason
        if done.passed or done.unavailable or _runs(done) >= runs:
            return done
        previous = spec
        ask = _correct(task, reply.get("spec"), f"It ran, and this came out:\n{outline(done.record)}\n{done.error}\n\n"
                       f"These parts state the problem and are fixed now: {', '.join(_fixed(kind, done.record))}.")
    done.error = f"no usable spec was written: {done.attempts[-1]['reason']}"
    return done


def _runs(done: Settled) -> int:
    return sum(a["run_id"] is not None for a in done.attempts)


def _fixed(kind: StudyKind, record: dict[str, Any] | None) -> list[str]:
    locked = kind in ("structural", "flow") and record is not None and "geometry_valid" in (record.get("seals") or [])
    return [*(["geometry"] if locked else []), *FIXED[kind]]


def _read(
    kind: StudyKind, reply: dict[str, Any], previous: Spec | None, record: dict[str, Any] | None
) -> tuple[Spec | None, list[str]]:
    """The spec of a reply, or why it is not used."""
    try:
        spec = parse_spec(kind, reply.get("spec"))
    except ValidationError as exc:
        return None, spec_problems(exc)
    if previous is None:
        return spec, []
    moved = moved_goalposts(kind, previous, spec)
    if "geometry" in _fixed(kind, record) and changes(_shape(previous), _shape(spec)):
        moved.append("geometry (the shape was found valid; changing it would answer a different question)")
    return (None, [f"it changes what the problem states: {m}" for m in moved]) if moved else (spec, [])


def _shape(spec: Spec) -> Spec:
    shape = getattr(spec, "geometry", spec)
    return shape if isinstance(shape, Spec) else spec


def _correct(task: str, spec: Any, what: str) -> str:
    return (f"The task:\n{task}\n\nYour last spec:\n{json.dumps(spec, ensure_ascii=False)[:20000]}\n\n{what}\n\n"
            "Correct the spec with the smallest change that removes the cause, and reply with the whole object again. If the "
            'cause cannot be removed that way, reply {"cannot": "the reason"}.')


__all__ = ["ABOUT", "MAX_RUNS", "Settled", "SpecModel", "settle", "study_of"]
