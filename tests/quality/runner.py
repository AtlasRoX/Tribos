"""The fixed test set for answer quality: what the checks and the reading of questions get right, as counts.

It needs no model and no network. Three groups, each with its data file in tests/quality/data:

- pairs     (pairs.json): one statement written rightly and slightly wrongly. A right one that is judged false is a false
            alarm, a wrong one that nothing objects to is missed.
- answers   (answers.json): whole answers of recorded runs on the twelve engineering questions of questions.json, all with
            right values, and the same answers with one final value changed by a tenth.
- reading   (reading.json): mathematical questions with their reviewed answers, solved by the pattern reader and the engine
            alone. "wrong" counts what is shown as verified and is not the right answer.

`python tests/quality/runner.py [group ...]` prints the counts beside the stored ones, `--store` stores them. The stored
counts (baseline.json) may only be replaced by better ones, see test_quality_set.py.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BASELINE = HERE / "baseline.json"
# Counts that must not grow, and counts that must not fall.
LOWER_IS_BETTER = ("missed", "false_alarms", "wrong", "crashed")
HIGHER_IS_BETTER = ("right",)


def load(name: str) -> Any:
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


def objections(text: str, question: str) -> list[str]:
    """What the two checks of an answer's mathematics call wrong."""
    from tribos.verify.math_claims import audit_answer
    from tribos.verify.units_audit import audit_units

    found = [f"{c.text}: {c.detail}" for c in audit_answer(text, question).claims if c.status == "failed"]
    return found + [str(x) for x in audit_units(text, question)["inconsistent"] if not found]


def run_pairs() -> dict[str, Any]:
    missed, alarms = {}, {}
    cases = load("pairs")
    for case in cases:
        if said := objections(case["right"], case["question"]):
            alarms[case["id"]] = said[0][:300]
        if case["wrong"] is not None and not objections(case["wrong"], case["question"]):
            missed[case["id"]] = case["wrong"][-200:]
    return {"cases": len(cases), "missed": missed, "false_alarms": alarms}


def evidence_of(case: dict[str, Any]) -> dict[str, Any]:
    """The simulations behind a recorded answer, run again: the results that its values are compared with."""
    from tribos.extensions import load_extensions
    from tribos.tools.registry import get_tool_registry

    if not case["evidence"]:
        return {}
    load_extensions()
    registry = get_tool_registry()

    async def run() -> dict[str, Any]:
        return {f"agent.engineering_loop.{n}.dynamis": await registry.execute(call["tool"], **call["args"])
                for n, call in enumerate(case["evidence"], 1)}

    results = asyncio.run(run())
    failed = [r.error for r in results.values() if not r.success]
    if failed:
        raise RuntimeError(f"{case['id']}: the recorded simulation did not run: {failed[0]}")
    return results


def run_answers() -> dict[str, Any]:
    from tribos.verify.verifier import TribosVerifier

    missed, alarms, cases, changed = {}, {}, load("answers"), 0
    for case in cases:
        evidence, question = evidence_of(case), case["question"]

        def defects(text: str) -> list[str]:
            return [d.description for d in TribosVerifier().verify_response(question, text, evidence).defects]  # noqa: B023

        for n, said in enumerate(defects(case["right"]), 1):
            alarms[f"{case['id']} {n}"] = said[:300]
        for w in case["wrong"]:
            changed += 1
            # Judged by the objections that the right answer does not raise too.
            if not set(defects(w["text"])) - set(defects(case["right"])):
                missed[f"{case['id']} ({w['part']})"] = f"{w['stated']} written as {w['changed']}"
    return {"cases": len(cases) + changed, "missed": missed, "false_alarms": alarms}


def same_answer(a: str, b: str) -> bool:
    """Whether two answers of the engine say the same, up to the form of an expression."""
    if "".join(a.split()) == "".join(b.split()):
        return True
    from sympy import simplify

    from tribos.axiom.engine import safe_parse_expr

    try:
        return bool(simplify(safe_parse_expr(a) - safe_parse_expr(b)) == 0)
    except Exception:  # noqa: BLE001 - text, a list or a relation: only equal text counts
        return False


def solve(question: str) -> tuple[str, str]:
    """(status, answer) of the mathematics agent without a model."""
    from tribos.axiom.agent import HybridPolicy, MathAgentConfig, solve_math_problem

    config = MathAgentConfig()
    try:
        out = asyncio.run(solve_math_problem(question, policy=HybridPolicy(None, config), config=config))
    except Exception as exc:  # noqa: BLE001 - a crash is one of the counts
        return "crash", f"{type(exc).__name__}: {exc}"
    answer = out.answer if isinstance(out.answer, dict) else {}
    return str(getattr(out.status, "value", out.status)), str(answer.get("text") or "")


def run_reading() -> dict[str, Any]:
    cases, right, wrong, crashed, unjudged = load("reading"), 0, {}, {}, {}
    for case in cases:
        status, answer = solve(case["question"])
        if status == "crash":
            crashed[case["question"]] = answer[:200]
        elif status != "verified":
            continue
        elif any(same_answer(answer, ref) for ref in case["answers"]):
            right += 1
        elif case["answers"] or case.get("no_answer"):
            wrong[case["question"]] = answer[:200]
        else:
            unjudged[case["question"]] = answer[:200]
    return {"cases": len(cases), "right": right, "wrong": wrong, "crashed": crashed, "unjudged": unjudged}


GROUPS = {"pairs": run_pairs, "answers": run_answers, "reading": run_reading}


def count(value: Any) -> int:
    return value if isinstance(value, int) else len(value)


def worse(group: str, now: dict[str, Any], stored: dict[str, Any]) -> list[str]:
    """What got worse against the stored counts, with the cases that are new; [] when nothing did."""
    out = []
    for key in LOWER_IS_BETTER:
        if key in now and count(now[key]) > count(stored.get(key, 0)):
            before = stored.get(key) if isinstance(stored.get(key), dict) else {}
            new = [f"{case}: {said}" for case, said in now[key].items() if case not in before]
            out.append(f"{group}: {key} {count(stored.get(key, 0))} -> {count(now[key])}; new: " + "; ".join(new)[:3000])
    for key in HIGHER_IS_BETTER:
        if key in now and count(now[key]) < count(stored.get(key, 0)):
            out.append(f"{group}: {key} {stored[key]} -> {now[key]}")
    return out


def line(group: str, result: dict[str, Any]) -> str:
    return f"{group}: " + ", ".join(f"{k} {count(v)}" for k, v in result.items())


def main(argv: list[str]) -> int:
    chosen = [a for a in argv if a in GROUPS] or list(GROUPS)
    stored = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    bad = 0
    for group in chosen:
        t0 = time.time()
        now = GROUPS[group]()
        print(line(group, now), f"({time.time() - t0:.0f} s)", flush=True)
        if group in stored:
            print("  stored " + line(group, stored[group]))
            found = worse(group, now, stored[group])
            bad += len(found)
            for text in found:
                print("  WORSE " + text)
            for key in LOWER_IS_BETTER:
                if key in now:
                    print(f"  {key}: gone {[c for c in stored[group][key] if c not in now[key]]}, "
                          f"new {[c for c in now[key] if c not in stored[group][key]]}")
        for case, answer in (now.get("unjudged") or {}).items():
            print(f"  no reference yet: {case} -> {answer}")
        if "--store" in argv:
            kept = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
            text = json.dumps({**kept, group: now}, ensure_ascii=False, indent=1, sort_keys=True)
            BASELINE.write_text(text + "\n", encoding="utf-8", newline="\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    sys.path.insert(0, str(HERE.parents[1]))
    sys.exit(main(sys.argv[1:]))
