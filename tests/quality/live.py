"""Asks a running engine the twelve engineering questions and grades the listed final values. It uses the engine's model.

    python tests/quality/live.py --url http://127.0.0.1:8765 --model <name> --out <folder> [1 4 7 ...]

Each run is kept as <folder>/NN.json, so `--grade` reads them again without asking. Printed per question: values right (1 %
tolerance), seconds, model calls, and whether the run's own check called something wrong. TRIBOS_TOKEN is sent as the
bearer token when it is set.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

DATA = json.loads((Path(__file__).resolve().parent / "data" / "questions.json").read_text(encoding="utf-8"))
TOLERANCE = 0.01
_NUMBER = re.compile(r"[-+−–]?\d[\d,\s\u202f]*(?:\.\d+)?(?:\s*(?:e|E|(?:\\times|×|x)\s*10\^?\{?)\s*[-−]?\d+)?")


def values(text: str) -> list[float]:
    out = []
    for found in _NUMBER.findall(text):
        plain = re.sub(r"[,\s\u202f]", "", found.replace("−", "-").replace("–", "-"))
        try:
            out.append(float(re.sub(r"(?:\\times|×|x)10\^?\{?", "e", plain)))
        except ValueError:
            continue
    return out


def grade(question: dict[str, Any], text: str) -> dict[str, str]:
    """The parts whose listed value is not the reference, with the line that was read; {} when all are right."""
    wrong = {}
    for letter, (name, ref) in zip("abcdefgh", question["answers"].items(), strict=False):
        lines = [ln for ln in text.splitlines() if re.search(rf"\(\s*{letter}\s*\)", ln) and re.search(r"[=≈:]", ln)]
        listed = lines[-1] if lines else ""
        stated = values(re.split(r"[=≈:]", listed, maxsplit=1)[-1])[:3]
        if not any(abs(v - ref) <= TOLERANCE * abs(ref) for v in stated):
            wrong[f"({letter}) {name}"] = f"reference {ref:.5g}, listed: {listed[:120]!r}"
    return wrong


def ask(url: str, model: str, question: str) -> dict[str, Any]:
    """The result of one run (the `done` event of the stream)."""
    body = {"message": question, "thread_id": f"quality_{time.time_ns()}", "enable_web_search": False}
    if model:
        body["model"] = model
    headers = {"content-type": "application/json"}
    if token := os.getenv("TRIBOS_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"{url.rstrip('/')}/api/chat/stream", json.dumps(body).encode(), headers)
    result: dict[str, Any] = {}
    with urllib.request.urlopen(request, timeout=1500) as stream:  # noqa: S310 - the address is the caller's own engine
        for raw in stream:
            if raw.startswith(b"data:"):
                try:
                    event = json.loads(raw[5:])
                except ValueError:
                    continue
                if event.get("type") == "done":
                    result = event.get("result") or {}
    return result


def report(question: dict[str, Any], run: dict[str, Any]) -> tuple[int, int, float, int]:
    result = run["result"]
    wrong, total = grade(question, str(result.get("response") or "")), len(question["answers"])
    artifacts = result.get("execution_artifacts") or {}
    budget = (artifacts.get("agent_run") or {}).get("budget") or {}
    calls = int((budget.get("used") or {}).get("llm_calls") or 0)
    one_pass = (artifacts.get("engineering_loop") or {}).get("one_pass") or {}
    defects = [d["description"] for d in (result.get("verification_report") or {}).get("defects") or []]
    print(f"{question['id']:2} {question['field']:17} {total - len(wrong)}/{total} right, {run['seconds']:4.0f} s, {calls} model calls"
          + (f", one pass: {one_pass.get('used')} {one_pass.get('why') or ''}" if one_pass else ""))
    for name, said in wrong.items():
        print(f"     WRONG {name}: {said}")
    for said in defects:
        print(f"     the run's own check objects: {said[:200]}")
    return total - len(wrong), total, run["seconds"], calls


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--model", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--at-once", type=int, default=2)
    ap.add_argument("--grade", action="store_true", help="only read the kept runs again")
    ap.add_argument("ids", nargs="*", type=int)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    questions = [q for q in DATA["questions"] if not args.ids or q["id"] in args.ids]

    def one(q: dict[str, Any]) -> None:
        t0 = time.time()
        try:
            while True:
                try:
                    result = ask(args.url, args.model, q["question"] + DATA["ending"])
                    break
                except urllib.error.HTTPError as refused:  # the engine's own request limit: not an answer
                    if refused.code != 429 or time.time() - t0 > 600:
                        raise
                    time.sleep(15)
        except Exception as exc:  # noqa: BLE001 - the other questions go on
            result = {"response": "", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            print(q["id"], result["error"], flush=True)
        run = {"id": q["id"], "seconds": time.time() - t0, "result": result}
        (out / f"{q['id']:02}.json").write_text(json.dumps(run, ensure_ascii=False), encoding="utf-8")

    if not args.grade:
        with ThreadPoolExecutor(max(1, args.at_once)) as pool:
            list(pool.map(one, questions))
    rows = [report(q, json.loads(path.read_text(encoding="utf-8"))) for q in questions
            if (path := out / f"{q['id']:02}.json").exists()]
    print(f"== {sum(r[0] for r in rows)} of {sum(r[1] for r in rows)} values right, {sum(r[2] for r in rows):.0f} s, "
          f"{sum(r[3] for r in rows)} model calls")
    return 0 if rows and all(r[0] == r[1] for r in rows) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    sys.exit(main())
