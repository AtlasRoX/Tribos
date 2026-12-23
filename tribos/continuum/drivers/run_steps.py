"""Runs a job's programs one after another inside the isolated environment. Standard library only.

    python -I run_steps.py <input dir> <output dir> <work dir>

The input directory holds job.json and the job's files; it is only read. Everything is written in the work directory.
At the end the requested results are copied to the output directory, smallest first, as far as the budget allows, with
run.json: what each program returned, how long it took and which results are missing. The host reads run.json; it does
not trust it for anything but bookkeeping, because every verdict is worked out again from the result files.
"""

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any

NOT_FOUND = 127
TIMEOUT = 124
LOG_BYTES = 2_000_000


def digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_step(step: dict[str, Any], source: str, work: str, deadline: float) -> tuple[int, float]:
    """Run one program, its output in a log file. Returns (exit code, seconds)."""
    started = time.monotonic()
    argv = [sys.executable if a == "{python}" else a.replace("{in}", source) for a in step["argv"]]
    if shutil.which(argv[0]) is None:
        return NOT_FOUND, 0.0
    left = min(float(step.get("timeout_s") or 1e9), deadline - started)
    if left <= 0:
        return TIMEOUT, 0.0
    with open(os.path.join(work, step["log"]), "wb") as log:
        try:
            code = subprocess.run(  # nosec B603 - a fixed program list written by Tribos, no shell
                argv, cwd=os.path.join(work, step.get("cwd") or "."), stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, timeout=left, check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            code = TIMEOUT
    return code, round(time.monotonic() - started, 3)


def trim(path: str) -> None:
    """Keep the start and the end of a log that grew too long."""
    size = os.path.getsize(path)
    if size <= LOG_BYTES:
        return
    with open(path, "rb") as fh:
        head = fh.read(LOG_BYTES // 2)
        fh.seek(size - LOG_BYTES // 2)
        tail = fh.read()
    with open(path, "wb") as fh:
        fh.write(head + b"\n...(cut)...\n" + tail)


def main(source: str, out: str, work: str) -> None:
    with open(os.path.join(source, "job.json"), encoding="utf-8") as fh:
        job = json.load(fh)
    for name in job["files"]:
        target = os.path.join(work, *name.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(source, "files", *name.split("/")), target)
    deadline = time.monotonic() + float(job["timeout_s"])
    steps = []
    for step in job["steps"]:
        code, seconds = run_step(step, source, work, deadline)
        steps.append({"name": step["name"], "exit": code, "seconds": seconds})
        log = os.path.join(work, step["log"])
        if os.path.exists(log):
            trim(log)
        if code != 0 and not step.get("may_fail"):
            break
    wanted = [s["log"] for s in job["steps"]] + job["outputs"]
    found: dict[str, str] = {}
    for pattern in wanted:
        for path in glob.glob(os.path.join(work, *pattern.split("/")), recursive=True):
            # A link could point outside the work directory.
            if os.path.isfile(path) and not os.path.islink(path):
                found[os.path.relpath(path, work).replace(os.sep, "/")] = path
    left = int(job["max_output_bytes"])
    files: dict[str, dict[str, Any]] = {}
    dropped: list[str] = []
    for name, path in sorted(found.items(), key=lambda item: (os.path.getsize(item[1]), item[0])):
        size = os.path.getsize(path)
        if size > left:
            dropped.append(name)
            continue
        left -= size
        target = os.path.join(out, "files", *name.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(path, target)
        files[name] = {"bytes": size, "sha256": digest(target)}
    with open(os.path.join(out, "run.json"), "w", encoding="utf-8") as fh:
        json.dump({"steps": steps, "files": files, "dropped": dropped}, fh)


if __name__ == "__main__":
    main(*sys.argv[1:4])
