"""
Put an entry folder for the PLE kit together from this checkout.

    python -m tribos.eval.ple.entry ../tribos-ple --kit ../ple

The folder holds serve.py, submission.yaml, the kit's taskbridge.py, the pinned requirements and the Tribos sources the
server needs. It becomes a Git repository of its own, which the kit requires. No key goes into it. Run the command again
after a change to Tribos: it replaces what it wrote and leaves `artifacts/` and anything else in the folder alone.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MARKER = ".tribos-entry"  # says that the folder was made by this command and may be written again
# What the server imports, at the versions of pyproject.toml. Torch and the other heavy packages stay out: the model runs
# elsewhere, and the bundle may have 2 GB.
PACKAGES = (
    "beautifulsoup4", "CoolProp", "cvxpy", "h5py", "httpx", "langchain-core", "langchain-openai", "mpmath", "networkx", "numpy",
    "openai", "openpyxl", "pandas", "pint", "pydantic", "pypdf", "python-docx", "python-dotenv", "python-flint", "PyYAML",
    "requests", "scikit-fem", "scipy", "sympy", "tabulate",
)
EXTRA = ("lxml", "pillow", "pypdfium2", "websockets")  # not named in pyproject.toml
LEFT_OUT = re.compile(r"^tribos/(?:evals/|eval/ablation/|evolve/(?!__init__\.py$|config\.py$|harness_config\.yaml$))")
MODEL = "openai-compatible/nvidia/nemotron-3.5-super-vl-120b-a12b"
BASE_URL = "https://integrate.api.nvidia.com/v1"

SERVE = '''"""Tribos on the PLE kit. Made by `python -m tribos.eval.ple.entry`; change it there."""

from tribos.eval.ple.serve import main

if __name__ == "__main__":
    main()
'''


def requirements() -> list[str]:
    declared = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    pins = {re.split(r"[=<>\[ ]", line, maxsplit=1)[0].lower(): line for line in declared}
    return [*(pins[name.lower()] for name in PACKAGES), *EXTRA]


def constraints() -> list[str]:
    """Every version of uv.lock. Without them the packages behind the named ones came in versions nobody has tested."""
    locked = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    return [f"{p['name']}=={p['version']}" for p in locked if "registry" in p.get("source", {})]


def submission(model_api: str, base_url: str) -> str:
    lines = ["name: tribos", f"model_api: {model_api}"]
    if model_api.startswith("openai-compatible/"):
        lines.append(f"model_base_url: {base_url}")
    return "\n".join([
        *lines,
        "install: >-",
        "  uv venv --python 3.12 /opt/harness/venv",
        "  && uv pip install --python /opt/harness/venv/bin/python -r {src}/requirements.txt -c {src}/constraints.txt",
        "  && /opt/harness/venv/bin/python -m compileall -q {src}/tribos",
        "serve: /opt/harness/venv/bin/python {src}/serve.py",
        "env:",
        '  PLE_COMPACT_AT_TOKENS: "100000"',
        '  PLE_MAX_OUTPUT_TOKENS: "16000"',
        '  PLE_REVIEWS: "2"',
        ""])


def sources() -> list[str]:
    """The tracked and new files of the package; what Git ignores (caches, keys, data) never gets in."""
    listed = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "--", "tribos"], cwd=ROOT, check=True,  # noqa: S603, S607
                            capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
    return [p for p in listed if not LEFT_OUT.match(p) and (ROOT / p).is_file()]


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")  # CRLF breaks the kit's shell


def build(target: Path, kit: Path, model_api: str = MODEL, base_url: str = BASE_URL) -> int:
    """Write the entry; the number of Tribos files in it."""
    bridge = kit / "sample_submissions" / "taskbridge.py"
    if not bridge.is_file():
        raise SystemExit(f"{kit} is not a clone of github.com/google-research/ple: {bridge} is missing")
    if target.resolve() == ROOT or ROOT in target.resolve().parents:
        raise SystemExit("Choose a folder outside this repository: the entry is a Git repository of its own")
    if target.exists() and any(target.iterdir()) and not (target / MARKER).is_file():
        raise SystemExit(f"{target} is not empty and was not made by this command")
    target.mkdir(parents=True, exist_ok=True)
    _write(target / MARKER, "Made by python -m tribos.eval.ple.entry\n")
    if (target / "tribos").exists():
        shutil.rmtree(target / "tribos")
    files = sources()
    for name in files:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target / name)
    shutil.copyfile(bridge, target / "taskbridge.py")
    _write(target / "serve.py", SERVE)
    _write(target / "requirements.txt", "\n".join(requirements()) + "\n")
    _write(target / "constraints.txt", "\n".join(constraints()) + "\n")
    _write(target / "submission.yaml", submission(model_api, base_url))
    _write(target / ".gitignore", "__pycache__/\n*.env\n")
    _write(target / ".gitattributes", "* -text\n")
    if not (target / ".git").exists():
        subprocess.run(["git", "init", "-q", str(target)], check=True)  # noqa: S603, S607
    return len(files)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tribos.eval.ple.entry", description=(__doc__ or "").strip().splitlines()[0])
    p.add_argument("target", type=Path, help="folder of the entry, outside this repository")
    p.add_argument("--kit", type=Path, required=True, help="a clone of github.com/google-research/ple")
    p.add_argument("--model-api", default=MODEL, help="as in the kit's docs/models.md; default %(default)s")
    p.add_argument("--model-base-url", default=BASE_URL, help="for an openai-compatible model; default %(default)s")
    args = p.parse_args(argv)
    count = build(args.target, args.kit, args.model_api, args.model_base_url)
    print(f"{args.target}: {count} Tribos files. Commit them there, then run the kit's `python -m kit check` on the folder.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
