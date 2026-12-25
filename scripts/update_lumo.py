"""Copy the Lumo Admission Gate from a checkout of https://github.com/AtlasRoX/Lumo-GATE into tribos/agents/lumo.

    python scripts/update_lumo.py ../Lumo-GATE
"""

import hashlib
import sys
from pathlib import Path

if __name__ == "__main__":
    source, target = Path(sys.argv[1]) / "lumo_gate", Path(__file__).resolve().parents[1] / "tribos" / "agents" / "lumo"
    files = {p.name: p.read_bytes().replace(b"\r\n", b"\n") for p in sorted(source.glob("*.py"))}
    if "admission.py" not in files:
        sys.exit(f"no Lumo package in {source}")
    target.mkdir(exist_ok=True)
    for old in target.glob("*.py"):
        if old.name not in files:
            old.unlink()
    for name, data in files.items():
        (target / name).write_bytes(data)
    (target / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(d).hexdigest()} {n}\n" for n, d in files.items()), encoding="utf-8", newline="\n")
    print(f"copied {len(files)} files to {target}")
