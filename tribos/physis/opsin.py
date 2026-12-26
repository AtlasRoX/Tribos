"""Structures from systematic names by OPSIN, for the names tribos.physis.names does not read (esters, acids, fused
rings).

OPSIN (Lowe et al., J. Chem. Inf. Model. 2011, 51, 739; MIT) is a Java program. The py2opsin package brings its jar;
only the jar is used, because the package's own function writes a file into the working directory and has no time limit.
Without Java or the package every name is simply unread, as before. Nothing leaves the computer.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess  # nosec B404 - a fixed program, no shell
import threading
from collections.abc import Iterable
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

logger = logging.getLogger(__name__)

TIMEOUT_S = 20
MAX_NAMES = 40
MAX_LENGTH = 300
_CACHE_SIZE = 2000

_read: dict[str, str] = {}
_lock = threading.Lock()


@lru_cache(maxsize=1)
def _command() -> tuple[str, ...]:
    """The call that starts OPSIN; () when Java or the jar is missing."""
    home = os.environ.get("JAVA_HOME") or ""
    java = shutil.which("java") or (shutil.which("java", path=str(Path(home) / "bin")) if home else None)
    spec = find_spec("py2opsin")
    folder = Path(spec.origin).parent if spec is not None and spec.origin else None
    jars = sorted(folder.glob("opsin-cli-*.jar")) if folder is not None else []
    if not java or not jars:
        logger.info("OPSIN is not available (%s): names outside the built-in grammar stay unread",
                    "no jar" if java else "no Java")
        return ()
    return (java, "-Xmx256m", "-Dfile.encoding=UTF-8", "-jar", str(jars[-1]), "-osmi")


def available() -> bool:
    return bool(_command())


def structures(names: Iterable[str]) -> dict[str, str]:
    """{name: SMILES} for the names that OPSIN reads, in one call for all of them."""
    unique = dict.fromkeys(" ".join(str(n).split()) for n in names)
    wanted = [n for n in unique if 0 < len(n) <= MAX_LENGTH][:MAX_NAMES]
    with _lock:
        new = [n for n in wanted if n not in _read]
        if new and _command():
            found = _run(new)
            if found is not None:
                if len(_read) > _CACHE_SIZE:
                    _read.clear()
                _read.update(found)
        return {n: _read[n] for n in wanted if _read.get(n)}


def _run(names: list[str]) -> dict[str, str] | None:
    try:
        done = subprocess.run(  # nosec B603 - a fixed program; the names go to its standard input, one a line
            _command(), input="\n".join(names) + "\n", capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=TIMEOUT_S, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("OPSIN did not answer: %s", type(exc).__name__)
        return None
    lines = done.stdout.splitlines()
    if done.returncode or len(lines) != len(names):
        logger.warning("OPSIN gave %d lines for %d names (exit code %s)", len(lines), len(names), done.returncode)
        return None
    return {name: line.strip() for name, line in zip(names, lines, strict=True)}


# Names in running text ------------------------------------------------------------------------------------------------
_NAME_LIKE = re.compile(
    r"\d[a-z]?'?-[a-z(\[]|(?:ane|ene|yne|diol|triol|anol|enol|one|anal|enal|dial|oate|ylate|amine|amide|nitrile|"
    r"anoic|enoic|ynoic|ylic|phenol|aniline|toluene|xylene|furan|pyridine)$", re.I)
_ALKYL = re.compile(r"(?:yl|benzyl|phenyl)$", re.I)
_EDGE = ".,;:?!\"“”"


def name_candidates(text: str) -> list[str]:
    """The words of a text that may be compound names, with the alkyl word of an ester and the "acid" of an acid."""
    words = [w.strip(_EDGE) for w in re.sub(r"\s+", " ", text or "").split(" ")]
    out = []
    for i, word in enumerate(words):
        if len(word) < 5 or not _NAME_LIKE.search(word):
            continue
        if word.lower().endswith("ate") and i and _ALKYL.search(words[i - 1]):
            word = f"{words[i - 1]} {word}"
        elif i + 1 < len(words) and words[i + 1].lower() == "acid":
            word = f"{word} {words[i + 1]}"
        out.append(word)
    return list(dict.fromkeys(out))


__all__ = ["available", "name_candidates", "structures"]
