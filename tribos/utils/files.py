"""Replacing a file that another thread or program may be reading."""

from __future__ import annotations

import os
import time

_ATTEMPTS = 40
_PAUSE_S = 0.025


def replace_file(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
    """os.replace, which on Windows is refused for as long as anybody has the target open.

    Readers and virus scanners hold a file for milliseconds, so the replacement is tried again for up to a second. When
    it still fails, the error is raised and the source stays where it is, as with os.replace.
    """
    for _ in range(_ATTEMPTS - 1):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != "nt":
                raise
            time.sleep(_PAUSE_S)
    os.replace(source, target)


__all__ = ["replace_file"]
