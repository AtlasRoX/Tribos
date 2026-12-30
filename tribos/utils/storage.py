"""What the stores do when a file cannot be written or is damaged.

A file that cannot be opened is never deleted and never written over: it gets a new name in the same folder, an empty one
takes its place, and `damaged_files()` says so to the user (/api/health and the page). A database that still opens stays in
place: only the query that meets the damaged part fails, and everything else in it can be read.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator

from .files import replace_file

logger = logging.getLogger(__name__)

_CHECK_TIMEOUT_S = 5.0
_DISK_FULL_WINDOWS = (39, 112)  # ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL

_lock = threading.RLock()
_set_aside: list[dict[str, str]] = []


class DamagedDatabaseError(sqlite3.DatabaseError):
    """The database could not be opened and an empty one is in its place; the message is written for the user."""


def disk_full(exc: BaseException) -> bool:
    if isinstance(exc, sqlite3.Error):
        return _code(exc) == sqlite3.SQLITE_FULL or "disk is full" in str(exc)
    return isinstance(exc, OSError) and (
        exc.errno in (errno.ENOSPC, errno.EDQUOT) or getattr(exc, "winerror", None) in _DISK_FULL_WINDOWS)


def save_problem(exc: BaseException) -> str:
    """Why something could not be saved, as the end of a sentence for the user."""
    if disk_full(exc):
        return "the disk is full"
    if isinstance(exc, PermissionError) or (isinstance(exc, sqlite3.Error)
                                            and (_code(exc) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or "locked" in str(exc))):
        return "another program is using the file"
    if is_damage(exc):
        return "the file is damaged at the place where this is kept; the rest of it may still open"
    return f"the file could not be written ({type(exc).__name__})"


def _code(exc: sqlite3.Error) -> int:
    """The primary result code (an extended code has it in its low byte); 0 when SQLite gave none."""
    return int(getattr(exc, "sqlite_errorcode", None) or 0) & 0xFF


def is_damage(exc: BaseException) -> bool:
    """Whether SQLite says that the file itself is broken. A lock or a full disk is no damage."""
    if not isinstance(exc, sqlite3.DatabaseError) or isinstance(exc, DamagedDatabaseError):
        return False
    return (_code(exc) in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)
            or "file is not a database" in str(exc) or "malformed" in str(exc))


def damaged_files() -> list[dict[str, str]]:
    """The files put aside since this process started: {"what", "file", "kept_as"} (names, not paths)."""
    with _lock:
        return [dict(entry) for entry in _set_aside]


def put_aside(path: str | os.PathLike[str], what: str) -> str:
    """Give a damaged file, and the journal files of a database, a new name; returns that name. `what` it holds is told
    to the user. Raises OSError when the file cannot be renamed, and then everything keeps its name."""
    source = os.fspath(path)
    stamp = target = f"{source}.damaged-{time.strftime('%Y%m%d-%H%M%S')}"
    number = 1
    while os.path.exists(target):
        number += 1
        target = f"{stamp}-{number}"
    moved: list[tuple[str, str]] = []
    try:
        # The journals first: one left behind would be read as part of the new, empty database.
        for ending in ("-wal", "-shm", ""):
            if os.path.exists(source + ending):
                replace_file(source + ending, target + ending)
                moved.append((source + ending, target + ending))
    except OSError:
        for old, new in moved:
            with contextlib.suppress(OSError):
                replace_file(new, old)
        raise
    logger.error("%s was damaged; it is kept as %s", source, target)
    with _lock:
        _set_aside.append({"what": what, "file": os.path.basename(source), "kept_as": os.path.basename(target)})
    return target


def damaged_text(entry: dict[str, str]) -> str:
    return (f"The file with your {entry['what']} was damaged and could not be read. Tribos kept it as {entry['kept_as']} "
            "and started a new, empty one.")


def _cannot_be_opened(path: str) -> bool:
    """Whether not even the list of tables can be read. Checked under the lock, before anything is moved: another thread
    may have replaced the file already."""
    if not os.path.isfile(path):
        return False
    try:
        with contextlib.closing(sqlite3.connect(path, timeout=_CHECK_TIMEOUT_S)) as conn:
            conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
            return False
    except sqlite3.Error as exc:
        return is_damage(exc)


@contextlib.contextmanager
def replacing_damaged(path: str | os.PathLike[str], what: str, start_again: Callable[[], None]) -> Iterator[None]:
    """Around every use of a SQLite store. When the file can no longer be opened it is put aside, `start_again` creates
    the tables of an empty one, and DamagedDatabaseError tells the caller; the next use works. A query that met a damaged
    page in a file that opens fails alone, with SQLite's error: the other rows are still there. The connection must be
    closed inside this block: Windows does not rename an open file."""
    try:
        yield
    except sqlite3.DatabaseError as exc:
        if not is_damage(exc):
            raise
        with _lock:
            if not _cannot_be_opened(os.fspath(path)):
                logger.error("A part of the file with the %s is damaged: %s", what, path)
                raise
            try:
                put_aside(path, what)
            except OSError as problem:
                logger.error("%s is damaged and could not be put aside: %s", path, problem)
                raise exc from None
            message = damaged_text(_set_aside[-1])
            start_again()
        raise DamagedDatabaseError(message) from exc


def check_database(path: str | os.PathLike[str], what: str) -> None:
    """At the start of the server: a database that cannot be opened is put aside now, so the page says so at once and the
    first use finds a new one. Never raises."""
    if not os.path.isfile(path):
        return
    with contextlib.suppress(sqlite3.Error, OSError), replacing_damaged(path, what, lambda: None):
        with contextlib.closing(sqlite3.connect(path, timeout=_CHECK_TIMEOUT_S)) as conn:
            conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()


__all__ = ["DamagedDatabaseError", "check_database", "damaged_files", "damaged_text", "disk_full", "is_damage", "put_aside",
           "replacing_damaged", "save_problem"]
