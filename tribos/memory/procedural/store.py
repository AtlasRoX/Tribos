"""
SQLite store of procedural skills (`procedural.db`, beside the projects store).

- A version is written once. A changed procedure is a new version; the old one stays with its provenance.
- Status changes follow TRANSITIONS and each is written to the event log with its reason.
- Statistics are counted from one row per (run, skill version), so a run that reports twice is counted once.
- There is no delete for a skill. `erase_scope` removes a whole scope when its owner deletes the project.

The store does not decide who may read or review (that is `review.py`) nor what may enter (that is `admission.py`).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Generator, Sequence
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import Any, Literal

from tribos.utils.storage import DamagedDatabaseError, replacing_damaged

from .models import Provenance, ReviewStatus, Skill, SkillDraft, SkillStats, SkillStatus, SourceRef

Outcome = Literal["verified_pass", "failed"]
DB_NAME = "procedural.db"

# Quarantine is left only through a new smoke test (back to candidate); deprecated versions are history.
TRANSITIONS: dict[str, frozenset[str]] = {
    "candidate": frozenset({"verified", "quarantined", "deprecated"}),
    "verified": frozenset({"quarantined", "deprecated"}),
    "quarantined": frozenset({"candidate", "deprecated"}),
    "deprecated": frozenset(),
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS skills (
    scope TEXT NOT NULL, skill_id TEXT NOT NULL, version INTEGER NOT NULL,
    content_hash TEXT NOT NULL, content TEXT NOT NULL, provenance TEXT NOT NULL,
    status TEXT NOT NULL, status_reason TEXT NOT NULL DEFAULT '',
    review_status TEXT NOT NULL DEFAULT 'not_required', reviewed_by TEXT, review_note TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL, updated_at REAL NOT NULL,
    PRIMARY KEY (scope, skill_id, version)
);
CREATE INDEX IF NOT EXISTS skills_by_status ON skills (scope, status);
CREATE TABLE IF NOT EXISTS skill_uses (
    run_id TEXT NOT NULL, scope TEXT NOT NULL, skill_id TEXT NOT NULL, version INTEGER NOT NULL,
    retrieved_at REAL NOT NULL, outcome TEXT, detail TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, scope, skill_id, version)
);
CREATE INDEX IF NOT EXISTS skill_uses_by_skill ON skill_uses (scope, skill_id, version);
CREATE TABLE IF NOT EXISTS skill_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, scope TEXT NOT NULL, skill_id TEXT NOT NULL,
    version INTEGER, event TEXT NOT NULL, actor TEXT NOT NULL DEFAULT '', detail TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS skill_events_by_skill ON skill_events (scope, skill_id);
"""

_SELECT = """
SELECT s.*, COUNT(u.run_id) AS retrievals,
       COALESCE(SUM(u.outcome = 'verified_pass'), 0) AS verified_passes,
       COALESCE(SUM(u.outcome = 'failed'), 0) AS failed_runs
FROM skills s LEFT JOIN skill_uses u ON u.scope = s.scope AND u.skill_id = s.skill_id AND u.version = s.version
"""
_GROUP = " GROUP BY s.scope, s.skill_id, s.version"


class SkillStoreError(ValueError):
    pass


class SkillStore:
    def __init__(self, storage_dir: str | Path) -> None:
        self.path = Path(storage_dir) / DB_NAME
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with suppress(DamagedDatabaseError):  # put aside; an empty one is in its place
            self._init_db()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        with (
            replacing_damaged(self.path, "learned methods", self._init_db),
            closing(sqlite3.connect(self.path, timeout=15)) as conn,
        ):
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            with conn:
                yield conn

    @staticmethod
    def _log(
        conn: sqlite3.Connection,
        scope: str,
        skill_id: str,
        version: int | None,
        event: str,
        detail: str = "",
        actor: str = "",
    ) -> None:
        conn.execute(
            "INSERT INTO skill_events (at, scope, skill_id, version, event, actor, detail) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (time.time(), scope, skill_id, version, event, actor, detail[:600]),
        )

    @staticmethod
    def _skill(row: sqlite3.Row) -> Skill:
        return Skill(
            **json.loads(row["content"]),
            version=row["version"],
            status=row["status"],
            status_reason=row["status_reason"],
            scope=row["scope"],
            review_status=row["review_status"],
            reviewed_by=row["reviewed_by"],
            review_note=row["review_note"],
            provenance=Provenance.model_validate_json(row["provenance"]),
            stats=SkillStats(
                retrievals=row["retrievals"], verified_passes=row["verified_passes"], failed_runs=row["failed_runs"]
            ),
        )

    # -- writing ------------------------------------------------------------------------------------------------------

    def add_candidate(
        self, scope: str, draft: SkillDraft, provenance: Provenance, *, review_status: ReviewStatus = "not_required"
    ) -> Skill:
        """Store the next version of `draft.skill_id`, always as a candidate."""
        now = time.time()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")  # the version number is read and written under one lock
            last = conn.execute(
                "SELECT MAX(version) AS v FROM skills WHERE scope = ? AND skill_id = ?", (scope, draft.skill_id)
            ).fetchone()["v"]
            version = int(last or 0) + 1
            conn.execute(
                "INSERT INTO skills (scope, skill_id, version, content_hash, content, provenance, status, review_status, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 'candidate', ?, ?, ?)",
                (
                    scope,
                    draft.skill_id,
                    version,
                    draft.content_hash(),
                    draft.model_dump_json(),
                    provenance.model_dump_json(),
                    review_status,
                    now,
                    now,
                ),
            )
            self._log(
                conn,
                scope,
                draft.skill_id,
                version,
                "candidate",
                f"{provenance.verification_seal} from {provenance.source_finding_id}",
            )
        return self.require(scope, draft.skill_id, version)

    def merge_source(self, scope: str, skill_id: str, version: int, source: SourceRef) -> Skill:
        """Record that another sealed finding yielded the same procedure."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT provenance FROM skills WHERE scope = ? AND skill_id = ? AND version = ?",
                (scope, skill_id, version),
            ).fetchone()
            if row is None:
                raise SkillStoreError(f"No skill {skill_id}@{version} here.")
            provenance = Provenance.model_validate_json(row["provenance"])
            known = {(s.run_id, s.source_finding_id) for s in (provenance, *provenance.merged)}
            if (source.run_id, source.source_finding_id) not in known:
                provenance.merged.append(source)
                conn.execute(
                    "UPDATE skills SET provenance = ?, updated_at = ? WHERE scope = ? AND skill_id = ? AND version = ?",
                    (provenance.model_dump_json(), time.time(), scope, skill_id, version),
                )
                self._log(
                    conn,
                    scope,
                    skill_id,
                    version,
                    "merged",
                    f"{source.verification_seal} from {source.source_finding_id}",
                )
        return self.require(scope, skill_id, version)

    def set_status(
        self, scope: str, skill_id: str, version: int, status: SkillStatus, reason: str, actor: str = ""
    ) -> Skill:
        """Change the status. Verifying a version deprecates the version it replaces."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT status, review_status FROM skills WHERE scope = ? AND skill_id = ? AND version = ?",
                (scope, skill_id, version),
            ).fetchone()
            if row is None:
                raise SkillStoreError(f"No skill {skill_id}@{version} here.")
            if status not in TRANSITIONS[row["status"]]:
                raise SkillStoreError(f"A {row['status']} skill cannot become {status}.")
            if status == "verified" and row["review_status"] in ("pending", "rejected"):
                raise SkillStoreError("A project skill is verified only after an owner or editor approves it.")
            if (
                status == "verified"
                and conn.execute(
                    "SELECT 1 FROM skills WHERE scope = ? AND skill_id = ? AND version > ? AND status = 'verified'",
                    (scope, skill_id, version),
                ).fetchone()
            ):
                raise SkillStoreError(f"A newer version of {skill_id} is in use.")
            self._write_status(conn, scope, skill_id, version, status, reason, actor)
            if status == "verified":
                older = conn.execute(
                    "SELECT version FROM skills WHERE scope = ? AND skill_id = ? AND version < ? "
                    "AND status = 'verified'",
                    (scope, skill_id, version),
                ).fetchall()
                for r in older:
                    self._write_status(
                        conn, scope, skill_id, r["version"], "deprecated", f"replaced by version {version}", actor
                    )
        return self.require(scope, skill_id, version)

    def _write_status(
        self, conn: sqlite3.Connection, scope: str, skill_id: str, version: int, status: str, reason: str, actor: str
    ) -> None:
        conn.execute(
            "UPDATE skills SET status = ?, status_reason = ?, updated_at = ? "
            "WHERE scope = ? AND skill_id = ? AND version = ?",
            (status, reason[:600], time.time(), scope, skill_id, version),
        )
        self._log(conn, scope, skill_id, version, status, reason, actor)

    def set_review(
        self, scope: str, skill_id: str, version: int, review: ReviewStatus, reviewer: str, note: str = ""
    ) -> Skill:
        with self._connect() as conn:
            changed = conn.execute(
                "UPDATE skills SET review_status = ?, reviewed_by = ?, review_note = ?, updated_at = ? "
                "WHERE scope = ? AND skill_id = ? AND version = ?",
                (review, reviewer, note[:300], time.time(), scope, skill_id, version),
            ).rowcount
            if not changed:
                raise SkillStoreError(f"No skill {skill_id}@{version} here.")
            self._log(conn, scope, skill_id, version, f"review.{review}", note, reviewer)
        return self.require(scope, skill_id, version)

    def log_event(
        self, scope: str, skill_id: str, version: int | None, event: str, detail: str = "", actor: str = ""
    ) -> None:
        with self._connect() as conn:
            self._log(conn, scope, skill_id, version, event, detail, actor)

    def erase_scope(self, scope: str) -> int:
        """Remove everything of one scope. Only for an owner who deletes the project itself."""
        with self._connect() as conn:
            count = conn.execute("DELETE FROM skills WHERE scope = ?", (scope,)).rowcount
            conn.execute("DELETE FROM skill_uses WHERE scope = ?", (scope,))
            conn.execute("DELETE FROM skill_events WHERE scope = ?", (scope,))
        return int(count)

    # -- statistics ---------------------------------------------------------------------------------------------------

    def record_retrieval(self, run_id: str, skills: Sequence[Skill]) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR IGNORE INTO skill_uses (run_id, scope, skill_id, version, retrieved_at) "
                "VALUES (?, ?, ?, ?, ?)",
                [(run_id, s.scope, s.skill_id, s.version, now) for s in skills],
            )

    def record_outcome(self, run_id: str, outcome: Outcome, detail: str = "") -> list[tuple[str, str, int]]:
        """Set the outcome of every skill the run recalled, once. Returns the (scope, skill_id, version) changed."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT scope, skill_id, version FROM skill_uses WHERE run_id = ? AND outcome IS NULL", (run_id,)
            ).fetchall()
            conn.execute(
                "UPDATE skill_uses SET outcome = ?, detail = ? WHERE run_id = ? AND outcome IS NULL",
                (outcome, detail[:300], run_id),
            )
        return [(r["scope"], r["skill_id"], int(r["version"])) for r in rows]

    # -- reading ------------------------------------------------------------------------------------------------------

    def get(self, scope: str, skill_id: str, version: int | None = None) -> Skill | None:
        """One version, or the latest when `version` is None."""
        where = " WHERE s.scope = ? AND s.skill_id = ?"
        args: list[Any] = [scope, skill_id]
        if version is not None:
            where += " AND s.version = ?"
            args.append(version)
        with self._connect() as conn:
            row = conn.execute(f"{_SELECT}{where}{_GROUP} ORDER BY s.version DESC LIMIT 1", args).fetchone()
        return self._skill(row) if row is not None else None

    def require(self, scope: str, skill_id: str, version: int | None = None) -> Skill:
        skill = self.get(scope, skill_id, version)
        if skill is None:
            raise SkillStoreError(f"No skill {skill_id} here.")
        return skill

    def list_skills(
        self, scopes: Sequence[str] | None = None, statuses: Sequence[SkillStatus] | None = None
    ) -> list[Skill]:
        """Skills of the given scopes (None: all, for maintenance only), newest version first within a skill."""
        clauses: list[str] = []
        args: list[Any] = []
        for column, values in (("s.scope", scopes), ("s.status", statuses)):
            if values is None:
                continue
            if not values:
                return []
            clauses.append(f"{column} IN ({', '.join('?' * len(values))})")
            args += list(values)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"{_SELECT}{where}{_GROUP} ORDER BY s.scope, s.skill_id, s.version DESC", args
            ).fetchall()
        return [self._skill(r) for r in rows]

    def events(self, scope: str, skill_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT at, version, event, actor, detail FROM skill_events "
                "WHERE scope = ? AND skill_id = ? ORDER BY id",
                (scope, skill_id),
            ).fetchall()
        return [dict(r) for r in rows]


_STORES: dict[str, SkillStore] = {}
_LOCK = threading.Lock()


def get_skill_store(storage_dir: str | None = None) -> SkillStore:
    """The process-wide store of a directory, by default the one that holds the projects."""
    from tribos.utils.memory.project_store import default_projects_dir

    key = str(Path(storage_dir or default_projects_dir()).resolve())
    with _LOCK:
        if key not in _STORES:
            _STORES[key] = SkillStore(key)
        return _STORES[key]


__all__ = ["DB_NAME", "TRANSITIONS", "Outcome", "SkillStore", "SkillStoreError", "get_skill_store"]
