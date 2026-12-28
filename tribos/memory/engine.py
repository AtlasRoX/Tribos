"""The memory behind /api/harness: server-side threads and the answer revision tree (session.py).

Facts a project remembers are kept by utils/memory/project_store.py and research memory by
utils/memory/research_memory.py; the materials and standards catalogues are in semantic.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils.paths import harness_dir
from .session import AnswerRevision, ConversationTurn, SessionMemory


class TribosMemoryEngine:
    """Threads, turns and answer revisions of a project."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        if base_dir is None:
            self.base_dir = harness_dir("sessions.sqlite3")
        else:
            self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        self.session = SessionMemory(self.base_dir / "sessions.sqlite3")

    # Session & Conversation Operations (F-17) ------------------------------------------------
    def create_thread(
        self, project_id: str, title: str, metadata: dict[str, Any] | None = None
    ) -> str:
        return self.session.create_thread(project_id, title, metadata)

    def add_turn(
        self, thread_id: str, role: str, content: str, metadata: dict[str, Any] | None = None
    ) -> str:
        return self.session.add_turn(thread_id, role, content, metadata)

    def get_thread_project(self, thread_id: str) -> str | None:
        return self.session.get_thread_project(thread_id)

    def get_thread_turns(self, thread_id: str, limit: int = 50) -> list[ConversationTurn]:
        return self.session.get_thread_turns(thread_id, limit)

    def list_project_threads(self, project_id: str) -> list[dict[str, Any]]:
        return self.session.list_project_threads(project_id)

    # Answer Versioning & Tree (F-16) ---------------------------------------------------------
    def create_answer_revision(
        self,
        project_id: str,
        content: str,
        summary: str = "",
        branch_name: str = "main",
        parent_id: str | None = None,
        author: str = "agent",
        metadata: dict[str, Any] | None = None,
    ) -> AnswerRevision:
        return self.session.create_revision(
            project_id=project_id,
            content=content,
            summary=summary,
            branch_name=branch_name,
            parent_id=parent_id,
            author=author,
            metadata=metadata,
        )

    def get_answer_revision(self, revision_id: str) -> AnswerRevision | None:
        return self.session.get_revision(revision_id)

    def list_answer_revisions(
        self, project_id: str, branch_name: str | None = None
    ) -> list[AnswerRevision]:
        return self.session.list_revisions(project_id, branch_name)

    def diff_answer_revisions(self, rev_id_a: str, rev_id_b: str) -> dict[str, Any]:
        return self.session.diff_revisions(rev_id_a, rev_id_b)


_DEFAULT_ENGINE: TribosMemoryEngine | None = None


def get_memory_engine() -> TribosMemoryEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = TribosMemoryEngine()
    return _DEFAULT_ENGINE
