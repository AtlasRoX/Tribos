"""A damaged part of a database fails alone, and the check of an ODE solution is stopped at its time limit."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tribos.agentic import jobs as jobs_mod
from tribos.agentic import ode_verification as ode_mod
from tribos.axiom import worker
from tribos.dynamis.verification import verify_ode_solution
from tribos.utils import storage
from tribos.utils.memory.project_store import ProjectStore
from tribos.writer import fact_worker

PAGE = 4096


@pytest.fixture(autouse=True)
def _nothing_set_aside(monkeypatch):
    monkeypatch.setattr(storage, "_set_aside", [])


def _break(path: str | os.PathLike[str], page_of, fill: bytes = b"\0") -> bytes:
    """Overwrite one page of a database; page_of(connection, data) gives its number, counted from 1."""
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
        assert conn.execute("PRAGMA page_size").fetchone()[0] == PAGE
        data = bytearray(Path(path).read_bytes())
        page = page_of(conn, data)
    data[(page - 1) * PAGE:page * PAGE] = fill * PAGE
    Path(path).write_bytes(data)
    return bytes(data)


def _holding(text: bytes):
    return lambda _conn, data: data.index(text) // PAGE + 1


def _root(name: str):
    return lambda conn, _data: conn.execute("SELECT rootpage FROM sqlite_master WHERE name = ?", (name,)).fetchone()[0]


# --- Damaged databases --------------------------------------------------------------------------------------------------

def test_a_bad_page_in_the_activity_log_leaves_every_project(tmp_path):
    store = ProjectStore(str(tmp_path))
    ids = [store.create_project("alice", f"Project {i}")["id"] for i in range(20)]
    for i in range(300):
        store.log_event(ids[5], "alice", "note", summary=f"MARK{i:05d} something happened")
    _break(store.db_path, _holding(b"MARK00150"))
    with pytest.raises(sqlite3.DatabaseError, match="malformed") as failed:
        store.list_activity(ids[5], "alice", 300)
    assert not isinstance(failed.value, storage.DamagedDatabaseError)
    for again in (store, ProjectStore(str(tmp_path))):
        assert len(again.list_projects("alice")) == 20
        assert again.list_activity(ids[6], "alice", 10)
    storage.check_database(store.db_path, "projects")  # the check at the start of the server
    assert storage.damaged_files() == []
    assert not list(tmp_path.glob("*.damaged-*"))


def test_a_bad_page_in_one_answer_leaves_the_others(tmp_path):
    store = jobs_mod.JobStore(str(tmp_path))
    ids = [store.create("alice", {"message": f"q{i}"})["job_id"] for i in range(6)]
    for i, job in enumerate(ids):
        store.update(job, status="succeeded", result={"response": f"ANS{i:03d} text " * 3000})
    _break(store.db_path, lambda _c, data: data.index(b"ANS003 text ANS003") // PAGE + 2, fill=b"\xff")
    with pytest.raises(sqlite3.DatabaseError, match="malformed"):
        store.get(ids[3])
    with contextlib.suppress(sqlite3.DatabaseError):  # the list reads over the damaged answer
        store.list("alice")
    for i in (0, 1, 2, 4, 5):
        assert store.get(ids[i])["result"]["response"].startswith(f"ANS{i:03d}")
    assert storage.damaged_files() == []


def test_a_damaged_index_moves_nothing(tmp_path):
    store = ProjectStore(str(tmp_path))
    for i in range(30):
        store.create_project("alice", f"Project {i}")
    _break(store.db_path, _root("idx_member_user"))
    with pytest.raises(sqlite3.DatabaseError, match="malformed"):
        store.list_projects("alice")
    with contextlib.closing(sqlite3.connect(store.db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM projects NOT INDEXED").fetchone() == (30,)
    assert storage.damaged_files() == []


@pytest.mark.parametrize("fill", [b"\0", b"\xff"])
def test_a_database_whose_tables_cannot_be_listed_is_put_aside(tmp_path, fill):
    store = ProjectStore(str(tmp_path))
    store.create_project("alice", "P")
    data = _break(store.db_path, lambda _c, _d: 1, fill)
    with pytest.raises(storage.DamagedDatabaseError, match="started a new, empty one"):
        store.list_projects("alice")
    assert store.list_projects("alice") == []
    (entry,) = storage.damaged_files()
    assert (tmp_path / entry["kept_as"]).read_bytes() == data


def test_the_message_names_the_damage():
    text = storage.save_problem(sqlite3.DatabaseError("database disk image is malformed"))
    assert "damaged" in text and "could not be written" not in text
    assert storage.save_problem(sqlite3.OperationalError("database is locked")) == "another program is using the file"
    assert storage.save_problem(sqlite3.OperationalError("database or disk is full")) == "the disk is full"


# --- The check of an ODE solution ---------------------------------------------------------------------------------------

EQUATION, ICS = "(2) x'' + (3) x' + (50) x = (10) cos((4) t)", {"x(0)": "0.1", "x'(0)": "0"}
SOLUTION = ("x(t) = (-0.250656440625879*sin(sqrt(391)*t/4) - 0.284615384615385*cos(sqrt(391)*t/4))*exp(-3*t/4)"
            " + 10*sin(4*t)/39 + 5*cos(4*t)/13")
# Its residual keeps sympy.simplify busy for minutes.
HARD = "x(t) = " + "*".join(f"(sin({k}*t)**{k + 3} + cos(t/{k})**{k + 4} + exp(sin({k}*t)))" for k in range(2, 9))


def test_the_worker_gives_the_same_ode_report():
    found = asyncio.run(worker.run_ode_check(EQUATION, "x(t)", ICS, SOLUTION, 20.0, 60.0))
    assert found == verify_ode_solution(EQUATION, "x(t)", ICS, SOLUTION, 20.0)
    assert found["residual_max"] < 1e-9 and found["parameters"] and found["energy"]
    assert asyncio.run(worker.run_ode_check(EQUATION, "x(t)", ICS, "x(t) = C1*t", 20.0, 60.0)) is None


def test_a_hanging_ode_check_is_stopped(monkeypatch):
    monkeypatch.setattr(ode_mod, "CHECK_SECONDS", 2.0)
    fact_worker.close()
    fact_worker.prepare()
    (busy,) = fact_worker._idle
    asyncio.run(worker.run_ode_check(EQUATION, "x(t)", ICS, SOLUTION, 1.0, 60.0))  # its imports are done
    steps = []

    async def step(*args, **_kw):
        steps.append(args[1])

    spec = SimpleNamespace(kind="ode", expression=EQUATION, func="x(t)", ics=ICS)
    state = SimpleNamespace(clean_query="Solve it and compare numerically", query="", bag={"math_problem_spec": spec}, step=step,
                            artifacts={"math_agent": {"answer": {"text": HARD}}})
    began = time.monotonic()
    assert asyncio.run(ode_mod.ODEVerificationPhase().run(state)) is None
    assert time.monotonic() - began < 15
    assert re.search("not possible", steps[-1]) and ode_mod.PHASE_KEY not in state.artifacts
    assert busy.process.wait(timeout=10) is not None  # nothing goes on computing
