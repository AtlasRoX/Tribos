"""Jobs, research projects and stores when the disk is full, a file is damaged or held by another program, the computer
sleeps, or the app is closed: nothing reads "running" for ever, nothing stored is lost or written over, and it is said."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import json
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from tests import test_feat_research_loop as research
from tribos.agentic import campaign as cmod
from tribos.agentic import jobs as jobs_mod
from tribos.agentic.research import judge as judge_mod
from tribos.agentic.research import loop as loop_mod
from tribos.utils import storage

FULL = sqlite3.OperationalError("database or disk is full")
DEAD_OWNER = "999999:1.0"


@pytest.fixture(autouse=True)
def _quiet(monkeypatch):
    monkeypatch.setattr(storage, "_set_aside", [])
    monkeypatch.setattr(jobs_mod, "_SAVE_PAUSES_S", (0.01, 0.01, 0.02))


async def _until(true, timeout: float = 20.0) -> None:
    end = time.monotonic() + timeout
    while not true():
        assert time.monotonic() < end, "it did not happen in time"
        await asyncio.sleep(0.01)


# --- The end of a job cannot be written -------------------------------------------------------------------------------

class FullStore(jobs_mod.JobStore):
    """`failures` writes of a job's end fail; with only_large, those that carry the answer."""

    failures = 0
    only_large = False

    def update(self, job_id, *, expect=None, events=(), **fields):
        if "finished_at" in fields and fields["finished_at"] and self.failures and (fields.get("result") or not self.only_large):
            self.failures -= 1
            raise FULL
        return super().update(job_id, expect=expect, events=events, **fields)


async def _answer(request, **_):
    return {"response": "42"}


def _jobs(tmp_path, runner=_answer, **store):
    s = FullStore(str(tmp_path / "jobs"))
    for name, value in store.items():
        setattr(s, name, value)
    return jobs_mod.JobManager(s, runner=runner, workers=1)


async def _ended(m, job_id):
    await _until(lambda: m.get(job_id, "u")["status"] not in jobs_mod.ACTIVE)
    return m.get(job_id, "u")


def test_an_answer_survives_a_disk_that_is_full_for_a_moment(tmp_path):
    async def go():
        m = _jobs(tmp_path, failures=1)
        jid = (await m.submit("u", {"message": "q"}))["job_id"]
        job = await _ended(m, jid)
        assert job["status"] == "succeeded" and job["result"] == {"response": "42"}  # at once, from memory
        assert m.store.count_active("u") == 0 and [j["status"] for j in m.list("u")] == ["succeeded"]
        seen = [ev["type"] async for ev in m.follow(jid) if ev]
        await _until(lambda: not m.store.unsaved)
        return jid, seen, m.store.events(jid)

    jid, seen, events = asyncio.run(go())
    assert seen[-1] == "done"
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1)) and events[-1]["result"] == {"response": "42"}
    stored = jobs_mod.JobStore(str(tmp_path / "jobs")).get(jid)  # as another start reads it
    assert stored["status"] == "succeeded" and stored["result"] == {"response": "42"} and stored["finished_at"]


@pytest.mark.parametrize("only_large", [True, False])
def test_an_answer_that_can_never_be_saved_leaves_a_job_that_says_so_and_can_be_resumed(tmp_path, only_large):
    async def go():
        m = _jobs(tmp_path, failures=10**9, only_large=only_large)
        jid = (await m.submit("u", {"message": "q"}))["job_id"]
        await _until(lambda: (m.get(jid, "u"))["status"] == "failed")
        failed = m.get(jid, "u")
        seen = [ev async for ev in m.follow(jid) if ev]
        assert m.store.count_active("u") == 0
        if not only_large:
            with pytest.raises(jobs_mod.JobError, match="disk is full") as refused:
                await m.resume(jid, "u")
            assert refused.value.status_code == 507
        m.store.failures = 0  # the user frees some space
        await m.resume(jid, "u")
        await _until(lambda: m.get(jid, "u")["status"] == "succeeded")
        await asyncio.sleep(0.1)  # nothing that waited to be written comes after it
        return failed, seen, m.get(jid, "u")

    failed, seen, done = asyncio.run(go())
    assert "disk is full" in failed["error"] and "resume" in failed["error"] and failed["result"] is None
    assert seen[-1]["type"] == "error" and "disk is full" in seen[-1]["detail"]
    assert done["result"] == {"response": "42"} and done["attempts"] == 2


def test_three_such_jobs_do_not_block_the_next_question(tmp_path):
    async def go():
        m = _jobs(tmp_path, failures=10**9)
        for _ in range(3):
            await _ended(m, (await m.submit("u", {"message": "q"}))["job_id"])
        return await m.submit("u", {"message": "one more"})

    assert asyncio.run(go())["status"] == "queued"


def test_a_result_that_cannot_be_written_as_json_ends_the_job_too(tmp_path):
    class Odd:
        def __str__(self):
            raise RuntimeError("no text")

    async def odd(request, **_):
        return {"response": Odd()}

    async def go():
        m = _jobs(tmp_path, odd)
        jid = (await m.submit("u", {"message": "q"}))["job_id"]
        await _until(lambda: m.store.get(jid)["status"] == "failed" and not m.store.unsaved)

    asyncio.run(go())


def test_stop_ends_a_running_job_that_nothing_works_on(tmp_path):
    async def go():
        m = _jobs(tmp_path)
        jid = m.store.create("u", {"message": "q"})["job_id"]
        m.store.update(jid, status="running")
        return await m.cancel(jid, "u")

    out = asyncio.run(go())
    assert out["status"] == "cancelled" and out["finished_at"]


def test_a_job_that_cannot_be_started_now_takes_its_turn_again(tmp_path):
    class Locked(jobs_mod.JobStore):
        locked = 1

        def update(self, job_id, **kw):
            if kw.get("status") == "running" and self.locked:
                self.locked -= 1
                raise sqlite3.OperationalError("database is locked")
            return super().update(job_id, **kw)

    async def go():
        m = jobs_mod.JobManager(Locked(str(tmp_path / "jobs")), runner=_answer, workers=1)
        jid = (await m.submit("u", {"message": "q"}))["job_id"]
        return await _ended(m, jid)

    assert asyncio.run(go())["status"] == "succeeded"


def test_an_event_that_cannot_be_written_does_not_stop_the_job(tmp_path):
    class NoLog(jobs_mod.JobStore):
        def append_event(self, job_id, seq, event):
            raise FULL

    async def go():
        m = jobs_mod.JobManager(NoLog(str(tmp_path / "jobs")), runner=_answer, workers=1)
        return await _ended(m, (await m.submit("u", {"message": "q"}))["job_id"])

    assert asyncio.run(go())["status"] == "succeeded"


# --- A research project cannot be saved --------------------------------------------------------------------------------

class FullCampaigns(cmod.CampaignStore):
    full = False


def _full_disk(monkeypatch, store: FullCampaigns) -> None:
    real = json.dump

    def dump(obj, fh, **kw):
        if store.full:
            fh.write('{"partial')
            raise OSError(errno.ENOSPC, "No space left on device")
        real(obj, fh, **kw)

    monkeypatch.setattr(cmod.json, "dump", dump)


@pytest.mark.parametrize("stops_by", ["saving its progress", "saving its end"])
def test_a_project_on_a_full_disk_stops_with_the_reason_and_resumes(tmp_path, monkeypatch, stops_by):
    store = FullCampaigns(str(tmp_path / "campaigns"))
    _full_disk(monkeypatch, store)

    async def go():
        m = cmod.CampaignManager(store, jobs=object())  # type: ignore[arg-type]

        async def stages(cid, c):
            if stops_by == "saving its progress" or store.full:
                store.full = True
                m._beat(c)
            store.full = True
            c.update(status="failed", error="Experiments: sandbox down")
            return c

        m._drive_stages = stages  # type: ignore[method-assign]
        cid = (await m.submit("u", "a goal", mode="stages"))["campaign_id"]
        await _until(lambda: m._tasks[cid].done())
        stopped = m.get(cid, "u")
        assert m._tasks[cid].exception() is None
        assert [c["status"] for c in m.list("u")] == ["failed"] and m.get(cid, "somebody else") is None
        assert m.active_count("u") == 0
        assert not [n for n in os.listdir(store.storage_dir) if n.endswith(".tmp")]
        with pytest.raises(jobs_mod.JobError, match="disk is full"):
            await m.resume(cid, "u")
        store.full = False

        async def fine(cid, c):
            c.update(status="succeeded")
            return c

        m._drive_stages = fine  # type: ignore[method-assign]
        await m.resume(cid, "u")
        await _until(lambda: store.get(cid)["status"] == "succeeded")
        await asyncio.sleep(0.05)
        return stopped, m.get(cid, "u"), m._unsaved

    stopped, done, unsaved = asyncio.run(go())
    assert stopped["status"] == "failed" and done["status"] == "succeeded" and not unsaved
    assert stopped["error"] == ("The project stopped because the disk is full. Free some space, then press Resume."
                                if stops_by == "saving its progress" else "Experiments: sandbox down")


def test_the_end_of_a_project_is_saved_once_there_is_space(tmp_path, monkeypatch):
    store = FullCampaigns(str(tmp_path / "campaigns"))
    _full_disk(monkeypatch, store)

    async def go():
        m = cmod.CampaignManager(store, jobs=object())  # type: ignore[arg-type]

        async def stages(cid, c):
            store.full = True
            c.update(status="succeeded")
            return c

        m._drive_stages = stages  # type: ignore[method-assign]
        cid = (await m.submit("u", "a goal", mode="stages"))["campaign_id"]
        await _until(lambda: cid in m._unsaved)
        assert store.get(cid)["status"] == "running" and m.get(cid, "u")["status"] == "succeeded"
        store.full = False
        await _until(lambda: not m._unsaved)
        return store.get(cid)["status"]

    assert asyncio.run(go()) == "succeeded"


def test_a_project_left_running_by_a_task_that_ended_here_can_be_resumed(tmp_path):
    async def go():
        m = cmod.CampaignManager(cmod.CampaignStore(str(tmp_path / "c")), jobs=object())  # type: ignore[arg-type]

        async def stages(cid, c):
            c.update(status="succeeded")
            return c

        m._drive_stages = stages  # type: ignore[method-assign]
        c = m.create("u", "goal")
        c.update(status="running")
        m.store.save(c)
        assert m.active_count("u") == 0
        await m.resume(c["campaign_id"], "u")
        await _until(lambda: m.store.get(c["campaign_id"])["status"] == "succeeded")

    asyncio.run(go())


def test_old_half_written_records_are_removed_at_the_start(tmp_path):
    old, new = (tmp_path / f"cmp_{'a' * 16}.json.{n}.tmp" for n in ("111111", "222222"))
    for p in (old, new):
        p.write_text("{", encoding="utf-8")
    os.utime(old, (time.time() - 7200,) * 2)
    cmod.CampaignStore(str(tmp_path))
    assert not old.exists() and new.exists()  # another process may be writing the new one


# --- The thesis from before a follow-up --------------------------------------------------------------------------------

class FollowUp(research.FakeModel):
    async def json(self, system, user, **kw):
        if "Plan tests for the new deliverable" in user:
            return {"new_tests": [{"title": "S(5000)", "kind": "compute", "objective": "Compute S(5000)", "serves": ["D3"],
                                   "tier": "computed"}]}
        return await super().json(system, user, **kw)


def _finished_project(m: cmod.CampaignManager) -> str:
    """A project with a finished round and a written thesis, without running one."""
    c = m.create("alice", research.GOAL, mode="loop")
    title = "Sums of squares"
    c.update(status="succeeded", owner=None, finished_at=time.time(), rounds=[{"round": 1, "finished_at": 1.0, "progress": True}],
             charter={"deliverables": [], "hypotheses": [], "tests": [], "summary": ""},
             thesis={"status": "succeeded", "title": title, "written_at": 1.0, "figures": [],
                     "markdown": f"# {title}\n\n## Abstract\n\nS(10) = 385.\n",
                     "chapters": [{"key": "abstract", "title": "Abstract", "markdown": "S(10) = 385."}]})
    c["review"]["status"] = "succeeded"
    m.store.save(c)
    return str(c["campaign_id"])


@pytest.mark.parametrize("how", ["the writing fails", "it is cancelled"])
def test_the_thesis_from_before_a_follow_up_stays_readable(tmp_path, monkeypatch, how):
    from fastapi.testclient import TestClient

    from app.backend.main import app

    async def one_round(self):
        if how == "it is cancelled":
            await asyncio.sleep(3600)
        self.c["rounds"].append({"round": 2, "finished_at": 2.0, "progress": True})

    async def no_thesis(*_, **__):
        raise RuntimeError("429 rate limit")

    monkeypatch.setattr(loop_mod.ResearchLoop, "rounds", one_round)
    monkeypatch.setattr(loop_mod, "write_thesis", no_thesis)
    monkeypatch.setenv("TRIBOS_AUTH_MODE", "disabled")

    async def go():
        m = cmod.CampaignManager(cmod.CampaignStore(str(tmp_path / "campaigns")), jobs=object())  # type: ignore[arg-type]
        m.research_model = lambda c: FollowUp()
        cid = _finished_project(m)
        # A second attempt, and a resume after it, keep the thesis as well.
        for step in ("continue", "resume", "continue"):
            await (m.continue_(cid, "alice", "Also S(5000).") if step == "continue" else m.resume(cid, "alice"))
            if how == "it is cancelled":
                await _until(lambda: m.store.get(cid)["status"] == "running")
                await m.cancel(cid, "alice")
            await _until(lambda: m._tasks.get(cid) is None or m._tasks[cid].done())
        return m, m.store.get(cid)

    m, c = asyncio.run(go())
    assert c["status"] == ("cancelled" if how == "it is cancelled" else "failed")
    text = cmod.report_markdown(c)
    assert text.startswith("# Sums of squares\n") and "S(10) = 385." in text and "does not include it" in text
    assert ("could not be written" in text) is (how == "the writing fails")
    shown = cmod.public_campaign(c)["thesis"]
    assert shown["status"] == "succeeded" and shown["outdated"] is True and shown["latest"]["status"] == c["thesis"]["status"]
    assert "markdown" not in shown and "previous" not in shown and shown["chapters"] == [{"key": "abstract", "title": "Abstract"}]

    c["user_id"] = "local_dev_user"
    m.store.save(c)
    cmod.set_campaign_manager(m)
    try:
        client = TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1")
        for fmt in ("md", "html"):
            page = client.get(f"/api/campaigns/{c['campaign_id']}/thesis?format={fmt}")
            assert page.status_code == 200 and "385" in page.text and "does not include it" in page.text
    finally:
        cmod.set_campaign_manager(None)


def test_a_project_without_a_thesis_still_says_so():
    assert cmod.readable_thesis({"thesis": {"status": "failed", "error": "x"}}) == {}
    assert cmod.readable_thesis({"thesis": {"status": "pending", "previous": {"status": "failed"}}}) == {}
    written = {"status": "succeeded", "markdown": "# T\n", "previous": {"status": "succeeded", "markdown": "# Old\n"}}
    assert cmod.readable_thesis({"thesis": written}) is written


# --- Sleep is not research time ----------------------------------------------------------------------------------------

def _loop_at(monkeypatch, clock: dict[str, float]) -> loop_mod.ResearchLoop:
    monkeypatch.setattr(loop_mod.time, "time", lambda: clock["now"])
    one = loop_mod.ResearchLoop.__new__(loop_mod.ResearchLoop)
    one.c = {"loop": {"segment_started": clock["now"], "active_s": 600.0}, "rounds": [{"progress": True}]}
    return one


LIMITS = {"max_rounds": 12, "max_hours": 8, "max_test_runs": 120, "stagnation": 2, "ready_tests": 3}


def test_a_night_of_sleep_adds_at_most_a_minute(monkeypatch):
    clock = {"now": 1_000_000.0}
    one = _loop_at(monkeypatch, clock)
    clock["now"] += 9 * 3600
    assert judge_mod.stop_reason(one.c, **LIMITS) is None  # asked before the clock ticks
    one.tick()
    clock["now"] += 15
    one.tick()
    assert one.c["loop"]["active_s"] == 600.0 + 60.0 + 15.0
    clock["now"] -= 3600  # the computer's clock was set back
    one.tick()
    assert one.c["loop"]["active_s"] == 675.0


def test_hours_of_work_still_reach_the_ceiling(monkeypatch):
    clock = {"now": 1_000_000.0}
    one = _loop_at(monkeypatch, clock)
    for _ in range(int(8 * 3600 / loop_mod.TICK_S)):
        assert judge_mod.stop_reason(one.c, **LIMITS) in (None, "time ceiling")
        clock["now"] += loop_mod.TICK_S
        one.tick()
    assert one.c["loop"]["active_s"] == 600.0 + 8 * 3600
    assert judge_mod.stop_reason(one.c, **LIMITS) == "time ceiling"


def test_the_clock_runs_while_a_model_call_is_quiet(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_mod, "TICK_S", 0.01)
    monkeypatch.setattr(judge_mod, "MAX_STEP_S", 0.05)

    async def quiet(self):
        await asyncio.sleep(0.4)

    async def nothing(self):
        return None

    for name in ("review", "plan", "thesis"):
        monkeypatch.setattr(loop_mod.ResearchLoop, name, quiet if name == "review" else nothing)
    monkeypatch.setattr(loop_mod.ResearchLoop, "rounds", nothing)
    monkeypatch.setattr(loop_mod.ResearchLoop, "ask_for_inputs", lambda self: None)
    monkeypatch.setattr(loop_mod, "build_dashboard", lambda c: {})

    async def go():
        m = cmod.CampaignManager(cmod.CampaignStore(str(tmp_path / "c")), jobs=object())  # type: ignore[arg-type]
        m.research_model = lambda c: FollowUp()
        cid = (await m.submit("u", "goal", mode="loop"))["campaign_id"]
        await _until(lambda: m._tasks[cid].done())
        return m.store.get(cid)

    c = asyncio.run(go())
    assert c["status"] == "succeeded" and c["loop"]["active_s"] > 0.2 and "segment_started" not in c["loop"]


# --- Closing the app is no crash ---------------------------------------------------------------------------------------

def test_a_project_goes_on_after_any_number_of_normal_closings(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIBOS_CAMPAIGN_AUTO_RESUME", "1")
    monkeypatch.setenv("TRIBOS_CAMPAIGN_MAX_ACTIVE", "1")  # so the second project is closed while it waits
    store = cmod.CampaignStore(str(tmp_path / "campaigns"))

    async def one_start(first: bool) -> list[str]:
        m = cmod.CampaignManager(store, jobs=object())  # type: ignore[arg-type]

        async def stages(cid, c):
            await asyncio.sleep(3600)
            return c

        m._drive_stages = stages  # type: ignore[method-assign]
        ids = [(await m.submit("u", f"goal {i}", mode="stages"))["campaign_id"] for i in range(2)] if first else m.autostart()
        await _until(lambda: sum(store.get(i)["status"] == "running" for i in ids) == 1)
        for task in m._tasks.values():
            task.cancel()
        await asyncio.gather(*m._tasks.values(), return_exceptions=True)
        return ids

    ids = asyncio.run(one_start(True))
    for _ in range(7):
        assert sorted(asyncio.run(one_start(False))) == sorted(ids)
    assert [store.get(i)["auto_resumes"] for i in ids] == [0, 0]


def _crash(store: cmod.CampaignStore, cid: str) -> None:
    c = store.get(cid)
    c.update(status="running", owner=DEAD_OWNER, finished_at=None)
    store.save(c)


def test_a_project_that_keeps_crashing_the_server_stops_until_resume_or_progress(tmp_path, monkeypatch):
    monkeypatch.setenv("TRIBOS_CAMPAIGN_AUTO_RESUME", "1")
    store = cmod.CampaignStore(str(tmp_path / "campaigns"))
    cid = cmod.CampaignManager(store).create("u", "goal", stages=["review", "analysis"])["campaign_id"]

    async def start(action: str = "autostart") -> list[str]:
        m = cmod.CampaignManager(store, jobs=object())  # type: ignore[arg-type]
        monkeypatch.setattr(m, "start", lambda _cid: None)  # the crash comes before anything is done
        if action == "resume":
            await m.resume(cid, "u")
            return []
        return m.autostart()

    for _ in range(cmod.MAX_AUTO_RESUMES):
        _crash(store, cid)
        assert asyncio.run(start()) == [cid]
    _crash(store, cid)
    assert asyncio.run(start()) == [] and "press Resume" in store.get(cid)["note"]
    asyncio.run(start("resume"))
    assert store.get(cid)["auto_resumes"] == 0
    _crash(store, cid)
    assert asyncio.run(start()) == [cid]

    # A stage that finishes is progress: the count starts again.
    async def finish_one() -> None:
        m = cmod.CampaignManager(store, jobs=object())  # type: ignore[arg-type]
        seen = []

        async def stage(campaign, index):
            seen.append(campaign["auto_resumes"])
            campaign["stages"][index].update(status="succeeded", response="x")
            return "succeeded"

        m._run_stage = stage  # type: ignore[method-assign]
        c = store.get(cid)
        assert c["auto_resumes"] == 1
        await m._drive_stages(cid, c)
        assert seen == [1, 0]

    asyncio.run(finish_one())


# --- Damaged files -----------------------------------------------------------------------------------------------------

def _stores(folder: Path) -> dict[str, tuple[Path, Any, Any]]:
    """name -> (file, open the store, use it)"""
    from tribos.agentic.router_store import RouterStore
    from tribos.memory.procedural.store import DB_NAME, SkillStore
    from tribos.utils.memory.project_store import ProjectStore
    from tribos.utils.memory.research_memory import ResearchMemoryEngine

    f = str(folder)
    return {
        "jobs": (folder / "jobs.db", lambda: jobs_mod.JobStore(f), lambda s: s.list("u")),
        "projects": (folder / "projects.db", lambda: ProjectStore(f), lambda s: s.list_projects("u")),
        "memory": (folder / "research_memory_v2.db", lambda: ResearchMemoryEngine(f), lambda s: s.get_memory_stats()),
        "router": (folder / "outcomes.db", lambda: RouterStore(f), lambda s: s.stats("b")),
        "methods": (folder / DB_NAME, lambda: SkillStore(f), lambda s: s.list_skills("user:u")),
    }


NAMES = ("jobs", "projects", "memory", "router", "methods")


def _damage(path: Path, size: int = 8192) -> bytes:
    data = bytes(size) + path.read_bytes()[size:]
    path.write_bytes(data)
    return data


@pytest.mark.parametrize("name", NAMES)
def test_a_damaged_database_is_put_aside_and_a_new_one_works(tmp_path, name):
    path, open_store, use = _stores(tmp_path)[name]
    use(open_store())
    data = _damage(path)
    (tmp_path / f"{path.name}-wal").write_bytes(b"left over")
    use(open_store())
    (entry,) = storage.damaged_files()
    assert entry["file"] == path.name and entry["kept_as"].startswith(f"{path.name}.damaged-")
    assert (tmp_path / entry["kept_as"]).read_bytes() == data
    use(open_store())
    assert len(storage.damaged_files()) == 1


@pytest.mark.parametrize("name", NAMES)
def test_damage_that_shows_during_use_is_told_and_the_next_use_works(tmp_path, name):
    path, open_store, use = _stores(tmp_path)[name]
    store = open_store()
    _damage(path)
    with pytest.raises(storage.DamagedDatabaseError, match="Tribos kept it as"):
        use(store)
    use(store)
    assert len(storage.damaged_files()) == 1


@pytest.mark.parametrize("name", NAMES)
def test_a_locked_database_is_never_put_aside(tmp_path, monkeypatch, name):
    path, open_store, use = _stores(tmp_path)[name]
    store = open_store()
    real = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda p, timeout=0.0, **kw: real(p, timeout=0.05, **kw))
    if hasattr(sys.modules[type(store).__module__], "_BUSY_TIMEOUT_S"):
        monkeypatch.setattr(sys.modules[type(store).__module__], "_BUSY_TIMEOUT_S", 0.05)
    with contextlib.closing(real(path, isolation_level=None)) as other:
        other.execute("PRAGMA locking_mode = EXCLUSIVE")
        other.execute("BEGIN EXCLUSIVE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            with store._connect() as conn:
                conn.execute("CREATE TABLE extra (x)")
        other.execute("ROLLBACK")
    use(store)
    assert storage.damaged_files() == [] and not list(tmp_path.glob("*.damaged-*"))


def test_only_damage_counts_as_damage():
    assert storage.is_damage(sqlite3.DatabaseError("file is not a database"))
    assert storage.is_damage(sqlite3.DatabaseError("database disk image is malformed"))
    for other in (FULL, sqlite3.OperationalError("database is locked"), sqlite3.OperationalError("disk I/O error"),
                  sqlite3.IntegrityError("UNIQUE constraint failed"), OSError("malformed"), ValueError("malformed")):
        assert not storage.is_damage(other), other


def test_a_claim_of_damage_that_a_check_does_not_confirm_moves_nothing(tmp_path):
    path = tmp_path / "x.db"
    with contextlib.closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE t (x)")
    with pytest.raises(sqlite3.DatabaseError, match="malformed"):
        with storage.replacing_damaged(path, "things", lambda: None):
            raise sqlite3.DatabaseError("database disk image is malformed")
    assert path.exists() and storage.damaged_files() == []


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to rename an open file")
def test_a_damaged_file_that_is_in_use_keeps_its_name_and_its_journal(tmp_path, monkeypatch):
    monkeypatch.setattr("tribos.utils.files._ATTEMPTS", 2)
    path = tmp_path / "jobs.db"
    path.write_bytes(b"x" * 9000)
    Path(f"{path}-wal").write_bytes(b"journal")
    with open(path, "rb"), pytest.raises(OSError):
        storage.put_aside(path, "background jobs")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["jobs.db", "jobs.db-wal"] and storage.damaged_files() == []


def test_the_app_starts_with_damaged_databases_and_says_which(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.backend.main import app
    from tribos.utils.memory import research_memory

    for var in ("TRIBOS_JOBS_DIR", "TRIBOS_RUNS_DIR", "TRIBOS_MEMORY_DIR", "TRIBOS_PROJECTS_DIR", "TRIBOS_CAMPAIGNS_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRIBOS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TRIBOS_AUTH_MODE", "disabled")
    monkeypatch.setenv("TRIBOS_VISION", "0")
    monkeypatch.setattr(research_memory, "_GLOBAL_RESEARCH_MEMORY", None)
    for folder, file in (("jobs", "jobs.db"), ("memory", "projects.db"), ("memory", "research_memory_v2.db")):
        (tmp_path / folder).mkdir(exist_ok=True)
        (tmp_path / folder / file).write_bytes(bytes(8192))
    bad = tmp_path / "jobs" / "campaigns" / f"cmp_{'b' * 16}.json"
    bad.parent.mkdir()
    bad.write_bytes(bytes(500))
    jobs_mod.set_job_manager(None)
    try:
        with TestClient(app, client=("127.0.0.1", 5), base_url="http://127.0.0.1") as client:
            health = client.get("/api/health").json()  # before anything else was asked
            assert health["status"] == "degraded"
            assert sorted(f["file"] for f in health["damaged_files"]) == ["jobs.db", "projects.db", "research_memory_v2.db"]
            assert str(tmp_path) not in json.dumps(health)
            for route in ("/api/jobs", "/api/projects", "/api/memory/stats"):
                assert client.get(route).status_code == 200, route
            (project,) = client.get("/api/campaigns").json()["campaigns"]
            assert project["status"] == "failed" and "cannot be read" in project["error"]
            # Found during a request: that one says what happened, and the next one works.
            _damage(tmp_path / "jobs" / "jobs.db")
            told = client.get("/api/jobs")
            assert told.status_code == 503 and "started a new, empty one" in told.json()["detail"]
            assert client.get("/api/jobs").status_code == 200
    finally:
        jobs_mod.set_job_manager(None)
        cmod.set_campaign_manager(None)


@pytest.mark.parametrize("content, listed", [
    (bytes(400), True), (b"", True), (b"[]", True),
    (b'{"campaign_id": "x", "user_id": "u", "goal": "cut o', True),
    (b'{"campaign_id": "x", "user_id": "bob", "goal": "cut o', False),
])
def test_a_project_file_that_cannot_be_read_is_listed_and_never_written_over(tmp_path, content, listed):
    m = cmod.CampaignManager(cmod.CampaignStore(str(tmp_path)), jobs=object())  # type: ignore[arg-type]
    good = m.create("u", "a good one")["campaign_id"]
    cid = f"cmp_{'c' * 16}"
    path = tmp_path / f"{cid}.json"
    path.write_bytes(content)
    again = cmod.CampaignManager(cmod.CampaignStore(str(tmp_path)), jobs=object())  # type: ignore[arg-type]
    shown = {c["campaign_id"]: cmod.public_campaign(c, full=False) for c in again.list("u")}
    assert good in shown and (cid in shown) is listed

    async def go():
        if not listed:
            assert await again.resume(cid, "u") is None and await again.delete(cid, "u") is False
            return
        assert "damaged" in shown[cid]["error"] and again.get(cid, "u")["unreadable"]
        for act in (again.resume(cid, "u"), again.continue_(cid, "u", "more")):
            with pytest.raises(jobs_mod.JobError, match="cannot be read"):
                await act
        assert path.read_bytes() == content
        assert await again.delete(cid, "u") is True

    asyncio.run(go())
    kept = path if not listed else next(tmp_path.glob("*.damaged-*"))
    assert kept.read_bytes() == content
    if listed:
        assert [c["campaign_id"] for c in again.list("u")] == [good]


def test_a_project_goes_on_while_its_file_cannot_be_read(tmp_path, monkeypatch):
    monkeypatch.setattr(cmod, "_READ_ATTEMPTS", 1)
    m = cmod.CampaignManager(cmod.CampaignStore(str(tmp_path)), jobs=object())  # type: ignore[arg-type]
    c = m.create("u", "goal")
    real = open

    def held(file, *a, **kw):
        if str(file).endswith(".json") and not a:
            raise PermissionError(13, "held by a virus scanner")
        return real(file, *a, **kw)

    monkeypatch.setattr("builtins.open", held)
    assert m._cancelled_elsewhere(c) is False
    assert "Try again in a moment" in m.get(c["campaign_id"], "u")["error"]
    monkeypatch.undo()
    assert m.get(c["campaign_id"], "u")["status"] == "queued"
    os.remove(tmp_path / f"{c['campaign_id']}.json")
    assert m._cancelled_elsewhere(c) is True


# --- The provider settings ---------------------------------------------------------------------------------------------

@pytest.fixture
def settings(tmp_path, monkeypatch):
    from tribos.utils.llm import providers

    monkeypatch.setenv("TRIBOS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(providers, "_cache", None)
    monkeypatch.setattr(providers, "_READ_ATTEMPTS", 1)
    monkeypatch.setattr(providers, "_refuse_metadata_host", lambda url: None)
    providers.add_provider("My lab", "https://lab.example.com/v1", ["m1", "m2"])
    monkeypatch.setattr(providers, "_cache", None)  # as after a start
    yield providers
    providers._cache = None


@contextlib.contextmanager
def _held(monkeypatch, path: Path):
    """The file as another program holds it: with a real exclusive handle on Windows."""
    if os.name == "nt":
        import ctypes

        create = ctypes.windll.kernel32.CreateFileW
        create.restype = ctypes.c_void_p
        handle = create(str(path), 0x80000000, 0, None, 3, 0, None)
        try:
            yield
        finally:
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))
    else:
        with monkeypatch.context() as m:
            m.setattr(Path, "read_text", lambda *a, **k: (_ for _ in ()).throw(PermissionError(13, "held")))
            yield


def test_a_failed_read_neither_hides_nor_deletes_the_added_providers(settings, monkeypatch):
    path = settings.store_path()
    before = path.read_bytes()
    with _held(monkeypatch, path):
        assert "my-lab" not in {p.id for p in settings.all_providers()}
        for change in (lambda: settings.set_models("openai", ["some-model"]),
                       lambda: settings.add_provider("Other", "https://other.example.com/v1")):
            with pytest.raises(settings.ProviderError, match="nothing was changed"):
                change()
    assert path.read_bytes() == before
    assert "my-lab" in {p.id for p in settings.all_providers()}  # the failure is not remembered
    settings.set_models("openai", ["some-model"])
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert [e["id"] for e in stored["custom"]] == ["my-lab"]
    assert stored["models"] == {"my-lab": ["m1", "m2"], "openai": ["some-model"]}


def test_what_was_read_before_is_used_while_the_file_is_held(settings, monkeypatch):
    path = settings.store_path()
    settings.all_providers()
    os.utime(path, (1, 1))  # changed since, so it has to be read again
    with _held(monkeypatch, path):
        assert "my-lab" in {p.id for p in settings.all_providers()}


@pytest.mark.parametrize("content", ['{"custom": [{"id": "my-l', "[1, 2]", "\0" * 50])
def test_a_damaged_settings_file_is_kept_beside_the_new_one(settings, content):
    path = settings.store_path()
    path.write_text(content, encoding="utf-8")
    assert "openai" in {p.id for p in settings.all_providers()}
    assert path.read_text(encoding="utf-8") == content  # reading changes nothing
    settings.set_models("openai", ["some-model"])
    (entry,) = storage.damaged_files()
    assert entry["file"] == "providers.json" and (path.parent / entry["kept_as"]).read_text(encoding="utf-8") == content
    assert json.loads(path.read_text(encoding="utf-8"))["models"] == {"openai": ["some-model"]}


# --- Long replies of an external tool server ---------------------------------------------------------------------------

MCP_SERVER = """
import json, os, sys
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    result = {}
    if m["method"] == "tools/call":
        with open(sys.argv[1], "a") as log:
            log.write("call\\n")
        result = {"content": [{"type": "text", "text": "x" * m["params"]["arguments"]["n"]}]}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": result}), flush=True)
"""


def test_a_long_reply_arrives_and_one_that_is_too_long_harms_no_later_call(tmp_path, monkeypatch):
    from tribos.tools import mcp_client

    server, log = tmp_path / "server.py", tmp_path / "calls"
    server.write_text(MCP_SERVER, encoding="utf-8")
    monkeypatch.setattr(mcp_client, "MAX_REPLY_BYTES", 1024 * 1024)

    async def go():
        client = mcp_client.StdioMCPClient("fake", [sys.executable, "-I", str(server), str(log)], timeout_s=30)
        try:
            sizes = [len((await client.call("t", {"n": n}))["text"]) for n in (1000, 200_000)]
            with pytest.raises(RuntimeError, match="larger than 1 MB"):
                await client.call("t", {"n": 3_000_000})
            return sizes, len((await client.call("t", {"n": 1000}))["text"])
        finally:
            await client.close()

    assert asyncio.run(go()) == ([1000, 200_000], 1000)
    assert log.read_text().count("call") == 4  # the tool with the long reply ran once
    assert mcp_client.StdioMCPClient("x", ["y"])._proc is None


def test_the_limit_of_a_reply_is_16_mb():
    from tribos.tools import mcp_client

    assert mcp_client.MAX_REPLY_BYTES == 16 * 1024 * 1024


# --- Lists do not hold up the server ------------------------------------------------------------------------------------

def test_a_slow_list_does_not_hold_up_other_requests(tmp_path, monkeypatch):
    from app.backend.routers import campaigns, jobs

    threads = []

    class Slow:
        def list(self, *a, **kw):
            threads.append(threading.current_thread())
            time.sleep(0.3)
            return []

    monkeypatch.setattr(jobs, "get_job_manager", Slow)
    monkeypatch.setattr(campaigns, "get_campaign_manager", Slow)

    async def go(call):
        gaps, last = [], time.monotonic()
        task = asyncio.create_task(call)
        while not task.done():
            await asyncio.sleep(0.01)
            gaps.append(time.monotonic() - last)
            last = time.monotonic()
        return await task, max(gaps)

    for call in (jobs.list_jobs(status=None, thread_id=None, limit=50, user_id="u"), campaigns.list_campaigns(limit=50, user_id="u")):
        _, gap = asyncio.run(go(call))
        assert gap < 0.25
    assert len(threads) == 2 and threading.main_thread() not in threads


def test_the_job_list_does_not_read_the_answers(tmp_path, monkeypatch):
    store = jobs_mod.JobStore(str(tmp_path))
    jid = store.create("u", {"message": "q"})["job_id"]
    store.update(jid, status="succeeded", result={"response": "x" * 1000})
    seen: list[str] = []
    real = store._connect

    @contextlib.contextmanager
    def traced():
        with real() as conn:
            conn.set_trace_callback(seen.append)
            yield conn

    monkeypatch.setattr(store, "_connect", traced)
    (job,) = store.list("u")
    assert store.get(jid, with_result=False)["status"] == job["status"] == "succeeded" and "result" not in job
    assert not any("result_json" in sql or "*" in sql for sql in seen if sql.startswith("SELECT"))
    assert store.get(jid)["result"] == {"response": "x" * 1000}
