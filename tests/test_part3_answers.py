"""Whole answers in every script, nested task lists, and sandbox runs that fit, stop, clean up and name their isolation."""

from __future__ import annotations

import asyncio
import math
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.test_part2_answers import answer, titles
from tribos.agentic import engineering_loop
from tribos.agentic.sandbox import appcontainer, process, runner
from tribos.agentic.sandbox import gateway as gw
from tribos.agents.orchestration.whole_answer import lost_from, settle_cut_off
from tribos.extensions import sandbox as sandbox_ext
from tribos.scientific import worker as worker_mod
from tribos.scientific.worker import ExecutionJobRequest, PythonExecutionWorker
from tribos.verify.formal import isolation
from tribos.writer.outline import task_outline

# ------------------------------------------------------------------------------------------------- a revision is whole


def wrong(claim: str) -> list[Any]:
    return [SimpleNamespace(claim=claim, sentence=claim, description="")]


SAG = "The deflection at midspan is 17.6 mm."
WORKING = f"## Working\nThe largest bending moment of the beam is $M = 12.5$ kN m at midspan.\n{SAG}\n\n"
SCRIPTS = {
    "cyrillic": "## Решение\nНаибольший изгибающий момент равен $M = 12.5$ kN m в середине.\n\n## Прогиб\nПрогиб равен 17.6 mm.\n\n"
                "## Напряжение\nНаибольшее напряжение равно 125 MPa в крайнем волокне.\n",
    "bengali": "## সমাধান\nসর্বোচ্চ বাঁকানো ভ্রামক $M = 12.5$ kN m মাঝখানে।\n\n## বিচ্যুতি\nবিচ্যুতি হলো 17.6 mm.\n\n"
               "## পীড়ন\nসর্বোচ্চ পীড়ন 125 MPa বাইরের তন্তুতে।\n",
    "chinese": "## 弯矩\n梁中点的最大弯矩为 12.5 kN m。\n\n## 挠度\n中点挠度为 17.6 mm。\n\n## 应力\n最大弯曲应力为 125 MPa，位于外侧纤维处。\n",
}


@pytest.mark.parametrize("draft", [
    WORKING + "## Answer\n\n$$\\sigma = \\frac{M}{W} = 125\\ \\text{MPa}$$\n",
    WORKING + "**Answer**\n- M = 12.5 kN m\n- σ = 125 MPa\n",
    WORKING + "**Answer:**\n\n$$x = 3.21\\ \\text{m},\\quad y = 4.56\\ \\text{m}$$\n",
    WORKING + "## The result\n$$y = Ax$$\n",
    WORKING + "### $M(x)$\n$M(x) = Px/2$ for $x < L/2$\n",
])
def test_a_heading_of_small_words_or_a_formula_is_found_again(draft):
    assert lost_from(draft, draft.replace("17.6", "1.76"), wrong(SAG)) is None


@pytest.mark.parametrize("script, claim", [("cyrillic", "Прогиб равен 17.6 mm."), ("bengali", "বিচ্যুতি হলো 17.6 mm."),
                                           ("chinese", "中点挠度为 17.6 mm。")])
def test_an_answer_in_another_script_can_be_corrected_but_not_shortened(script, claim):
    draft = SCRIPTS[script]
    revised = draft.replace("17.6", "1.76")
    assert lost_from(draft, revised, wrong(claim)) is None
    assert lost_from(draft, revised, wrong("nothing like it")) is None
    assert lost_from(draft, "## " + revised.split("## ")[1] + "## " + revised.split("## ")[2], wrong(claim))
    assert lost_from(draft, revised[:revised.rindex("\n", 0, -1)] + "\n...\n", wrong(claim))


def test_the_end_of_an_answer_may_get_another_heading_but_not_go():
    draft = WORKING + "## Answer\n\n$$W = 100\\ \\text{cm}^3,\\quad \\sigma = 125\\ \\text{MPa}$$\n"
    fixed = draft.replace("17.6", "1.76")
    assert lost_from(draft, fixed.replace("## Answer", "## Final answer"), wrong(SAG)) is None
    assert lost_from(draft, fixed.replace("## Answer", "In short:"), wrong(SAG)) is None
    assert "Answer" in lost_from(draft, fixed.split("## Answer")[0], wrong(SAG))


DERIVED = ("### (a) Bending moment\nBy symmetry each support carries $P/2$. The moment at midspan is therefore $M = PL/4$.\n\n"
           "### (b) Stress\nThe flexure formula gives $\\sigma = Mc/I = PLc/(4I)$ at the outer fibre.\n\n")
PART_C = ("### (c) Deflection\nThe elastic line of a simply supported beam under a central load follows from integrating the moment twice, "
          "with the slope zero at midspan and the deflection zero at the supports.\nThe deflection at midspan is 17.6 mm.\n"
          "The usual limit of the span divided by 360 is a common check of the stiffness of such a beam in buildings, and the "
          "engineer should compare the calculated deflection with it before the section is chosen.")


@pytest.mark.parametrize("remark", ["(unchanged)", "...", "[...]", "No change needed.", "Correct as stated before.", "See above.",
                                    "The moment is as in the previous answer.", "(без изменений)", "",
                                    "Kept from the first version.", "This part is fine and needs no edit."])
def test_a_label_without_its_content_is_a_lost_part(remark):
    revised = f"### (a) Bending moment\n{remark}\n\n### (b) Stress\n{remark}\n\n{PART_C.replace('17.6', '1.76')}"
    assert "part (a)" in (lost_from(DERIVED + PART_C, revised, wrong(SAG)) or "")
    assert "part (a)" in (lost_from(DERIVED + PART_C, revised, None) or "")  # a rewrite has no list of defects


def test_what_looks_like_a_remark_may_be_the_answer():
    draft = "(a) The pressure does not change.\n\n(b) The largest deflection at midspan is 17.6 mm."
    revised = "(a) The pressure stays the same.\n\n(b) The largest deflection at midspan is 1.76 mm."
    assert lost_from(draft, revised, wrong("The largest deflection at midspan is 17.6 mm.")) is None
    assert lost_from(draft, revised.replace("The pressure stays the same", "Unchanged"),
                     wrong("The largest deflection at midspan is 17.6 mm."))


def test_a_short_verdict_may_change_with_the_value_it_rests_on():
    stress = "The stress is $\\sigma = 120$ MPa."
    draft = f"(a) {stress}\n\n(b) It is safe, because 120 MPa < 250 MPa.\n\n(c) The mass is 12 kg."
    revised = "(a) The stress is $\\sigma = 320$ MPa.\n\n(b) It fails.\n\n(c) The mass is 12 kg."
    assert lost_from(draft, revised, wrong(stress)) is None
    assert "part (c)" in lost_from(draft, revised.replace("The mass is 12 kg", "Kept"), wrong(stress))


def test_a_part_that_is_only_a_formula_counts():
    draft = f"### Force\n$N = 40.5$\n\n### Deflection\n{SAG}"
    revised = "### Deflection\nThe deflection at midspan is 1.76 mm."
    assert "Force" in lost_from(draft, revised, wrong(SAG))
    assert lost_from(draft, f"{revised}\n$N = 40.5$", wrong(SAG)) is None
    twice = f"{SAG}\n### Result\n$M = 30.5$\n### Result\n$N = 40.5$"
    fixed = twice.replace("17.6", "1.76")
    assert lost_from(twice, fixed, wrong(SAG)) is None
    assert "Result" in lost_from(twice, fixed[:fixed.rindex("###")], wrong(SAG))


def test_a_similar_heading_of_another_part_does_not_stand_for_a_lost_one():
    draft = ("### How the beam is loaded\nA central load of 5 kN acts downwards on the upper flange.\n\n"
             f"### How the beam is supported\nA pin carries the left end and a roller the right one.\n\n### Deflection\n{SAG}")
    fixed = draft.replace("17.6", "1.76")
    assert lost_from(draft, fixed, wrong(SAG)) is None
    without = fixed[:fixed.index("### How the beam is supported")] + fixed[fixed.index("### Deflection"):]
    assert "supported" in lost_from(draft, without, wrong(SAG))


def test_a_part_may_be_said_shorter_and_get_headings_of_its_own():
    whole = DERIVED + PART_C.replace("17.6", "1.76")
    shorter = whole.replace("By symmetry each support carries $P/2$. The moment at midspan is therefore $M = PL/4$.",
                            "With $P/2$ at each support, $M = PL/4$ at midspan.")
    assert lost_from(DERIVED + PART_C, shorter, wrong(SAG)) is None
    nested = whole.replace("### (b) Stress\n", "### (b) Stress\n#### From the flexure formula\n")
    assert lost_from(DERIVED + PART_C, nested, wrong(SAG)) is None


def test_two_questions_with_the_same_letters_are_told_apart():
    first = "### 1. Beam\n(a) The moment is PL/4 at midspan of the beam.\n(b) The stress follows from the flexure formula.\n\n"
    second = "### 2. Column\n(a) Euler gives the critical load of the column.\n(b) The slenderness decides whether it holds.\n"
    draft = f"{first}{second}\n{SAG}"
    assert lost_from(draft, draft.replace("17.6", "1.76"), wrong(SAG)) is None
    assert "part (a)" in lost_from(draft, f"### 1. Column\n{second.split(chr(10), 1)[1]}\n{SAG.replace('17.6', '1.76')}", wrong(SAG))


@pytest.mark.parametrize("reply", ["(unchanged)", "..."])
def test_a_reply_that_keeps_only_the_labels_does_not_become_the_answer(monkeypatch, tmp_path, reply):
    draft = (DERIVED + PART_C).replace("17.6 mm", "$\\delta = \\frac{5000 \\times 3^3}{48 \\times 200\\times10^9 \\times 8.0\\times10^{-6}} "
                                                  "= 17.6\\ \\text{mm}$")
    emptied = f"### (a) Bending moment\n{reply}\n\n### (b) Stress\n{reply}\n\n{draft[draft.index('### (c)'):].replace('17.6', '1.76')}"
    res, events, _calls = answer(monkeypatch, tmp_path, [(draft, "stop"), (emptied, "stop")])
    assert "PL/4" in res.response and any("not complete" in t for t in titles(events))


def test_a_long_answer_is_compared_quickly():
    draft = "## Values\n" + "".join(f"- item{i}: $x_{{{i}}} = {i}.37$ mm\n" for i in range(1500))
    started = time.perf_counter()
    assert lost_from(draft, draft.replace(" 5.37", " 5.38"), wrong("item5: $x_{5} = 5.37$ mm")) is None
    reworded = draft.replace("- item", "- The item ").replace(" 5.37", " 5.38")
    assert lost_from(draft, reworded, wrong("item5: $x_{5} = 5.37$ mm")) is None
    assert time.perf_counter() - started < 8  # each took 26 s and more when every value was compared with every other


# -------------------------------------------------------------------------------------------- the end of a cut answer

CUT = "The deflection at midspan is 17.6 mm, by integrating the moment twice.\n\nThe bending stress is found from the flexure formula, and it"
OPEN = "Find the deflection, then the bending stress and the shear stress in the web."
LETTERED = "Find (a) the deflection, (b) the bending stress and (c) the shear stress."


def cut_off_after(question: str, after: str, before: str = CUT) -> str:
    run = SimpleNamespace(cut_off="the answer reached the output limit", answer_outline=[], resolved_query=question, query=question)
    settle_cut_off(run, before, after)
    return run.cut_off


@pytest.mark.parametrize("question, after, whole", [
    (OPEN, CUT.replace(", and it", ".").replace("17.6", "1.76"), False),  # only tidied
    (LETTERED, CUT.replace(", and it", ".").replace("17.6", "1.76"), False),
    (OPEN, CUT + " grows with the distance.", False),
    (OPEN, CUT.replace("17.6", "1.76") + " is 35.2 MPa.\n\nThe shear stress in the web is 2.1 MPa.", True),
    (OPEN, "Something else entirely, which says nothing about the place of the cut.", False),  # cannot be decided
    (LETTERED, "(a) 1.76 mm.\n\n(b) From the flexure formula, 35.2 MPa.\n\n(c) 2.1 MPa.", True),
    (LETTERED, "(a) 1.76 mm.\n\n(b) From the flexure formula, 35.2 MPa.\n\n(c) ...", False),
])
def test_the_mark_of_a_cut_answer_goes_only_when_more_was_written(question, after, whole):
    assert (cut_off_after(question, after) == "") is whole


@pytest.mark.parametrize("mark", ["### 1({}) Part", "### 1{}. Part", "(1{})", "**Part 1{}:**", "**1 ({})**"])
def test_a_label_of_two_levels_is_read(mark):
    question = "1. For the beam find (a) the moment (b) the shear."
    question += " 2. Find the load."
    whole = f"{mark.format('a')}\n3 kN m\n\n{mark.format('b')}\n5 kN\n\n### 2. Load\n7 kN"
    assert cut_off_after(question, whole, whole.split("### 2.")[0]) == ""
    assert cut_off_after(question, whole.split("### 2.")[0], whole.split("### 2.")[0])


def test_labels_that_were_there_before_the_cut_prove_nothing():
    before = "(a) 1.76 mm.\n\n(b) 35.2 MPa.\n\n(c) The shear stress in the web follows from the shear force, and it"
    assert cut_off_after(LETTERED, before.replace(", and it", "."), before)
    assert cut_off_after("1. A beam. (a) Find M. (b) Find s. 2. A column. (a) Find P. (b) Find s.",
                         "1. Beam\n(a) 3 kN m\n(b) 5 MPa", "1. Beam\n(a) 3 kN m")


# ------------------------------------------------------------------------------------------------- lists inside a list


@pytest.mark.parametrize("question, labels", [
    ("(a) Find the moment. (b) Find the tip deflection for (i) steel and (ii) aluminium. (c) Find it for 8 kN.", "a b c"),
    ("1. A beam. (a) Find M. (b) Find s. 2. A column. (a) Find P. (b) Find s.", "1a 1b 2a 2b"),
    ("1.(a) Find M. (b) Find s. 2.(a) Find P. (b) Find s.", "1a 1b 2a 2b"),
    ("1. For the beam:\n   a. find M\n   b. find s\n2. For the column:\n   a. find P\n   b. find s", "1a 1b 2a 2b"),
    ("Problem 1\nA beam.\n(a) Find M\n(b) Find s\nProblem 2\nA column.\n(a) Find P\n(b) Find s", "1a 1b 2a 2b"),
    ("(a) Find x. (b)(i) Find y. (ii) Find z. (c) Find w.", "a bi bii c"),
    ("1. For the beam find (a) the moment (b) the shear. 2. For the column find (a) the load (b) the slenderness", "1a 1b 2a 2b"),
    ("(a) Find:\n\n(i) the stress\n\n(ii) the strain\n\n(b) Plot it.", "ai aii b"),
    ("1. Derive x. 2. (a) Find y. (b) Find z. 3. Plot x.", "1 2a 2b 3"),
    ("1. Find a: 1) this 2) that 2. Find b 3. Find c", "1 2 3"),
    (" ".join(f"({c}) Find x{c}." for c in "abcdefghijk"), "a b c d e f g h i j k"),
    ("i. Find p ii. Find q iii. Find r iv. Find s v. Find t vi. Find u", "i ii iii iv v vi"),
    ("(i) Find p. (ii) Find q. (iii) Find r. (iv) Find v. (v) Find w.", "i ii iii iv v"),
    ("(h) no (a) Find x. (b) Find y.", "a b"),
    ("The ratio is 1. (a) Find x. (b) Find y if the ratio is 2. (c) Find z.", "a b c"),
    ("(a) Find x with Eq. (1). (b) Find y with Eq. (2) and Fig. 2 (a). (c) Find z.", "a b c"),
    ("1. Solve the equation.\n2. Check it in the equation.\n3. Plot x.", "1 2 3"),
    ("(a) Find x (b) Find y\n\nThe data: (i) steel (ii) brass", "a b"),
    ("The function f (x) is given. Compute 2.5 + 3.1.", ""),
])
def test_no_part_is_lost_in_a_nested_list(question, labels):
    assert " ".join(label for label, _text in task_outline(question)) == labels


def test_a_letter_at_the_end_of_a_task_is_not_the_next_mark():
    outline = dict(task_outline("(i) Find p. (ii) Find q. (iii) Find r. (iv) Find v. (v) Find w."))
    assert outline["iv"] == "Find v." and outline["v"] == "Find w."


def test_a_list_inside_one_task_stays_in_its_text():
    outline = dict(task_outline("(a) Find M. (b) Find the deflection for (i) steel and (ii) aluminium. (c) Find it for 8 kN."))
    assert outline["b"] == "Find the deflection for (i) steel and (ii) aluminium." and outline["c"] == "Find it for 8 kN."


def test_the_engineering_loop_sees_the_open_part_after_a_sub_list():
    question = "(a) Find the moment. (b) Find the deflection for (i) steel and (ii) aluminium. (c) Find the deflection for 8 kN."
    done = {"results": [{"part": "a", "value": 1}, {"part": "b", "value": 2}]}
    assert [p["part"] for p in engineering_loop.open_parts(question, done)] == ["c"]
    done = {"results": [{"part": "a", "value": 1}, {"part": "b(i)", "value": 2}, {"part": "b(ii)", "value": 3}]}
    assert [p["part"] for p in engineering_loop.open_parts(question, done)] == ["c"]
    done["not_done"] = [{"part": "b(iii)", "reason": "no E"}]
    assert [p["part"] for p in engineering_loop.open_parts(question, done)] == ["b", "c"]
    done = {"results": [{"part": "a", "value": 1}], "not_done": [{"part": "b", "reason": "no E"}]}
    assert [p["part"] for p in engineering_loop.open_parts(question, done)] == ["b", "c"]
    romans = "(i) Find the load. (ii) Find the moment. (iii) Find the stress."
    assert [p["part"] for p in engineering_loop.open_parts(romans, {"results": [{"part": "ii", "value": 1}]})] == ["i", "iii"]
    exam = "1. A beam. (a) Find M. (b) Find s. 2. A column. (a) Find P. (b) Find s."
    done = {"results": [{"part": "1(a)", "value": 1}, {"part": "1b", "value": 2}, {"part": "2 (a)", "value": 3}]}
    assert [p["part"] for p in engineering_loop.open_parts(exam, done)] == ["2b"]


# ------------------------------------------------------------------------------------------------- the sandbox

UNISOLATED = {"TRIBOS_SANDBOX": "on", "TRIBOS_SANDBOX_BACKEND": "subprocess", "TRIBOS_SANDBOX_ALLOW_UNISOLATED": "1"}


@pytest.fixture
def sandbox_on(monkeypatch):
    for name, value in UNISOLATED.items():
        monkeypatch.setenv(name, value)


def test_a_dataset_larger_than_the_write_budget_can_be_read(tmp_path, monkeypatch):
    data = tmp_path / "big.csv"
    data.write_bytes(b"1\n" * 2**20)
    copies: list[int] = []
    real = process.shutil.copyfile
    monkeypatch.setattr(process.shutil, "copyfile", lambda *a: (copies.append(1), real(*a))[1])
    files = {"big.csv": str(data), "ds_0123456789ab.csv": str(data)}
    read = runner.run_code("result = [len(open(n).read()) for n in ('big.csv', 'ds_0123456789ab.csv')]\n", files, max_disk_mb=1)
    assert read["status"] == "ok" and read["result"] == [2**21, 2**21]
    assert len(copies) == 1  # the second name is a link to the first copy


def test_what_the_code_writes_still_counts(tmp_path, monkeypatch):
    data = tmp_path / "big.csv"
    data.write_bytes(b"1\n" * 2**20)

    def spawn(argv, *, cwd, stdout, stderr, env, **_kw):  # writes past the guard inside the child
        return runner._spawn_subprocess(
            [sys.executable, "-c", "open('more.bin', 'wb').write(b'x' * 2 * 2**20)"], cwd=cwd, env=env, stdout=stdout, stderr=stderr)

    report = runner.run_code("result = 1\n", {"big.csv": str(data)}, max_disk_mb=1, spawn=spawn)
    assert report["status"] == "error" and f"wrote {2 * 2**20} bytes" in report["error"]


def test_the_note_counts_what_it_does_not_name():
    report = {"result": 1, "tables": [{"rows": ["x" * 1000]} for _ in range(12)], "notes": []}
    assert gw._fit_payload(report, 100)
    assert "table 10 and 2 more" in report["notes"][0]["text"]
    figures = [{"name": f"f{i}", "png_base64": "x", "svg": "y" * 1000} for i in range(12)]
    report = {"result": 1, "figures": figures, "notes": []}
    assert gw._fit_payload(report, 200) and "and 2 more was too large" in report["notes"][0]["text"]
    report = {"result": 1, "tables": [{"rows": ["x" * 1000]} for _ in range(3)], "notes": []}
    assert gw._fit_payload(report, 100) and "more" not in report["notes"][0]["text"]


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(sys, "platform", "win32")
    for module in (appcontainer, isolation):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda _s: None))
    monkeypatch.setattr(appcontainer, "_probe_result", None)
    monkeypatch.setattr(appcontainer, "_probe_again_at", 0.0)
    return now


@pytest.mark.parametrize("first", [OSError(1455, "The paging file is too small"), appcontainer._NoAnswer("did not finish in time")])
def test_a_check_that_did_not_finish_is_made_again(clock, monkeypatch, first):
    answers: list[Any] = [first, (True, "ok")]

    def probe():
        value = answers.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(appcontainer, "_probe", probe)
    available, reason = appcontainer.appcontainer_available()
    assert not available and "made again" in reason
    assert not appcontainer.appcontainer_available()[0] and len(answers) == 1  # not at once: each check costs time
    clock[0] += 31
    assert appcontainer.appcontainer_available() == (True, "ok")
    clock[0] += 1e6
    assert appcontainer.appcontainer_available() == (True, "ok") and not answers


def test_a_container_that_does_not_isolate_is_a_final_answer(clock, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(appcontainer, "_probe", lambda: (calls.append(1) is not None, "it reached the registry"))
    appcontainer.appcontainer_available()
    clock[0] += 1e6
    assert appcontainer.appcontainer_available() == (False, "it reached the registry") and len(calls) == 1


@pytest.mark.parametrize("outcome", ["time", "memory"])
def test_a_probe_process_that_breaks_gives_no_answer(monkeypatch, tmp_path, outcome):
    class Child:
        def wait(self, _timeout=None):
            if outcome == "time" and not self.killed:
                raise appcontainer.subprocess.TimeoutExpired("python", 1)
            return 1

        killed = False

        def kill(self):
            self.killed = True

    monkeypatch.setattr(appcontainer, "_grant_runtime", lambda: None)
    monkeypatch.setattr(appcontainer, "spawn", lambda *_a, **_k: Child())
    monkeypatch.setattr(appcontainer.tempfile, "mkdtemp", lambda prefix: str(tmp_path))
    with pytest.raises(appcontainer._NoAnswer):
        appcontainer._probe()


def test_lean_is_prepared_again_after_a_failure(clock, monkeypatch):
    ready = isolation.Isolation("appcontainer", argv=("lean",))
    answers = [(None, "a trial proof did not compile in there"), (ready, "")]
    monkeypatch.setattr(appcontainer, "appcontainer_available", lambda **_: (True, "ok"))
    monkeypatch.setattr(isolation, "_prepare", lambda _command: answers.pop(0))
    monkeypatch.setattr(isolation, "_PREPARED", {})
    monkeypatch.setattr(isolation, "_AGAIN_AT", {})
    command = {"argv": ["lean"], "cwd": None, "kind": "lean"}
    assert isolation._appcontainer(command)[0] is None and isolation._appcontainer(command)[0] is None and len(answers) == 1
    clock[0] += 31
    assert isolation._appcontainer(command)[0] is ready
    clock[0] += 1e6
    assert isolation._appcontainer(command)[0] is ready


ENDLESS = "x = 0\nwhile True:\n    x += 1\n"


def _until(condition, seconds: float = 20.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


def test_stopping_a_tool_call_stops_its_program(sandbox_on, monkeypatch):
    from tribos.tools.registry import ToolRegistry

    worker = PythonExecutionWorker(concurrency=1, container_engine="subprocess")
    monkeypatch.setattr(worker_mod, "_WORKER_INSTANCE", worker)
    registry = ToolRegistry()
    sandbox_ext.register_tools(registry)

    async def go() -> Any:
        call = asyncio.create_task(registry.execute("calcula_run_python", code=ENDLESS, timeout_s=60))
        assert await asyncio.to_thread(_until, lambda: bool(worker._active_procs))
        proc = next(iter(worker._active_procs.values()))
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        return proc

    proc = asyncio.run(go())
    assert _until(lambda: proc.poll() is not None and not worker._jobs, 10)  # its own limit is 60 s
    assert not worker._active_procs and not worker._cancelled and worker._pending_count == 0


def test_a_stop_before_the_program_starts_is_not_lost(monkeypatch):
    worker = PythonExecutionWorker(concurrency=1, container_engine="subprocess")
    job = ExecutionJobRequest(code="result = np.pi\n")
    killed, runs = [], []
    monkeypatch.setattr(worker_mod, "_kill_tree", killed.append)

    def execute(code, *, on_spawn, **_kw):
        runs.append(code)
        assert worker.cancel_job(job.job_id)  # the folder is being prepared: there is no process yet
        on_spawn("process")
        return {"status": "error", "error": "NameError: name 'np' is not defined"}

    monkeypatch.setattr(worker_mod, "_gateway_execute", execute)
    worker.execute_job_sync(job)
    assert killed == ["process"] and len(runs) == 1  # and no repaired version is started
    assert not worker.cancel_job(job.job_id)


def test_the_worker_threads_see_the_permission_of_the_request(monkeypatch):
    import contextvars

    asked = contextvars.ContextVar("asked", default="nobody")
    seen = []
    worker = PythonExecutionWorker(concurrency=1, container_engine="subprocess")
    monkeypatch.setattr(worker_mod, "_gateway_execute",
                        lambda code, **_kw: seen.append((asked.get(), threading.current_thread().name)) or {"status": "ok", "result": 1})

    async def go():
        asked.set("alice")
        await worker.execute_job(ExecutionJobRequest(code="result = 1"))

    asyncio.run(go())
    assert seen[0][0] == "alice" and seen[0][1].startswith("tribos-worker")


def test_a_worker_that_was_shut_down_is_replaced(monkeypatch):
    worker = PythonExecutionWorker(concurrency=1, container_engine="subprocess")
    monkeypatch.setattr(worker_mod, "_WORKER_INSTANCE", worker)
    assert worker_mod.get_python_worker() is worker
    worker.shutdown()
    assert not worker_mod.get_python_worker().closed


def test_the_maintenance_sweep_removes_folders_of_killed_runs(tmp_path, monkeypatch):
    from tribos.utils import maintenance

    old, new = tmp_path / "tribos-sbx-old", tmp_path / "tribos-sbx-new"
    for folder in (old, new):
        (folder / "work").mkdir(parents=True)
        (folder / "work" / "data.csv").write_text("1")
    os.utime(old, (time.time() - 86_400,) * 2)
    running = tmp_path / "tribos-sbx-solver"
    running.mkdir()
    os.utime(running, (time.time() - 7_300,) * 2)  # a solver job may take two hours
    monkeypatch.setattr(process.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setenv("TRIBOS_DATA_DIR", str(tmp_path / "data"))
    assert maintenance.run_maintenance(force=True)["sandbox"] == {"deleted": 1}
    assert not old.exists() and new.exists() and running.exists()


def test_the_desktop_engine_removes_them_when_it_starts(monkeypatch):
    from app.backend import desktop, warmup

    swept = []
    monkeypatch.setattr(warmup, "run", lambda _disabled: None)
    monkeypatch.setattr(warmup, "prepare_sandbox", lambda: None)
    monkeypatch.setattr(desktop.gc, "freeze", lambda: None)
    monkeypatch.setattr(process, "sweep_stale_runs", lambda: swept.append(1))
    desktop._load_the_rest({})
    assert swept == [1]


@pytest.mark.parametrize("backend, isolated", [("appcontainer", True), ("subprocess", False)])
def test_the_record_names_the_backend_that_ran_the_code(sandbox_on, monkeypatch, backend, isolated):
    ran = SimpleNamespace(name=backend, os_isolated=isolated,
                          run=lambda _request: {"status": "ok", "result": 4, "limits": {}})
    monkeypatch.setattr(gw, "_select_backend", lambda _engine: (ran, None))
    worker = PythonExecutionWorker(concurrency=1, container_engine="subprocess")
    worker.isolation_label = "docker container"  # what the computer has, not what was used
    monkeypatch.setattr(worker_mod, "_WORKER_INSTANCE", worker)
    report = sandbox_ext.run_calcula_python("result = 2 + 2").data
    assert report["runtime_manifest"]["isolation"].startswith(backend)
    assert report["policy"]["isolation"].startswith(backend) and report["policy"]["os_isolated"] is isolated
    assert ("no isolation" in report["policy"]["isolation"]) is not isolated
    assert report["policy"]["timeout_s"] and math.isfinite(report["policy"]["timeout_s"])


def test_code_that_was_refused_ran_nowhere(sandbox_on, monkeypatch):
    monkeypatch.setattr(worker_mod, "_WORKER_INSTANCE", PythonExecutionWorker(concurrency=1, container_engine="subprocess"))
    report = sandbox_ext.run_calcula_python("import subprocess\nresult = 1").data
    assert report["status"] == "policy_violation" and report["policy"] == {}
    assert "not run" in report["runtime_manifest"]["isolation"]


def test_a_stopped_docker_client_does_not_leave_its_container(monkeypatch):
    from tribos.agentic.sandbox import container
    from tribos.agentic.sandbox.backends import ExecutionRequest

    stopped = []

    class Client:
        returncode = None
        pid = 0

        def wait(self, timeout=None):
            self.returncode = 1
            return 1

        def poll(self):
            return self.returncode

    monkeypatch.setattr(container, "_container_engine", lambda: "docker")
    monkeypatch.setattr(container, "_stop_container", lambda _engine, name: stopped.append(name))
    monkeypatch.setattr(container, "kill_tree", lambda _proc: None)
    monkeypatch.setattr(container.subprocess, "Popen", lambda *_a, **_k: Client())
    container.ContainerBackend().run(ExecutionRequest(code="result = 1"))
    assert len(stopped) == 1


def test_the_card_of_a_run_does_not_call_every_backend_a_subprocess():
    card = Path(__file__).resolve().parents[1] / "web/src/components/agentic/SandboxAnalysisArtifact.tsx"
    text = card.read_text(encoding="utf-8")
    assert "policy.os_isolated === true" in text and "restricted Python subprocess" not in text
