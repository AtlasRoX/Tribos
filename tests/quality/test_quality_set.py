"""The checks and the reading of questions may not get worse than the stored counts (tests/quality/baseline.json)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location("quality_runner", Path(__file__).with_name("runner.py"))
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)
STORED = json.loads(runner.BASELINE.read_text(encoding="utf-8"))


@pytest.mark.slow
@pytest.mark.parametrize("group", list(runner.GROUPS))
def test_no_count_is_worse_than_the_stored_one(group):
    now = runner.GROUPS[group]()
    assert now["cases"] == STORED[group]["cases"], "the data changed: store the baseline of the unchanged code again"
    assert not runner.worse(group, now, STORED[group])
    # A question that is answered for the first time needs a reviewed answer in reading.json before it counts.
    assert set(now.get("unjudged", {})) <= set(STORED[group].get("unjudged", {}))


def test_a_worse_count_is_found_and_named():
    stored = {"missed": {"a": "x"}, "false_alarms": {}, "right": 3}
    assert not runner.worse("g", {"missed": {"b": "y"}, "false_alarms": {}, "right": 3}, stored)
    found = runner.worse("g", {"missed": {"a": "x", "b": "y"}, "false_alarms": {"c": "z"}, "right": 2}, stored)
    assert [f.split(";")[0] for f in found] == ["g: missed 1 -> 2", "g: false_alarms 0 -> 1", "g: right 3 -> 2"]
    assert "b: y" in found[0] and "a: x" not in found[0]


def _module(name):
    spec = importlib.util.spec_from_file_location(f"quality_{name}", Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_reference_answers_are_what_scipy_calculates():
    references, questions = _module("references").REFERENCES, runner.load("questions")["questions"]
    assert len(references) == len(questions) == 12
    for calculate, question in zip(references, questions, strict=True):
        assert calculate() == pytest.approx(question["answers"], rel=1e-6), question["field"]


def test_the_live_grader_reads_the_recorded_answers():
    live, questions = _module("live"), {q["id"]: q for q in runner.load("questions")["questions"]}
    recorded = {a["id"]: a for a in runner.load("answers") if len(a["id"]) == len("live12/01")}
    for name, answer in recorded.items():
        question = questions[int(name[-2:])]
        assert not live.grade(question, answer["right"]), name
        for changed in answer["wrong"]:
            assert any(part.startswith(f"({changed['part']})") for part in live.grade(question, changed["text"])), name
