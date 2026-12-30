"""A reply in which the bracket behind "args" is missing is read without asking the model again."""

from __future__ import annotations

import pytest

from tribos.agentic.engineering_loop import _in_place
from tribos.agentic.llm import extract_json

SLIP = ('{"think": "Need the current", "calls": [{"id": "n1", "tool": "calcula_run_python", "args": {"code": "r={\'a\': 1}\\nprint(r)", '
        '"purpose": "the current"}, {"last": false}]}')


def test_the_calls_of_such_a_reply_are_read():
    reply = _in_place(extract_json(SLIP))
    assert [c["id"] for c in reply["calls"]] == ["n1"] and reply["calls"][0]["args"]["code"] == "r={'a': 1}\nprint(r)"
    assert reply["last"] is False


def test_a_correct_reply_stays_as_it_is():
    reply = {"think": "x", "calls": [{"id": "n1", "tool": "t", "args": {"a": 1}, "purpose": "p"}], "last": True}
    assert _in_place(reply) == reply
    assert _in_place({"finish": {}}) == {"finish": {}}


def test_two_objects_without_a_key_are_not_guessed_at():
    with pytest.raises(ValueError):
        extract_json('{"a": {"b": 1}, {"c": 2}}')
