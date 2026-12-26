"""Compound names read by OPSIN (tribos/physis/opsin.py): what is sent to it, what happens when it is missing or fails,
and, where Java is installed, the structures themselves. Only the last group starts Java."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from tribos.physis import opsin

needs_java = pytest.mark.skipif(not opsin.available(), reason="OPSIN needs Java")


@pytest.fixture
def fresh(monkeypatch):
    """An empty cache and a command that no test starts."""
    monkeypatch.setattr(opsin, "_read", {})
    monkeypatch.setattr(opsin, "_command", lambda: ("java", "-jar", "opsin.jar"))


def _answers(monkeypatch, table: dict[str, str], **result) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(command, *, input, **kwargs):  # noqa: A002 - the name subprocess.run uses
        assert kwargs["timeout"] == opsin.TIMEOUT_S and not kwargs.get("shell")
        names = input.splitlines()
        calls.append(names)
        out = "".join(f"{table.get(n, '')}\n" for n in names)
        return SimpleNamespace(**{"stdout": out, "returncode": 0, **result})

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_all_names_go_in_one_call_and_are_read_once(monkeypatch, fresh):
    calls = _answers(monkeypatch, {"ethyl acetate": "CCOC(C)=O"})
    assert opsin.structures(["ethyl  acetate", "nonsense", "ethyl acetate"]) == {"ethyl acetate": "CCOC(C)=O"}
    assert opsin.structures(["ethyl acetate", "nonsense"]) == {"ethyl acetate": "CCOC(C)=O"}
    assert calls == [["ethyl acetate", "nonsense"]]  # an unread name is remembered too


def test_a_name_cannot_add_a_line_and_the_input_is_bounded(monkeypatch, fresh):
    calls = _answers(monkeypatch, {})
    opsin.structures(["ethanol\nmethanol", "", "x" * (opsin.MAX_LENGTH + 1), *(f"name{i}" for i in range(100))])
    assert calls[0][0] == "ethanol methanol" and len(calls[0]) == opsin.MAX_NAMES
    assert all(0 < len(n) <= opsin.MAX_LENGTH for n in calls[0])


@pytest.mark.parametrize("result", [{"returncode": 1}, {"stdout": "CCO\n"}])
def test_a_failed_call_reads_nothing_and_is_not_remembered(monkeypatch, fresh, result):
    _answers(monkeypatch, {"ethanol": "CCO"}, **result)
    assert opsin.structures(["ethanol", "methanol"]) == {}
    _answers(monkeypatch, {"ethanol": "CCO", "methanol": "CO"})
    assert opsin.structures(["ethanol", "methanol"]) == {"ethanol": "CCO", "methanol": "CO"}


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("java", 20), FileNotFoundError("java")])
def test_a_call_that_does_not_return_reads_nothing(monkeypatch, fresh, error):
    def run(*args, **kwargs):
        raise error

    monkeypatch.setattr(subprocess, "run", run)
    assert opsin.structures(["ethanol"]) == {}


def test_without_java_nothing_is_started(monkeypatch):
    monkeypatch.setattr(opsin, "_read", {})
    monkeypatch.setattr(opsin.shutil, "which", lambda *args, **kwargs: None)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: pytest.fail("a program was started"))
    opsin._command.cache_clear()
    try:
        assert not opsin.available() and opsin.structures(["ethyl acetate"]) == {}
    finally:
        opsin._command.cache_clear()


def test_names_in_running_text():
    text = "What is needed to make methyl 2-methylbenzoate, hex-2-ynoic acid and toluene from a plain block?"
    assert opsin.name_candidates(text) == ["methyl 2-methylbenzoate", "hex-2-ynoic acid", "toluene"]


@needs_java
@pytest.mark.parametrize(("name", "smiles"), [
    ("methyl prop-2-ynoate", "COC(=O)C#C"),
    ("2-methylbenzoic acid", "Cc1ccccc1C(=O)O"),
    ("(2R)-butan-2-ol", "CC[C@@H](C)O"),
])
def test_opsin_reads_the_name(name, smiles):
    from rdkit import Chem

    read = opsin.structures([name, "not a compound"])
    assert set(read) == {name} and Chem.CanonSmiles(read[name]) == Chem.CanonSmiles(smiles)
