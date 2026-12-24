"""Model-written code without OS-level isolation is refused unless the operator says this is local development."""

from __future__ import annotations

import logging

import pytest

from tribos.agentic.sandbox import appcontainer, container, gateway
from tribos.agentic.sandbox.backends import ENGINE_SAGE


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    for name in ("TRIBOS_SANDBOX_ALLOW_UNISOLATED", "TRIBOS_SANDBOX_STRICT_LIMITS", "TRIBOS_SANDBOX_BACKEND"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def no_boundary(monkeypatch):
    monkeypatch.setattr(container, "container_available", lambda: (False, "no docker"))
    monkeypatch.setattr(appcontainer, "appcontainer_available", lambda: (False, "not Windows"))


def test_auto_refuses_to_fall_back_to_a_plain_subprocess(no_boundary):
    report = gateway.execute("result = 1 + 1")
    assert report["status"] == "failed" and report["result"] is None
    assert "no docker" in report["error"] and "TRIBOS_SANDBOX_ALLOW_UNISOLATED=1" in report["error"]
    status = gateway.isolation_status()
    assert status["backend"] is None and status["os_isolated"] is False and status["refused_reason"]


@pytest.mark.parametrize("strict", ["0", "1"])
def test_the_subprocess_backend_must_be_allowed_even_when_it_is_chosen(monkeypatch, strict):
    monkeypatch.setenv("TRIBOS_SANDBOX_BACKEND", "subprocess")
    monkeypatch.setenv("TRIBOS_SANDBOX_STRICT_LIMITS", strict)
    assert gateway.execute("result = 1 + 1")["status"] == "failed"
    monkeypatch.setenv("TRIBOS_SANDBOX_ALLOW_UNISOLATED", "1")
    report = gateway.execute("result = 1 + 1")
    assert report["status"] == "ok" and report["limits"]["os_isolated"] is False


def test_sagemath_must_be_allowed_too(monkeypatch):
    backend, reason = gateway._select_backend(ENGINE_SAGE)
    assert backend is None and "TRIBOS_SANDBOX_ALLOW_UNISOLATED=1" in str(reason)
    monkeypatch.setenv("TRIBOS_SANDBOX_ALLOW_UNISOLATED", "1")
    assert gateway._select_backend(ENGINE_SAGE)[0].name == "sage"


def test_local_development_falls_back_with_a_warning(monkeypatch, no_boundary, caplog):
    monkeypatch.setenv("TRIBOS_SANDBOX_ALLOW_UNISOLATED", "1")
    monkeypatch.setattr(gateway, "_UNISOLATED_WARNED", False)
    with caplog.at_level(logging.WARNING, logger=gateway.__name__):
        backend, _ = gateway._select_backend("python")
    assert backend.name == "subprocess" and "NOT an OS-level isolation boundary" in caplog.text


@pytest.mark.parametrize(("docker", "expected"), [(True, "container"), (False, "appcontainer")])
def test_isolated_backends_need_no_permission(monkeypatch, docker, expected):
    monkeypatch.setattr(container, "container_available", lambda: (docker, ""))
    monkeypatch.setattr(appcontainer, "appcontainer_available", lambda: (True, ""))
    backend, reason = gateway._select_backend("python")
    assert backend.name == expected and backend.os_isolated and reason is None
