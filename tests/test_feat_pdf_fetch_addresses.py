"""Full-text PDF links come from third-party indexes: the link and every redirect must lead to a public address (audit
finding S5)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from tribos.archivon import engine as eng
from tribos.tools import web_search

PUBLIC = "https://93.184.216.34/paper.pdf"


def _fetch(monkeypatch: pytest.MonkeyPatch, url: str, redirects: dict[str, str]) -> tuple[list[dict[str, Any]], list[str]]:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        if str(request.url) in redirects:
            return httpx.Response(302, headers={"location": redirects[str(request.url)]})
        return httpx.Response(200, content=b"%PDF-1.4", headers={"content-type": "application/pdf"})

    monkeypatch.setattr(eng, "_pdf_paragraphs", lambda _data: ["The blow-up criterion for Navier-Stokes " + "holds " * 40])
    monkeypatch.setenv("TRIBOS_ARCHIVON_PDF_FULLTEXT", "1")
    engine = eng.ArchivonEngine(transport=httpx.MockTransport(handler), check_integrity=False)
    passages = [{"title": "Paper A", "passage_id": "p1", "score": 1.0}]
    return asyncio.run(engine._pdf_passages(passages, ["navier", "stokes"], {"Paper A": url})), requested


@pytest.mark.parametrize("target", [
    "http://127.0.0.1/admin", "http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/", "http://[::1]/",
    "file:///etc/passwd",
])
def test_a_redirect_to_an_internal_address_is_not_requested(monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    passages, requested = _fetch(monkeypatch, PUBLIC, {PUBLIC: target})
    assert passages == [] and requested == [PUBLIC]


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/a.pdf", "http://169.254.169.254/a.pdf", "http://192.168.1.1/a.pdf"])
def test_an_internal_link_is_not_requested(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    assert _fetch(monkeypatch, url, {}) == ([], [])


def test_a_later_hop_is_checked_too(monkeypatch: pytest.MonkeyPatch) -> None:
    second = "https://93.184.216.34/second"
    passages, requested = _fetch(monkeypatch, PUBLIC, {PUBLIC: "/second", second: "http://127.0.0.1/"})
    assert passages == [] and requested == [PUBLIC, second]


def test_public_redirects_are_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    second = "https://93.184.216.34/second.pdf"
    passages, requested = _fetch(monkeypatch, PUBLIC, {PUBLIC: "/second.pdf"})
    assert len(passages) == 1 and requested == [PUBLIC, second]


def test_a_redirect_loop_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    passages, requested = _fetch(monkeypatch, PUBLIC, {PUBLIC: PUBLIC})
    assert passages == [] and len(requested) == eng.PDF_MAX_REDIRECTS + 1


def test_a_host_that_resolves_to_an_internal_address_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        async def resolve(*_args: Any, **_kwargs: Any) -> list[Any]:
            return [(0, 0, 0, "", ("127.0.0.1", 80))]

        monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", resolve)
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200))) as client:
            with pytest.raises(web_search.UnsafeURLError, match="non-public"):
                async with web_search.public_stream(client, "https://papers.example/a.pdf"):
                    pass

    asyncio.run(scenario())
