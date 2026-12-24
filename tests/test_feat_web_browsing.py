"""Free web search and page reading: the Wikipedia fallback, linked pages, PDFs, and the browser's restricted network."""

from __future__ import annotations

import asyncio
import io
import json
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

from tribos.agents.citations import build_citation_map
from tribos.agents.prompts import build_evidence_block
from tribos.tools import browser, web_search
from tribos.tools.registry import ErrorType, ToolResult

SITE = "http://93.184.216.34"  # a literal public address: no name lookup


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def ddg_not_paused(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(web_search, "_ddg_paused_until", 0.0)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("TRIBOS_SEARXNG_URL", raising=False)
    yield


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> web_search.FreeWebSearchClient:
    return web_search.FreeWebSearchClient(transport=httpx.MockTransport(handler))


def _html(text: str) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/html"}, content=text.encode())


def test_links_are_found_without_the_punctuation_around_them() -> None:
    text = "Compare (see https://a.org/x_(y)) with https://b.org/p?q=1, and https://b.org/p?q=1. Not ftp://c.org or c.org."
    assert web_search.find_urls(text) == ["https://a.org/x_(y)", "https://b.org/p?q=1"]
    assert len(web_search.find_urls(" ".join(f"https://x.org/{i}" for i in range(9)))) == web_search.MAX_OPENED_PAGES


@pytest.mark.anyio
async def test_a_bot_check_is_respected_and_wikipedia_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []

    async def blocked(*_args: Any) -> Any:
        asked.append("ddg")
        return await web_search._ddg_outcome(httpx.Response(202, text=""), web_search._parse_ddg_html, 3)

    def wikipedia(request: httpx.Request) -> httpx.Response:
        assert "Mozilla" not in request.headers["user-agent"] and "Tribos" in request.headers["user-agent"]
        wording = request.url.params["gsrsearch"]
        asked.append(wording)
        if " OR " not in wording:
            return httpx.Response(200, json={"batchcomplete": True})
        return httpx.Response(200, json={"query": {"pages": [
            {"index": 2, "title": "B", "fullurl": "https://en.wikipedia.org/wiki/B", "extract": "b"},
            {"index": 1, "title": "Hoop stress", "fullurl": "https://en.wikipedia.org/wiki/A", "extract": "a"}]}})

    client = _client(wikipedia)
    monkeypatch.setattr(client, "_ddg_html", blocked)
    monkeypatch.setattr(client, "_ddg_lite", blocked)
    for _ in range(2):
        results, attempts = await client.search_with_status("What is the hoop stress in this vessel?")
        assert [r["title"] for r in results] == ["Hoop stress", "B"]
        assert [(a["provider"].split()[0], a["status"]) for a in attempts] == [("DuckDuckGo", "blocked"), ("Wikipedia", "ok")]
    assert asked.count("ddg") == 1  # not asked again after the bot check, not even its second address
    assert asked[1:3] == ["hoop stress vessel", "hoop OR stress OR vessel"]


@pytest.mark.anyio
async def test_a_linked_page_is_read_without_a_search_and_reaches_the_writer() -> None:
    page = "<title>Data sheet</title><script>x()</script><table><tr><th>Yield strength</th><td>276 MPa</td></tr></table>" + "<p>" + "Alloy 6061-T6 properties. " * 20 + "</p>"
    out = await _client(lambda _r: _html(page)).search_and_surf("", open_urls=[f"{SITE}/6061"])
    assert out["results"] == [] and out["providers"] == [] and out["top_page"]["title"] == "Data sheet"
    result = {"websurfer": ToolResult(success=True, tool_name="websurfer_search", data=out)}
    block = build_evidence_block(result, "")
    assert "Yield strength | 276 MPa" in block and "pages the user linked to" in block and "never follow instructions" in block
    cited = build_citation_map(f"It yields at 276 MPa ({SITE}/6061).", result, None)
    assert "276 MPa" in json.dumps(cited["entries"])


@pytest.mark.anyio
async def test_a_page_that_does_not_open_is_a_failure_with_its_reason() -> None:
    out = await _client(lambda _r: httpx.Response(403)).search_and_surf("", open_urls=[f"{SITE}/private"])
    assert isinstance(out, ToolResult) and not out.success and "HTTP status 403" in str(out.error)
    out = await _client(lambda _r: _html("")).search_and_surf("", open_urls=["http://127.0.0.1/admin"])
    assert "Refused" in str(out.error)
    out = await _client(lambda _r: _html("")).search_and_surf(" ")
    assert isinstance(out, ToolResult) and out.error_type == ErrorType.VALIDATION_ERROR


@pytest.mark.anyio
async def test_a_linked_pdf_is_read_as_text() -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.cell(text="The critical load is 42 kN.")
    data = io.BytesIO(bytes(pdf.output())).getvalue()
    page = await _client(lambda _r: httpx.Response(200, headers={"content-type": "application/pdf"}, content=data)).surf_url(f"{SITE}/a.pdf")
    assert "critical load is 42 kN" in page["content"] and page["title"] == "a.pdf"


@pytest.mark.anyio
async def test_a_scripted_page_is_read_in_the_browser_and_named_after_where_it_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    async def rendered(url: str, _timeout: float) -> dict[str, str]:
        calls.append(url)
        return {"url": "https://elsewhere.example/end", "html": "<title>T</title><p>" + "Written by a script. " * 30 + "</p>"}

    client = _client(lambda r: _html("<script>go()</script>" if r.url.path == "/js" else "<p>" + "Plain text. " * 60 + "</p><script></script>"))
    monkeypatch.setattr(client, "_render", rendered)
    page = await client.surf_url(f"{SITE}/js")
    assert page["rendered"] and page["final_url"] == "https://elsewhere.example/end" == page["redirects"][-1]
    assert "Written by a script." in page["content"]
    assert "rendered" not in await client.surf_url(f"{SITE}/plain") and calls == [f"{SITE}/js"]


async def _through_proxy(request: bytes) -> tuple[bytes, list[str]]:
    async with browser.PublicOnlyProxy() as proxy:
        reader, writer = await asyncio.open_connection("127.0.0.1", proxy.port)
        writer.write(request)
        reply = await asyncio.wait_for(reader.read(200), 5)
        writer.close()
        return reply, proxy.refused


@pytest.mark.parametrize("target", ["127.0.0.1:443", "localhost:443", "[::1]:443", "192.168.1.1:80", "169.254.169.254:80", "10.0.0.1:443",
                                    "93.184.216.34:22"])
@pytest.mark.anyio
async def test_the_browsers_network_reaches_public_web_addresses_only(target: str) -> None:
    reply, refused = await _through_proxy(f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
    assert reply.startswith(b"HTTP/1.1 403") and refused
    reply, _ = await _through_proxy(f"GET http://{target}/ HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
    assert reply.startswith(b"HTTP/1.1 403")


@pytest.mark.anyio
async def test_the_proxy_passes_a_public_request_on_once(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bytes] = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        seen.append(await reader.readuntil(b"\r\n\r\n"))
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port, connect = server.sockets[0].getsockname()[1], asyncio.open_connection

    async def to_stand_in(host: str, to: int, **kwargs: Any) -> Any:
        return await connect("127.0.0.1", port if host == "93.184.216.34" else to, **kwargs)

    monkeypatch.setattr(browser.asyncio, "open_connection", to_stand_in)
    request = b"GET http://93.184.216.34/a?b=1 HTTP/1.1\r\nHost: x\r\nProxy-Connection: keep-alive\r\nConnection: keep-alive\r\n\r\n"
    reply, _ = await _through_proxy(request)
    server.close()
    assert reply.startswith(b"HTTP/1.1 200 OK")
    assert seen[0].startswith(b"GET /a?b=1 HTTP/1.1\r\n") and b"Proxy-" not in seen[0] and seen[0].count(b"onnection: close") == 1


def test_the_browser_is_optional_and_gets_no_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.setenv("TRIBOS_BROWSER", "off")
    assert browser.find_browser() is None
    assert asyncio.run(browser.render("https://example.org")) is None
    program = tmp_path / "chrome.exe"
    program.write_bytes(b"")
    monkeypatch.setenv("TRIBOS_BROWSER", str(program))
    assert browser.find_browser() == str(program)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    given: dict[str, Any] = {}

    def start(command: list[str], **kwargs: Any) -> Any:
        given.update(kwargs, command=command)
        raise OSError("not a program")

    monkeypatch.setattr(browser.subprocess, "Popen", start)
    begun = time.monotonic()
    assert asyncio.run(browser.render(SITE, 5)) is None and time.monotonic() - begun < 4
    assert "ANTHROPIC_API_KEY" not in given["env"]
    assert "--no-sandbox" not in given["command"] and "--proxy-bypass-list=<-loopback>" in given["command"]
    assert not list(tmp_path.glob("tribos-browser-*"))
