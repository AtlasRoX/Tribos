"""The NVIDIA client goes through the proxy the environment names; its own transport used to ignore it."""

from __future__ import annotations

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from tribos.utils.llm.provider_retry import provider_http_clients, proxy_for


@pytest.fixture
def proxy(monkeypatch: pytest.MonkeyPatch):
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"from the proxy")

        def log_message(self, *args: object) -> None: ...

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{server.server_port}")
    yield seen
    server.shutdown()
    server.server_close()


def test_both_clients_use_the_proxy(proxy: list[str]) -> None:
    sync_client, async_client = provider_http_clients(5)
    with sync_client:
        assert sync_client.get("http://models.invalid/v1").text == "from the proxy"

    async def ask() -> str:
        async with async_client:
            return (await async_client.get("http://models.invalid/v1")).text

    assert asyncio.run(ask()) == "from the proxy"
    assert proxy == ["http://models.invalid/v1"] * 2


def test_no_proxy_is_respected(proxy: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NO_PROXY", "models.invalid")
    assert proxy_for(httpx.URL("http://models.invalid/v1")) is None
    assert proxy_for(httpx.URL("http://other.invalid/v1")) is not None
