"""
Opens a web page in the browser that is already installed, for pages that write their text with JavaScript.

It costs nothing and needs no key: Chrome, Edge, Brave or Chromium runs without a window, with an empty profile that is
deleted afterwards (no cookies, no logins, no history), and hands over the finished page.

A page can run any script it likes in there, so it must not reach what the person's computer can reach. The browser gets
its network only through a small proxy in this process (`PublicOnlyProxy`), which resolves every host itself and
connects to public addresses only: a redirect, an image or a script cannot open the router's page or a local service.
The browser's own sandbox stays on; if it cannot start with it, the page is not opened.

This is for pages that are open to everyone. A page that refuses automated readers (HTTP 403, a bot check) is not opened
this way: the caller asks for a page only after a plain request was answered with status 200.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..config.settings import get_str
from .web_search import MAX_RESPONSE_BYTES, UnsafeURLError, _check_public_url, _is_public_ip

logger = logging.getLogger(__name__)

MAX_TRAFFIC_BYTES = 25_000_000
MAX_HEADER_BYTES = 64_000
CONNECT_TIMEOUT_S = 6.0
SETTLE_S = 0.35  # the page counts as finished when its text did not grow for this long, twice
_running = threading.BoundedSemaphore(2)  # each browser takes a few hundred MB

_NAMES = ("msedge", "chrome", "google-chrome", "google-chrome-stable", "microsoft-edge", "chromium", "chromium-browser", "brave")
_WINDOWS_PLACES = (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe",
                   r"BraveSoftware\Brave-Browser\Application\brave.exe", r"Chromium\Application\chrome.exe")
_MAC_PLACES = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
               "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
               "/Applications/Chromium.app/Contents/MacOS/Chromium")
# What a browser needs to start. Keys and other settings of this process stay out of it.
_ENV = ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA", "LOCALAPPDATA", "APPDATA",
        "USERPROFILE", "PATH", "TEMP", "TMP", "HOME", "LANG", "LD_LIBRARY_PATH", "XDG_RUNTIME_DIR")


def find_browser() -> str | None:
    """The installed browser to use, or None. TRIBOS_BROWSER: `auto`, `off`, or the path of one."""
    choice = str(get_str("TRIBOS_BROWSER") or "auto").strip()
    if choice.lower() == "off":
        return None
    if choice.lower() != "auto":
        return choice if os.path.isfile(choice) else None
    places: list[str] = []
    if sys.platform == "win32":
        roots = [os.environ.get(n) for n in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
        places = [os.path.join(root, place) for place in _WINDOWS_PLACES for root in roots if root]
    elif sys.platform == "darwin":
        places = list(_MAC_PLACES)
    return next((p for p in places if os.path.isfile(p)), None) or next((p for n in _NAMES if (p := shutil.which(n))), None)


class PublicOnlyProxy:
    """An HTTP proxy on the loopback interface that connects to public addresses on ports 80 and 443 only."""

    def __init__(self) -> None:
        self.port = 0
        self.refused: list[str] = []
        self._left = MAX_TRAFFIC_BYTES
        self._server: asyncio.Server | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    async def __aenter__(self) -> PublicOnlyProxy:
        self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0, limit=MAX_HEADER_BYTES)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_exc: object) -> None:
        assert self._server is not None
        self._server.close()
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._tasks.add(task)
        try:
            await self._serve(reader, writer)
        except (OSError, TimeoutError, ValueError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass  # the page sees a failed request
        finally:
            self._tasks.discard(task)
            writer.close()

    async def _resolve(self, host: str, port: int) -> str:
        """One public address of the host. The connection goes to this very address, so a second, different answer of
        the name server cannot lead elsewhere."""
        if port not in (80, 443):
            raise UnsafeURLError(f"port {port}")
        try:
            addresses = [str(ipaddress.ip_address(host))]
        except ValueError:
            found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
            addresses = [str(info[4][0]).split("%")[0] for info in found]
        if not addresses or not all(_is_public_ip(a) for a in addresses):
            raise UnsafeURLError(host)
        return addresses[0]

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), CONNECT_TIMEOUT_S)
        first, _, rest = head.partition(b"\r\n")
        method, target, version = first.decode("latin-1").split(" ", 2)
        tunnel = method == "CONNECT"
        parts = urlsplit(f"//{target}" if tunnel else target)
        host, port = parts.hostname or "", parts.port or (443 if tunnel else 80)
        try:
            if not tunnel and parts.scheme != "http":
                raise UnsafeURLError(target)
            address = await self._resolve(host, port)
        except (UnsafeURLError, OSError) as exc:
            if isinstance(exc, UnsafeURLError):
                self.refused.append(host[:200])
            writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
            return
        far_reader, far_writer = await asyncio.wait_for(asyncio.open_connection(address, port), CONNECT_TIMEOUT_S)
        try:
            if tunnel:
                writer.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
                await writer.drain()
            else:
                # One request per connection: the next one may be for another host.
                kept = [line for line in rest.split(b"\r\n") if line and not line.lower().startswith((b"proxy-", b"connection:"))]
                path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
                far_writer.write(b"\r\n".join([f"{method} {path} {version}".encode("latin-1"), *kept, b"Connection: close", b"", b""]))
                await far_writer.drain()
            async with asyncio.TaskGroup() as group:
                group.create_task(self._pump(reader, far_writer))
                group.create_task(self._pump(far_reader, writer))
        except* OSError:
            pass
        finally:
            far_writer.close()

    async def _pump(self, source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
        while self._left > 0 and (data := await source.read(65536)):
            self._left -= len(data)
            sink.write(data)
            await sink.drain()
        with contextlib.suppress(OSError, RuntimeError):
            if sink.can_write_eof():
                sink.write_eof()


def _command(browser: str, profile: str, proxy_port: int) -> list[str]:
    return [browser, "--headless=new", f"--user-data-dir={profile}", "--remote-debugging-port=0",
            f"--proxy-server=http://127.0.0.1:{proxy_port}", "--proxy-bypass-list=<-loopback>",  # loopback too goes to the proxy
            "--disable-quic", "--force-webrtc-ip-handling-policy=disable_non_proxied_udp", "--no-first-run",
            "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--disable-background-networking",
            "--disable-component-update", "--disable-default-apps", "--disable-gpu", "--mute-audio", "--no-pings",
            "--password-store=basic", "--blink-settings=imagesEnabled=false", "--window-size=1280,2000", "about:blank"]


class _Session:
    """The few DevTools calls needed, over the browser's WebSocket."""

    def __init__(self, ws: Any) -> None:
        self.ws, self.id, self.session = ws, 0, ""
        self.events: set[str] = set()

    async def call(self, method: str, **params: Any) -> dict[str, Any]:
        self.id += 1
        await self.ws.send(json.dumps({"id": self.id, "method": method, "params": params,
                                       **({"sessionId": self.session} if self.session else {})}))
        while True:
            message = json.loads(await self.ws.recv())
            if message.get("method"):
                self.events.add(str(message["method"]))
            if message.get("id") == self.id:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error'].get('message')}")
                return dict(message.get("result") or {})

    async def evaluate(self, expression: str) -> Any:
        reply = await self.call("Runtime.evaluate", expression=expression, returnByValue=True)
        return (reply.get("result") or {}).get("value")


async def _read(ws_url: str, url: str, deadline: float) -> dict[str, str]:
    from websockets.asyncio.client import connect

    async with connect(ws_url, max_size=32_000_000, proxy=None) as ws:
        page = _Session(ws)
        await page.call("Browser.setDownloadBehavior", behavior="deny")
        target = await page.call("Target.createTarget", url="about:blank")
        attached = await page.call("Target.attachToTarget", targetId=target["targetId"], flatten=True)
        page.session = str(attached["sessionId"])
        opened = await page.call("Page.navigate", url=url)
        if opened.get("errorText"):
            raise RuntimeError(f"the browser could not open the page ({opened['errorText']})")
        length, same = -1, 0
        while same < 2 and time.monotonic() < deadline - 1.0:
            await asyncio.sleep(SETTLE_S)
            state = await page.evaluate("[document.readyState, document.body ? document.body.innerText.length : 0]") or ["", 0]
            done = state[0] == "complete" and state[1] > 0
            same = same + 1 if done and state[1] == length else 0
            length = state[1]
        found = await page.evaluate(
            f"({{url: location.href, html: document.documentElement.outerHTML.slice(0, {MAX_RESPONSE_BYTES})}})")
        with contextlib.suppress(Exception):
            page.session = ""
            await asyncio.wait_for(page.call("Browser.close"), 1.0)
        return {"url": str(found["url"]), "html": str(found["html"])}


async def _devtools_url(process: subprocess.Popen[bytes], profile: Path, deadline: float) -> str:
    file = profile / "DevToolsActivePort"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"the browser ended with code {process.returncode}")
        with contextlib.suppress(OSError, ValueError):
            port, path = file.read_text(encoding="ascii").split("\n")[:2]
            if path:
                return f"ws://127.0.0.1:{int(port)}{path}"
        await asyncio.sleep(0.05)
    raise TimeoutError("the browser did not start in time")


def _clean_up(process: subprocess.Popen[bytes] | None, profile: Path) -> None:
    if process is not None:
        try:
            process.wait(1.5)
        except subprocess.TimeoutExpired:
            process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(3)
    for _ in range(10):  # the browser's helper processes let go of their files a moment later
        shutil.rmtree(profile, ignore_errors=True)
        if not profile.exists():
            return
        time.sleep(0.2)
    logger.info("A temporary browser profile could not be deleted yet: %s", profile)


async def render(url: str, timeout: float = 12.0) -> dict[str, str] | None:
    """{url, html} of the page after its scripts ran; None when no browser is available or the page did not open. `url`
    is where the page ended up."""
    browser = find_browser()
    if browser is None:
        return None
    await _check_public_url(url)
    if not _running.acquire(blocking=False):
        logger.info("Two pages are open in the browser already; %s is read without it", urlsplit(url).hostname)
        return None
    deadline = time.monotonic() + timeout
    profile = Path(tempfile.mkdtemp(prefix="tribos-browser-"))
    process: subprocess.Popen[bytes] | None = None
    try:
        async with PublicOnlyProxy() as proxy:
            process = subprocess.Popen(  # noqa: S603  # nosec B603 - an installed browser, fixed arguments, no shell
                _command(browser, str(profile), proxy.port), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, env={k: v for k, v in os.environ.items() if k.upper() in _ENV},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            async with asyncio.timeout(timeout):
                page = await _read(await _devtools_url(process, profile, deadline), url, deadline)
            if proxy.refused:
                logger.info("The page asked for non-public addresses, which were refused: %s", ", ".join(proxy.refused[:5]))
        await _check_public_url(page["url"])
        return page
    except UnsafeURLError:
        raise
    except Exception as exc:  # noqa: BLE001 - the page as it was without its scripts is still there
        logger.info("The browser could not read %s: %s: %s", urlsplit(url).hostname, type(exc).__name__, exc)
        return None
    finally:
        await asyncio.shield(asyncio.to_thread(_clean_up, process, profile))
        _running.release()


__all__ = ["PublicOnlyProxy", "find_browser", "render"]
