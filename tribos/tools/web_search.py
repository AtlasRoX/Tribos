"""
Free Web Search and Internet Surfing Tool for Tribos.
Requires no API keys: DuckDuckGo first, and Wikipedia's search when DuckDuckGo gives nothing. A SearXNG instance
(TRIBOS_SEARXNG_URL) or a Tavily API key (TAVILY_API_KEY, free for 1,000 credits a month) is tried first when configured.

DuckDuckGo answers automated traffic it distrusts with an anti-bot challenge (HTTP 202, "anomaly" page) on both
its HTML and Lite endpoints. The challenge is respected: DuckDuckGo is left alone for a while and other sources answer.
That is a provider failure, not an empty result: when every provider failed, the search returns a failed ToolResult
("Web search unavailable: ...") instead of "0 results".

Pages the user links to are opened directly. A page that writes its text with JavaScript is read in the browser that is
installed on this computer (tools/browser.py), and a linked PDF through its text.

Every request has its own timeout and the whole search-and-surf call has a budget that fits inside the
registry's tool timeout, so results already found are returned instead of being lost to a late fetch.
Surfing only fetches public http(s) addresses (no loopback, private, link-local or reserved hosts, checked on
every redirect hop), reads at most MAX_RESPONSE_BYTES, and parses HTML off the event loop.
"""

import asyncio
import contextlib
import ipaddress
import logging
import os
import re
import socket
import time
import urllib.parse
import urllib.request
from collections.abc import AsyncIterator
from typing import Any

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger("tribos.tools.web_search")

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

MAX_RESPONSE_BYTES = 2_000_000
MAX_REDIRECTS = 3
# The registry kills websurfer_search at 20 s; leave headroom for validation and serialization.
DEFAULT_BUDGET_SECONDS = 17.0
# Longer queries are cut at a word boundary: a pasted research brief matches nothing on a search engine.
MAX_QUERY_CHARS = 250
_DASHES = str.maketrans(dict.fromkeys("‐‑‒–—―−", "-"))
# DuckDuckGo's anti-bot interstitial ("Unfortunately, bots use DuckDuckGo too").
# A check for humans that arrives with HTTP 200: it is respected, and no browser is started to get past it.
_CHALLENGE_PAGE_RE = re.compile(r"cf-challenge|cf_chl_|challenge-platform|<title>\s*(?:just a moment|attention required)|g-recaptcha|h-captcha|px-captcha", re.I)
_DDG_CHALLENGE_RE = re.compile(r"anomaly-modal|challenge-form|bots use DuckDuckGo", re.I)


def clean_search_query(query: str) -> str:
    """One line of plain text for a search engine: Unicode hyphens as "-", no control characters, whitespace
    collapsed, at most MAX_QUERY_CHARS (cut at a word boundary)."""
    text = (query or "").translate(_DASHES)
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", text)
    text = " ".join(text.split())
    if len(text) > MAX_QUERY_CHARS:
        cut = text[:MAX_QUERY_CHARS]
        text = cut.rsplit(" ", 1)[0] if " " in cut else cut
    return text


_URL_RE = re.compile(r"https?://[^\s<>\"'`\\^{}|\[\]]+", re.I)
MAX_OPENED_PAGES = 3


def find_urls(text: str) -> list[str]:
    """The web addresses written in a text, at most MAX_OPENED_PAGES, without the punctuation that follows them."""
    found = []
    for match in _URL_RE.finditer(text or ""):
        url = match.group(0).rstrip(".,;:!?*_")
        while url.endswith(")") and url.count(")") > url.count("("):  # "(see https://…)"
            url = url[:-1].rstrip(".,;:!?*_")
        found.append(url)
    return list(dict.fromkeys(found))[:MAX_OPENED_PAGES]


# After a challenge DuckDuckGo is not asked again for this long: more requests only prolong its block.
DDG_PAUSE_SECONDS = 600.0
_ddg_paused_until = 0.0


def _attempt(provider: str, status: str, detail: str = "") -> dict[str, str]:
    """One provider's outcome: ok (results), empty (answered, nothing found), blocked or error."""
    return {"provider": provider, "status": status, **({"detail": detail[:200]} if detail else {})}


def _ddg_blocked(resp: httpx.Response) -> bool:
    return resp.status_code == 202 or bool(_DDG_CHALLENGE_RE.search(resp.text[:20000]))


class UnsafeURLError(ValueError):
    """The URL points at a non-public address or uses a scheme other than http(s)."""


_NAT64 = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("64:ff9b:1::/48"))


def _is_public_ip(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    if isinstance(addr, ipaddress.IPv6Address):
        # An IPv6 address can carry an IPv4 one, and the packet goes there: that one decides.
        if any(addr in net for net in _NAT64):
            return _is_public_ip(str(ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)))
        inner = addr.ipv4_mapped or addr.sixtofour or (addr.teredo[1] if addr.teredo else None)
        if inner is not None:
            return _is_public_ip(str(inner))
    # is_global also rules out the shared address space of carriers and VPNs (100.64.0.0/10), which is not "private".
    return addr.is_global and not (
        addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved
        or addr.is_multicast or addr.is_unspecified
    )


async def _check_public_url(url: str) -> None:
    """Raise UnsafeURLError unless every address the host resolves to is public."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise UnsafeURLError(f"unsupported URL: {url[:120]}")
    host = parsed.hostname
    try:
        ips = [host] if _looks_like_ip(host) else [
            info[4][0] for info in await asyncio.get_running_loop().getaddrinfo(host, parsed.port or None, type=socket.SOCK_STREAM)
        ]
    except socket.gaierror as err:
        raise UnsafeURLError(f"cannot resolve {host}: {err}") from err
    if not ips or not all(_is_public_ip(str(ip).split("%")[0]) for ip in ips):
        raise UnsafeURLError(f"{host} resolves to a non-public address")


def _proxy_configured(url: str) -> bool:
    """True when an environment proxy carries this request (the peer is then the proxy, not the host)."""
    try:
        scheme = urllib.parse.urlsplit(url).scheme
        proxies = urllib.request.getproxies()
        host = urllib.parse.urlsplit(url).hostname or ""
        return bool(proxies.get(scheme) or proxies.get("all")) and not urllib.request.proxy_bypass(host)
    except Exception:  # noqa: BLE001
        return False


def _check_connected_peer(resp: httpx.Response, url: str) -> None:
    """Raise UnsafeURLError when the socket the response came over is connected to a non-public address.

    _check_public_url resolves the host before the request, and the HTTP client resolves it again to connect: a
    DNS-rebinding host can answer the first lookup with a public address and the second with 127.0.0.1. The
    connected peer is what was actually reached, so it is checked after the response headers arrive and before
    the body is read. Requests through an environment proxy connect to the proxy and are not checked here."""
    stream = resp.extensions.get("network_stream")
    get_extra = getattr(stream, "get_extra_info", None)
    if not callable(get_extra):
        return  # no socket information (a custom or mock transport)
    try:
        peer = get_extra("server_addr")
    except Exception:  # noqa: BLE001
        logger.debug("No peer address for %s", url[:120], exc_info=True)
        return
    if not peer:
        return
    ip = str(peer[0] if isinstance(peer, (tuple, list)) else peer).split("%")[0]
    try:
        public = _is_public_ip(ip)
    except ValueError:
        return  # not an IP address (a Unix socket path)
    if not public and not _proxy_configured(url):
        host = urllib.parse.urlsplit(url).hostname or url[:120]
        raise UnsafeURLError(f"{host} connected to a non-public address ({ip})")


@contextlib.asynccontextmanager
async def public_stream(client: httpx.AsyncClient, url: str, *, headers: dict[str, str] | None = None,
                        max_redirects: int = MAX_REDIRECTS) -> AsyncIterator[httpx.Response]:
    """The response to a GET of `url`, a URL taken from retrieved data, with redirects followed here: every hop must be
    a public address before it is requested and once it is connected. Raises UnsafeURLError otherwise."""
    current = url
    for _hop in range(max_redirects + 1):
        await _check_public_url(current)
        async with client.stream("GET", current, headers=headers, follow_redirects=False) as resp:
            _check_connected_peer(resp, current)
            location = resp.headers.get("location")
            if not (resp.is_redirect and location):
                yield resp
                return
            current = urllib.parse.urljoin(current, location)
    raise UnsafeURLError(f"too many redirects from {url[:120]}")


def _looks_like_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


async def _read_capped(resp: httpx.Response, limit: int = MAX_RESPONSE_BYTES) -> str:
    chunks: list[bytes] = []
    size = 0
    async for chunk in resp.aiter_bytes():
        size += len(chunk)
        if size > limit:
            chunks.append(chunk[: max(0, limit - (size - len(chunk)))])
            break
        chunks.append(chunk)
    return b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")


def _parse_ddg_html(html: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    soup = BeautifulSoup(html, "html.parser")
    for item in soup.select(".result__body"):
        title_el = item.select_one(".result__title a")
        snippet_el = item.select_one(".result__snippet")
        if title_el and snippet_el:
            href_val = title_el.get("href")
            href = href_val if isinstance(href_val, str) else ""
            # Unwrap DuckDuckGo redirect if present
            uddg_match = re.search(r"uddg=([^&]+)", href)
            actual_url = urllib.parse.unquote(uddg_match.group(1)) if uddg_match else href
            results.append({
                "title": title_el.get_text(strip=True),
                "url": actual_url,
                "snippet": snippet_el.get_text(strip=True),
            })
            if len(results) >= max_results:
                break
    return results


def _parse_ddg_lite(html: str, max_results: int) -> list[dict[str, str]]:
    soup = BeautifulSoup(html, "html.parser")
    links = soup.select(".result-link")
    snippets = soup.select(".result-snippet")
    return [
        {
            "title": link.get_text(strip=True),
            "url": str(link.get("href") or ""),
            "snippet": snippets[i].get_text(strip=True) if i < len(snippets) else "",
        }
        for i, link in enumerate(links[:max_results])
    ]


def _extract_article(html: str, url: str, max_chars: int) -> dict[str, Any]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else url
    # Remove non-content elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "svg", "noscript", "form"]):
        tag.decompose()
    # Gather meaningful paragraphs, and table rows: values are often only there.
    paragraphs = []
    for el in soup.find_all(["p", "h2", "h3", "li", "tr"]):
        if el.name == "tr":
            cells = [" ".join(c.get_text(" ", strip=True).split()) for c in el.find_all(["th", "td"], recursive=False)]
            if sum(map(bool, cells)) > 1 and not el.find("table"):
                paragraphs.append(" | ".join(cells))
        elif el.find_parent("tr") is None and len(text := " ".join(el.get_text().split())) > 35:
            paragraphs.append(text)
    content = "\n\n".join(paragraphs)
    if len(content) < SCRIPTED_PAGE_CHARS:
        # A page built of plain blocks (div, span) has text too.
        lines = [" ".join(t.split()) for t in (soup.body or soup).get_text("\n").splitlines()]
        whole = "\n".join(dict.fromkeys(t for t in lines if len(t) > 2))
        content = whole if len(whole) > max(len(content), 80) else content
    if len(content) > max_chars:
        content = content[:max_chars] + "... [Content clipped for brevity]"
    return {"title": title, "url": url, "content": content or "No readable text content extracted."}


class FreeWebSearchClient:
    """
    High-performance, free web search and URL surfing client.
    Does not require any external paid API keys.
    """

    def __init__(self, timeout: float = 6.0, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.timeout = timeout
        self._transport = transport  # tests inject an httpx.MockTransport for surf_url
        self.headers = {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

    def _timeout(self, remaining: float | None) -> float:
        return max(0.5, min(self.timeout, remaining)) if remaining is not None else self.timeout

    async def search(self, query: str, max_results: int = 5, *, deadline: float | None = None) -> list[dict[str, str]]:
        """
        Search the web (configured Tavily / SearXNG first, then DuckDuckGo HTML, then DuckDuckGo Lite).
        Returns top titles, URLs, and text snippets; search_with_status also says what each provider did.
        """
        results, _ = await self.search_with_status(query, max_results, deadline=deadline)
        return results

    async def search_with_status(
        self, query: str, max_results: int = 5, *, deadline: float | None = None
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """(results, attempts): the first provider's results, and each tried provider's outcome
        (_attempt: ok / empty / blocked / error). Providers are tried in order while time is left."""
        clean_query = clean_search_query(query)
        if not clean_query:
            return [], []

        def remaining() -> float | None:
            return None if deadline is None else deadline - time.monotonic()

        providers: list[tuple[str, Any]] = []
        if _tavily_key():
            providers.append(("Tavily", self._tavily))
        if os.getenv("TRIBOS_SEARXNG_URL", "").strip():
            providers.append(("SearXNG", self._searxng))
        providers += [("DuckDuckGo HTML", self._ddg_html), ("DuckDuckGo Lite", self._ddg_lite), ("Wikipedia", self._wikipedia)]
        attempts: list[dict[str, str]] = []
        for i, (name, fn) in enumerate(providers):
            left = remaining()
            if i and left is not None and left <= 2.0:
                break
            if name.startswith("DuckDuckGo") and time.monotonic() < _ddg_paused_until:
                if not any(a["provider"].startswith("DuckDuckGo") for a in attempts):
                    attempts.append(_attempt("DuckDuckGo", "blocked", "paused after its bot check"))
                continue
            try:
                results, attempt = await fn(clean_query, max_results, self._timeout(left))
            except Exception as err:  # noqa: BLE001 - one provider failing never ends the search
                results, attempt = [], _attempt(name, "error", f"{type(err).__name__}: {err}")
            attempt["provider"] = name
            attempts.append(attempt)
            if attempt["status"] in ("blocked", "error"):
                logger.warning("Web search provider %s %s: %s", name, attempt["status"], attempt.get("detail", ""))
            if results:
                return results, attempts
        return [], attempts

    async def _ddg_html(self, query: str, max_results: int, timeout: float) -> tuple[list[dict[str, str]], dict[str, str]]:
        async with httpx.AsyncClient(headers=self.headers, timeout=timeout, follow_redirects=True) as client:
            resp = await client.post("https://html.duckduckgo.com/html/", data={"q": query})
        return await _ddg_outcome(resp, _parse_ddg_html, max_results)

    async def _ddg_lite(self, query: str, max_results: int, timeout: float) -> tuple[list[dict[str, str]], dict[str, str]]:
        async with httpx.AsyncClient(headers=self.headers, timeout=timeout, follow_redirects=True) as client:
            resp = await client.get("https://lite.duckduckgo.com/lite/", params={"q": query})
        return await _ddg_outcome(resp, _parse_ddg_lite, max_results)

    async def _wikipedia(self, query: str, max_results: int, timeout: float) -> tuple[list[dict[str, str]], dict[str, str]]:
        """Wikipedia's own search, open to programs that say who they are. The snippet is the start of the article."""
        words = [w for w in re.findall(r"[^\W_][\w'.+-]*", query) if len(w) > 1 and w.lower() not in _STOPWORDS]
        # Every word must occur; a long question has no such article, so then any of its words may.
        wordings = list(dict.fromkeys([" ".join(words[:6]), " OR ".join(words[:8])])) if words else [query]
        params = {"action": "query", "format": "json", "formatversion": "2", "generator": "search", "gsrlimit": str(min(10, max_results)),
                  "prop": "extracts|info", "inprop": "url", "exintro": "1", "explaintext": "1", "exchars": "700", "exlimit": "10"}
        async with httpx.AsyncClient(headers={"User-Agent": _own_user_agent()}, timeout=timeout,
                                     transport=getattr(self, "_transport", None)) as client:
            for wording in wordings:
                resp = await client.get("https://en.wikipedia.org/w/api.php", params={**params, "gsrsearch": wording})
                if resp.status_code != 200:
                    return [], _attempt("", "blocked" if resp.status_code in (403, 429) else "error", f"HTTP {resp.status_code}")
                pages = ((resp.json() or {}).get("query") or {}).get("pages") or []
                rows = sorted((p for p in pages if isinstance(p, dict)), key=lambda p: p.get("index") or 0)
                results = [{"title": _plain(p.get("title")), "url": str(p.get("fullurl") or ""), "snippet": _plain(p.get("extract"))}
                           for p in rows if str(p.get("fullurl") or "").startswith("https://")][:max_results]
                if results:
                    return results, _attempt("", "ok")
        return [], _attempt("", "empty")

    async def _searxng(self, query: str, max_results: int, timeout: float) -> tuple[list[dict[str, str]], dict[str, str]]:
        """A SearXNG instance's JSON API (its settings must enable the json format)."""
        base = os.getenv("TRIBOS_SEARXNG_URL", "").strip().rstrip("/")
        async with httpx.AsyncClient(headers=self.headers, timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(f"{base}/search", params={"q": query, "format": "json"})
        if resp.status_code in (403, 429):
            return [], _attempt("", "blocked", f"HTTP {resp.status_code}")
        if resp.status_code != 200:
            return [], _attempt("", "error", f"HTTP {resp.status_code}")
        rows = (resp.json() or {}).get("results") or []
        results = [
            {"title": _plain(r.get("title")), "url": str(r.get("url") or ""), "snippet": _plain(r.get("content"))}
            for r in rows if isinstance(r, dict) and str(r.get("url") or "").startswith("http")
        ][:max_results]
        return results, _attempt("", "ok" if results else "empty")

    async def _tavily(self, query: str, max_results: int, timeout: float) -> tuple[list[dict[str, str]], dict[str, str]]:
        """The Tavily search API (TAVILY_API_KEY): an LLM-oriented search returning extracted page content."""
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {_tavily_key()}"}
        body = {"query": query, "max_results": max(1, min(20, max_results)), "search_depth": "basic",
                "include_answer": False, "include_raw_content": False}
        async with httpx.AsyncClient(headers=headers, timeout=max(timeout, 8.0)) as client:
            resp = await client.post("https://api.tavily.com/search", json=body)
        if resp.status_code in (401, 403):
            return [], _attempt("", "error", f"HTTP {resp.status_code}: the Tavily API key was rejected")
        if resp.status_code in (429, 432, 433):
            return [], _attempt("", "blocked", f"HTTP {resp.status_code}: Tavily rate or usage limit reached")
        if resp.status_code != 200:
            return [], _attempt("", "error", f"HTTP {resp.status_code}")
        rows = (resp.json() or {}).get("results") or []
        results = [
            {"title": _plain(r.get("title")), "url": str(r.get("url") or ""), "snippet": _plain(r.get("content"))[:800]}
            for r in rows if isinstance(r, dict) and str(r.get("url") or "").startswith("http")
        ][:max_results]
        return results, _attempt("", "ok" if results else "empty")

    async def surf_url(self, url: str, max_chars: int = 3500, *, timeout: float | None = None) -> dict[str, Any]:
        """
        Surfs to a public URL, extracts clean main article text, strips ads and navigation. A PDF is read through its
        text; a page that has none without its scripts is opened in the installed browser.
        """
        started = time.monotonic()
        if not url or not url.startswith("http"):
            return {"url": url, "error": "Invalid URL"}

        current = url
        hops: list[str] = []  # each redirect target, in order: the page's publisher is the last hop's host
        try:
            async with httpx.AsyncClient(
                headers=self.headers, timeout=timeout or self.timeout, follow_redirects=False,
                transport=getattr(self, "_transport", None),
            ) as client:
                for _hop in range(MAX_REDIRECTS + 1):
                    await _check_public_url(current)
                    async with client.stream("GET", current, headers=_identify(current)) as resp:
                        _check_connected_peer(resp, current)  # DNS rebinding: the address actually reached
                        if resp.is_redirect and resp.headers.get("location"):
                            current = urllib.parse.urljoin(current, resp.headers["location"])
                            hops.append(current)
                            continue
                        if resp.status_code != 200:
                            return {"url": url, "error": f"HTTP status {resp.status_code}"}
                        ctype = resp.headers.get("content-type", "")
                        if "pdf" in ctype:
                            return await _read_pdf(resp, url, current, max_chars, hops)
                        if ctype and "html" not in ctype and "text" not in ctype:
                            return {"url": url, "error": f"Unsupported content type {ctype.split(';')[0]}"}
                        html = await _read_capped(resp)
                        page = await asyncio.to_thread(_extract_article, html, current, max_chars)
                        if _CHALLENGE_PAGE_RE.search(html[:20000]) and len(page["content"]) < SCRIPTED_PAGE_CHARS:
                            return {"url": url, "error": "The site asks visitors to prove that they are human; its page was not read."}
                        if len(page["content"]) < SCRIPTED_PAGE_CHARS and "<script" in html.lower():
                            left = (timeout or RENDER_SECONDS) - (time.monotonic() - started)
                            rendered = await self._render(current, min(RENDER_SECONDS, left))
                            if rendered is not None and urllib.parse.urldefrag(rendered["url"])[0] != urllib.parse.urldefrag(current)[0]:
                                current = rendered["url"]  # a script sent the browser on: that page is the source
                                hops.append(current)
                            if rendered is not None:
                                page = await asyncio.to_thread(_extract_article, rendered["html"], current, max_chars)
                                page["rendered"] = True
                        page["status"] = resp.status_code
                        page["requested_url"] = url
                        page["final_url"] = current
                        if hops:
                            page["redirects"] = hops
                        return page
                return {"url": url, "error": "Too many redirects"}
        except UnsafeURLError as err:
            logger.info("Refused to surf %s: %s", url, err)
            return {"url": url, "error": f"Refused: {err}"}
        except Exception as err:
            logger.warning("Web surfing error for %s: %s", url, err)
            # Never an empty text: a page counts as opened when it has no error.
            late = isinstance(err, httpx.TimeoutException)
            return {"url": url, "error": "The page did not answer in time" if late else str(err) or type(err).__name__}

    async def _render(self, url: str, timeout: float) -> dict[str, str] | None:
        if getattr(self, "_transport", None) is not None or timeout < 3.0:
            return None  # a test's stand-in network, or no time to start a browser
        from .browser import render  # it uses this module's address checks

        return await render(url, timeout)

    async def _open(self, url: str, seconds: float) -> dict[str, Any]:
        try:
            return await asyncio.wait_for(self.surf_url(url, max_chars=LINKED_PAGE_CHARS, timeout=seconds), timeout=seconds)
        except TimeoutError:
            return {"url": url, "error": "The page did not answer in time"}

    async def search_and_surf(
        self, query: str, max_results: int = 3, surf_top: bool = True, budget_seconds: float = DEFAULT_BUDGET_SECONDS,
        open_urls: list[str] | None = None,
    ) -> Any:
        """
        Convenience method: searches the web, and if surf_top is True and time remains in the budget,
        surfs and extracts full text from the highest-ranked result. Search results are kept even if the
        page fetch fails or is skipped.

        open_urls are pages to read as they are (the user linked to them); with an empty query nothing is searched.

        Returns {"query", "results", "top_page", "providers"} and, for open_urls, "pages". When no provider answered (each was blocked
        or failed), returns a failed ToolResult (UPSTREAM_API_ERROR, "Web search unavailable: ...") instead,
        so the run reports that web search failed rather than that the web has nothing.
        """
        deadline = time.monotonic() + budget_seconds
        links = [u for u in (open_urls or []) if u.startswith(("http://", "https://"))][:MAX_OPENED_PAGES]
        if not query.strip() and not links:
            from .registry import ErrorType, ToolResult

            return ToolResult(success=False, tool_name="websurfer_search", error="Give a search query, web addresses to open, or both",
                              error_type=ErrorType.VALIDATION_ERROR)
        opening = asyncio.gather(*(self._open(u, budget_seconds - 0.5) for u in links))
        try:
            search_results, attempts = await self.search_with_status(query, max_results=max_results, deadline=deadline)
            pages = await opening
        except BaseException:
            opening.cancel()
            raise
        opened = [p for p in pages if not p.get("error")]
        if opened:
            return {"query": clean_search_query(query), "results": search_results, "top_page": opened[0], "pages": pages,
                    "providers": attempts}
        if links and not search_results:
            return _unavailable(query, attempts, pages)
        if not search_results and attempts and all(a["status"] in ("blocked", "error") for a in attempts):
            return _unavailable(query, attempts)
        surfed_page: dict[str, Any] | None = None

        left = deadline - time.monotonic()
        if surf_top and search_results and left > 1.5:
            top_url = search_results[0].get("url", "")
            if top_url and top_url.startswith("http"):
                try:
                    surfed_page = await asyncio.wait_for(
                        self.surf_url(top_url, max_chars=2500, timeout=self._timeout(left - 0.5)), timeout=left - 0.5
                    )
                except TimeoutError:
                    surfed_page = {"url": top_url, "error": "Page fetch skipped: search budget exhausted"}

        return {
            "query": clean_search_query(query),
            "results": search_results,
            "top_page": surfed_page,
            "providers": attempts,
            **({"pages": pages} if links else {}),
        }


async def _ddg_outcome(resp: httpx.Response, parse: Any, max_results: int) -> tuple[list[dict[str, str]], dict[str, str]]:
    global _ddg_paused_until
    if _ddg_blocked(resp):
        _ddg_paused_until = time.monotonic() + DDG_PAUSE_SECONDS
        return [], _attempt("", "blocked", f"anti-bot challenge (HTTP {resp.status_code}); DuckDuckGo is rate-limiting this host")
    if resp.status_code != 200:
        return [], _attempt("", "error", f"HTTP {resp.status_code}")
    results = await asyncio.to_thread(parse, resp.text[:MAX_RESPONSE_BYTES], max_results)
    return results, _attempt("", "ok" if results else "empty")


# A page with less text than this and with scripts writes its text with them.
SCRIPTED_PAGE_CHARS = 250
RENDER_SECONDS = 12.0
LINKED_PAGE_CHARS = 8000
MAX_PDF_BYTES = 15_000_000
MAX_PDF_PAGES = 40
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how in into is it its me my of on or our please should show tell that the "
    "their them there these this to us was were what when where which who why will with would you your".split())


async def _read_pdf(resp: httpx.Response, url: str, final_url: str, max_chars: int, hops: list[str]) -> dict[str, Any]:
    body = bytearray()
    async for chunk in resp.aiter_bytes():
        body += chunk
        if len(body) > MAX_PDF_BYTES:
            return {"url": url, "error": "The PDF is too large to read from the web; attach it instead"}
    title, content = await asyncio.to_thread(_pdf_text, bytes(body), max_chars)
    if not content:
        return {"url": url, "error": "The PDF has no text (scanned pages); attach it instead"}
    return {"title": title or final_url.rsplit("/", 1)[-1] or final_url, "url": final_url, "content": content, "status": resp.status_code,
            "requested_url": url, "final_url": final_url, **({"redirects": hops} if hops else {})}


def _pdf_text(data: bytes, max_chars: int) -> tuple[str, str]:
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    parts: list[str] = []
    for page in reader.pages[:MAX_PDF_PAGES]:
        parts.append(page.extract_text() or "")
        if sum(map(len, parts)) > max_chars:
            break
    text = re.sub(r"[ \t]+", " ", "\n\n".join(parts)).strip()
    clipped = text[:max_chars] + "... [Content clipped for brevity]" if len(text) > max_chars else text
    return str((reader.metadata.title if reader.metadata else "") or "").strip(), clipped


def _identify(url: str) -> dict[str, str]:
    """Wikimedia asks programs to say who they are, and limits those that do not."""
    host = urllib.parse.urlsplit(url).hostname or ""
    return {"User-Agent": _own_user_agent()} if host.endswith((".wikipedia.org", ".wikimedia.org")) else {}


def _own_user_agent() -> str:
    from ..config.settings import get_str

    return f"Tribos/1.0 (research assistant; mailto:{get_str('TRIBOS_CONTACT_EMAIL')})"


def _tavily_key() -> str:
    return (os.getenv("TAVILY_API_KEY") or "").strip()


def _plain(text: Any) -> str:
    return re.sub(r"<[^>]+>", "", str(text or "")).strip()


def _unavailable(query: str, attempts: list[dict[str, str]], pages: list[dict[str, Any]] | None = None) -> Any:
    """The failed ToolResult of a search no provider answered, or of linked pages that did not open."""
    from .registry import (  # the registry imports this module lazily; keep it that way
        ErrorType,
        ToolResult,
    )

    reasons = "; ".join(f"{a['provider']}: {a['status']}" + (f" ({a['detail']})" if a.get("detail") else "") for a in attempts)
    return ToolResult(
        success=False,
        tool_name="websurfer_search",
        error="; ".join([*(f"Could not open {p.get('url')}: {p.get('error')}" for p in pages or []),
                         *([f"Web search unavailable: {reasons}"] if reasons else [])]),
        error_type=ErrorType.UPSTREAM_API_ERROR,
        data={"query": clean_search_query(query), "results": [], "top_page": None, "providers": attempts},
    )


# Alias for backward compatibility
WebSearch = FreeWebSearchClient

__all__ = ["FreeWebSearchClient", "WebSearch", "UnsafeURLError", "find_urls"]
