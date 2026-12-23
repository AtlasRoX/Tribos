"""HTTP clients that get along with any OpenAI-compatible provider, and the list of models a provider serves.

"OpenAI-compatible" servers differ in the request fields they accept: some refuse `temperature`, some know only one
of `max_tokens` and `max_completion_tokens`, some have fewer reasoning levels or a lower output limit. Such a server
answers 400 and names the field. The clients here correct that one field, send the request again, and remember the
correction for the model, so any provider works without a table of its peculiarities. Only the fields in ADJUSTABLE
change; the model, the messages and the tools never do, and an error about anything else is returned as it came.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import weakref
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx
from openai import DefaultAsyncHttpxClient, DefaultHttpxClient

from .providers import KeyRefusedError, Provider, ProviderError, resolve

logger = logging.getLogger(__name__)

MAX_CORRECTIONS = 4
LIMIT_FIELDS = ("max_completion_tokens", "max_tokens")
ADJUSTABLE = ("temperature", "top_p", *LIMIT_FIELDS, "reasoning_effort", "stream_options")
_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_REFUSED_RE = re.compile(
    r"unsupported|not support|n't support|unknown|unrecogni[sz]ed|unexpected|not permitted|not allowed|extra (?:input|field)"
    r"|invalid|deprecated|only the default|must be|cannot|can't|too large|too high|exceed|at most|less than|maximum|removed"
    r"|omit", re.I)
# The conversation does not fit: a smaller output limit would hide that, and the caller has its own answer to it.
_CONTEXT_RE = re.compile(r"context (?:length|window|size)|prompt is too long|input tokens", re.I)


@dataclass
class Corrections:
    """What one model of one server taught us."""

    drop: set[str] = field(default_factory=set)
    rename: dict[str, str] = field(default_factory=dict)
    output_limit: int | None = None
    efforts: dict[str, str] = field(default_factory=dict)

    def apply(self, body: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for key, value in body.items():
            if key in self.drop:
                continue
            if key == "reasoning_effort":
                value = self.efforts.get(value, value)
            key = self.rename.get(key, key)
            if key in LIMIT_FIELDS and self.output_limit and isinstance(value, int):
                value = min(value, self.output_limit)
            out[key] = value
        return out


_learned: dict[tuple[str, str], Corrections] = {}
_lock = threading.Lock()


def _error_text(payload: Any) -> tuple[str, str]:
    """(message, the field the server blames) of an error reply."""
    if isinstance(payload, list) and payload:
        payload = payload[0]  # Gemini wraps the error in a list
    if not isinstance(payload, dict):
        return "", ""
    error = payload.get("error", payload)
    if isinstance(error, str):
        return error, ""
    if not isinstance(error, dict):
        return "", ""
    message = error.get("message") or error.get("detail") or payload.get("detail") or ""
    return message if isinstance(message, str) else json.dumps(message), str(error.get("param") or "")


def learn(corrections: Corrections, body: dict[str, Any], payload: Any) -> bool:
    """Take one correction from an error reply; False when it is not about a field we may change."""
    message, param = _error_text(payload)
    # A long message quotes the request back; words of the question must not be mistaken for a field name.
    if not message or len(message) > 2000 or _CONTEXT_RE.search(message) or not _REFUSED_RE.search(message):
        return False
    present = [f for f in ADJUSTABLE if f in body]
    blamed = next((f for f in present if f == param), None) or next(
        (f for f in present if re.search(rf"(?<![\w-]){f}(?![\w-])", message)), None)
    if blamed is None:
        return False
    if blamed in LIMIT_FIELDS:
        value = body[blamed]
        numbers = [int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", message)]
        limit = max((n for n in numbers if isinstance(value, int) and 256 <= n < value), default=None)
        if limit is not None:
            corrections.output_limit = limit
            return True
        other = LIMIT_FIELDS[1 - LIMIT_FIELDS.index(blamed)]
        if other in corrections.rename:  # both spellings were refused: the server takes no limit
            corrections.rename.clear()
            corrections.drop.update(LIMIT_FIELDS)
        else:
            corrections.rename[blamed] = other
        return True
    if blamed == "reasoning_effort":
        sent = str(body[blamed])
        named = [w for w in _LEVELS if w != sent and re.search(rf"(?<![\w-]){w}(?![\w-])", message.lower())]
        # A level this model does not have: the nearest one it names. "maximum" or "no" would be read as levels only
        # as whole words, and the level just refused is never chosen again.
        named = [w for w in named if w not in corrections.efforts]
        if sent in _LEVELS and named:
            at = _LEVELS.index(sent)
            nearest = min(named, key=lambda w: (abs(_LEVELS.index(w) - at), _LEVELS.index(w)))
            # Levels that were already replaced by the one just refused move on with it.
            corrections.efforts = {**{k: nearest if v == sent else v for k, v in corrections.efforts.items()}, sent: nearest}
        else:
            corrections.drop.add(blamed)
        return True
    corrections.drop.add(blamed)
    return True


def _body_of(request: httpx.Request) -> dict[str, Any] | None:
    if request.method != "POST" or not request.url.path.endswith("/chat/completions"):
        return None
    try:
        body = json.loads(request.content)
    except (ValueError, httpx.RequestNotRead):
        return None
    return body if isinstance(body, dict) else None


def _with_body(request: httpx.Request, body: dict[str, Any]) -> httpx.Request:
    headers = [(k, v) for k, v in request.headers.raw if k.lower() not in (b"content-length", b"transfer-encoding")]
    return httpx.Request(request.method, request.url, headers=headers, extensions=request.extensions,
                         content=json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode())


class _Exchange:
    """One chat request with its corrections; the sync and async clients only differ in how they send."""

    def __init__(self, request: httpx.Request, headroom: int) -> None:
        self.request = request
        self.body = _body_of(request)
        self.sent = 0
        if self.body is None:
            return
        self.key = (str(request.url.copy_with(query=None)), str(self.body.get("model")))
        if headroom:
            for name in LIMIT_FIELDS:
                if isinstance(self.body.get(name), int):
                    self.body[name] += headroom
        self._build()

    def _build(self) -> None:
        assert self.body is not None
        with _lock:
            known = _learned.get(self.key)
            self.current = known.apply(self.body) if known else dict(self.body)
        self.request = _with_body(self.request, self.current)

    def correct(self, content: bytes) -> bool:
        """Learn from an error reply; True when a corrected request is ready to send."""
        if self.body is None or self.sent >= MAX_CORRECTIONS:
            return False
        try:
            payload = json.loads(content)
        except ValueError:
            return False
        before = self.current
        with _lock:
            if not learn(_learned.setdefault(self.key, Corrections()), before, payload):
                return False
        self._build()
        if self.current == before:
            return False
        self.sent += 1
        changed = sorted(k for k in {*before, *self.current} if before.get(k) != self.current.get(k))
        logger.info("%s, model %s: request field(s) %s corrected as the provider asked", urlsplit(self.key[0]).hostname,
                    self.key[1][:80], ", ".join(changed))
        return True


REFUSAL_CODES = (400, 422)
OPENAI_BASE_URL = "https://api.openai.com/v1"

# The hosts that refused a key during the current run (see `watch_keys`).
_refused_hosts: ContextVar[set[str] | None] = ContextVar("tribos_refused_key_hosts", default=None)
_BAD_KEY_RE = re.compile(rb"api[ _-]?key", re.I)


def key_refused(status: int, content: bytes) -> bool:
    """Whether an error reply is about the key. Gemini and xAI answer 400 to a wrong key, others 401."""
    return status == 401 or (status == 400 and _BAD_KEY_RE.search(content) is not None)


def watch_keys() -> None:
    """From here on, this context and the tasks it starts remember which providers refused their key."""
    _refused_hosts.set(set())


def refused_provider(model: str) -> Provider | None:
    """The provider of `model` when it has refused its key since `watch_keys`."""
    hosts = _refused_hosts.get()
    if not hosts:
        return None
    provider = resolve(model)[0]
    return provider if urlsplit(provider.base_url or OPENAI_BASE_URL).hostname in hosts else None


def _note_refusal(request: httpx.Request, status: int, content: bytes) -> None:
    hosts = _refused_hosts.get()
    if hosts is not None and key_refused(status, content):
        hosts.add(request.url.host)


class CompatClient(DefaultHttpxClient):
    headroom = 0

    def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        exchange = _Exchange(request, self.headroom)
        while True:
            response = super().send(exchange.request, **kwargs)
            if response.status_code != 401 and response.status_code not in REFUSAL_CODES:
                return response
            content = response.read()
            _note_refusal(request, response.status_code, content)
            if response.status_code == 401 or not exchange.correct(content):
                return response
            response.close()


class AsyncCompatClient(DefaultAsyncHttpxClient):
    headroom = 0

    async def send(self, request: httpx.Request, **kwargs: Any) -> httpx.Response:
        exchange = _Exchange(request, self.headroom)
        while True:
            response = await super().send(exchange.request, **kwargs)
            if response.status_code != 401 and response.status_code not in REFUSAL_CODES:
                return response
            content = await response.aread()
            _note_refusal(request, response.status_code, content)
            if response.status_code == 401 or not exchange.correct(content):
                return response
            await response.aclose()


# Connections are kept between calls: a client per call would open a new TLS connection for every step of a run. An
# async client belongs to its event loop.
_sync: dict[int, CompatClient] = {}
_async: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[int, AsyncCompatClient]] = weakref.WeakKeyDictionary()


def _new_async(headroom: int) -> AsyncCompatClient:
    client = AsyncCompatClient()
    client.headroom = headroom
    return client


def http_clients(headroom: int = 0) -> tuple[CompatClient, AsyncCompatClient]:
    """(sync, async) clients for ChatOpenAI; `headroom` output tokens are added to every reply limit."""
    with _lock:
        client = _sync.get(headroom)
        if client is None or client.is_closed:
            client = _sync[headroom] = CompatClient()
            client.headroom = headroom
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return client, _new_async(headroom)
        per_loop = _async.setdefault(loop, {})
        if headroom not in per_loop or per_loop[headroom].is_closed:
            per_loop[headroom] = _new_async(headroom)
        return client, per_loop[headroom]


# --- The models a provider serves ---------------------------------------------------------------------------------

LIST_TIMEOUT_S = 12.0
MAX_LIST_BYTES = 8 * 1024 * 1024
# Models that do not answer questions.
_NOT_CHAT_RE = re.compile(
    r"embed|whisper|tts|speech|transcri|audio|realtime|moderation|dall-e|image|imagen|veo|sora|rerank|guard|lyria"
    r"|stable-diffusion|flux|ocr|-live|live-", re.I)


async def list_models(provider: Provider, key: str | None, transport: httpx.AsyncBaseTransport | None = None) -> list[dict[str, str]]:
    """[{id, name}] of the chat models the provider serves for this key. Raises ProviderError with a reason the user
    can act on; the provider's own error text is not repeated."""
    base = (provider.base_url or OPENAI_BASE_URL).rstrip("/")
    refused = KeyRefusedError(f"{provider.name} does not accept this key. It may be incomplete, revoked or expired.")
    headers = {"Accept": "application/json"}
    if key and provider.id == "anthropic":
        headers |= {"x-api-key": key, "anthropic-version": "2023-06-01"}
    elif key:
        headers["Authorization"] = f"Bearer {key}"
    url = f"{base}/models" + ("?limit=1000" if provider.id == "anthropic" else "")
    try:
        async with asyncio.timeout(LIST_TIMEOUT_S):
            async with httpx.AsyncClient(timeout=LIST_TIMEOUT_S, follow_redirects=False, transport=transport) as client:
                if provider.id == "openrouter" and key:
                    # Its model list is public and says nothing about the key.
                    probe = await client.get(f"{base}/key", headers=headers)
                    if probe.status_code in (401, 403):
                        raise refused
                async with client.stream("GET", url, headers=headers) as response:
                    if response.status_code in (401, 403):
                        raise refused if key else ProviderError(f"{provider.name} needs an API key.")
                    if response.status_code == 400 and key:
                        detail = await response.aread()
                        if provider.id == "anthropic" and b"workspace" in detail.lower():
                            raise KeyRefusedError("This key belongs to the whole Anthropic organization, and Tribos cannot "
                                                  "name a workspace. Create a key for one workspace.")
                        if key_refused(400, detail):
                            raise refused
                    if response.status_code != 200:
                        raise ProviderError(f"{provider.name} did not send a model list (status {response.status_code}). "
                                            "Check the address, or type the model id yourself.")
                    content = b""
                    async for chunk in response.aiter_bytes():
                        content += chunk
                        if len(content) > MAX_LIST_BYTES:
                            raise ProviderError(f"{provider.name}'s model list is too long to read; type the model id.")
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise ProviderError(f"{provider.name} did not answer in time.") from exc
    except httpx.HTTPError as exc:
        where = "Is it running on this computer?" if provider.local else "Check the address and your connection."
        raise ProviderError(f"{provider.name} could not be reached. {where}") from exc
    try:
        data = json.loads(content)
    except ValueError as exc:
        raise ProviderError(f"{provider.name} did not send a model list. Check that the address ends in /v1 or "
                            "whatever its documentation says.") from exc
    rows = data.get("data", data.get("models")) if isinstance(data, dict) else data
    found: dict[str, str] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or not isinstance(row.get("id") or row.get("name"), str):
            continue
        model_id = str(row.get("id") or row["name"]).removeprefix("models/")
        if not _NOT_CHAT_RE.search(model_id):
            name = row.get("display_name") or row.get("name")
            found[model_id] = name if isinstance(name, str) and len(name) <= 100 else model_id
    return [{"id": i, "name": n} for i, n in sorted(found.items())]


__all__ = ["AsyncCompatClient", "CompatClient", "Corrections", "http_clients", "learn", "key_refused", "list_models", "refused_provider", "watch_keys"]
