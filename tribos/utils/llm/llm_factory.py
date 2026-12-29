"""
The one place where chat models are created, for every AI provider (see providers.py for the providers, model names
and keys, and compat.py for how differences between their APIs are settled).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any

from pydantic import SecretStr

from tribos.config.settings import get_float
from . import providers
from .providers import allowed_model_ids, default_model, is_allowed_model, usable_key

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import BaseMessage

logger = logging.getLogger(__name__)


def __getattr__(name: str) -> Any:
    """`ChatOpenAI`, imported on first use: with the OpenAI SDK it is about a third of the server's import time."""
    if name != "ChatOpenAI":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from langchain_openai import ChatOpenAI

    return globals().setdefault("ChatOpenAI", ChatOpenAI)


def _chat_openai() -> Any:
    """The client class: a test's replacement (monkeypatched module attribute) or the real one."""
    return globals().get("ChatOpenAI") or __getattr__("ChatOpenAI")

# Silence allowed between bytes when a model reasons deeply before answering (LLM_DEEP_REASONING_TIMEOUT, seconds).
DEEP_REASONING_EFFORTS = ("high", "xhigh", "max", "ultra")
DEEP_REASONING_READ_TIMEOUT_S = float(get_float("LLM_DEEP_REASONING_TIMEOUT"))


def get_supported_models() -> list[dict[str, Any]]:
    """The models on offer, of every provider (see providers.catalog)."""
    return providers.catalog()


class LLMUnavailableError(RuntimeError):
    """No usable API key is configured for the requested model; raised before any network call."""


class ModelNotAllowedError(LLMUnavailableError):
    """The model is outside the allow-list and no caller key was supplied, so the server's key would pay (SEC-003)."""


# Per-request client timeout. Reasoning models on NVIDIA NIM routinely take 20-60 s for a planning or
# critique reply, so the old 10 s default (x2 with one retry) killed every non-streaming agent phase at ~21 s.
DEFAULT_LLM_TIMEOUT_S = float(get_float("LLM_TIMEOUT"))

# The model that answers an NVIDIA request when no NVIDIA key is configured but an OpenAI key is.
FALLBACK_MODEL = "gpt-4o"


def _retries(asked: Any) -> int:
    return 1 if asked is None else max(0, int(asked))  # 0 means: do not try again


def fallback_enabled() -> bool:
    """TRIBOS_LLM_FALLBACK (default off): an NVIDIA model may be answered by gpt-4o when only OPENAI_API_KEY
    is set. The substitution is logged and recorded in the run manifest (PRV-002)."""
    return (os.getenv("TRIBOS_LLM_FALLBACK") or "0").strip().lower() not in ("0", "false", "no", "off")


def _record_client(
    *, requested: str, served: str, provider: str, base_url: str | None, key_source: str, temperature: float | None,
    kwargs: dict[str, Any], fallback: bool = False, reason: str | None = None,
) -> None:
    """Tell the active run recorder which model actually serves this client (PRV-002). Never raises."""
    try:
        from ...provenance.run_manifest import record_llm_client

        record_llm_client(
            requested_model=requested, served_model=served, provider=provider, base_url=base_url,
            fallback=fallback, fallback_reason=reason, key_source=key_source, temperature=temperature,
            max_tokens=kwargs.get("max_tokens"),
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("LLM client provenance not recorded: %s", exc)


def _no_key_message(provider: providers.Provider, model: str) -> str:
    if not providers.any_available():
        return ("No AI provider is set up. Add the API key of any provider (OpenAI, Anthropic, Google, Meta and others) in "
                f"Settings, or set one on the server, for example {provider.key_env or 'OPENAI_API_KEY'}. "
                f"No API key configured for model '{model}'.")
    return (f"No API key configured for model '{model}': set {provider.key_env} or supply a {provider.name} API key in "
            "Settings.")


def _is_openai_reasoning(model: str) -> bool:
    """OpenAI's o-series and GPT-5 or later: they take reasoning_effort and refuse any temperature but the default."""
    found = re.match(r"(?:ft:)?(?:o\d|gpt-(\d+))", model.lower())
    return bool(found) and (found[1] is None or int(found[1]) >= 5) and "-chat" not in model.lower()  # type: ignore[index]


def get_llm(
    model_name: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.0,
    **kwargs: Any,
) -> BaseChatModel:
    """
    A LangChain chat model for any provider.

    Args:
        model_name: `provider:model` or a bare model id (see providers.resolve); the default model when empty.
        api_key: The caller's own key. It is only sent to the provider it was given for (providers.bind_key).
        temperature: Sampling temperature; left out for models that refuse it.
        **kwargs: Passed to the client. `reasoning_effort` takes Tribos's effort words, for every provider.

    Key policy (SEC-003), enforced here where the key is resolved rather than only at request validation:
    a caller key that looks like a template value is refused (LLMUnavailableError) instead of being replaced by
    the server's key, and a model outside the allow-list (the offered models + operator-configured ids) is refused
    (ModelNotAllowedError) whenever the server's key would pay for it. Every client is reported to the active
    run recorder with the model that actually serves it (PRV-002).
    """
    selected = model_name or default_model()
    try:
        provider, model = providers.resolve(selected)
    except providers.ProviderError as exc:
        raise LLMUnavailableError(str(exc)) from exc

    if isinstance(api_key, providers.BoundKey) and api_key.provider != provider.id:
        api_key = None  # another provider's key: this model runs on the server's own, or not at all
    caller_key = usable_key(api_key)
    if api_key and api_key.strip() and caller_key is None:
        raise LLMUnavailableError(
            "The supplied API key looks like a placeholder; supply a real key or leave it empty to use the server's key."
        )
    if caller_key is None and not is_allowed_model(selected):
        raise ModelNotAllowedError(
            f"Model '{selected[:80]}' is not in the allowed model list; the server's API keys only pay for "
            "models listed by /api/models (or TRIBOS_ALLOWED_MODELS). Choose it in Settings, or supply your own API key."
        )
    key = caller_key or providers.server_key(provider)
    if key is None and provider.needs_key:
        if provider.id == "nvidia" and fallback_enabled() and usable_key(os.getenv("OPENAI_API_KEY")):
            return _openai_fallback(selected, temperature, kwargs)
        raise LLMUnavailableError(_no_key_message(provider, selected))
    if problem := providers.key_problem(key):
        raise LLMUnavailableError(problem)

    effort = str(kwargs.pop("reasoning_effort", None) or "").lower()
    explicit_timeout = kwargs.pop("timeout", None)
    timeout = float(explicit_timeout or DEFAULT_LLM_TIMEOUT_S)
    if not explicit_timeout and effort in DEEP_REASONING_EFFORTS and provider.id != "nvidia":
        # The model sends no bytes while it reasons, and deep reasoning on a hard proof lasts minutes: the 60 s
        # read timeout ended the request mid-thought (ReadTimeout). The stream's total limit still applies.
        timeout = max(timeout, DEEP_REASONING_READ_TIMEOUT_S)
    retries = _retries(kwargs.pop("max_retries", None))
    headroom, sent_temperature = provider.thinking_headroom, temperature if provider.sends_temperature else None
    if provider.id == "openai" and not _is_openai_reasoning(model):
        headroom, effort = 0, ""
    elif provider.id == "openai":
        sent_temperature = None

    if provider.id == "nvidia":
        if effort:
            extra = kwargs.setdefault("extra_body", {})
            if isinstance(extra, dict) and isinstance(template := extra.setdefault("chat_template_kwargs", {}), dict):
                template.setdefault("enable_thinking", effort not in ("low", "minimal"))
        # Audit I26: transient NIM faults come in bursts; one bounded policy in the transport (backoff, Retry-After,
        # deadline, request ids logged) replaces the SDK retry, which stays at 0 so attempts are not multiplied.
        from .provider_retry import provider_http_clients

        retries = 0
        sync_http, async_http = provider_http_clients(timeout)
        kwargs |= {"http_client": sync_http, "http_async_client": async_http}
    else:
        # Reasoning tokens count against max_tokens: a dropped effort made "answer without extended reasoning" retries
        # reason as long as the first attempt, and a hard proof spent its whole allocation thinking (no answer text).
        if value := provider.efforts.get(effort):
            kwargs["reasoning_effort"] = value
        elif provider.id == "deepseek" and effort == "minimal":
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}, **(kwargs.get("extra_body") or {})}
        from .compat import http_clients

        sync_http2, async_http2 = http_clients(headroom)
        kwargs = {"http_client": sync_http2, "http_async_client": async_http2, **kwargs}
    if provider.base_url:
        kwargs["base_url"] = provider.base_url
        # Other providers have Chat Completions only; LangChain would pick OpenAI's Responses API by model name.
        kwargs.setdefault("use_responses_api", False)

    logger.info("Model client: %s at %s", model, provider.name)
    client = _chat_openai()(
        model=model,
        # A local server ignores the key, but the client library insists on one.
        api_key=SecretStr(key or "not-needed"),
        temperature=sent_temperature,
        timeout=timeout,
        max_retries=retries,
        **kwargs,
    )
    _record_client(requested=selected, served=model, provider="nvidia_nim" if provider.id == "nvidia" else provider.id,
                   base_url=provider.base_url, key_source="caller" if caller_key else "server",
                   temperature=sent_temperature, kwargs=kwargs)
    return client


def _openai_fallback(selected: str, temperature: float, kwargs: dict[str, Any]) -> BaseChatModel:
    """No NVIDIA key but an OpenAI key, and TRIBOS_LLM_FALLBACK allows it: answer with gpt-4o, loudly, and record it."""
    logger.warning(
        "Model '%s' requested but no NVIDIA API key is configured: answering with %s via OPENAI_API_KEY "
        "(TRIBOS_LLM_FALLBACK=0 disables this substitution)", selected, FALLBACK_MODEL,
    )
    kwargs.pop("extra_body", None)  # NIM-only options (e.g. Nemotron's enable_thinking) would be rejected
    kwargs.pop("reasoning_effort", None)
    # The same request bounds as every other client: without them the SDK waits 10 min and retries twice.
    timeout = float(kwargs.pop("timeout", None) or DEFAULT_LLM_TIMEOUT_S)
    retries = _retries(kwargs.pop("max_retries", None))
    from .compat import http_clients

    sync_http, async_http = http_clients()
    kwargs = {"http_client": sync_http, "http_async_client": async_http, **kwargs}
    client = _chat_openai()(model=FALLBACK_MODEL, api_key=SecretStr(usable_key(os.getenv("OPENAI_API_KEY")) or ""),
                            temperature=temperature, timeout=timeout, max_retries=retries, **kwargs)
    _record_client(requested=selected, served=FALLBACK_MODEL, provider="openai", base_url=None, key_source="server",
                   temperature=temperature, kwargs=kwargs, fallback=True,
                   reason="no NVIDIA API key configured; OPENAI_API_KEY used instead")
    return client


# -----------------------------------------------------------------------------
# Streaming with the model's own reasoning
# -----------------------------------------------------------------------------

DeltaCallback = Callable[[str], Awaitable[None]]

# Reasoning models stream their chain of thought separately from the answer. NVIDIA NIM
# (Nemotron 3) and most OpenAI-compatible servers use `reasoning_content`; some use `reasoning`.
_REASONING_FIELDS = ("reasoning_content", "reasoning")

# Read timeout between streamed chunks. Generous because reasoning models can pause before answering.
STREAM_READ_TIMEOUT = float(get_float("LLM_STREAM_TIMEOUT"))
# Wall-clock cap on one whole streamed completion; the read timeout alone never ends a slow, steady stream.
STREAM_TOTAL_TIMEOUT = float(get_float("LLM_STREAM_TOTAL_TIMEOUT"))  # runs have no time limit; 30 min guards a hung stream


class LLMStreamTimeoutError(TimeoutError):
    """A streamed completion exceeded its total timeout (STREAM_TOTAL_TIMEOUT, or the run's remaining time)."""


def stream_timeout(remaining_s: float | None) -> float:
    """Total wall-clock limit for one stream: STREAM_TOTAL_TIMEOUT, bounded by the run's remaining time when the run
    has an absolute deadline (audit F4); `None` means the run has no deadline."""
    if remaining_s is None:
        return STREAM_TOTAL_TIMEOUT
    return max(0.0, min(STREAM_TOTAL_TIMEOUT, float(remaining_s)))


class _ThinkTagSplitter:
    """Route `<think>...</think>` spans in a text stream to reasoning, for models that inline it."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        self._buf += chunk
        out: list[tuple[str, str]] = []
        while self._buf:
            tag = self.CLOSE if self._in_think else self.OPEN
            idx = self._buf.find(tag)
            if idx >= 0:
                if idx:
                    out.append(("reasoning" if self._in_think else "text", self._buf[:idx]))
                self._buf = self._buf[idx + len(tag):]
                self._in_think = not self._in_think
                continue
            # Hold back a possible partial tag at the end of the buffer.
            keep = next((k for k in range(len(tag) - 1, 0, -1) if self._buf.endswith(tag[:k])), 0)
            emit, self._buf = self._buf[: len(self._buf) - keep], self._buf[len(self._buf) - keep:]
            if emit:
                out.append(("reasoning" if self._in_think else "text", emit))
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        rest, self._buf = self._buf, ""
        return [("reasoning" if self._in_think else "text", rest)] if rest else []


def _part(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _to_openai_messages(messages: Sequence[BaseMessage]) -> list[dict[str, str]]:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    roles = {SystemMessage: "system", HumanMessage: "user", AIMessage: "assistant"}
    return [
        {"role": next((r for t, r in roles.items() if isinstance(m, t)), "user"), "content": str(m.content)}
        for m in messages
    ]


async def astream_with_reasoning(
    llm: Any,
    messages: Sequence[BaseMessage],
    on_reasoning: DeltaCallback | None = None,
    on_text: DeltaCallback | None = None,
    total_timeout: float | None = None,
    on_finish: Callable[[str], Any] | None = None,
    on_usage: Callable[[dict[str, int]], Any] | None = None,
) -> tuple[str, str]:
    """
    Stream a completion, forwarding the model's real reasoning and answer text as they arrive.

    LangChain's ChatOpenAI drops `reasoning_content` from streamed deltas, so for ChatOpenAI
    instances this reads the raw OpenAI-compatible stream. Other chat models fall back to
    `astream`, then `ainvoke`. Returns (answer_text, reasoning_text). total_timeout (default
    STREAM_TOTAL_TIMEOUT) bounds the whole stream; pass stream_timeout(run remaining seconds). on_finish receives
    the provider's finish reason ("stop", "length", ...) when the stream reports one: "length" means the answer was
    cut off at max_tokens. on_usage receives {"input_tokens", "output_tokens"} as the provider counted them.
    """
    limit = STREAM_TOTAL_TIMEOUT if total_timeout is None else max(0.0, float(total_timeout))
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    splitter = _ThinkTagSplitter()

    async def route(kind: str, delta: str) -> None:
        if not delta:
            return
        if kind == "reasoning":
            reasoning_parts.append(delta)
            if on_reasoning:
                await on_reasoning(delta)
        else:
            text_parts.append(delta)
            if on_text:
                await on_text(delta)

    async def route_text(delta: str) -> None:
        for kind, part in splitter.feed(delta):
            await route(kind, part)

    try:
        async with asyncio.timeout(limit):
            client = getattr(llm, "root_async_client", None)
            if isinstance(llm, _chat_openai()) and client is not None:
                params: dict[str, Any] = {
                    "model": llm.model_name,
                    "messages": _to_openai_messages(messages),
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                if llm.temperature is not None:
                    params["temperature"] = llm.temperature
                if llm.max_tokens:
                    params["max_tokens"] = llm.max_tokens
                if getattr(llm, "reasoning_effort", None):
                    # The raw request bypasses LangChain's payload builder, which is what sent reasoning_effort: without
                    # this every streamed draft reasoned at the provider default, and a "minimal" retry did not apply.
                    params["reasoning_effort"] = llm.reasoning_effort
                if getattr(llm, "extra_body", None):
                    params["extra_body"] = llm.extra_body  # e.g. Nemotron's enable_thinking=false for edit rounds
                # A reasoning model sends nothing while it thinks: a client created with a longer timeout (deep
                # efforts, research calls) gets that much silence before the read is abandoned.
                read_timeout = STREAM_READ_TIMEOUT
                with contextlib.suppress(TypeError, ValueError):
                    read_timeout = max(read_timeout, float(getattr(llm, "request_timeout", None) or 0))
                create = client.with_options(timeout=read_timeout).chat.completions.create
                try:
                    stream = await create(**params)
                except Exception as exc:  # noqa: BLE001 - a server that does not know the option is asked without it
                    if getattr(exc, "status_code", None) not in (400, 422) or "stream_options" not in str(exc):
                        raise
                    params.pop("stream_options")
                    stream = await create(**params)
                async for chunk in stream:
                    counted = getattr(chunk, "usage", None)
                    if on_usage is not None and counted is not None:
                        sent, written = getattr(counted, "prompt_tokens", None), getattr(counted, "completion_tokens", None)
                        if isinstance(sent, int) and isinstance(written, int) and sent > 0:
                            on_usage({"input_tokens": sent, "output_tokens": written})
                    if not chunk.choices:
                        continue
                    if on_finish is not None and getattr(chunk.choices[0], "finish_reason", None):
                        on_finish(str(chunk.choices[0].finish_reason))
                    delta = chunk.choices[0].delta
                    extra = getattr(delta, "model_extra", None) or {}
                    reasoning = next((extra[f] for f in _REASONING_FIELDS if extra.get(f)), None)
                    if reasoning:
                        await route("reasoning", reasoning)
                    if isinstance(delta.content, list):  # Mistral streams thinking as typed parts of the content
                        for part in delta.content:
                            kind = "reasoning" if _part(part, "type") == "thinking" else "text"
                            inner = _part(part, "thinking") if kind == "reasoning" else _part(part, "text")
                            for piece in inner if isinstance(inner, list) else [inner]:
                                await route(kind, str((piece if isinstance(piece, str) else _part(piece, "text")) or ""))
                    elif delta.content:
                        await route_text(delta.content)
            elif hasattr(llm, "astream"):
                async for chunk in llm.astream(list(messages)):
                    extra = getattr(chunk, "additional_kwargs", None) or {}
                    reasoning = next((extra[f] for f in _REASONING_FIELDS if extra.get(f)), None)
                    if reasoning:
                        await route("reasoning", str(reasoning))
                    content = chunk.content if isinstance(chunk.content, str) else ""
                    await route_text(content)
                    finish = (getattr(chunk, "response_metadata", None) or {}).get("finish_reason")
                    if on_finish is not None and finish:
                        on_finish(str(finish))
            else:
                res = await llm.ainvoke(list(messages))
                res_content = getattr(res, "content", res)
                content_str = res_content if isinstance(res_content, str) else str(res_content)
                await route_text(content_str)
                finish = (getattr(res, "response_metadata", None) or {}).get("finish_reason")
                if on_finish is not None and finish:
                    on_finish(str(finish))

    except TimeoutError as exc:
        raise LLMStreamTimeoutError(f"Model stream exceeded {limit:g}s") from exc

    for kind, part in splitter.flush():
        await route(kind, part)
    return "".join(text_parts), "".join(reasoning_parts)


__all__ = [
    "LLMStreamTimeoutError", "LLMUnavailableError", "ModelNotAllowedError", "allowed_model_ids", "astream_with_reasoning",
    "default_model", "fallback_enabled", "get_llm", "get_supported_models", "is_allowed_model", "stream_timeout",
    "usable_key",
]
