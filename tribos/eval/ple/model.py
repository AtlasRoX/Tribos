"""The model an entry runs on: the kit names it in MODEL_NAME, MODEL_BASE_URL and MODEL_API_KEY, Tribos calls it."""

from __future__ import annotations

import os
import re
from typing import Any
from urllib.parse import urlsplit

from ...utils.llm.llm_factory import get_llm
from ...utils.llm.providers import get_provider

# How endpoints say that the conversation no longer fits the model's context window.
_CONTEXT_FULL = re.compile(
    r"context.?(?:length|window)|prompt is too long|maximum prompt length|exceed[^.]{0,40}(?:token|context)", re.I)


# What the kit and submission.yaml set for the server. These are no settings of Tribos, so they are read through this name
# and stay out of docs/configuration.md; the guide lists them (docs/agentic/ple-benchmark.md).
ENTRY = os.environ


def number(name: str, default: int) -> int:
    """A setting of the entry (`env:` in submission.yaml); the default when it is missing or not a number."""
    try:
        return int(ENTRY.get(name, "") or default)
    except ValueError:
        return default


def reference(name: str, base_url: str, key: str) -> str:
    """The `provider:model` Tribos knows the kit's model by, with the key filed under that provider.

    NVIDIA's own address goes to the NVIDIA provider, which retries its bursts of errors and can switch reasoning on.
    Every other endpoint speaks the OpenAI protocol at OPENAI_BASE_URL, which the client library reads itself."""
    nvidia = get_provider("nvidia")
    if urlsplit(base_url).hostname == urlsplit(nvidia.base_url or "").hostname:
        os.environ[nvidia.key_env] = key
        ref = f"nvidia:{name}"
    else:
        ENTRY["OPENAI_BASE_URL"], ENTRY["OPENAI_API_KEY"] = base_url, key
        ref = f"openai:{name}"
    os.environ["TRIBOS_LLM_MODEL"] = ref  # Tribos pays only for models that were configured
    return ref


def connect() -> tuple[Any, str]:
    """(chat model, the name to report usage under). Replies are streamed: a silent connection is cut by the proxy."""
    name = ENTRY["MODEL_NAME"]
    ref = reference(name, ENTRY["MODEL_BASE_URL"], ENTRY["MODEL_API_KEY"])
    effort = ENTRY.get("REASONING_EFFORT", "high")
    options: dict[str, Any] = {"reasoning_effort": effort}
    if ref.startswith("openai:") and "REASONING_EFFORT" in ENTRY:
        options["extra_body"] = {"reasoning_effort": effort}  # get_llm leaves it out for models OpenAI does not make
    llm = get_llm(ref, timeout=number("PLE_READ_TIMEOUT", 900), max_tokens=number("PLE_MAX_OUTPUT_TOKENS", 16_000),
                  streaming=True, stream_usage=True, use_responses_api=False, **options)
    return llm, name


def context_full(exc: BaseException) -> bool:
    return getattr(exc, "status_code", None) in (400, 413) and bool(_CONTEXT_FULL.search(str(exc)))


def transient(exc: BaseException) -> bool:
    """Worth sending again: no HTTP answer at all (a dropped stream, a time-out), or one that says "later"."""
    status = getattr(exc, "status_code", None)
    if status is None:
        return type(exc).__module__.split(".")[0] in ("openai", "httpx", "httpcore") or isinstance(exc, (OSError, TimeoutError))
    return status in (408, 409, 429) or status >= 500
