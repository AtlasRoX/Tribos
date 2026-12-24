"""
Counting what a run spends, and stopping it at its limits, the same way in every orchestration mode.

The run budget of the agentic modes (tribos/agentic/budget.py) does not exist in the classic pipeline, does not keep
prompt and completion tokens apart, and does not see the token usage of streamed answers. So the worker counts at the
one place every live call passes: the chat-completions method of the OpenAI SDK. There

- a call is refused once the run's calls or tokens are used up, and its output is capped at the tokens that are left;
- the usage the provider reports is recorded, also for streamed replies; a reply without usage is counted at four
  characters per token and marked as an estimate;
- the SDK's other endpoints that generate text are closed, so that nothing is spent without being counted;
- every call is written to a timeline with its start and its length, as is every tool call, so that a run that used up
  its time shows where the time went.

A retry inside the SDK after a dropped connection is not visible here; the provider may have charged for it.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

CHARS_PER_TOKEN = 4
MIN_OUTPUT = 64  # a call that could not produce this much is refused
# Above this no cap is sent when the caller sent none: some providers reject a value over the model's output limit.
OPEN_CAP = 16_384
# Failures of the service, the connection or the key: they say nothing about the configuration.
OUTAGES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
        "AuthenticationError",
        "PermissionDeniedError",
    }
)


class BudgetSpent(RuntimeError):
    """The run reached one of its limits; the call was not made."""


@dataclass
class Ticket:
    prompt_estimate: int
    cap: int | None
    held: int
    open: bool = True
    row: dict[str, Any] = field(default_factory=dict)  # this call in the timeline


@dataclass
class Meter:
    max_tokens: int
    max_calls: int
    max_tools: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0
    tools: int = 0
    estimated_calls: int = 0
    refused: list[str] = field(default_factory=list)
    outages: list[str] = field(default_factory=list)
    last_call_failed: bool = False
    uncounted: str = ""  # a model client whose calls do not pass here; the run is then no result
    held: int = 0
    started: float = field(default_factory=time.perf_counter)
    timeline: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def clock(self) -> float:
        """Seconds since the run started."""
        return round(time.perf_counter() - self.started, 3)

    def _refuse(self, reason: str) -> BudgetSpent:
        self.refused.append(reason)
        self.timeline.append({"kind": "model", "at": self.clock(), "seconds": 0.0, "refused": reason})
        return BudgetSpent(reason)

    def admit(self, prompt_chars: int, wanted: int | None) -> Ticket:
        """Let one model call start, holding the most it may still use, so that parallel calls cannot overshoot."""
        with self._lock:
            estimate = max(1, prompt_chars // CHARS_PER_TOKEN)
            if self.calls >= self.max_calls:
                raise self._refuse(f"the run's {self.max_calls} model calls are used")
            room = self.max_tokens - self.tokens - self.held - estimate
            if room < MIN_OUTPUT:
                raise self._refuse(f"the run's {self.max_tokens} tokens are used")
            cap = min(wanted, room) if wanted else (room if room < OPEN_CAP else None)
            ticket = Ticket(estimate, cap, estimate + (cap or OPEN_CAP))
            # A call without "seconds" was still running when the run ended.
            ticket.row = {"kind": "model", "at": self.clock(), "prompt_estimate": estimate}
            self.timeline.append(ticket.row)
            self.calls += 1
            self.held += ticket.held
            return ticket

    def settle(
        self,
        ticket: Ticket,
        *,
        prompt: int | None = None,
        completion: int | None = None,
        reply_chars: int = 0,
        error: BaseException | None = None,
    ) -> None:
        """Replace what a call held by what it used. Settling twice changes nothing."""
        with self._lock:
            if not ticket.open:
                return
            ticket.open = False
            self.held -= ticket.held
            estimated = prompt is None or completion is None
            if prompt is None or completion is None:
                self.estimated_calls += 1
                prompt, completion = ticket.prompt_estimate, reply_chars // CHARS_PER_TOKEN
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            ticket.row.update(
                seconds=round(self.clock() - ticket.row.get("at", 0.0), 3),
                prompt_tokens=prompt,
                completion_tokens=completion,
                estimated=estimated,
                **({"error": type(error).__name__} if error is not None else {}),
            )
            self.last_call_failed = error is not None
            if error is not None and type(error).__name__ in OUTAGES:
                self.outages.append(type(error).__name__)

    def tool(self, name: str) -> str | None:
        """Count one tool call, or say why it may not run."""
        with self._lock:
            if self.tools >= self.max_tools:
                reason = f"the run's {self.max_tools} tool calls are used"
                self.refused.append(f"{name}: {reason}")
                return reason
            self.tools += 1
            return None

    def report(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "model_calls": self.calls,
            "tool_calls": self.tools,
            "estimated_calls": self.estimated_calls,
            "refused": self.refused[:20],
            "outages": self.outages[:20],
            "last_call_failed": self.last_call_failed,
        }


# -- the OpenAI SDK ----------------------------------------------------------------------------------------------------


def _prompt_chars(request: dict[str, Any]) -> int:
    return len(json.dumps([request.get("messages"), request.get("tools")], ensure_ascii=False, default=str))


def _usage(reply: Any) -> tuple[int | None, int | None]:
    usage = getattr(reply, "usage", None)
    prompt, completion = getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)
    return (int(prompt), int(completion)) if isinstance(prompt, int) and isinstance(completion, int) else (None, None)


def _parts(message: Any) -> tuple[int, int]:
    """Characters of the reply and of the reasoning shown before it."""
    extra = getattr(message, "model_extra", None) or {}
    text, thoughts = getattr(message, "content", None), (extra.get("reasoning_content"), extra.get("reasoning"))
    return len(text) if isinstance(text, str) else 0, sum(len(p) for p in thoughts if isinstance(p, str))


def _reply_chars(message: Any) -> int:
    return sum(_parts(message))


class _Stream:
    """A streamed reply that settles its ticket when it ends, fails or is closed."""

    def __init__(self, stream: Any, meter: Meter, ticket: Ticket) -> None:
        self._stream, self._meter, self._ticket = stream, meter, ticket
        self._usage: tuple[int | None, int | None] = (None, None)
        self._chars = 0
        self._ended = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def _see(self, chunk: Any) -> Any:
        usage = _usage(chunk)
        self._usage = usage if usage[0] is not None else self._usage
        row = self._ticket.row
        for choice in getattr(chunk, "choices", None) or []:
            text, thought = _parts(choice.delta)
            self._chars += text + thought
            row["reply_chars"] = row.get("reply_chars", 0) + text
            row["thinking_chars"] = row.get("thinking_chars", 0) + thought
            if text + thought:
                row.setdefault("first_output_s", round(self._meter.clock() - row.get("at", 0.0), 3))
            if getattr(choice, "finish_reason", None):
                row["finish_reason"] = str(choice.finish_reason)
        return chunk

    def _settle(self, error: BaseException | None = None) -> None:
        if self._ticket.open and not self._ended:
            self._ticket.row["stream"] = "closed before its end"
        self._meter.settle(
            self._ticket, prompt=self._usage[0], completion=self._usage[1], reply_chars=self._chars, error=error
        )

    async def __aiter__(self) -> AsyncIterator[Any]:
        failure: BaseException | None = None
        try:
            async for chunk in self._stream:
                yield self._see(chunk)
            self._ended = True
        except Exception as exc:
            failure = exc
            raise
        finally:
            self._settle(failure)

    def __iter__(self) -> Iterator[Any]:
        failure: BaseException | None = None
        try:
            for chunk in self._stream:
                yield self._see(chunk)
            self._ended = True
        except Exception as exc:
            failure = exc
            raise
        finally:
            self._settle(failure)

    async def __aenter__(self) -> _Stream:
        await self._stream.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self._settle()
        await self._stream.__aexit__(*exc)

    def __enter__(self) -> _Stream:
        self._stream.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._settle()
        self._stream.__exit__(*exc)


def _prepare(meter: Meter, request: dict[str, Any]) -> Ticket:
    limit = "max_completion_tokens" if isinstance(request.get("max_completion_tokens"), int) else "max_tokens"
    wanted = request.get(limit)
    ticket = meter.admit(_prompt_chars(request), wanted if isinstance(wanted, int) else None)
    ticket.row["streamed"] = request.get("stream") is True
    if ticket.cap is not None:
        request[limit] = ticket.cap
    if request.get("stream") is True and not isinstance(request.get("stream_options"), dict):
        request["stream_options"] = {"include_usage": True}
    return ticket


def _finish(meter: Meter, ticket: Ticket, request: dict[str, Any], reply: Any) -> Any:
    if request.get("stream") is True:
        if hasattr(reply, "parse"):
            raise RuntimeError("a raw streamed response is closed in an ablation run: its tokens would not be counted")
        return _Stream(reply, meter, ticket)
    # LangChain asks for the raw response; `parse` keeps what it read, so the caller can still parse it.
    body = reply.parse() if hasattr(reply, "parse") else reply
    prompt, completion = _usage(body)
    chars = sum(_reply_chars(c.message) for c in getattr(body, "choices", None) or [])
    meter.settle(ticket, prompt=prompt, completion=completion, reply_chars=chars)
    return reply


def _no_usage_option(exc: Exception, request: dict[str, Any]) -> bool:
    """The provider does not know `stream_options`: ask again without it, and estimate the usage."""
    return (
        getattr(exc, "status_code", None) in (400, 422)
        and "stream_options" in str(exc)
        and bool(request.pop("stream_options", None))
    )


def meter_openai(meter: Meter) -> Callable[[], None]:
    """Count every call of the OpenAI SDK in this process. Returns the function that undoes it."""
    from openai.resources.chat.completions import AsyncCompletions, Completions
    from openai.resources.completions import AsyncCompletions as AsyncText
    from openai.resources.completions import Completions as Text
    from openai.resources.responses import AsyncResponses, Responses

    patched: list[tuple[Any, str, Any]] = []

    def put(owner: Any, name: str, value: Any) -> None:
        patched.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    call, acall = Completions.create, AsyncCompletions.create

    def create(self: Any, **request: Any) -> Any:
        ticket = _prepare(meter, request)
        while True:
            try:
                return _finish(meter, ticket, request, call(self, **request))
            except BaseException as exc:
                if isinstance(exc, Exception) and _no_usage_option(exc, request):
                    continue
                meter.settle(ticket, error=exc)
                raise

    async def acreate(self: Any, **request: Any) -> Any:
        ticket = _prepare(meter, request)
        while True:
            try:
                return _finish(meter, ticket, request, await acall(self, **request))
            except BaseException as exc:
                if isinstance(exc, Exception) and _no_usage_option(exc, request):
                    continue
                meter.settle(ticket, error=exc)
                raise

    def closed(self: Any, *_: Any, **__: Any) -> Any:
        raise RuntimeError(f"{type(self).__name__} is closed in an ablation run: its tokens would not be counted")

    put(Completions, "create", create)
    put(AsyncCompletions, "create", acreate)
    for owner, names in (
        (Completions, ("parse", "stream")),
        (AsyncCompletions, ("parse", "stream")),
        (Responses, ("create", "parse", "stream")),
        (AsyncResponses, ("create", "parse", "stream")),
        (Text, ("create",)),
        (AsyncText, ("create",)),
    ):
        for name in names:
            if hasattr(owner, name):
                put(owner, name, closed)

    def undo() -> None:
        for owner, name, value in reversed(patched):
            setattr(owner, name, value)

    return undo


def countable(model: Any) -> bool:
    """Whether the calls of a model client pass through the metered SDK, whichever provider answers them."""
    from langchain_openai.chat_models.base import BaseChatOpenAI

    return isinstance(model, BaseChatOpenAI)


class MeteredModel:
    """The stand-in model of a rehearsal, counted by its characters."""

    temperature = 0.0

    def __init__(self, model: Any, meter: Meter) -> None:
        self._model, self._meter = model, meter

    async def ainvoke(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        ticket = self._meter.admit(sum(len(str(getattr(m, "content", ""))) for m in messages), None)
        reply = await self._model.ainvoke(messages, *args, **kwargs)
        self._meter.settle(ticket, reply_chars=len(str(reply.content)))
        return reply


def meter_tools(registry: Any, meter: Meter) -> None:
    """Count every tool call of a registry and refuse those over the limit."""
    from ...tools.registry import ErrorType, ToolResult

    execute = registry.execute

    async def counted(tool_name: str, *args: Any, **kwargs: Any) -> Any:
        refused = meter.tool(tool_name)
        if refused:
            return ToolResult(success=False, tool_name=tool_name, error=refused, error_type=ErrorType.INTERNAL_ERROR)
        row: dict[str, Any] = {"kind": "tool", "name": tool_name, "at": meter.clock()}
        meter.timeline.append(row)
        try:
            result = await execute(tool_name, *args, **kwargs)
        except BaseException as exc:
            row["error"] = type(exc).__name__
            raise
        finally:
            row["seconds"] = round(meter.clock() - row["at"], 3)
        if getattr(result, "success", True) is False:
            row["error"] = str(getattr(result, "error", "") or "failed")[:300]
        return result

    registry.execute = counted


__all__ = ["BudgetSpent", "Meter", "MeteredModel", "Ticket", "countable", "meter_openai", "meter_tools"]
