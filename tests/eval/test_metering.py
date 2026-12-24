"""The meter at the OpenAI SDK: every call is counted or refused, streamed or not. No client here reaches a network."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai.resources.chat.completions import AsyncCompletions, Completions
from openai.resources.responses import AsyncResponses, Responses

from tribos.eval.ablation.metering import (
    MIN_OUTPUT,
    OPEN_CAP,
    BudgetSpent,
    Meter,
    meter_openai,
    meter_tools,
)

MESSAGES = [{"role": "user", "content": "x" * 400}]


def usage(prompt: int, completion: int) -> Any:
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)


def reply(text: str = "hello", used: Any = None) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, model_extra=None))], usage=used
    )


def chunk(text: str = "", used: Any = None) -> Any:
    choices = [SimpleNamespace(delta=SimpleNamespace(content=text, model_extra=None))] if text else []
    return SimpleNamespace(choices=choices, usage=used)


class Stream:
    """A streamed reply of the SDK."""

    def __init__(self, chunks: list[Any], error: Exception | None = None) -> None:
        self.chunks, self.error, self.closed = chunks, error, False

    def __iter__(self) -> Any:
        yield from self.chunks
        if self.error:
            raise self.error

    async def __aiter__(self) -> Any:
        for c in self.chunks:
            yield c
        if self.error:
            raise self.error

    def __enter__(self) -> Stream:
        return self

    def __exit__(self, *_: Any) -> None:
        self.closed = True

    async def __aenter__(self) -> Stream:
        return self

    async def __aexit__(self, *_: Any) -> None:
        self.closed = True


class APIConnectionError(Exception):
    """Named like the SDK's error, which is what the meter looks at."""


class BadRequest(Exception):
    status_code = 400


@pytest.fixture
def sdk(monkeypatch):
    """Replaces the SDK's own methods by an answer, then installs the meter over them."""
    undo = []

    def install(answer: Any, **limits: Any) -> tuple[Meter, list[dict[str, Any]]]:
        seen: list[dict[str, Any]] = []

        def create(self: Any, **request: Any) -> Any:
            seen.append(dict(request))
            out = answer(request) if callable(answer) else answer
            if isinstance(out, Exception):
                raise out
            return out

        async def acreate(self: Any, **request: Any) -> Any:
            return create(self, **request)

        monkeypatch.setattr(Completions, "create", create)
        monkeypatch.setattr(AsyncCompletions, "create", acreate)
        meter = Meter(**{"max_tokens": 100_000, "max_calls": 10, "max_tools": 2, **limits})
        undo.append(meter_openai(meter))
        return meter, seen

    yield install
    for u in reversed(undo):
        u()


def call(asynchronous: bool = False, **request: Any) -> Any:
    request = {"model": "m", "messages": MESSAGES, **request}
    if asynchronous:
        return asyncio.run(AsyncCompletions.create(object.__new__(AsyncCompletions), **request))
    return Completions.create(object.__new__(Completions), **request)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_the_usage_of_the_provider_is_what_counts(sdk, asynchronous):
    meter, _ = sdk(reply(used=usage(120, 30)))
    call(asynchronous)
    assert (meter.prompt_tokens, meter.completion_tokens, meter.calls, meter.held, meter.estimated_calls) == (
        120,
        30,
        1,
        0,
        0,
    )


def test_a_reply_without_usage_is_estimated_and_marked(sdk):
    meter, _ = sdk(reply("y" * 80))
    call()
    assert meter.completion_tokens == 20 and meter.prompt_tokens >= 100 and meter.estimated_calls == 1


def test_a_raw_response_is_counted_and_still_handed_on(sdk):
    raw = SimpleNamespace(parse=lambda: reply(used=usage(7, 3)))
    meter, _ = sdk(raw)
    assert call() is raw and meter.tokens == 10


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_streamed_reply_is_counted_when_it_ends(sdk, asynchronous):
    meter, seen = sdk(Stream([chunk("he"), chunk("llo"), chunk(used=usage(50, 9))]))
    stream = call(asynchronous, stream=True)
    assert meter.tokens == 0 and meter.held > 0

    async def read() -> str:
        return "".join([c.choices[0].delta.content async for c in stream if c.choices])

    text = asyncio.run(read()) if asynchronous else "".join(c.choices[0].delta.content for c in stream if c.choices)
    assert text == "hello" and (meter.prompt_tokens, meter.completion_tokens, meter.held) == (50, 9, 0)
    assert seen[0]["stream_options"] == {"include_usage": True}


def test_a_stream_closed_early_is_counted_by_what_was_read(sdk):
    meter, _ = sdk(Stream([chunk("a" * 40), chunk("b" * 40)]))
    with call(stream=True) as stream:
        next(iter(stream))
    assert meter.completion_tokens == 10 and meter.estimated_calls == 1 and meter.held == 0


def test_a_stream_that_breaks_is_an_outage(sdk):
    meter, _ = sdk(Stream([chunk("a" * 40)], APIConnectionError("gone")))
    with pytest.raises(APIConnectionError):
        list(call(stream=True))
    assert meter.outages == ["APIConnectionError"] and meter.last_call_failed and meter.completion_tokens == 10


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_provider_that_does_not_know_the_usage_option(sdk, asynchronous):
    def answer(request: dict[str, Any]) -> Any:
        return BadRequest("unknown field stream_options") if "stream_options" in request else Stream([chunk("abcd")])

    meter, seen = sdk(answer)
    stream = call(asynchronous, stream=True)
    if not asynchronous:
        list(stream)
        assert meter.completion_tokens == 1
    assert len(seen) == 2 and meter.calls == 1  # one call of the pipeline, asked twice


def test_the_output_is_capped_at_what_is_left(sdk):
    meter, seen = sdk(reply(used=usage(100, 10)), max_tokens=1000)
    call(max_tokens=5000)
    call()
    assert 800 < seen[0]["max_tokens"] < 900  # 1000 less the prompt
    assert seen[1]["max_tokens"] < seen[0]["max_tokens"]
    call(max_completion_tokens=100)
    assert seen[2]["max_completion_tokens"] == 100 and "max_tokens" not in seen[2]


def test_a_large_budget_sends_no_cap(sdk):
    meter, seen = sdk(reply(used=usage(1, 1)), max_tokens=10 * OPEN_CAP)
    call()
    assert "max_tokens" not in seen[0]


def test_calls_beyond_a_limit_are_not_made(sdk):
    meter, seen = sdk(reply(used=usage(1, 1)), max_calls=1)
    call()
    with pytest.raises(BudgetSpent, match="1 model calls"):
        call()
    assert len(seen) == 1 and meter.refused
    meter, seen = sdk(reply(), max_tokens=100 + MIN_OUTPUT // 2)
    with pytest.raises(BudgetSpent, match="tokens are used"):
        call()
    assert not seen and meter.calls == 0


def test_parallel_calls_cannot_share_the_same_tokens():
    meter = Meter(max_tokens=1000, max_calls=10, max_tools=0)
    first = meter.admit(400, 500)
    second = meter.admit(400, 500)
    assert second.cap is not None and first.held + second.held <= 1000
    with pytest.raises(BudgetSpent):
        meter.admit(400, 500)
    meter.settle(first, prompt=100, completion=10)
    meter.settle(first, prompt=100, completion=10)  # twice changes nothing
    assert meter.tokens == 110 and meter.held == second.held


def test_an_error_that_is_no_outage_is_not_called_one(sdk):
    meter, _ = sdk(ValueError("bad"))
    with pytest.raises(ValueError):
        call()
    assert not meter.outages and meter.last_call_failed and meter.held == 0


def test_the_other_ways_to_generate_text_are_closed_and_opened_again(monkeypatch):
    originals = (
        Responses.create,
        AsyncResponses.create,
        Completions.create,
        AsyncCompletions.create,
        Completions.parse,
    )
    undo = meter_openai(Meter(1000, 1, 1))
    try:
        for owner in (Responses, AsyncResponses):
            with pytest.raises(RuntimeError, match="is closed in an ablation run"):
                owner.create(object.__new__(owner), model="m", input="x")
        with pytest.raises(RuntimeError, match="closed"):
            Completions.parse(object.__new__(Completions), model="m", messages=MESSAGES)
    finally:
        undo()
    assert originals == (
        Responses.create,
        AsyncResponses.create,
        Completions.create,
        AsyncCompletions.create,
        Completions.parse,
    )


def _transport(seen: list[dict[str, Any]]) -> httpx.MockTransport:
    """A provider inside the process: a normal reply, or a stream that reports its usage only when asked to."""

    def frame(**fields: Any) -> str:
        return (
            "data: "
            + json.dumps({"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m", **fields})
            + "\n\n"
        )

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        used = {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13}
        if not body.get("stream"):
            message = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "four"}}
            return httpx.Response(
                200,
                json={
                    "id": "1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "m",
                    "choices": [message],
                    "usage": used,
                },
            )
        text = frame(choices=[{"index": 0, "delta": {"role": "assistant", "content": "four"}, "finish_reason": "stop"}])
        if (body.get("stream_options") or {}).get("include_usage"):
            text += frame(choices=[], usage=used)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=text + "data: [DONE]\n\n")

    return httpx.MockTransport(handle)


@pytest.mark.parametrize("streamed", [False, True])
def test_the_client_of_the_product_goes_through_the_meter(streamed):
    """LangChain and the real OpenAI SDK over a transport that never leaves the process."""
    from langchain_openai import ChatOpenAI

    seen: list[dict[str, Any]] = []
    meter = Meter(5_000, 5, 5)
    undo = meter_openai(meter)

    async def ask() -> str:
        async with httpx.AsyncClient(transport=_transport(seen)) as http:
            client = ChatOpenAI(
                model="m",
                api_key="not-a-key",
                base_url="http://provider.invalid/v1",
                max_retries=0,
                http_async_client=http,
            )
            if streamed:
                return "".join([str(part.content) async for part in client.astream("2 + 2")])
            return str((await client.ainvoke("2 + 2")).content)

    try:
        assert asyncio.run(ask()) == "four"
    finally:
        undo()
    assert (meter.prompt_tokens, meter.completion_tokens, meter.calls, meter.estimated_calls, meter.held) == (
        11,
        2,
        1,
        0,
        0,
    )
    assert seen[0].get("max_tokens") or seen[0].get("max_completion_tokens")  # the cap reached the provider


def test_tool_calls_are_counted_and_limited():
    ran = []

    async def execute(name: str, **kwargs: Any) -> Any:
        ran.append(name)
        return "done"

    registry = SimpleNamespace(execute=execute)
    meter = Meter(1000, 1, 2)
    meter_tools(registry, meter)
    results = [asyncio.run(registry.execute("t", x=1)) for _ in range(3)]
    assert results[:2] == ["done", "done"] and ran == ["t", "t"]
    assert results[2].success is False and "2 tool calls" in results[2].error and meter.tools == 2


def test_the_timeline_shows_where_the_time_went(sdk):
    meter, _ = sdk(lambda request: Stream([chunk("ab"), chunk("c", usage(7, 3))]))
    for _ in call(stream=True):
        pass
    stream = call(stream=True)
    next(iter(stream))
    with stream:
        pass
    whole, cut = meter.timeline
    assert (whole["kind"], whole["prompt_tokens"], whole["completion_tokens"], whole["estimated"]) == ("model", 7, 3, False)
    assert whole["reply_chars"] == 3 and "stream" not in whole and whole["first_output_s"] <= whole["seconds"]
    assert cut["estimated"] is True and cut["stream"] == "closed before its end"


def test_failed_and_refused_calls_and_tools_are_in_the_timeline(sdk):
    meter, _ = sdk(APIConnectionError("down"), max_calls=1)
    with pytest.raises(APIConnectionError):
        call()
    with pytest.raises(BudgetSpent):
        call()

    async def execute(name: str) -> Any:
        if name == "raises":
            raise ValueError("x")
        return SimpleNamespace(success=False, error="no data")

    registry = SimpleNamespace(execute=execute)
    meter_tools(registry, meter)
    asyncio.run(registry.execute("t"))
    with pytest.raises(ValueError):
        asyncio.run(registry.execute("raises"))
    failed, refused, tool, raised = meter.timeline
    assert failed["error"] == "APIConnectionError" and "1 model calls" in refused["refused"]
    assert (tool["name"], tool["error"], raised["error"]) == ("t", "no data", "ValueError") and "seconds" in raised
