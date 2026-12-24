"""The clients that settle request fields a provider refuses, against a stand-in server."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from tribos.utils.llm import compat, llm_factory
from tribos.utils.llm.providers import BUILTIN, KeyRefusedError, Provider, ProviderError

URL = "https://api.example.com/v1/chat/completions"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(autouse=True)
def nothing_learned() -> None:
    compat._learned.clear()


def _error(message: str, param: str | None = None) -> httpx.Response:
    return httpx.Response(400, json={"error": {"message": message, "param": param, "type": "invalid_request_error"}})


def _serve(check: Callable[[dict[str, Any]], httpx.Response | None]) -> tuple[list[dict[str, Any]], httpx.MockTransport]:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert int(request.headers["content-length"]) == len(request.content)
        assert request.headers["authorization"] == "Bearer k"
        seen.append(body)
        return check(body) or httpx.Response(200, json={"ok": True})

    return seen, httpx.MockTransport(handler)


def _post(transport: httpx.MockTransport, headroom: int = 0, **fields: Any) -> httpx.Response:
    client = compat.CompatClient(transport=transport)
    client.headroom = headroom
    return client.post(URL, json={"model": "m", "messages": [{"role": "user", "content": "q"}], **fields},
                       headers={"Authorization": "Bearer k"})


def test_a_refused_temperature_is_left_out_and_remembered() -> None:
    seen, server = _serve(lambda b: _error("Unsupported value: 'temperature' does not support 0.0 with this model. Only the "
                                           "default (1) value is supported.", "temperature") if "temperature" in b else None)
    assert _post(server, temperature=0.0).status_code == 200
    assert _post(server, temperature=0.0).status_code == 200
    assert ["temperature" in b for b in seen] == [True, False, False]  # the second call is right at once
    assert all(b["messages"] == [{"role": "user", "content": "q"}] for b in seen)


def test_the_other_name_of_the_output_limit_is_tried() -> None:
    seen, server = _serve(lambda b: _error("Unsupported parameter: 'max_tokens' is not supported with this model. Use "
                                           "'max_completion_tokens' instead.", "max_tokens") if "max_tokens" in b else None)
    assert _post(server, max_tokens=500).status_code == 200
    assert seen[-1]["max_completion_tokens"] == 500 and "max_tokens" not in seen[-1]


def test_an_output_limit_above_the_models_own_is_lowered() -> None:
    seen, server = _serve(lambda b: _error("max_tokens is too large: 32,000. This model supports at most 8,192 completion "
                                           "tokens.") if b["max_tokens"] > 8192 else None)
    assert _post(server, max_tokens=32000).status_code == 200 and seen[-1]["max_tokens"] == 8192
    assert _post(server, max_tokens=100).status_code == 200 and seen[-1]["max_tokens"] == 100


def test_the_nearest_reasoning_level_is_used_then_none() -> None:
    def check(b: dict[str, Any]) -> httpx.Response | None:
        if b.get("reasoning_effort") == "xhigh":
            return _error("Unsupported value: 'reasoning_effort' does not support 'xhigh'. Supported: 'low', 'medium', 'high'.")
        return None

    seen, server = _serve(check)
    assert _post(server, reasoning_effort="xhigh").status_code == 200 and seen[-1]["reasoning_effort"] == "high"
    compat._learned.clear()
    seen, server = _serve(lambda b: _error("Unknown field: reasoning_effort") if "reasoning_effort" in b else None)
    assert _post(server, reasoning_effort="low").status_code == 200 and "reasoning_effort" not in seen[-1]


@pytest.mark.parametrize("message", [
    "This model's maximum context length is 8192 tokens; you requested 9000 (max_tokens 4000).",
    "Your credit balance is too low.", "Invalid model", "The question about temperature was refused by policy.",
])
def test_other_errors_come_back_unchanged(message: str) -> None:
    seen, server = _serve(lambda b: _error(message))
    response = _post(server, max_tokens=4000)
    assert response.status_code == 400 and response.json()["error"]["message"] == message and len(seen) == 1


def test_a_server_that_never_agrees_is_asked_a_few_times_only() -> None:
    seen, server = _serve(lambda b: _error("max_tokens, max_completion_tokens, temperature, top_p: not supported"))
    assert _post(server, temperature=0, top_p=1, max_tokens=5, stream_options={}).status_code == 400
    assert len(seen) <= compat.MAX_CORRECTIONS + 1


def test_thinking_gets_room_on_top_of_the_reply_limit() -> None:
    seen, server = _serve(lambda b: None)
    _post(server, headroom=8192, max_completion_tokens=30)
    _post(server, headroom=8192)
    assert seen[0]["max_completion_tokens"] == 8222 and "max_completion_tokens" not in seen[1]


@pytest.mark.anyio
async def test_a_real_chat_client_is_corrected_while_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    from langchain_core.messages import HumanMessage

    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "temperature" in body:
            return _error("`temperature` is deprecated for this model.")
        parts = [{"content": [{"type": "thinking", "thinking": [{"type": "text", "text": "hm"}]}]}, {"content": "4"}]
        chunks = [{"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                   "choices": [{"index": 0, "delta": p, "finish_reason": None}]} for p in parts]
        text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})

    client = compat.AsyncCompatClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(compat, "http_clients", lambda headroom=0: (compat.CompatClient(), client))
    llm = llm_factory.get_llm("mistral-large-latest", api_key="key-123", temperature=0.3, max_tokens=50)
    text, reasoning = await llm_factory.astream_with_reasoning(llm, [HumanMessage(content="2+2?")])
    assert (text, reasoning) == ("4", "hm") and len(seen) == 2


def test_connections_are_shared_within_an_event_loop() -> None:
    async def pair() -> tuple[Any, Any, Any]:
        return compat.http_clients()[1], compat.http_clients()[1], compat.http_clients(8192)[1]

    first, again, other = asyncio.run(pair())
    assert first is again and first is not other
    assert asyncio.run(pair())[0] is not first


# --- The models a provider serves ---------------------------------------------------------------------------------

BY_ID = {p.id: p for p in BUILTIN}


async def _list(provider: Provider, key: str | None, handler: Callable[[httpx.Request], httpx.Response]) -> list[dict[str, str]]:
    return await compat.list_models(provider, key, transport=httpx.MockTransport(handler))


@pytest.mark.anyio
async def test_the_model_list_leaves_out_what_does_not_chat() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer k" and request.url.path == "/v1beta/openai/models"
        return httpx.Response(200, json={"data": [{"id": "models/gemini-9"}, {"id": "models/text-embedding-9"}, {"no": 1}]})

    assert await _list(BY_ID["google"], "k", handler) == [{"id": "gemini-9", "name": "gemini-9"}]


@pytest.mark.anyio
async def test_claudes_list_uses_its_own_key_header() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "k" and "authorization" not in request.headers
        return httpx.Response(200, json={"data": [{"id": "claude-x", "display_name": "Claude X"}]})

    assert await _list(BY_ID["anthropic"], "k", handler) == [{"id": "claude-x", "name": "Claude X"}]


@pytest.mark.parametrize(("answer", "said"), [
    (httpx.Response(401, text="key sk-secret is bad"), "does not accept this key"),
    (httpx.Response(302, headers={"location": "http://169.254.169.254/"}), "status 302"),
    (httpx.Response(200, text="<html>"), "did not send a model list"),
])
@pytest.mark.anyio
async def test_a_failed_check_says_what_to_do(answer: httpx.Response, said: str) -> None:
    with pytest.raises(ProviderError, match=said) as caught:
        await _list(BY_ID["xai"], "k", lambda _request: answer)
    assert "sk-secret" not in str(caught.value)


@pytest.mark.anyio
async def test_a_public_model_list_does_not_prove_a_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401 if request.url.path.endswith("/key") else 200, json={"data": []})

    with pytest.raises(ProviderError, match="does not accept"):
        await _list(BY_ID["openrouter"], "k", handler)


@pytest.mark.anyio
async def test_a_local_server_that_is_off_is_reported_as_such() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ProviderError, match="running on this computer"):
        await _list(BY_ID["ollama"], None, handler)


@pytest.mark.parametrize(("provider", "answer"), [
    ("anthropic", httpx.Response(401, json={"error": {"message": "Invalid Anthropic API Key"}})),
    ("google", httpx.Response(400, json=[{"error": {"message": "API key not valid. Please pass a valid API key."}}])),
    ("anthropic", httpx.Response(400, json={"error": {"message": "anthropic-workspace-id is required"}})),
])
@pytest.mark.anyio
async def test_a_refused_key_is_told_apart_from_other_failures(provider: str, answer: httpx.Response) -> None:
    with pytest.raises(KeyRefusedError):
        await _list(BY_ID[provider], "k", lambda _request: answer)
    with pytest.raises(ProviderError) as caught:
        await _list(BY_ID[provider], "k", lambda _request: httpx.Response(400, json={"error": {"message": "bad limit"}}))
    assert not isinstance(caught.value, KeyRefusedError)


@pytest.mark.anyio
async def test_a_run_remembers_which_provider_refused_its_key() -> None:
    status = 401
    transport = httpx.MockTransport(lambda _request: httpx.Response(status, json={"error": {"message": "no"}}))
    compat.watch_keys()
    async with compat.AsyncCompatClient(transport=transport) as client:
        async def call() -> None:
            await client.post("https://api.anthropic.com/v1/chat/completions", json={"model": "claude-x"})

        status = 500
        await call()
        assert compat.refused_provider("claude-opus-5-6") is None
        status = 401
        await asyncio.create_task(call())  # a task of the run, as the router's call is
    found = compat.refused_provider("claude-opus-5-6")
    assert found is not None and found.id == "anthropic"
    assert compat.refused_provider("gemini-helium") is None
    compat.watch_keys()
    assert compat.refused_provider("claude-opus-5-6") is None


@pytest.mark.parametrize(("kind", "stops"), [("literature", True), ("open", True), ("closed_computation", False)])
def test_a_refused_key_stops_a_run_that_needs_the_model(monkeypatch: pytest.MonkeyPatch, kind: str, stops: bool) -> None:
    from types import SimpleNamespace

    from tribos.agents import authoritative_orchestrator as orchestrator

    monkeypatch.setattr(orchestrator, "refused_provider", lambda _model: BY_ID["anthropic"])
    run: Any = SimpleNamespace(ctx=SimpleNamespace(evidence_need=SimpleNamespace(kind=kind)), requested_plan=None,
                               dataset_ids=None, model_name="claude-opus-5-6")
    stop = orchestrator.AuthoritativeOrchestrator._stop_on_refused_key
    if stops:
        with pytest.raises(KeyRefusedError, match=r"Anthropic.*Settings"):
            stop(run)
    else:
        stop(run)
