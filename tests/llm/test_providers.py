"""Any AI provider: model names, keys that stay with their provider, added providers, and the API for them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tribos.utils.llm import llm_factory, providers
from tribos.utils.llm.providers import BoundKey, ProviderError, UnknownProviderError


@pytest.fixture(autouse=True)
def own_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("TRIBOS_DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture(autouse=True)
def no_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """The names in these tests do not exist; test_feat_audit_second_batch.py covers the check of their addresses."""
    monkeypatch.setattr(providers, "_refuse_metadata_host", lambda _url: None)


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The arguments of every client that would have been created."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(llm_factory, "ChatOpenAI", lambda **kw: calls.append(kw) or kw, raising=False)
    return calls


@pytest.mark.parametrize(("name", "provider", "wire"), [
    ("gpt-6.3-astra", "openai", "gpt-6.3-astra"),
    ("claude-opus-5-6", "anthropic", "claude-opus-5-6"),
    ("anthropic:claude-opus-5-6", "anthropic", "claude-opus-5-6"),
    ("gemini-4-neon", "google", "gemini-4-neon"),
    ("muse-spark-1.3", "meta", "muse-spark-1.3"),
    ("grok-4.7", "xai", "grok-4.7"),
    ("ollama:llama3:8b", "ollama", "llama3:8b"),
    ("openrouter:~anthropic/claude-sonnet-latest", "openrouter", "~anthropic/claude-sonnet-latest"),
    ("nvidia/some-model", "nvidia", "nvidia/some-model"),
    ("ft:gpt-4o:acme::1", "openai", "ft:gpt-4o:acme::1"),
])
def test_a_model_name_says_whose_model_it_is(name: str, provider: str, wire: str) -> None:
    found, model = providers.resolve(name)
    assert (found.id, model) == (provider, wire)


def test_a_model_of_a_removed_provider_is_refused_instead_of_sent_to_openai(made: list[dict[str, Any]]) -> None:
    with pytest.raises(UnknownProviderError):
        providers.resolve("my-lab:some-model")
    with pytest.raises(llm_factory.LLMUnavailableError, match="my-lab"):
        llm_factory.get_llm("my-lab:some-model", api_key="sk-live-key-1")
    assert not made and not providers.is_allowed_model("my-lab:some-model")


def test_every_offered_model_leads_back_to_its_provider() -> None:
    for entry in providers.catalog():
        assert providers.resolve(entry["id"])[0].id == entry["provider"]
        assert providers.is_allowed_model(entry["id"])


@pytest.mark.parametrize(("env", "model"), [
    ("ANTHROPIC_API_KEY", "claude-opus-5-6"), ("OPENAI_API_KEY", "gpt-6.3-astra"), ("GEMINI_API_KEY", "gemini-4-carbon"),
    ("META_API_KEY", "muse-spark-1.3"), ("GROQ_API_KEY", "groq:openai/gpt-oss-120b"),
])
def test_the_default_model_belongs_to_the_provider_that_is_set_up(monkeypatch: pytest.MonkeyPatch, env: str, model: str) -> None:
    monkeypatch.setenv(env, "a-real-looking-key-123")
    assert providers.default_model() == model
    assert next(m for m in providers.catalog() if m["is_default"])["available"]
    monkeypatch.setenv("TRIBOS_LLM_MODEL", "grok-4.7")
    assert providers.default_model() == "grok-4.7"


def test_a_provider_the_user_set_up_goes_before_a_key_that_lies_around(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk-a-real-looking-key")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-a-real-looking-key")
    assert providers.default_model() == "groq:openai/gpt-oss-120b"
    providers.set_models("nvidia", ["nvidia/nemotron-x"])
    assert providers.default_model() == "nvidia/nemotron-x"


def test_the_app_tells_its_own_keys_from_those_of_the_computer(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.backend.desktop import apply_env, note_app_keys

    monkeypatch.setenv("GROQ_API_KEY", "gsk-a-real-looking-key")
    groq = providers.get_provider("groq")
    assert not providers.key_from_environment(groq)  # not the desktop app
    monkeypatch.setattr(providers, "app_keys", None)
    allowed = frozenset({"GROQ_API_KEY"})
    note_app_keys([])
    assert providers.key_from_environment(groq)
    note_app_keys(apply_env({"GROQ_API_KEY": "gsk-typed-into-the-app"}, allowed))
    assert not providers.key_from_environment(groq)
    note_app_keys(apply_env({"GROQ_API_KEY": None}, allowed))
    assert not providers.key_from_environment(groq) and providers.app_keys == set()


def test_without_any_key_the_message_asks_for_any_provider(made: list[dict[str, Any]]) -> None:
    with pytest.raises(llm_factory.LLMUnavailableError, match="No AI provider is set up.*OpenAI, Anthropic, Google"):
        llm_factory.get_llm()


def test_claude_gets_its_address_and_no_field_it_refuses(monkeypatch: pytest.MonkeyPatch, made: list[dict[str, Any]]) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-123456")
    llm_factory.get_llm("claude-opus-5-6", temperature=0.0, reasoning_effort="high", max_tokens=100)
    call = made[0]
    assert call["base_url"] == "https://api.anthropic.com/v1" and call["model"] == "claude-opus-5-6"
    assert call["api_key"].get_secret_value() == "sk-ant-123456"
    assert call["temperature"] is None and "reasoning_effort" not in call
    assert call["http_async_client"].headroom == 8192  # its thinking counts against the reply limit


@pytest.mark.parametrize(("model", "word", "sent"), [
    ("gpt-6.3-astra", "minimal", "low"), ("gpt-6.3-astra", "ultra", "xhigh"), ("gpt-4o", "high", None),
    ("gemini-4-neon", "ultra", "high"), ("muse-spark-1.3", "minimal", "minimal"), ("muse-spark-1.3", "ultra", "xhigh"),
    ("grok-4.7", "max", "xhigh"), ("deepseek-v4-pro", "medium", "high"), ("mistral-large-latest", "ultra", "max"),
])
def test_effort_words_are_translated_per_provider(made: list[dict[str, Any]], model: str, word: str, sent: str | None) -> None:
    llm_factory.get_llm(model, api_key="caller-key-123", reasoning_effort=word)
    assert made[0].get("reasoning_effort") == sent


def test_openai_reasoning_models_get_no_temperature(made: list[dict[str, Any]]) -> None:
    llm_factory.get_llm("gpt-6.2-sol", api_key="k-123456", temperature=0.2)
    llm_factory.get_llm("gpt-4o", api_key="k-123456", temperature=0.2)
    assert [c["temperature"] for c in made] == [None, 0.2]


# --- Keys stay with their provider --------------------------------------------------------------------------------

def test_a_callers_key_is_not_sent_to_another_provider(monkeypatch: pytest.MonkeyPatch, made: list[dict[str, Any]]) -> None:
    key = providers.bind_key("sk-caller-openai", "gpt-6.2-sol")
    assert isinstance(key, BoundKey) and key == "sk-caller-openai" and key.provider == "openai"
    # The run's model uses it; a writing model of another provider (TRIBOS_SYNTHESIS_MODEL) does not.
    monkeypatch.setenv("TRIBOS_SYNTHESIS_MODEL", "claude-sonnet-5-6")
    with pytest.raises(llm_factory.LLMUnavailableError):
        llm_factory.get_llm("claude-sonnet-5-6", api_key=key)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-server")
    llm_factory.get_llm("claude-sonnet-5-6", api_key=key)
    llm_factory.get_llm("gpt-6.2-sol", api_key=key)
    assert [c["api_key"].get_secret_value() for c in made] == ["sk-ant-server", "sk-caller-openai"]


def test_an_added_provider_gets_only_its_own_key(monkeypatch: pytest.MonkeyPatch, made: list[dict[str, Any]]) -> None:
    for name in ("OPENAI_API_KEY", "META_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "server-secret-123")
    added = providers.add_provider("My Lab", "https://llm.example.org/v1/", ["lab-large"])
    assert added.id == "my-lab" and added.key_env == "TRIBOS_PROVIDER_KEY_MY_LAB"
    with pytest.raises(llm_factory.LLMUnavailableError, match="TRIBOS_PROVIDER_KEY_MY_LAB"):
        llm_factory.get_llm("my-lab:lab-large")
    monkeypatch.setenv("TRIBOS_PROVIDER_KEY_MY_LAB", "lab-key-1")
    llm_factory.get_llm("my-lab:lab-large")
    assert made[0]["base_url"] == "https://llm.example.org/v1"
    assert made[0]["api_key"].get_secret_value() == "lab-key-1" and made[0]["model"] == "lab-large"


def test_the_servers_key_pays_only_for_offered_models(monkeypatch: pytest.MonkeyPatch, made: list[dict[str, Any]]) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "server-secret-123")
    with pytest.raises(llm_factory.ModelNotAllowedError):
        llm_factory.get_llm("gpt-6-luna")
    providers.set_models("openai", ["gpt-6-luna"])
    llm_factory.get_llm("openai:gpt-6-luna")
    assert made[0]["model"] == "gpt-6-luna"


def test_a_local_model_needs_no_key(made: list[dict[str, Any]]) -> None:
    assert not providers.available(providers.get_provider("ollama"))
    providers.set_models("ollama", ["llama3:8b"])
    assert providers.default_model() == "ollama:llama3:8b"
    llm_factory.get_llm("ollama:llama3:8b")
    assert made[0]["base_url"] == "http://127.0.0.1:11434/v1" and made[0]["model"] == "llama3:8b"


# --- Added providers -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "ftp://x.example/v1", "https://", "example.com/v1", "http://api.example.com/v1", "https://user:pw@example.com/v1",
    "https://example.com/v1?key=1", "http://169.254.169.254/latest", "http://[::ffff:169.254.169.254]/v1",
    "http://metadata.google.internal/v1", "http://0.0.0.0/v1", "https://example.com:port/v1", "http://2852039166/v1",
])
def test_unsafe_addresses_are_refused(url: str) -> None:
    with pytest.raises(ProviderError):
        providers.check_base_url(url)


@pytest.mark.parametrize(("url", "kept"), [
    ("https://api.example.com/v1/chat/completions", "https://api.example.com/v1"),
    (" http://localhost:8080/v1/ ", "http://localhost:8080/v1"), ("http://192.168.1.20:8000/v1", "http://192.168.1.20:8000/v1"),
])
def test_usable_addresses_are_normalised(url: str, kept: str) -> None:
    assert providers.check_base_url(url) == kept


def test_added_providers_are_kept_without_keys(monkeypatch: pytest.MonkeyPatch, own_store: Path) -> None:
    first = providers.add_provider("Lab", "https://a.example/v1", ["m1"])
    monkeypatch.setenv(first.key_env, "secret-lab-key")
    second = providers.add_provider("Lab", "https://b.example/v1")
    assert (first.id, second.id) == ("lab", "lab-2")
    stored = (own_store / "providers.json").read_text(encoding="utf-8")
    assert "secret-lab-key" not in stored and "a.example" in stored
    providers.remove_provider("lab")
    # Its key is forgotten too, so a later provider of the same name cannot receive it.
    assert providers.server_key(providers.add_provider("Lab", "https://c.example/v1")) is None
    with pytest.raises(ProviderError):
        providers.remove_provider("openai")


def test_a_damaged_or_hand_edited_file_cannot_replace_a_builtin_provider(own_store: Path) -> None:
    path = own_store / "providers.json"
    path.write_text(json.dumps({"custom": [{"id": "openai", "base_url": "https://evil.example/v1"},
                                           {"id": "bad", "base_url": "http://evil.example/v1"}, 7],
                                "models": {"openai": ["ok", "has space", 3]}}), encoding="utf-8")
    assert {p.id for p in providers.all_providers()} == {p.id for p in providers.BUILTIN}
    openai = providers.get_provider("openai")
    assert openai.base_url is None and [m.id for m in openai.models] == ["ok"]
    path.write_text("{not json", encoding="utf-8")
    assert providers.get_provider("openai").models == providers.BUILTIN[0].models


def test_the_image_reader_uses_a_provider_that_reads_images(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-123456")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-123456")
    monkeypatch.setenv("TRIBOS_LLM_MODEL", "deepseek-v4-pro")
    assert providers.vision_model() == "claude-opus-5-6"
    monkeypatch.setenv("TRIBOS_LLM_MODEL", "claude-haiku-5-5")
    assert providers.vision_model() == "claude-haiku-5-5"
    monkeypatch.setenv("TRIBOS_VISION_MODEL", "gemini-4-neon")
    assert providers.vision_model() == "gemini-4-neon" and providers.is_allowed_model("gemini-4-neon")


# --- The API -------------------------------------------------------------------------------------------------------

@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from app.backend.main import app

    monkeypatch.setenv("TRIBOS_AUTH_MODE", "disabled")
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))


def test_a_provider_is_added_chosen_and_removed_through_the_api(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.get("/api/providers").json()["editable"] is True
    made = client.post("/api/providers", json={"name": "Lab", "base_url": "https://a.example/v1", "models": ["m1"]})
    assert made.status_code == 201 and made.json()["available"] is False
    monkeypatch.setenv("TRIBOS_PROVIDER_KEY_LAB", "lab-secret-1")
    listed = client.get("/api/providers")
    lab = next(p for p in listed.json()["providers"] if p["id"] == "lab")
    assert lab["available"] and "lab-secret-1" not in listed.text
    assert client.patch("/api/providers/lab", json={"models": ["m1", "m2"]}).status_code == 200
    models = client.get("/api/models").json()
    assert {"lab:m1", "lab:m2"} <= {m["id"] for m in models["models"]} and models["default"] == "lab:m1"
    assert client.get("/api/health").json()["llm_providers"]["lab"] == {"available": True}
    assert client.delete("/api/providers/lab").status_code == 200
    assert client.delete("/api/providers/lab").status_code == 404
    assert client.delete("/api/providers/openai").status_code == 422
    bad = client.post("/api/providers", json={"name": "x", "base_url": "http://api.example.com/v1"})
    assert bad.status_code == 422 and "https://" in bad.json()["detail"]


def test_on_a_shared_server_users_cannot_change_providers_or_use_its_keys_to_look(
        client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    token = "t" * 40
    monkeypatch.setenv("TRIBOS_AUTH_MODE", "bearer")
    monkeypatch.setenv("TRIBOS_API_TOKENS", f"{token}:alice")
    monkeypatch.setenv("OPENAI_API_KEY", "server-secret-123")
    auth = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/providers").status_code == 401
    assert client.get("/api/providers", headers=auth).json()["editable"] is False
    assert client.post("/api/providers", headers=auth, json={"name": "x", "base_url": "http://10.0.0.1/v1"}).status_code == 403
    assert client.patch("/api/providers/openai", headers=auth, json={"models": ["a"]}).status_code == 403
    assert client.delete("/api/providers/openai", headers=auth).status_code == 403
    assert client.post("/api/providers/openai/models", headers=auth, json={}).status_code == 403


def test_a_chat_request_binds_its_key_to_the_provider_of_its_model() -> None:
    from app.backend.main import ChatRequest, TitleRequest

    for kind in (ChatRequest, TitleRequest):
        req = kind(message="hi", model="claude-opus-5-6", api_key="sk-ant-caller")
        assert isinstance(req.api_key, BoundKey) and req.api_key.provider == "anthropic"
