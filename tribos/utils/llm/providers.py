"""The AI providers Tribos can use: the built-in ones, and any other the user adds.

Every provider is reached through its OpenAI-compatible chat endpoint, so one client serves them all; what differs
(address, key, how reasoning effort is spelled, which request fields are refused) is data in this module.

A model is named `provider:model` ("anthropic:claude-opus-5-6", "ollama:llama3:8b"). A bare id still works when its
name says whose model it is ("claude-opus-5-6", "gemini-4-neon"); any other bare id is an OpenAI model.

What the user chooses is kept in `<data>/providers.json`: the providers they added (name and address) and the models
they picked per provider. API keys are never written there. They come from the environment (the desktop app fills it
from the Windows Credential Manager) or with a request.

Two rules keep a key with its owner:
- a server key is looked up by provider, so it is only ever sent to that provider's address;
- a caller's key is bound to the provider of the model it was sent for (`bind_key`), and a run that also uses a model
  of another provider does not send it there.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import socket
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ...config.settings import get_str
from ..files import replace_file
from ..paths import WORKSPACE_ROOT, data_root
from ..storage import put_aside, save_problem

logger = logging.getLogger(__name__)

KEY_PREFIX = "TRIBOS_PROVIDER_KEY_"  # + the added provider's id in capitals: the key of a provider the user added
MAX_CUSTOM_PROVIDERS = 40
MAX_MODELS_PER_PROVIDER = 60
PROVIDER_ID_RE = re.compile(r"^[a-z][a-z0-9-]{1,30}$")
MODEL_ID_RE = re.compile(r"^[^\s\x00-\x1f]{1,150}$")


class ProviderError(ValueError):
    """The provider settings are not usable; the message is written for the user."""


class KeyRefusedError(ProviderError):
    """The provider answered that this key is not good."""


class UnknownProviderError(ProviderError):
    """A model id names a provider that is not set up."""


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    description: str = ""


@dataclass(frozen=True)
class Provider:
    id: str
    name: str
    base_url: str | None  # None: the OpenAI client's own address (OPENAI_BASE_URL is honoured)
    key_envs: tuple[str, ...] = ()
    models: tuple[Model, ...] = ()  # offered before the user picks others; the first is the provider's default
    # Bare model names that belong to this provider (matched in lower case).
    pattern: str | None = None
    # Tribos effort word -> the provider's reasoning_effort. Empty: the provider has no such field.
    efforts: Mapping[str, str] = field(default_factory=dict)
    sends_temperature: bool = True
    # Output tokens added to a reply's cap where the models always think and the thinking counts against the cap:
    # without them a 30-token title or a short JSON verdict comes back empty. Runs are charged for actual use.
    thinking_headroom: int = 0
    vision: bool = False
    needs_key: bool = True
    local: bool = False
    custom: bool = False
    picked: bool = False  # `models` is the user's own choice, not the built-in starting point
    key_url: str = ""
    note: str = ""

    @property
    def key_env(self) -> str:
        return self.key_envs[0] if self.key_envs else ""


def _efforts(minimal: str, low: str, medium: str, high: str, xhigh: str, top: str) -> dict[str, str]:
    return {"minimal": minimal, "low": low, "medium": medium, "high": high, "xhigh": xhigh, "max": top, "ultra": top}


_THREE_LEVELS = _efforts("low", "low", "medium", "high", "high", "high")
_FOUR_LEVELS = _efforts("low", "low", "medium", "high", "xhigh", "xhigh")

# In the order the settings page shows them. Addresses, model ids and effort levels were read from each provider's
# documentation in December 2026. The ids are starting points: the settings page lists what the provider serves today.
BUILTIN: tuple[Provider, ...] = (
    Provider(
        "openai", "OpenAI", None, ("OPENAI_API_KEY",),
        (Model("gpt-6.3-astra", "GPT-6.3 Astra", "OpenAI's flagship model."),
         Model("gpt-6.2-sol", "GPT-6.2 Sol", "OpenAI's mid-size model."),
         Model("gpt-6.1-terra", "GPT-6.1 Terra", "A smaller, faster OpenAI model.")),
        pattern=r"^(gpt-|chatgpt-|o\d)", efforts=_FOUR_LEVELS, thinking_headroom=8192, vision=True,
        key_url="https://platform.openai.com/api-keys"),
    Provider(
        "anthropic", "Anthropic (Claude)", "https://api.anthropic.com/v1", ("ANTHROPIC_API_KEY",),
        (Model("claude-opus-5-6", "Claude Opus 5.6", "Anthropic's Opus model, for hard reasoning and long work."),
         Model("claude-sonnet-5-6", "Claude Sonnet 5.6", "A faster, cheaper Claude model."),
         Model("claude-haiku-5-5", "Claude Haiku 5.5", "The fastest and cheapest Claude model.")),
        # The compatibility endpoint ignores reasoning_effort and refuses temperature on current models.
        pattern=r"^claude-", sends_temperature=False, thinking_headroom=8192, vision=True,
        key_url="https://platform.claude.com/keys/api-keys",
        note="Claude decides itself how long to think: Tribos's effort setting does not change it."),
    Provider(
        "google", "Google (Gemini)", "https://generativelanguage.googleapis.com/v1beta/openai", ("GEMINI_API_KEY",),
        (Model("gemini-4-carbon", "Gemini 4 Carbon", "Google's strongest reasoning model."),
         Model("gemini-4-neon", "Gemini 4 Neon", "Fast, for everyday and long tasks."),
         Model("gemini-helium", "Gemini Helium", "For many small tasks at low cost.")),
        pattern=r"^gemini", efforts=_THREE_LEVELS, thinking_headroom=8192, vision=True,
        key_url="https://aistudio.google.com/apikey"),
    Provider(
        "meta", "Meta", "https://api.meta.ai/v1", ("META_API_KEY",),
        (Model("muse-spark-1.3", "Meta Muse Spark 1.3", "Reads images; 1M-token context."),
         Model("muse-wonder-1.0", "Meta Muse Wonder 1.0", "Meta's most capable model, in preview. It costs more than Muse Spark.")),
        pattern=r"muse", efforts={**_efforts("minimal", "low", "medium", "high", "xhigh", "max"), "ultra": "xhigh"},
        vision=True, key_url="https://dev.meta.ai/"),
    Provider(
        "xai", "xAI (Grok)", "https://api.grok.com/v1", ("XAI_API_KEY",),
        (Model("grok-4.7", "Grok 4.7", "xAI's most capable model."),),
        pattern=r"^grok", efforts=_FOUR_LEVELS, thinking_headroom=8192, key_url="https://console.x.ai"),
    Provider(
        "deepseek", "DeepSeek", "https://api.deepseek.com", ("DEEPSEEK_API_KEY",),
        (Model("deepseek-v4-pro", "DeepSeek V4 Pro", "DeepSeek's larger model."),
         Model("deepseek-flash", "DeepSeek Flash", "DeepSeek's faster model.")),
        pattern=r"^deepseek-[^/]*$", efforts=_efforts("", "low", "high", "high", "high", "max"),
        key_url="https://platform.deepseek.com/api_keys"),
    Provider(
        "mistral", "Mistral", "https://api.mistral.ai/v1", ("MISTRAL_API_KEY",),
        (Model("mistral-large-latest", "Mistral Large", "Mistral's large model, newest version."),
         Model("mistral-small-latest", "Mistral Small", "Mistral's small model, newest version.")),
        pattern=r"^(mistral|magistral|ministral|codestral|devstral|pixtral)-[^/]*$",
        efforts=_efforts("minimal", "low", "medium", "high", "xhigh", "max"), key_url="https://console.mistral.ai/api-keys"),
    Provider(
        "openrouter", "OpenRouter", "https://openrouter.ai/api/v1", ("OPENROUTER_API_KEY",),
        (Model("~anthropic/claude-sonnet-latest", "Claude Sonnet, newest", "Through OpenRouter."),
         Model("~openai/gpt-sol-latest", "GPT Sol, newest", "Through OpenRouter.")),
        efforts=_THREE_LEVELS, thinking_headroom=8192, key_url="https://openrouter.ai/keys",
        note="One key for the models of many providers."),
    Provider(
        "groq", "Groq", "https://api.groq.com/openai/v1", ("GROQ_API_KEY",),
        (Model("openai/gpt-oss-120b", "GPT-OSS 120B", "Open model, served fast by Groq."),
         Model("llama-3.3-70b-versatile", "Llama 3.3 70B", "Open model, served fast by Groq.")),
        efforts=_THREE_LEVELS, key_url="https://console.groq.com/keys"),
    Provider(
        "together", "Together AI", "https://api.together.ai/v1", ("TOGETHER_API_KEY",),
        (Model("MiniMaxAI/MiniMax-M3.1-Flash", "MiniMax M3.1 Flash", "Open model, hosted by Together AI."),),
        efforts=_THREE_LEVELS, key_url="https://api.together.ai/settings/api-keys"),
    Provider(
        # No preset models: NIM has withdrawn several without notice (they answer 404), so the user picks from its list.
        "nvidia", "NVIDIA NIM", "https://integrate.api.nvidia.com/v1", ("NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY"),
        pattern=r"^(nvidia/|meta/)|nemotron", key_url="https://build.nvidia.com/settings/api-keys"),
    Provider(
        "ollama", "Ollama (this computer)", "http://127.0.0.1:11434/v1", efforts=_THREE_LEVELS,
        needs_key=False, local=True, note="Models that run on your own computer. Start Ollama, then load the list."),
    Provider(
        "lmstudio", "LM Studio (this computer)", "http://127.0.0.1:1234/v1", efforts=_THREE_LEVELS,
        needs_key=False, local=True,
        note="Models that run on your own computer. Start LM Studio's server, then load the list."),
)
_BUILTIN_BY_ID = {p.id: p for p in BUILTIN}
# Whose model a fresh installation starts with when several keys are set. Meta stays first so an existing
# installation that has its key next to others does not start billing another account after an update.
DEFAULT_ORDER = ("meta", *(p.id for p in BUILTIN if p.id != "meta"))


# --- What the user set up -----------------------------------------------------------------------------------------

_lock = threading.RLock()
_READ_ATTEMPTS = 10
_cache: tuple[Path, tuple[int, int] | None, dict[str, Any]] | None = None


def store_path() -> Path:
    root = data_root()
    return (root if root is not None else WORKSPACE_ROOT / ".tribos_providers") / "providers.json"


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def _read(path: Path) -> dict[str, Any]:
    """The stored choices, {} without a file. OSError when it cannot be read now, ValueError when it is damaged."""
    global _cache
    for attempt in range(1, _READ_ATTEMPTS + 1):
        try:
            stamp = _stamp(path)
            if _cache is not None and _cache[:2] == (path, stamp):
                return _cache[2]
            text = path.read_text(encoding="utf-8") if stamp is not None else "{}"
            break
        except OSError:  # a virus scanner or a backup holds the file for a moment
            if attempt == _READ_ATTEMPTS:
                raise
            time.sleep(0.025)
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("the provider settings are not an object")
    _cache = (path, stamp, raw)
    return raw


def _load() -> dict[str, Any]:
    """The stored choices, re-read when the file changed. While the file cannot be read, the last ones that could be
    are used, or none; that is never remembered, so the next call reads it again."""
    path = store_path()
    with _lock:
        try:
            return _read(path)
        except (OSError, ValueError) as exc:
            known = _cache[2] if _cache is not None and _cache[0] == path and isinstance(exc, OSError) else None
            logger.warning("The provider settings could not be read (%s); %s", type(exc).__name__,
                           "only the built-in ones are used" if known is None else "the last known ones are used")
            return known or {}


def _load_to_change() -> dict[str, Any]:
    """A copy of the stored choices that may be changed and saved. Choices that could not be read are never saved over: the
    change is refused, and a damaged file is put aside first."""
    path = store_path()
    try:
        return dict(_read(path))
    except OSError as exc:
        raise ProviderError("The provider settings could not be read just now, so nothing was changed. Another program "
                            "may be using the file; try again in a moment.") from exc
    except ValueError:
        try:
            put_aside(path, "AI provider settings")
        except OSError as exc:
            raise ProviderError("The file with the provider settings is damaged and could not be put aside, so nothing "
                                "was changed. Close other programs that may use it and try again.") from exc
        return {}


def _save(data: dict[str, Any]) -> None:
    global _cache
    path = store_path()
    stored = {"version": 1, **data}
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="providers-", suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(stored, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(tmp, path)
    except BaseException as exc:
        if tmp is not None:
            Path(tmp).unlink(missing_ok=True)
        if isinstance(exc, OSError):
            raise ProviderError(f"The provider settings could not be saved: {save_problem(exc)}.") from exc
        raise
    try:
        _cache = (path, _stamp(path), stored)
    except OSError:
        _cache = None


def custom_key_env(provider_id: str) -> str:
    return KEY_PREFIX + provider_id.upper().replace("-", "_")


def _custom(entry: Any) -> Provider | None:
    """A stored provider, checked again: the file may have been edited by hand."""
    if not isinstance(entry, dict):
        return None
    pid = str(entry.get("id") or "")
    if not PROVIDER_ID_RE.fullmatch(pid) or pid in _BUILTIN_BY_ID:
        return None
    try:
        url = check_base_url(str(entry.get("base_url") or ""))
    except ProviderError as exc:
        logger.warning("Provider %s is ignored: %s", pid, exc)
        return None
    return Provider(pid, str(entry.get("name") or pid)[:60], url, (custom_key_env(pid),), efforts=_THREE_LEVELS,
                    vision=True, needs_key=entry.get("needs_key") is not False, custom=True)


def all_providers() -> list[Provider]:
    """Built-in providers, then the added ones, with their current address and the models the user picked."""
    data = _load()
    entries = data.get("custom")
    custom = [p for p in map(_custom, entries if isinstance(entries, list) else []) if p is not None]
    picked = data.get("models")
    picked = picked if isinstance(picked, dict) else {}
    out = []
    for p in (*BUILTIN, *custom):
        chosen = picked.get(p.id)
        ids = [m for m in chosen if isinstance(m, str) and MODEL_ID_RE.fullmatch(m)] if isinstance(chosen, list) else []
        if ids:
            known = {m.id: m for m in p.models}
            p = replace(p, models=tuple(known.get(m) or Model(m, m) for m in ids), picked=True)
        if p.id == "meta" and (base := get_str("META_API_BASE")):
            p = replace(p, base_url=str(base).rstrip("/"))
        out.append(p)
    return out


def get_provider(provider_id: str) -> Provider:
    found = next((p for p in all_providers() if p.id == provider_id), None)
    if found is None:
        raise UnknownProviderError(f"There is no AI provider {provider_id[:40]!r}. Add it in Settings.")
    return found


def check_base_url(value: str) -> str:
    """The address of an added provider, normalised. The key travels to it, so plain http is accepted only for this
    computer and private networks, and link-local addresses (cloud metadata services) are refused."""
    text = value.strip().rstrip("/")
    text = re.sub(r"/(chat/completions|models)$", "", text)
    try:
        parts = urlsplit(text)
        host = (parts.hostname or "").lower()
        _ = parts.port  # raises for a port that is not a number
    except ValueError as exc:
        raise ProviderError("The address is not valid.") from exc
    if parts.scheme not in ("http", "https") or not host or len(text) > 300 or re.search(r"[\s\\]", text):
        raise ProviderError("Enter the address of the API, for example https://api.example.com/v1")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ProviderError("The address must not contain a user name, a password, or anything after ? or #.")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
        # "169.254.1", "0xa9fea9fe" and the like are addresses to the operating system, not names.
        if re.fullmatch(r"(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+))*", host):
            raise ProviderError("Write the IP address in the usual form, for example 192.168.1.20.") from None
    mapped = getattr(ip, "ipv4_mapped", None)
    ip = mapped or ip
    if ip is not None and (ip.is_link_local or ip.is_multicast or ip.is_unspecified):
        raise ProviderError("This address cannot be an AI provider.")
    if host == "metadata.google.internal":
        raise ProviderError("This address cannot be an AI provider.")
    private = host == "localhost" or host.endswith((".localhost", ".local")) or (ip is not None and ip.is_private)
    if parts.scheme == "http" and not private:
        raise ProviderError("Use an https:// address: over http:// your key could be read on the way.")
    return text


def _refuse_metadata_host(url: str) -> None:
    """A name may lead to an address that check_base_url refuses (a cloud's metadata service). A name that cannot be looked
    up now is accepted: the computer may be offline, and the first call will say so."""
    try:
        found = socket.getaddrinfo(urlsplit(url).hostname, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return
    for *_rest, address in found:
        ip = ipaddress.ip_address(str(address[0]).split("%")[0])
        ip = getattr(ip, "ipv4_mapped", None) or ip
        # An IPv6 link-local address is what the name of a computer in the same network may give, next to its IPv4 one.
        if ip.is_multicast or ip.is_unspecified or (ip.version == 4 and ip.is_link_local):
            raise ProviderError("This address cannot be an AI provider.")


def _clean_models(models: Iterable[str]) -> list[str]:
    out = list(dict.fromkeys(str(m).strip() for m in models if str(m).strip()))
    bad = next((m for m in out if not MODEL_ID_RE.fullmatch(m)), None)
    if bad is not None:
        raise ProviderError(f"{bad[:60]!r} is not a model id: it must not contain spaces.")
    if len(out) > MAX_MODELS_PER_PROVIDER:
        raise ProviderError(f"Choose at most {MAX_MODELS_PER_PROVIDER} models per provider.")
    return out


def add_provider(name: str, base_url: str, models: Iterable[str] = (), needs_key: bool = True) -> Provider:
    name = " ".join(name.split())[:60]
    if not name:
        raise ProviderError("Give the provider a name.")
    url, picked = check_base_url(base_url), _clean_models(models)
    _refuse_metadata_host(url)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:24].strip("-")
    if not re.match(r"[a-z]", slug) or len(slug) < 2:
        slug = f"ai-{slug}".rstrip("-")
    with _lock:
        data = _load_to_change()
        custom = [e for e in data.get("custom") or [] if _custom(e) is not None]
        if len(custom) >= MAX_CUSTOM_PROVIDERS:
            raise ProviderError("There are too many added providers; remove one first.")
        # An id never repeats a key name either, so a new provider cannot pick up the key of another one.
        taken = {e["id"] for e in custom} | set(_BUILTIN_BY_ID) | {"ft"}
        pid = next(c for c in (slug, *(f"{slug}-{i}" for i in range(2, 100)))
                   if c not in taken and not os.getenv(custom_key_env(c)))
        custom.append({"id": pid, "name": name, "base_url": url, "needs_key": bool(needs_key)})
        data["custom"] = custom
        data["models"] = {**(data.get("models") or {}), **({pid: picked} if picked else {})}
        _save(data)
    return get_provider(pid)


def set_models(provider_id: str, models: Iterable[str]) -> Provider:
    """The models offered for a provider; an empty list goes back to the built-in ones."""
    get_provider(provider_id)
    picked = _clean_models(models)
    with _lock:
        data = _load_to_change()
        chosen = dict(data.get("models") or {})
        chosen.pop(provider_id, None)
        if picked:
            chosen[provider_id] = picked
        data["models"] = chosen
        _save(data)
    return get_provider(provider_id)


def remove_provider(provider_id: str) -> None:
    if not get_provider(provider_id).custom:
        raise ProviderError("Built-in providers cannot be removed; remove their key instead.")
    with _lock:
        data = _load_to_change()
        data["custom"] = [e for e in data.get("custom") or [] if not (isinstance(e, dict) and e.get("id") == provider_id)]
        data["models"] = {k: v for k, v in (data.get("models") or {}).items() if k != provider_id}
        _save(data)
    os.environ.pop(custom_key_env(provider_id), None)


def editable() -> bool:
    """Whether people using this server may add providers and choose models (TRIBOS_PROVIDER_SETTINGS). `auto` allows
    it only where the user owns the server: authentication disabled (one local user), or the desktop app, which says
    `on`. On a shared server the operator decides, since its keys pay and it makes the requests."""
    mode = str(get_str("TRIBOS_PROVIDER_SETTINGS"))
    if mode != "auto":
        return mode == "on"
    return os.getenv("TRIBOS_AUTH_MODE", "").strip().lower() == "disabled"


# --- Keys ----------------------------------------------------------------------------------------------------------

_PLACEHOLDER_MARKERS = ("placeholder", "your-", "your_", "changeme", "change-me", "xxxx", "<", "...")


def usable_key(key: str | None) -> str | None:
    """The key, or None when it is empty or an obvious template value such as 'sk-placeholder'."""
    if not key or not key.strip():
        return None
    lowered = key.strip().lower()
    if any(marker in lowered for marker in _PLACEHOLDER_MARKERS) or lowered in ("sk-", "nvapi-", "none", "null"):
        return None
    return key.strip()


def key_problem(key: str | None) -> str | None:
    """Why this key cannot be sent. It travels in an HTTP header, so a dash or a quotation mark that a word processor
    replaced, or a line break inside it, stops every request before it leaves; that is not a connection problem."""
    if not key or re.fullmatch(r"[\x20-\x7e]+", key.strip()):
        return None
    return ("The API key contains a character that does not belong in a key, such as a long dash, a curly quotation mark "
            "or a line break. Copy it again from the provider's page.")


# Each name written out once where it is read, so the configuration reference finds it.
def _registered_keys() -> dict[str, str | None]:
    return {
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "ANTHROPIC_API_KEY": os.getenv("ANTHROPIC_API_KEY"),
        "GEMINI_API_KEY": os.getenv("GEMINI_API_KEY"),
        "META_API_KEY": os.getenv("META_API_KEY"),
        "XAI_API_KEY": os.getenv("XAI_API_KEY"),
        "DEEPSEEK_API_KEY": os.getenv("DEEPSEEK_API_KEY"),
        "MISTRAL_API_KEY": os.getenv("MISTRAL_API_KEY"),
        "OPENROUTER_API_KEY": os.getenv("OPENROUTER_API_KEY"),
        "GROQ_API_KEY": os.getenv("GROQ_API_KEY"),
        "TOGETHER_API_KEY": os.getenv("TOGETHER_API_KEY"),
        "NVIDIA_API_KEY": os.getenv("NVIDIA_API_KEY"),
        "NVIDIA_NIM_API_KEY": os.getenv("NVIDIA_NIM_API_KEY"),
    }


def server_key(provider: Provider) -> str | None:
    """The key the server holds for this provider."""
    registered = _registered_keys()
    for name in provider.key_envs:
        key = usable_key(registered[name] if name in registered else os.getenv(name))
        if key:
            return key
    return None


# The desktop app names here the keys it handed over; None where there is no such app.
app_keys: set[str] | None = None


def key_from_environment(provider: Provider) -> bool:
    """In the desktop app: the key was not saved in the app but found in an environment variable of the computer."""
    if app_keys is None or server_key(provider) is None:
        return False
    return not any(name in app_keys for name in provider.key_envs)


def available(provider: Provider) -> bool:
    """Usable without a key from the caller: its key is set, or it needs none and the user chose models of it."""
    return server_key(provider) is not None if provider.needs_key else bool(provider.models)


class BoundKey(str):
    """A caller's API key that remembers which provider it is for."""

    provider: str

    def __new__(cls, value: str, provider: str) -> BoundKey:
        key = super().__new__(cls, value)
        key.provider = provider
        return key


def bind_key(key: str | None, model: str | None) -> str | None:
    """Tie a caller's key to the provider of the model it came with (see the module text)."""
    if not key or isinstance(key, BoundKey):
        return key
    try:
        return BoundKey(key, resolve(model or default_model())[0].id)
    except ProviderError:
        return key  # the model is refused later, with its own message, before any request


# --- Models --------------------------------------------------------------------------------------------------------

def resolve(model: str) -> tuple[Provider, str]:
    """(provider, the model id that provider knows) for a `provider:model` or bare model id."""
    text = model.strip()
    prefix, sep, rest = text.partition(":")
    providers = {p.id: p for p in all_providers()}
    if sep and rest and prefix in providers:
        return providers[prefix], rest
    lowered = text.lower()
    # Meta before NVIDIA: "meta/muse-…" is Meta's own model, other "meta/…" ids are models NVIDIA hosts.
    for pid in DEFAULT_ORDER:
        pattern = providers[pid].pattern
        if pattern and re.search(pattern, lowered):
            return providers[pid], text
    if sep and PROVIDER_ID_RE.fullmatch(prefix) and prefix != "ft":  # ft:…: an OpenAI fine-tuned model
        # Never guess: the question and a key would go to the wrong company.
        raise UnknownProviderError(f"There is no AI provider {prefix!r} (model {text[:80]!r}). Add it in Settings.")
    return providers["openai"], text


def model_ref(provider: Provider, model_id: str) -> str:
    """The id to offer for a model: the bare one when that alone leads back to this provider."""
    try:
        found, wire = resolve(model_id)
        if found.id == provider.id and wire == model_id:
            return model_id
    except ProviderError:
        pass
    return f"{provider.id}:{model_id}"


def canonical(model: str) -> str:
    provider, wire = resolve(model)
    return f"{provider.id}:{wire}"


def default_model() -> str:
    """The model used when none is chosen: TRIBOS_LLM_MODEL, else the first model of a provider that is set up. A
    provider whose models the user picked goes first: a key that merely lies in the environment is no choice."""
    configured = (os.getenv("TRIBOS_LLM_MODEL") or "").strip()
    if configured:
        return configured
    providers = {p.id: p for p in all_providers()}
    order = [providers[i] for i in DEFAULT_ORDER] + [p for p in providers.values() if p.custom]
    ready = sorted((p for p in order if p.models and available(p)), key=lambda p: not p.picked)
    # With nothing set up any id serves: the first call reports that no provider is set up.
    first = (ready or order)[0]
    return model_ref(first, first.models[0].id)


def any_available() -> bool:
    return any(available(p) for p in all_providers())


def vision_model() -> str:
    """The model that reads images: TRIBOS_VISION_MODEL, else the default model when its provider reads images, else
    the first model of a provider that does."""
    configured = str(get_str("TRIBOS_VISION_MODEL") or "").strip()
    if configured:
        return configured
    default = default_model()
    try:
        if resolve(default)[0].vision:
            return default
    except ProviderError:
        pass
    for p in all_providers():
        if p.vision and p.models and available(p):
            return model_ref(p, p.models[0].id)
    return default


def catalog() -> list[dict[str, Any]]:
    """Every model on offer, for the model menu; `available` is false while its provider has no key."""
    default = default_model()
    out: list[dict[str, Any]] = []
    for p in all_providers():
        ready = available(p)
        for m in p.models:
            ref = model_ref(p, m.id)
            out.append({"id": ref, "name": m.name, "provider": p.id, "provider_name": p.name,
                        "description": m.description, "available": ready, "is_default": ref == default})
    return out


def allowed_model_ids() -> set[str]:
    """Models a caller may use with the server's own keys, as `provider:model`: the offered ones and those the
    operator configured."""
    refs = [f"{p.id}:{m.id}" for p in all_providers() for m in p.models]
    names = [os.getenv("TRIBOS_LLM_MODEL"), os.getenv("TRIBOS_SYNTHESIS_MODEL"), os.getenv("TRIBOS_AGENT_MODEL"),
             os.getenv("TRIBOS_EVAL_JUDGE_MODEL"), get_str("TRIBOS_VISION_MODEL"),
             *os.getenv("TRIBOS_ALLOWED_MODELS", "").split(",")]
    for name in names:
        if name and name.strip():
            try:
                refs.append(canonical(name))
            except ProviderError as exc:
                logger.warning("A configured model is ignored: %s", exc)
    return set(refs)


def is_allowed_model(model: str | None) -> bool:
    if not model:
        return True
    try:
        return canonical(model) in allowed_model_ids()
    except ProviderError:
        return False


__all__ = [
    "BUILTIN", "BoundKey", "KeyRefusedError", "Model", "Provider", "ProviderError", "UnknownProviderError", "add_provider",
    "all_providers", "allowed_model_ids", "any_available", "available", "bind_key", "canonical", "catalog",
    "check_base_url", "default_model", "editable", "get_provider", "is_allowed_model", "key_from_environment", "model_ref", "remove_provider",
    "resolve", "server_key", "set_models", "usable_key", "vision_model",
]
