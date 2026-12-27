# AI providers

Tribos works with any AI provider that has an OpenAI-compatible chat API. Set up one provider, or several and choose a
model per question.

| Provider | Key | Reads images |
| :--- | :--- | :---: |
| OpenAI (GPT) | `OPENAI_API_KEY` | yes |
| Anthropic (Claude) | `ANTHROPIC_API_KEY` | yes |
| Google (Gemini) | `GEMINI_API_KEY` | yes |
| Meta | `META_API_KEY` | yes |
| xAI (Grok) | `XAI_API_KEY` | |
| DeepSeek | `DEEPSEEK_API_KEY` | |
| Mistral | `MISTRAL_API_KEY` | |
| OpenRouter (many providers, one key) | `OPENROUTER_API_KEY` | |
| Groq | `GROQ_API_KEY` | |
| Together AI | `TOGETHER_API_KEY` | |
| NVIDIA NIM | `NVIDIA_API_KEY` | |
| Ollama, LM Studio (models on your own computer) | none | |

"Reads images" says which providers Tribos picks by itself to read an attached photo. Set `TRIBOS_VISION_MODEL` to use
a model of another provider.

## Set up a provider

**In the app:** open Settings, then *AI model*. Pick a provider, paste its key and save it.

- The Windows app keeps keys in the Windows Credential Manager.
- The web app keeps a key only until the page closes. To keep it, set the variable in the table on the server.

**On a server:** set the key in `.env` and restart. Each provider with a key offers its models under Settings, AI model.

A key found in a Windows environment variable, such as `GROQ_API_KEY`, also makes its provider ready. Settings says so
when a key comes from there.

## Choose the models

The model in use is shown beside the question box. Click it to choose another one, or to add one: pick the provider,
type the model id and press *Add and use*. The ids the provider serves are suggested while you type.

Every provider starts with a few models. *Load all models* asks the provider for its own list; tick the ones you want in
the menu. You can also type a model id. NVIDIA, Ollama and LM Studio start with an empty list, because what they serve
depends on you.

Where a model name is typed (`TRIBOS_LLM_MODEL`, the API, a command line), write `provider:model`:

```sh
TRIBOS_LLM_MODEL=anthropic:claude-opus-5-6
TRIBOS_LLM_MODEL=ollama:llama3:8b
```

A bare id works when its name says whose model it is, such as `claude-opus-5-6` or `gemini-helium`. Any other bare id is
taken as an OpenAI model. When no model is chosen, Tribos uses `TRIBOS_LLM_MODEL`, or else the first model of a provider
that is set up. A provider whose models you picked goes before one that only has a key.

Some free plans allow only a few thousand tokens per minute, which is less than one research question needs. Tribos then
says how much was needed and allowed: choose another model, or a lower effort.

## Add any other provider

In Settings, choose *Add another provider* and enter its name, its API address (the part before `/chat/completions`,
usually ending in `/v1`) and its key. This also works for your own server, such as vLLM or llama.cpp.

The model must support tool calls; Tribos does its calculations through them. Small local models often do this badly.

On a server, the key of an added provider is `TRIBOS_PROVIDER_KEY_` plus its id in capitals, with `_` for `-`. Settings
shows the exact name.

## Who may change this

`TRIBOS_PROVIDER_SETTINGS` decides whether people using a server may add providers and choose models:

| Value | Meaning |
| :--- | :--- |
| `auto` (default) | Only when authentication is disabled, so one local user owns the server |
| `on` | Everyone who can use the server |
| `off` | Nobody; the settings are read-only |

**On a shared server, setting a provider's key offers its models to every user of that server, and the key pays for
them.** Set only the keys you want to share.

## How keys are kept apart

- A key is sent only to the provider it belongs to. A question that also uses a model of another provider does not take
  the key there.
- Keys are never written to the provider settings file (`providers.json`).
- An address must use `https`, except on your own computer or network.

## Differences between providers

Providers do not all accept the same request fields. Tribos starts with what is known about each one. When a provider
refuses a field, Tribos corrects the request, tries again and remembers the correction until it restarts.

- **Effort.** Tribos's effort levels are translated to the closest level each provider has. Claude ignores the setting
  over this API and decides itself how long to think.
- **Claude.** Tribos uses Anthropic's
  [OpenAI-compatible endpoint](https://platform.claude.com/docs/en/api/openai-sdk). Anthropic describes it as meant for
  testing and comparing models, not as a long-term production solution. It has no prompt caching, so long research runs
  cost more than they would over Anthropic's own API.
- **Data retention.** Claude Opus 5.6 requires 30-day data retention at Anthropic. An organisation with zero data
  retention needs another model.

Answers are checked the same way whichever model wrote them: see the [agentic architecture](agentic/README.md).

The code is in `tribos/utils/llm/providers.py` (the providers) and `tribos/utils/llm/compat.py` (the corrections).
