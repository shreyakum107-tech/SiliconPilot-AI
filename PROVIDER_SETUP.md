# AI provider setup

SiliconPilot is a bring-your-own-model application. Each user chooses a provider and model and supplies their own key where one is needed. Nothing is selected by default, and a key alone never activates a provider. Without a provider, the assistant answers from its built-in notes.

## Choose a provider

1. Open the **AI Engineering Assistant** page and expand **AI provider and model**.
2. Choose Ollama, Google Gemini or OpenAI.
3. For Gemini or OpenAI, paste your own API key and press **Save key**.
4. Choose a model. The panel shows whether it supports images and how much text it can handle, or says that this is not confirmed.
5. Press **Test connection** if you want to check it, then **Use this provider**.

The choice is remembered in `.streamlit/ai_provider.json`. Git ignores this file, and it holds the provider name, the model name and the kind of place the key comes from, never the key. Choose **No AI** to stop using a provider.

Anthropic Claude is planned but not available yet. A Claude subscription is not the same as Claude API access.

## Ollama

Ollama runs models on your own computer, so there is no key and no charge per request. After a model is installed, chat works without an internet connection.

- SiliconPilot never downloads a model. Install one yourself, for example `ollama pull qwen3-vl:4b` (3.3 GB) for a model that reads images.
- Only an Ollama address on this computer is accepted, and Ollama's cloud-hosted models are refused.
- A text-only model cannot receive images. The app checks this with Ollama before sending.
- Small local models make mistakes in analog design. Check their formulas and explanations.

| Optional setting | Purpose | Default |
|---|---|---|
| `SILICONPILOT_OLLAMA_URL` | Ollama address on this computer | `http://127.0.0.1:11434` |
| `SILICONPILOT_OLLAMA_CONTEXT_TOKENS` | Context size to use. A larger one needs more memory | `8192` |
| `SILICONPILOT_OLLAMA_TIMEOUT_SECONDS` | Longest wait for the next part of a reply | `300` |

## API keys

- A key saved in the app goes to Windows Credential Manager for your Windows account. It is not written to the project folder, chat history, logs or diagnostics, and the app never shows it again.
- **Remove saved key** deletes it. If that provider was selected, the app returns to **No AI**. It never switches to another key by itself: a key from a different place is used only after you press **Use this provider** again.
- You can instead set `GEMINI_API_KEY` or `OPENAI_API_KEY` as an environment variable or in `.streamlit/secrets.toml`, which Git ignores. The app shows where it found a key. Remove such a key at its source. A key saved in the app is used first.
- On systems other than Windows, use an environment variable or the settings file.

Settings can also name a provider with `SILICONPILOT_VISION_PROVIDER` and a model with `SILICONPILOT_GEMINI_MODEL`, `SILICONPILOT_OPENAI_MODEL` or `SILICONPILOT_OLLAMA_MODEL`. A choice made in the app takes priority.

## What is sent

- Each message sends one request to the selected provider. There is no automatic retry and no switch to another provider or model.
- A request contains your message, up to eight recent messages and any images you agreed to send. Images need your consent for each request.
- After a change of provider, earlier messages are not sent to the new one, and a failed question from before the change cannot be retried.
- Greetings and thanks are answered locally.
- **Test connection** looks up the model for Ollama and OpenAI without running it. For Gemini it sends one very small request, which counts toward your Google quota.

Google says free-tier Gemini content may be used to improve its products. Check each provider's data policy before you send proprietary designs.

## Adding a provider

Write an adapter in `src/assistant/providers/` that extends `ChatProvider` in `base.py`, then add one entry to `CHAT_PROVIDERS` in `provider_factory.py`. The chat code does not change.

## What has been tested

Automated tests use stand-in servers and fake keys. Ollama chat was also run live with `qwen2.5-coder:7b`. No live Gemini or OpenAI request was made, so check model access, quotas and prices on your own account.
