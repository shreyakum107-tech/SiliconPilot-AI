# AI providers: architecture and image analysis

This document describes how the assistant connects to AI models. For setup steps, see [PROVIDER_SETUP.md](../PROVIDER_SETUP.md).

SiliconPilot is a bring-your-own-model application. Each user chooses a provider and a model and supplies their own key where one is needed. Nothing is selected by default. Without a provider, the assistant answers from its built-in notes.

## Current providers

| Provider | Status | Text chat | Images | Key | Requests go to |
|---|---|---|---|---|---|
| Ollama | Available | Yes | Only if Ollama reports that the model reads images | None | This computer only |
| Google Gemini | Available | Yes | Yes for `gemini-3.8-flash`; "not confirmed" for other models | Your own | Google `generateContent` and `streamGenerateContent` |
| OpenAI | Available | Yes | Yes for `gpt-6-astra`; "not confirmed" for other models | Your own | OpenAI Responses API with `store: false` |
| Anthropic Claude | **Not implemented** | No | No | None | Nothing is sent. The app shows it as planned |

All providers use the existing `requests` package. No provider SDK is installed.

Testing so far: Ollama text chat was run live with `qwen2.5-coder:7b`. No image model has been run with Ollama. Gemini and OpenAI were tested only against stand-in servers, so check access, quotas and prices on your own account.

## How it fits together

| Part | File | Job |
|---|---|---|
| Provider list | `src/assistant/providers/provider_factory.py` | `CHAT_PROVIDERS` holds the providers the app offers. `PLANNED_PROVIDERS` holds names shown as not available |
| Shared interface | `src/assistant/providers/base.py` | `ChatProvider`: chat, connection test, and what the model can do |
| Adapters | `ollama_provider.py`, `gemini_provider.py`, `openai_provider.py` in the same folder | Translate between the interface and each API |
| Choice and keys | `src/assistant/provider_settings.py`, `credential_store.py` | Remember the choice, find the key, and store it in Windows Credential Manager |
| Provider panel | `dashboard/components/provider_panel.py` | Choose a provider and model, save or remove a key, test the connection |
| Chat | `dashboard/chat.py` | Answers greetings locally and sends other questions to the selected provider only |

To add a provider, write an adapter that extends `ChatProvider` and add one entry to `CHAT_PROVIDERS`.

## Rules the code follows

- One message makes at most one model request. There is no automatic retry and no switch to another provider or model. Ollama also gets a local model lookup first, which does not run the model.
- A key alone never activates a provider. A key from a different place is used only after the user accepts it.
- The saved choice, `.streamlit/ai_provider.json`, holds the provider name, the model name and the kind of place the key comes from. It never holds the key, and Git ignores it.
- After a change of provider, earlier messages are not sent to the new one.
- Ollama must be on this computer. Its cloud-hosted models are refused, and SiliconPilot never downloads a model.
- A reply that was cut off or interrupted is marked and never shown as complete.

## Images

- Images need consent for each request. The consent covers only the exact question, images, provider and model shown.
- If a model is known to read text only, the images are not sent. If image support is not confirmed, the consent text says so.
- A request includes the question, up to eight recent messages and the agreed images.
- Images stay in the browser session. They are not saved to disk or included in exported reports.
- Image answers are visual impressions. They are not measurements, DRC, LVS or parasitic extraction.

The chat accepts up to four images per message and 10 MB per file.

`SILICONPILOT_VISION_MAX_OUTPUT_TOKENS` sets the longest reply (3,000 tokens by default). Ollama replies are also limited to a third of the context size, which is 2,730 tokens by default.

## Structured image analysis

`src/assistant/vision.py` also contains an older service that returns image findings in fixed fields. The command-line script `scripts/evaluate_vision_providers.py` uses it. It supports Gemini (Interactions API), OpenAI, and one OpenAI-compatible address set with `SILICONPILOT_VISION_API_URL`. It does not support Ollama, and the chat page does not offer the OpenAI-compatible option.

These settings apply to this service only:

| Setting | Default |
|---|---|
| `SILICONPILOT_VISION_MAX_IMAGES` | 4 images per request |
| `SILICONPILOT_VISION_MAX_PAYLOAD_MB` | 18 MB per request |

## Privacy

- **Ollama:** messages and images stay on this computer.
- **Gemini:** Google says free-tier content may be used to improve its products. SiliconPilot cannot tell which tier your key has. See [Gemini pricing and data use](https://ai.google.dev/gemini-api/docs/pricing).
- **OpenAI:** OpenAI says API data is not used for training by default and may be kept for abuse monitoring. See [OpenAI API data controls](https://developers.openai.com/api/docs/guides/your-data).

Do not send proprietary designs unless your organization permits the chosen provider and account.
