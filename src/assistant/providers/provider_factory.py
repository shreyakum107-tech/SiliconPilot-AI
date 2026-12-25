"""Provider registry. To add a chat provider, write its adapter and add one entry to CHAT_PROVIDERS."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ..vision import VisionAnalysisError, VisionProviderConfig, resolve_configured_provider_configs
from .base import ChatProvider
from .gemini_provider import GeminiVisionProvider
from .ollama_provider import OllamaProvider
from .openai_provider import OpenAIVisionProvider


@dataclass(frozen=True)
class ProviderInfo:
    """What the app needs to know to offer a provider."""
    provider_id: str
    label: str
    build: Callable[[VisionProviderConfig], ChatProvider]
    key_setting: str | None  # None when no key is needed
    cost: str
    data_use: str
    test_note: str
    suggested_model: str = ""
    is_local: bool = False


CHAT_PROVIDERS: dict[str, ProviderInfo] = {
    info.provider_id: info
    for info in (
        ProviderInfo(
            "ollama", "Ollama", OllamaProvider, None,
            cost="No key and no charge per request.",
            data_use="Your messages and images stay on this computer.",
            test_note="Checks that Ollama is running and the model is installed. It does not run the model.",
            is_local=True,
        ),
        ProviderInfo(
            "gemini", "Google Gemini", GeminiVisionProvider, "GEMINI_API_KEY",
            cost="Needs your own Google API key. Google may charge you, depending on your account.",
            data_use="Your messages, recent chat and any images you agree to send go to Google. On the free tier Google may use them to improve its products.",
            test_note="Sends one very small request, which counts toward your Google quota.",
            suggested_model="gemini-3.8-flash",
        ),
        ProviderInfo(
            "openai", "OpenAI", OpenAIVisionProvider, "OPENAI_API_KEY",
            cost="Needs your own OpenAI API key. OpenAI charges your account for each request.",
            data_use="Your messages, recent chat and any images you agree to send go to OpenAI.",
            test_note="Looks up the model with your key. It does not run the model.",
            suggested_model="gpt-6-astra",
        ),
    )
}

# Shown as not available yet, so that nobody expects them to work.
PLANNED_PROVIDERS = {"claude": "Anthropic Claude", "anthropic": "Anthropic Claude"}


def build_provider(config: VisionProviderConfig) -> Any:
    """Adapter for the structured image-analysis service."""
    if not config.is_configured:
        raise VisionAnalysisError("Vision provider settings are incomplete.")
    if config.provider == "gemini":
        return GeminiVisionProvider(config)
    if config.provider == "openai":
        return OpenAIVisionProvider(config)
    if config.provider == "openai_compatible":
        from ..vision import OpenAICompatibleVisionProvider
        return OpenAICompatibleVisionProvider(config)
    raise VisionAnalysisError(f"Unsupported vision provider '{config.provider}'.")


def configured_providers(environ=None, secrets=None) -> dict[str, VisionProviderConfig]:
    return resolve_configured_provider_configs(environ, secrets)
