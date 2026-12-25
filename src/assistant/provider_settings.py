"""Which AI provider and model the user chose, and where that provider's API key comes from.

The choice is kept in its own small file, apart from chat history and simulation settings. It holds
the provider and model names and the kind of place the key comes from, never the key itself. When nothing was chosen, no provider is used.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

from src.utils.logger import get_logger

from . import credential_store
from .providers.base import ChatProvider, ProviderError, redact
from .providers.provider_factory import CHAT_PROVIDERS, PLANNED_PROVIDERS, ProviderInfo
from .vision import VisionAnalysisError, _read_setting, resolve_provider_config, selected_provider_name

logger = get_logger(__name__)

KEY_SOURCES = {
    "saved": "saved in Windows Credential Manager",
    "environment": "in an environment variable",
    "file": "in your settings file (.streamlit/secrets.toml)",
}

_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}")


@dataclass(frozen=True)
class ProviderSelection:
    provider: str | None = None
    model: str | None = None
    key_from: str | None = None  # one of KEY_SOURCES; only a key from this place is used


NO_PROVIDER = ProviderSelection()


def _choice_file() -> Path:
    return Path(__file__).resolve().parents[2] / ".streamlit" / "ai_provider.json"


def check_model_name(provider: str, model: str) -> str:
    """Return a usable model name. Rejects text that could be a key or change the request address."""
    name = (model or "").strip()
    slash_allowed = provider == "ollama"
    if not _MODEL_NAME.fullmatch(name) or ".." in name or ("/" in name and not slash_allowed) or _looks_like_a_key(name):
        raise ValueError("Enter a valid model name, for example the ID shown in the provider's model list.")
    return name


def _looks_like_a_key(text: str) -> bool:
    """True for known key shapes and for long unbroken runs of mixed letters and digits, which model names do not have."""
    return redact(text) != text or any(
        re.search("[a-z]", run) and re.search("[A-Z]", run) and re.search("[0-9]", run)
        for run in re.findall(r"[A-Za-z0-9]{20,}", text)
    )


def load_selection(
    secrets: Mapping[str, Any] | None = None, environ: Mapping[str, str] | None = None
) -> ProviderSelection:
    """The choice saved in the app, or else the provider the user named in their own settings, or else none."""
    path = _choice_file()
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            provider = data["provider"]
            if provider is None:
                return NO_PROVIDER
            if not isinstance(provider, str) or not isinstance(data["model"], str):
                raise ValueError("unexpected contents")
            source = data.get("key_from")
            return ProviderSelection(provider, check_model_name(provider, data["model"]), source if source in KEY_SOURCES else None)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Could not read the saved provider choice (%s). No provider is selected.", type(exc).__name__)
            return NO_PROVIDER
    provider = selected_provider_name(environ, secrets)
    if provider is None:
        return NO_PROVIDER
    model = resolve_provider_config(environ, secrets, provider=provider).model
    info = CHAT_PROVIDERS.get(provider)
    source = find_key(info, secrets, environ)[1] if info else None
    source = source if source in KEY_SOURCES else None
    try:
        return ProviderSelection(provider, check_model_name(provider, model) if model else None, source)
    except ValueError:
        return ProviderSelection(provider, None, source)


def save_selection(selection: ProviderSelection) -> None:
    """Remember the provider and model names for the next start."""
    if selection.provider is not None:
        check_model_name(selection.provider, selection.model or "")
    path = _choice_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    contents = {"provider": selection.provider, "model": selection.model, "key_from": selection.key_from}
    temporary.write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def find_key(
    info: ProviderInfo, secrets: Mapping[str, Any] | None = None, environ: Mapping[str, str] | None = None
) -> tuple[str | None, str | None]:
    """The user's key for one provider and the kind of place it was found. The key saved in the app comes first.

    When Windows cannot read the saved key, this returns (None, "unreadable") instead of trying another key.
    """
    if not info.key_setting:
        return None, None
    try:
        saved = credential_store.read_key(info.provider_id)
    except credential_store.CredentialStoreError as exc:
        logger.warning("%s", exc)
        return None, "unreadable"
    if saved:
        return saved, "saved"
    env = os.environ if environ is None else environ
    from_env = _read_setting(env, {}, info.key_setting)
    key = from_env or resolve_provider_config(env, secrets, provider=info.provider_id).api_key
    if not key or key.lower().startswith("your_"):  # the placeholder in the example files
        return None, None
    return key, "environment" if from_env else "file"


def connect(
    selection: ProviderSelection, secrets: Mapping[str, Any] | None = None, environ: Mapping[str, str] | None = None
) -> tuple[ChatProvider | None, str | None]:
    """Return the chosen provider, or the reason it cannot be used. Sends nothing and never picks another one."""
    if selection.provider is None:
        return None, None
    info = CHAT_PROVIDERS.get(selection.provider)
    if info is None:
        name = PLANNED_PROVIDERS.get(selection.provider, f"`{redact(selection.provider)}`")
        return None, f"{name} is not available in chat yet."
    if not selection.model:
        return None, f"No {info.label} model is chosen yet."
    key, source = find_key(info, secrets, environ)
    if source == "unreadable":
        return None, f"Windows could not read the saved {info.label} key. No other key is used in its place."
    if info.key_setting and not key:
        return None, f"{info.label} is selected, but it has no API key."
    if selection.key_from and source != selection.key_from:
        return None, f"The {info.label} key you chose is no longer the one in use. Press \"Use this provider\" again to accept the key {KEY_SOURCES[source]}."
    if key and key.lower() in selection.model.lower():
        return None, "The model name contains your API key. Enter the model name instead."
    config = replace(
        resolve_provider_config(environ, secrets, provider=info.provider_id), model=selection.model, api_key=key,
    )
    try:
        return info.build(config), None
    except (ProviderError, VisionAnalysisError) as exc:
        return None, redact(exc, key)
