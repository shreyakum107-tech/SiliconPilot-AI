"""AI provider panel: choose a provider and model, manage the API key, and test the connection.

Nothing is selected until the user presses "Use this provider". Opening the panel sends nothing to a
cloud provider. For Ollama it only reads the list of installed models from this computer.
"""
from __future__ import annotations

from typing import Any, Mapping

import streamlit as st

from src.assistant import credential_store
from src.assistant.provider_settings import (
    KEY_SOURCES, NO_PROVIDER, ProviderSelection, check_model_name, connect, find_key, load_selection, save_selection,
)
from src.assistant.providers.base import ProviderError
from src.assistant.providers.ollama_provider import installed_models
from src.assistant.providers.provider_factory import CHAT_PROVIDERS, ProviderInfo
from src.assistant.vision import resolve_provider_config

IMAGE_MODEL_EXAMPLE = "qwen3-vl:4b"
IMAGE_MODEL_SIZE = "3.3 GB"


def current_selection(secrets: Mapping[str, Any] | None = None) -> ProviderSelection:
    """The choice for this browser session. It changes only when the user changes it here."""
    if "ai_selection" not in st.session_state:
        st.session_state.ai_selection = load_selection(secrets)
    return st.session_state.ai_selection


def _activate(selection: ProviderSelection) -> None:
    previous = st.session_state.get("ai_selection", NO_PROVIDER)
    st.session_state.ai_selection = selection
    if previous.provider != selection.provider:
        # Earlier messages were written for another destination, so they are not sent to the new one.
        st.session_state.chat_context_start = len(st.session_state.get("chat_history", []))
    try:
        save_selection(selection)
        notice = ("success", "Provider choice saved.")
    except (OSError, ValueError):
        notice = ("warning", "The choice is active now, but it could not be saved for the next start.")
    st.session_state.provider_notice = notice


def _save_key(info: ProviderInfo, widget_key: str) -> None:
    entered = st.session_state.get(widget_key, "")
    st.session_state[widget_key] = ""  # do not keep the key in the page
    try:
        credential_store.save_key(info.provider_id, entered)
        st.session_state.provider_notice = ("success", f"{info.label} key saved in Windows Credential Manager. Nothing was sent.")
    except credential_store.CredentialStoreError as exc:
        st.session_state.provider_notice = ("error", str(exc))
    st.session_state.provider_test = None


def _remove_key(info: ProviderInfo) -> None:
    try:
        credential_store.delete_key(info.provider_id)
    except credential_store.CredentialStoreError as exc:
        st.session_state.provider_notice = ("error", str(exc))
        return
    if current_selection().provider == info.provider_id:
        _activate(NO_PROVIDER)
    st.session_state.provider_notice = ("success", f"{info.label} key removed from Windows Credential Manager.")
    st.session_state.provider_test = None


def _key_controls(info: ProviderInfo, secrets: Mapping[str, Any]) -> str | None:
    """Show where the key comes from, never the key itself. Returns that place, or None when there is no key."""
    key, source = find_key(info, secrets)
    if key:
        st.markdown(f"**API key:** found, {KEY_SOURCES[source]}.")
    elif source == "unreadable":
        st.warning("Windows could not read the saved key. Save it again, or remove it.")
    else:
        st.markdown("**API key:** none yet.")
    if not credential_store.is_available():
        st.caption(f"Saving keys in the app needs Windows. Set the environment variable {info.key_setting} instead.")
        return source if key else None
    widget_key = f"provider_key_{info.provider_id}"
    with st.form(f"provider_key_form_{info.provider_id}", border=False):
        st.text_input(
            f"Your own {info.label} API key", type="password", key=widget_key, autocomplete="off",
            help="Saved encrypted for your Windows account, outside the project folder. It is not shown again.",
        )
        st.form_submit_button("Save key", on_click=_save_key, args=(info, widget_key))
    if source in {"saved", "unreadable"}:
        st.button("Remove saved key", key=f"provider_remove_{info.provider_id}", on_click=_remove_key, args=(info,))
    elif key:
        st.caption(f"To remove this key ({info.key_setting}), delete it there and restart the app.")
    return source if key else None


def _ollama_state(address: str, refresh: bool) -> dict[str, Any]:
    state = st.session_state.get("ollama_models")
    if refresh or state is None:
        try:
            state = {"models": installed_models(address), "error": None, "abilities": {}}
        except ProviderError as exc:
            state = {"models": [], "error": str(exc), "abilities": {}}
        st.session_state.ollama_models = state
    return state


def _choose_model(info: ProviderInfo, secrets: Mapping[str, Any], active: ProviderSelection) -> str | None:
    configured = resolve_provider_config(secrets=secrets, provider=info.provider_id)
    preferred = active.model if active.provider == info.provider_id else None
    if info.provider_id != "ollama":
        return st.text_input(
            "Model", value=preferred or info.suggested_model, key=f"provider_model_{info.provider_id}",
            help="Use the model ID from the provider's own model list.",
        )

    refresh = st.button("Refresh installed models", key="provider_ollama_refresh")
    state = _ollama_state(configured.endpoint, refresh)
    if state["error"]:
        st.warning(f"{state['error']}.")
        return None
    local = [item for item in state["models"] if not item.runs_in_cloud]
    if len(local) < len(state["models"]):
        st.caption("Models that run on Ollama's cloud servers are not offered, because they would not stay on this computer.")
    if not local:
        st.info("Ollama has no local model installed. Install one with Ollama, then refresh. SiliconPilot never downloads models.")
        return None
    names = [item.name for item in local]
    sizes = {item.name: item.size_gb for item in local}
    preferred = preferred or configured.model
    return st.selectbox(
        "Installed model", names, index=names.index(preferred) if preferred in names else None,
        format_func=lambda name: f"{name} ({sizes[name]} GB)", key="provider_model_ollama", placeholder="Choose a model",
    )


def _show_capabilities(info: ProviderInfo, selection: ProviderSelection, provider: Any) -> None:
    cache = st.session_state.get("ollama_models", {}).get("abilities", {}) if info.is_local else {}
    abilities = cache.get(selection.model) or provider.capabilities()
    if abilities.problem:
        st.warning(abilities.problem)
        return
    if info.is_local:
        cache[selection.model] = abilities
    images = {True: "yes", False: "no, text only", None: "not confirmed"}[abilities.images]
    context = f"{abilities.context_tokens:,} tokens" if abilities.context_tokens else "not confirmed"
    st.markdown(f"**This model:** text: yes · images: {images} · context limit: {context}")
    st.caption(f"{abilities.source} Only the last 8 chat messages are sent with a question.")
    if info.is_local and not abilities.images:
        st.caption(
            f"To read layout screenshots you need an image model, for example `{IMAGE_MODEL_EXAMPLE}` ({IMAGE_MODEL_SIZE} download). "
            f"SiliconPilot never downloads it for you. To install it yourself, run `ollama pull {IMAGE_MODEL_EXAMPLE}`, then refresh."
        )


def render_provider_panel(secrets: Mapping[str, Any]) -> None:
    active = current_selection(secrets)
    with st.expander("AI provider and model", icon=":material/tune:", expanded=active.provider is None):
        notice = st.session_state.pop("provider_notice", None)
        if notice:
            getattr(st, notice[0])(notice[1])
        options: list[str | None] = [None, *CHAT_PROVIDERS]
        chosen = st.selectbox(
            "Provider", options, index=options.index(active.provider) if active.provider in options else 0,
            format_func=lambda item: "No AI (local answers only)" if item is None else CHAT_PROVIDERS[item].label,
            key="provider_choice",
        )
        st.caption("Anthropic Claude is planned but not available yet.")
        if chosen is None:
            st.caption("Questions are answered from the built-in notes on this computer. Nothing is sent anywhere.")
            if active.provider is not None and st.button("Use no AI provider", key="provider_use", type="primary"):
                _activate(NO_PROVIDER)
                st.rerun()
            return

        info = CHAT_PROVIDERS[chosen]
        st.caption(f"{info.cost} {info.data_use}")
        key_from = _key_controls(info, secrets) if info.key_setting else None
        entered = _choose_model(info, secrets, active)
        if not entered or (info.key_setting and not key_from):
            return
        try:
            selection = ProviderSelection(chosen, check_model_name(chosen, entered), key_from)
        except ValueError as exc:
            st.warning(str(exc))
            return
        provider, problem = connect(selection, secrets)
        if provider is None:
            st.warning(problem or "This provider cannot be used.")
            return
        _show_capabilities(info, selection, provider)

        with st.container(horizontal=True):
            use = st.button("Use this provider", key="provider_use", type="primary", disabled=selection == active)
            test = st.button("Test connection", key="provider_test_button", help=info.test_note)
        st.caption(f"Test connection: {info.test_note}")
        if use:
            _activate(selection)
            st.rerun()
        if test:
            with st.spinner(f"Checking {info.label}..."):
                st.session_state.provider_test = (selection, provider.test_connection())
        tested = st.session_state.get("provider_test")
        if tested and tested[0] == selection:
            result = tested[1]
            if result["status"] == "verified_operational":
                st.success(f"{result['message']} Checked at {result['timestamp']}.")
            else:
                st.error(f"Connection failed: {result['error']}")
