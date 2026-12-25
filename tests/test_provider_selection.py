"""Choosing a provider, handling keys, and the shared provider interface. Keys are fake and no real service is used."""
from __future__ import annotations

from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import sys
import threading
import uuid

import pytest
from streamlit.testing.v1 import AppTest

from dashboard.chat import SiliconPilotChatbot
from src.assistant import credential_store, provider_settings, vision
from src.assistant.provider_settings import (
    NO_PROVIDER, ProviderSelection, check_model_name, connect, find_key, load_selection, save_selection,
)
from src.assistant.providers import provider_factory
from src.assistant.providers.base import ChatProvider, ModelCapabilities
from src.assistant.providers.gemini_provider import GeminiVisionProvider
from src.assistant.providers.provider_factory import CHAT_PROVIDERS
from src.assistant.vision import ImageInput, VisionProviderConfig

# The real functions, taken before the shared test fixture replaces them with stand-ins.
REAL_STORE = (credential_store.is_available, credential_store.save_key, credential_store.read_key, credential_store.delete_key)
REAL_CHOICE_FILE = provider_settings._choice_file

KEY = "FAKE-KEY-do-not-leak-0123456789"
QUESTION = "What is an OTA?"
PAGE = "from dashboard.pages import ai_assistant\nai_assistant.render()"
ROOT = Path(__file__).resolve().parents[1]


# --- the choice ------------------------------------------------------------------------------

def test_nothing_is_selected_by_default_even_when_keys_exist(saved_keys, monkeypatch):
    saved_keys.update(gemini=KEY, openai=KEY)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    bot = SiliconPilotChatbot()
    assert bot.selection == NO_PROVIDER and not bot.is_ai_active and bot.provider_problem is None
    assert bot.respond("What is a differential pair?").source == "local"


def test_the_choice_survives_a_restart_and_holds_no_key(saved_keys):
    saved_keys["openai"] = KEY
    save_selection(ProviderSelection("openai", "gpt-test"))
    text = provider_settings._choice_file().read_text(encoding="utf-8")
    assert json.loads(text) == {"provider": "openai", "model": "gpt-test", "key_from": None}
    assert load_selection({}) == ProviderSelection("openai", "gpt-test")


def test_choosing_no_ai_overrides_the_settings_file():
    settings = {"provider": "gemini", "GEMINI_API_KEY": KEY}
    assert load_selection(settings).provider == "gemini"
    save_selection(NO_PROVIDER)
    assert load_selection(settings) == NO_PROVIDER


@pytest.mark.parametrize("text", ["", "{", "[]", "null", '{"provider": "gemini"}', '{"provider": "gemini", "model": "../x"}', '{"provider": "gemini", "model": null}'])
def test_a_damaged_choice_file_selects_nothing(text):
    provider_settings._choice_file().write_text(text, encoding="utf-8")
    assert load_selection({"provider": "gemini", "GEMINI_API_KEY": KEY}) == NO_PROVIDER


@pytest.mark.parametrize("name", ["", "a b", "../models", "a/b", "x?key=1", "AIza" + "B" * 35, "sk-" + "c" * 30, "AQ." + "Ab8" * 15, "Zx9" * 12, "a" * 200])
def test_bad_model_names_are_refused_including_a_pasted_key(name):
    with pytest.raises(ValueError) as caught:
        check_model_name("gemini", name)
    assert not name or name not in str(caught.value)


def test_the_choice_file_is_ignored_by_git_and_outside_simulation_data():
    path = REAL_CHOICE_FILE()
    assert path == ROOT / ".streamlit" / "ai_provider.json"
    assert ".streamlit/ai_provider.json" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


# --- keys ------------------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform != "win32", reason="Windows Credential Manager")
def test_the_real_windows_store_saves_reads_replaces_and_removes_a_key():
    available, save, read, delete = REAL_STORE
    name = f"test-{uuid.uuid4().hex}"
    assert available() and read(name) is None
    try:
        save(name, f"  {KEY}\n")
        assert read(name) == KEY
        save(name, "second-key")
        assert read(name) == "second-key"
    finally:
        assert delete(name) is True
    assert read(name) is None and delete(name) is False


@pytest.mark.parametrize("bad", ["", "   ", "two words-secret", "line\nbreak-secret", "k\u00e9y-secret", "s" * 2000])
def test_text_that_cannot_be_a_key_is_refused_without_repeating_it(bad):
    with pytest.raises(credential_store.CredentialStoreError) as caught:
        credential_store.check_key(bad)
    assert "secret" not in str(caught.value) and "sss" not in str(caught.value)


def test_key_order_and_source(saved_keys):
    info = CHAT_PROVIDERS["gemini"]
    settings = {"GEMINI_API_KEY": "from-file"}
    assert find_key(info, {}, {}) == (None, None)
    assert find_key(info, {"GEMINI_API_KEY": "your_gemini_api_key_here"}, {}) == (None, None)
    assert find_key(info, settings, {})[0] == "from-file" and find_key(info, settings, {})[1] == "file"
    assert find_key(info, settings, {"GEMINI_API_KEY": "from-env"}) == ("from-env", "environment")
    saved_keys["gemini"] = "from-app"
    key, source = find_key(info, settings, {"GEMINI_API_KEY": "from-env"})
    assert (key, source) == ("from-app", "saved")


def test_a_provider_never_uses_another_providers_key(saved_keys):
    saved_keys["gemini"] = KEY
    provider, problem = connect(ProviderSelection("openai", "m"), {}, {"GEMINI_API_KEY": KEY})
    assert provider is None and "no API key" in problem


def test_a_key_from_another_place_is_not_used_until_the_user_accepts_it(saved_keys):
    chosen = ProviderSelection("openai", "m", "saved")
    environment = {"OPENAI_API_KEY": KEY}
    provider, problem = connect(chosen, {}, environment)
    assert provider is None and "Use this provider" in problem and KEY not in problem
    assert connect(replace(chosen, key_from="environment"), {}, environment)[1] is None
    save_selection(chosen)
    assert connect(load_selection({}), {}, environment)[0] is None, "also after a restart"


def test_an_unreadable_saved_key_is_not_replaced_by_another(monkeypatch):
    def fail(_):
        raise credential_store.CredentialStoreError("error 1312")
    monkeypatch.setattr(credential_store, "read_key", fail)
    provider, problem = connect(ProviderSelection("openai", "m"), {}, {"OPENAI_API_KEY": KEY})
    assert provider is None and "could not read" in problem


def test_the_users_own_key_is_refused_as_a_model_name(saved_keys):
    saved_keys["openai"] = "plain-key-text"
    provider, problem = connect(ProviderSelection("openai", "plain-key-text"), {}, {})
    assert provider is None and "contains your API key" in problem and "plain-key-text" not in problem


# --- the shared interface ----------------------------------------------------------------------

class _EchoProvider(ChatProvider):
    provider_id, label = "echo", "Echo"

    def __init__(self, config):
        self.config = config

    def capabilities(self):
        return ModelCapabilities(images=False, context_tokens=10, source="test")

    def test_connection(self):
        return self._test_result(0.0, message="ok")

    def stream_chat_turn(self, history, user_text, attachments=(), *, telemetry_out=None, **_):
        telemetry_out.update({"status": "success", "source": "echo", "api_call_count": 1})
        yield user_text


def test_a_new_provider_needs_only_a_registry_entry(monkeypatch):
    info = replace(CHAT_PROVIDERS["ollama"], provider_id="echo", label="Echo", build=_EchoProvider)
    monkeypatch.setitem(provider_factory.CHAT_PROVIDERS, "echo", info)
    result = SiliconPilotChatbot(secrets={}, selection=ProviderSelection("echo", "m")).respond(QUESTION)
    assert (str(result), result.source) == (QUESTION, "echo")


@pytest.mark.parametrize("name", list(CHAT_PROVIDERS))
def test_every_provider_implements_the_whole_interface(saved_keys, name):
    saved_keys.update(gemini=KEY, openai=KEY)
    provider, problem = connect(ProviderSelection(name, "some-model"), {}, {})
    assert problem is None and isinstance(provider, ChatProvider)
    assert (provider.provider_id, provider.label) == (name, CHAT_PROVIDERS[name].label)
    assert KEY not in repr(provider.config)


def test_an_unknown_model_is_not_said_to_support_images():
    for name in ("gemini", "openai"):
        provider = CHAT_PROVIDERS[name].build(VisionProviderConfig(name, "unknown-model", "https://example.invalid", KEY))
        assert provider.capabilities().images is None and provider.capabilities().context_tokens is None


def test_a_gemini_reply_cut_off_at_the_length_limit_is_marked(monkeypatch):
    lines = [b'data: {"candidates": [{"content": {"parts": [{"text": "Half"}]}, "finishReason": "MAX_TOKENS"}]}']

    class Response:
        status_code = 200
        iter_lines = staticmethod(lambda: iter(lines))
        close = staticmethod(lambda: None)

    provider = GeminiVisionProvider(VisionProviderConfig("gemini", "m", "https://example.invalid", KEY))
    monkeypatch.setattr(provider, "session", type("Session", (), {"post": staticmethod(lambda *a, **k: Response)}))
    result = provider.send_chat_turn([], QUESTION)
    assert result["status"] == "truncated" and result["text"].startswith("Half") and "Cut off" in result["text"]
    lines[0] = b'data: {"candidates": [{"finishReason": "MAX_TOKENS"}]}'
    assert provider.send_chat_turn([], QUESTION)["status"] == "error"


# --- OpenAI chat against a stand-in server -------------------------------------------------------

class _OpenAI(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.seen.append((self.command, self.path, dict(self.headers), body))
        status = self.server.status
        data = f"echo {self.headers['Authorization']}".encode() if status != 200 else b"".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in self.server.events)
        self.send_response(status)
        if status == 302:
            self.send_header("Location", "/elsewhere")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST


def _delta(text):
    return {"type": "response.output_text.delta", "delta": text}


@pytest.fixture
def openai(monkeypatch, saved_keys):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _OpenAI)
    server.daemon_threads = True
    server.seen, server.status = [], 200
    server.events = [{"type": "response.created"}, _delta("Two "), _delta("parts"), {"type": "response.completed"}]
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    monkeypatch.setattr(vision, "OPENAI_RESPONSES_ENDPOINT", f"http://127.0.0.1:{server.server_port}/v1/responses")
    saved_keys["openai"] = KEY
    yield server
    server.shutdown()
    server.server_close()


def _openai_bot():
    return SiliconPilotChatbot(secrets={}, selection=ProviderSelection("openai", "gpt-test"))


def test_openai_chat_sends_one_request_with_the_key_in_the_header_only(openai):
    image = ImageInput("i", "a.png", "image/png", b"bytes", 1, 1)
    bot = _openai_bot()
    result = bot.respond(QUESTION, history=[{"role": "user", "content": "before"}], attachments=[image])
    assert (str(result), result.source, result.status) == ("Two parts", "openai", "success")
    ((method, path, headers, body),) = openai.seen
    assert (method, path, headers["Authorization"]) == ("POST", "/v1/responses", f"Bearer {KEY}")
    assert KEY.encode() not in body
    sent = json.loads(body)
    assert sent["store"] is False and sent["stream"] is True
    assert sent["input"][0] == {"role": "user", "content": "before"}
    assert [part["type"] for part in sent["input"][1]["content"]] == ["input_text", "input_image"]


@pytest.mark.parametrize("last,status", [
    ([{"type": "response.incomplete", "response": {"incomplete_details": {"reason": "max_output_tokens"}}}], "truncated"),
    ([{"type": "response.incomplete", "response": {"incomplete_details": {"reason": "content_filter"}}}], "error"),
    ([{"type": "response.failed"}], "error"),
    ([{"type": "error", "message": "secret detail"}], "error"),
    ([], "error"),
])
def test_an_unfinished_openai_reply_is_never_shown_as_complete(openai, last, status):
    openai.events = [_delta("Half"), *last]
    result = _openai_bot().respond(QUESTION)
    assert result.status == status and result.startswith("Half") and "secret detail" not in result
    assert len(openai.seen) == 1


@pytest.mark.parametrize("status,expected", [(302, "HTTP 302"), (401, "did not accept the API key"), (404, "does not offer the model"), (429, "quota"), (500, "unavailable")])
def test_openai_failures_are_explained_without_the_key(openai, caplog, status, expected):
    openai.status = status
    caplog.set_level(logging.DEBUG)
    bot = _openai_bot()
    result, checked = bot.respond(QUESTION), bot.test_connection()
    assert expected in result and expected in checked["error"]
    assert result.status == ("quota_exhausted" if status == 429 else "error") and checked["status"] == "failed"
    assert len(openai.seen) == 2, "one request for each action, no retry and no redirect"
    assert KEY not in json.dumps([str(result), result.to_dict(), checked]) + caplog.text


def test_openai_connection_test_does_not_run_the_model(openai):
    assert _openai_bot().test_connection()["status"] == "verified_operational"
    assert [(method, path) for method, path, *_ in openai.seen] == [("GET", "/v1/models/gpt-test")]


def test_a_failed_provider_is_not_replaced_by_another_one(openai, saved_keys, monkeypatch):
    saved_keys["gemini"] = KEY
    monkeypatch.setattr(GeminiVisionProvider, "stream_chat_turn", lambda *a, **k: pytest.fail("Gemini was used"))
    openai.status = 500
    result = _openai_bot().respond("What is a differential pair?")
    assert (result.source, result.status) == ("openai", "error") and "Knowledge Engine" not in result


# --- the panel on the real page --------------------------------------------------------------------

def _page(selection: ProviderSelection | None = None) -> AppTest:
    app = AppTest.from_string(PAGE, default_timeout=60)
    if selection:
        app.session_state["ai_selection"] = selection
    return _run(app)


def _run(app):
    app.run()
    assert not app.exception
    return app


def _visible(app) -> str:
    return str(app) + json.dumps(app.session_state._state.filtered_state, default=str)


def test_the_page_starts_with_no_provider():
    app = _page()
    assert app.selectbox(key="provider_choice").value is None
    assert any("No AI provider selected" in item.value for item in app.info)


def test_enter_a_key_use_the_provider_and_remove_the_key(openai, saved_keys, caplog):
    caplog.set_level(logging.DEBUG)
    saved_keys.clear()
    app = _page()
    app.selectbox(key="provider_choice").select("openai")
    _run(app)
    assert not [button for button in app.button if button.key == "provider_use"], "no key, nothing to use"
    app.text_input(key="provider_key_openai").set_value(KEY)
    next(button for button in app.button if button.label == "Save key").click()
    _run(app)
    assert saved_keys == {"openai": KEY} and app.text_input(key="provider_key_openai").value == ""
    assert KEY not in _visible(app)
    assert app.session_state["ai_selection"] == NO_PROVIDER, "saving a key does not select the provider"
    app.text_input(key="provider_model_openai").set_value("gpt-test")
    _run(app)
    assert not openai.seen, "nothing is sent before a button is pressed"
    app.button(key="provider_test_button").click()
    _run(app)
    assert len(openai.seen) == 1 and any("accepted the key" in item.value for item in app.success)
    app.button(key="provider_use").click()
    _run(app)
    assert app.session_state["ai_selection"] == ProviderSelection("openai", "gpt-test", "saved") == load_selection({})
    app.chat_input[0].set_value(QUESTION)
    _run(app)
    assert app.session_state["chat_history"][-1]["source"] == "openai"
    assert len(openai.seen) == 2
    app.button(key="provider_remove_openai").click()
    _run(app)
    assert not saved_keys and app.session_state["ai_selection"] == NO_PROVIDER == load_selection({})
    assert KEY not in _visible(app) + caplog.text


def test_removing_a_saved_key_does_not_fall_back_to_another_key(openai, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "other-" + KEY)
    app = _page(ProviderSelection("openai", "gpt-test"))
    app.button(key="provider_remove_openai").click()
    _run(app)
    app.chat_input[0].set_value(QUESTION)
    _run(app)
    assert not openai.seen


def test_removing_a_key_in_one_tab_stops_another_tab(openai, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "other-" + KEY)
    tabs = [_page(ProviderSelection("openai", "gpt-test", "saved")) for _ in range(2)]
    tabs[0].button(key="provider_remove_openai").click()
    _run(tabs[0])
    tabs[1].chat_input[0].set_value(QUESTION)
    _run(tabs[1])
    assert not openai.seen and "Nothing was sent" in tabs[1].session_state["chat_history"][-1]["content"]


def test_a_failed_question_cannot_be_retried_with_a_new_provider(openai):
    app = AppTest.from_string(PAGE, default_timeout=60)
    app.session_state["chat_history"] = [
        {"role": "user", "content": "Private note", "images": []},
        {"role": "assistant", "content": "failed", "images": [], "status": "error"},
    ]
    _run(app)
    assert [b for b in app.button if "Retry" in b.label]
    app.selectbox(key="provider_choice").select("openai")
    _run(app)
    app.button(key="provider_use").click()
    _run(app)
    assert not [b for b in app.button if "Retry" in b.label]
    assert any("not sent to the new provider" in item.value for item in app.caption), "shown at once"


def test_answers_are_marked_as_unverified_and_new_chat_clears_the_marker(openai):
    app = _page(ProviderSelection("openai", "gpt-test"))
    app.chat_input[0].set_value(QUESTION)
    _run(app)
    marked = [item.value for item in app.caption if "not verified" in item.value]
    assert len(marked) == 1 and "OpenAI" in marked[0]
    app.session_state["chat_context_start"] = 2
    next(button for button in app.button if "New Chat" in button.label).click()
    _run(app)
    assert app.session_state["chat_context_start"] == 0


def test_an_interrupted_reply_stays_visible_as_a_failure(openai, monkeypatch):
    def broken(self, *args, **kwargs):
        yield "Half"
        raise RuntimeError("page rerun")
    monkeypatch.setattr(SiliconPilotChatbot, "respond_stream", broken)
    app = _page(ProviderSelection("openai", "gpt-test"))
    app.chat_input[0].set_value(QUESTION)
    app.run()
    last = app.session_state["chat_history"][-1]
    assert last["status"] == "error" and "interrupted" in last["content"]


def test_consent_and_test_results_belong_to_one_model(openai):
    from tests.test_phase2_chat import _png
    app = _page(ProviderSelection("openai", "gpt-test"))
    next(item for item in app.file_uploader if str(item.key).startswith("composer_uploader_")).set_value([("a.png", _png(), "image/png")])
    _run(app)
    app.checkbox[0].check()
    app.button(key="provider_test_button").click()
    _run(app)
    assert app.checkbox[0].value and any("accepted the key" in item.value for item in app.success)
    app.text_input(key="provider_model_openai").set_value("gpt-other")
    _run(app)
    assert not any("accepted the key" in item.value for item in app.success)
    app.button(key="provider_use").click()
    _run(app)
    assert app.checkbox[0].value is False


def test_a_new_provider_does_not_receive_the_earlier_conversation(openai):
    app = _page()
    app.chat_input[0].set_value("Private note about my differential pair")
    _run(app)
    app.selectbox(key="provider_choice").select("openai")
    _run(app)
    app.button(key="provider_use").click()
    _run(app)
    for text in (QUESTION, "And its gain?"):
        app.chat_input[0].set_value(text)
        _run(app)
    first, second = (json.loads(item[3])["input"] for item in openai.seen)
    assert len(first) == 1
    assert [part["content"] for part in second[:2]] == [QUESTION, "Two parts"]
    assert "Private note" not in str(openai.seen)
    assert any("not sent to the new provider" in item.value for item in app.caption)


def test_unconfirmed_image_support_is_said_in_the_consent_text(openai):
    app = _page(ProviderSelection("openai", "gpt-test"))
    from tests.test_phase2_chat import _png
    next(item for item in app.file_uploader if str(item.key).startswith("composer_uploader_")).set_value([("a.png", _png(), "image/png")])
    _run(app)
    assert "not confirmed" in app.checkbox[0].label and app.checkbox[0].value is False


def test_diagnostics_and_overview_show_the_choice_but_not_the_key(openai, caplog):
    save_selection(ProviderSelection("openai", "gpt-test"))
    for name in ("system_info", "overview"):
        app = _run(AppTest.from_string(f"from dashboard.pages import {name}\n{name}.render()", default_timeout=60))
        assert "gpt-test" in str(app) and KEY not in _visible(app)
    assert not openai.seen, "opening a page sends nothing"
