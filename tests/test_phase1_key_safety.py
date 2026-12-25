"""Phase 1: the API key never leaks, and one user action sends at most one request.

Requests go to a small HTTP server on this computer. The key is fake.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import socket
import threading
import time
from urllib.parse import urlsplit

import pytest
import requests
import requests.adapters
from streamlit.testing.v1 import AppTest

from dashboard.chat import SiliconPilotChatbot
from src.assistant.providers import base
from src.assistant.providers.gemini_provider import GeminiVisionProvider, get_shared_gemini_session
from src.assistant import vision
from src.assistant.vision import ImageInput, VisionProviderConfig, _secrets_file_candidates as real_secrets_file_candidates

FAKE_KEY = "FAKE-KEY-do-not-leak-0123456789"
GOOGLE = "https://generativelanguage.googleapis.com"
QUESTION = "Explain MOSFET triode versus saturation"
FAILURE_STATUSES = [302, 400, 401, 403, 404, 408, 429, 500, 503, 504]


def _sse(text: str, **extra) -> bytes:
    return b"data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}, **extra}]}).encode() + b"\n\n"


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    behaviour: object = "success"

    def handle_error(self, request, client_address):  # keep expected broken pipes quiet
        pass


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def _hang_up(self) -> None:
        self.close_connection = True
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.seen.append({"path": self.path, "headers": dict(self.headers), "body": body})
        behaviour = self.server.behaviour
        if behaviour == "drop_before_reply":
            return self._hang_up()
        if behaviour == "slow":
            time.sleep(1.0)
            return self._hang_up()
        if isinstance(behaviour, int):
            # A hostile or careless server may echo the credential back.
            data = f"server detail echo {self.path} {self.headers.get('x-goog-api-key')}".encode()
            self.send_response(behaviour)
            if behaviour == 302:
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/elsewhere")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return None
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        if behaviour != "empty":
            self._chunk(_sse("First half "))
        if behaviour == "drop_mid_reply":
            return self._hang_up()
        if behaviour == "stall_mid_reply":
            time.sleep(1.0)
            return self._hang_up()
        if behaviour == "garbage_mid_reply":
            self._chunk(b"data: {not json\n\n")
        if behaviour == "error_mid_reply":
            self._chunk(b'data: {"error": {"code": 503, "message": "server detail echo"}}\n\n')
        if behaviour == "stopped_mid_reply":
            self._chunk(b'data: {"candidates": [{"finishReason": "SAFETY"}]}\n\n')
        if behaviour == "success":
            self._chunk(_sse("second half.", finishReason="STOP"))
        self.wfile.write(b"0\r\n\r\n")
        return None

    do_GET = do_POST


class _Redirector(requests.adapters.BaseAdapter):
    """Send Google-bound requests to the local server through the app's own adapter."""

    def __init__(self, inner, port: int) -> None:
        super().__init__()
        self.inner, self.port = inner, port

    def send(self, request, **kwargs):
        parts = urlsplit(request.url)
        request.url = f"http://127.0.0.1:{self.port}{parts.path}" + (f"?{parts.query}" if parts.query else "")
        return self.inner.send(request, **kwargs)

    def close(self):
        self.inner.close()


@pytest.fixture
def server():
    srv = _Server(("127.0.0.1", 0), _Handler)
    srv.seen = []
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    session = get_shared_gemini_session()
    session.mount(GOOGLE, _Redirector(session.get_adapter("https://"), srv.server_port))
    yield srv
    session.adapters.pop(GOOGLE, None)
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def offline():
    """Point Google-bound requests at a closed port on this computer."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    session = get_shared_gemini_session()
    session.mount(GOOGLE, _Redirector(session.get_adapter("https://"), port))
    yield
    session.adapters.pop(GOOGLE, None)


@pytest.fixture
def all_logs():
    """Capture every log record, including loggers that do not propagate."""
    records: list[str] = []

    class _Collector(logging.Handler):
        def emit(self, record):
            records.append(self.format(record))

    handler = _Collector(level=logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(name)s %(message)s"))
    loggers = [logging.getLogger()] + [item for item in logging.root.manager.loggerDict.values() if isinstance(item, logging.Logger)]
    saved = [(item, item.level) for item in loggers]
    for item in loggers:
        item.addHandler(handler)
        if item.name.startswith(("urllib3", "requests")) or item is logging.getLogger():
            item.setLevel(logging.DEBUG)
    yield records
    for item, level in saved:
        item.removeHandler(handler)
        item.setLevel(level)


def _config(**changes) -> VisionProviderConfig:
    values = {"provider": "gemini", "model": "gemini-test-model", "endpoint": GOOGLE, "api_key": FAKE_KEY}
    return VisionProviderConfig(**{**values, **changes})


def _chatbot() -> SiliconPilotChatbot:
    return SiliconPilotChatbot(secrets={"GEMINI_API_KEY": FAKE_KEY, "provider": "gemini"})


def _image() -> ImageInput:
    return ImageInput("img1", "layout.png", "image/png", b"fake", 10, 10)


# --- one request, key in the header only ----------------------------------------------------

def test_key_is_sent_in_the_header_and_never_in_the_url(server):
    provider = GeminiVisionProvider(_config())
    result = provider.send_chat_turn([], QUESTION)
    assert result["status"] == "success"
    assert result["text"] == "First half second half."
    provider.test_connection()
    assert len(server.seen) == 2
    for request in server.seen:
        assert FAKE_KEY not in request["path"] and "key=" not in request["path"]
        assert FAKE_KEY.encode() not in request["body"]
        assert request["headers"].get("x-goog-api-key") == FAKE_KEY
    assert FAKE_KEY not in str(provider.session.headers)


@pytest.mark.parametrize("behaviour", [*FAILURE_STATUSES, "drop_before_reply", "drop_mid_reply", "garbage_mid_reply", "error_mid_reply", "stopped_mid_reply", "empty", "success"])
def test_one_chat_message_sends_exactly_one_request(server, behaviour):
    server.behaviour = behaviour
    for index, call in enumerate((
        lambda bot: bot.respond(QUESTION),
        lambda bot: list(bot.respond_stream(QUESTION)),
        lambda bot: bot.respond(QUESTION, attachments=[_image()]),
    ), start=1):
        bot = _chatbot()
        call(bot)
        assert len(server.seen) == index
        assert bot.last_turn_telemetry["api_call_count"] == 1
        assert bot.last_turn_telemetry["retry_count"] == 0
        assert bot.last_turn_telemetry["actual_model"] == bot.provider.model_name


@pytest.mark.parametrize("behaviour", ["slow", "stall_mid_reply"])
def test_a_timeout_sends_exactly_one_request_and_is_an_error(server, behaviour):
    server.behaviour = behaviour
    result = GeminiVisionProvider(_config()).send_chat_turn([], QUESTION, timeout=0.3)
    assert len(server.seen) == 1
    assert result["status"] == "error"


@pytest.mark.parametrize("behaviour", [*FAILURE_STATUSES, "drop_before_reply"])
def test_connection_test_sends_exactly_one_request(server, behaviour):
    server.behaviour = behaviour
    result = GeminiVisionProvider(_config()).test_connection()
    assert len(server.seen) == 1
    assert result["status"] == "failed"


def test_connection_failures_are_not_retried(offline, monkeypatch):
    attempts = []
    real_connect = socket.socket.connect
    monkeypatch.setattr(socket.socket, "connect", lambda self, address: (attempts.append(address), real_connect(self, address))[1])
    _chatbot().respond(QUESTION)
    assert len(attempts) == 1


# --- the key never appears in anything the app shows, stores or logs ------------------------

@pytest.mark.parametrize("behaviour", [*FAILURE_STATUSES, "drop_before_reply", "drop_mid_reply", "garbage_mid_reply", "error_mid_reply", "stopped_mid_reply", "empty"])
def test_failures_do_not_expose_the_key(server, all_logs, behaviour):
    server.behaviour = behaviour
    bot = _chatbot()
    result = bot.respond(QUESTION, attachments=[_image()])
    streamed = "".join(bot.respond_stream(QUESTION))
    checked = bot.test_connection()
    shown = json.dumps([str(result), result.to_dict(), streamed, bot.last_turn_telemetry, checked], default=str)
    for text in (shown, "\n".join(all_logs), repr(bot.provider.config)):
        assert FAKE_KEY not in text
        assert "server detail echo" not in text


def test_offline_failures_do_not_expose_the_key(offline, all_logs):
    bot = _chatbot()
    result = bot.respond(QUESTION, attachments=[_image()])
    streamed = "".join(bot.respond_stream(QUESTION))
    checked = bot.test_connection()
    assert result.status == "error" and checked["status"] == "failed"
    shown = json.dumps([str(result), result.to_dict(), streamed, bot.last_turn_telemetry, checked], default=str)
    assert FAKE_KEY not in shown + "\n".join(all_logs)
    assert "HTTPConnectionPool" not in shown


def test_redact_removes_known_keys_and_key_shaped_text():
    text = (
        f"value {FAKE_KEY}; url https://host/x?alt=sse&key=abc123&z=1; Authorization: Bearer tok-456; "
        "x-goog-api-key: hdr789; 'x-api-key': 'hdr790'; AIza" + "B" * 35 + "; sk-ant-" + "c" * 30
    )
    cleaned = base.redact(text, FAKE_KEY)
    for secret in (FAKE_KEY, "abc123", "tok-456", "hdr789", "hdr790", "AIza" + "B" * 35, "sk-ant-" + "c" * 30):
        assert secret not in cleaned
    assert "z=1" in cleaned
    assert base.redact(None) == ""
    assert base.redact("nothing secret here", None, "") == "nothing secret here"


# --- failures and interrupted replies are reported honestly ---------------------------------

@pytest.mark.parametrize("behaviour", ["drop_mid_reply", "garbage_mid_reply", "error_mid_reply", "stopped_mid_reply", "ends_early"])
def test_interrupted_reply_is_marked_incomplete(server, behaviour):
    server.behaviour = behaviour
    result = _chatbot().respond(QUESTION)
    assert result.status == "error"
    assert result.error
    assert result.text.startswith("First half")
    assert result.text.count("First half") == 1
    assert "Incomplete reply" in result.text


def test_failed_text_request_is_an_error_and_not_a_local_answer(offline):
    bot = _chatbot()
    result = bot.respond("What is a differential pair?")
    assert (result.source, result.status) == ("gemini", "error")
    streamed = "".join(bot.respond_stream("What is a differential pair?"))
    assert bot.last_turn_telemetry["status"] == "error"
    assert "Knowledge Engine" not in streamed + str(result)


def test_quota_message_is_kept(server):
    server.behaviour = 429
    result = _chatbot().respond(QUESTION)
    assert result.status == "quota_exhausted"
    assert "429" in result.text


# --- one shared settings loader -------------------------------------------------------------

def test_real_settings_location_is_the_project_folder():
    root = Path(__file__).resolve().parents[1]
    assert real_secrets_file_candidates()[0] == root / ".streamlit" / "secrets.toml"


def test_settings_loader_reads_the_project_file_and_survives_bad_files(tmp_path, monkeypatch, all_logs):
    good = tmp_path / "good.toml"
    good.write_text(f'GEMINI_API_KEY = "{FAKE_KEY}"\nprovider = "gemini"\n', encoding="utf-8")
    bad = tmp_path / "bad.toml"
    bad.write_text(f'GEMINI_API_KEY = "{FAKE_KEY}\n', encoding="utf-8")
    monkeypatch.setattr(vision, "_secrets_file_candidates", lambda: (tmp_path / "missing.toml", good))
    assert vision.load_provider_secrets() == {"GEMINI_API_KEY": FAKE_KEY, "provider": "gemini"}
    assert SiliconPilotChatbot().is_ai_active
    monkeypatch.setattr(vision, "_secrets_file_candidates", lambda: (bad,))
    assert vision.load_provider_secrets() == {}
    assert FAKE_KEY not in "\n".join(all_logs)


def test_every_page_uses_the_same_provider_settings(tmp_path, monkeypatch):
    secrets = tmp_path / "secrets.toml"
    secrets.write_text(f'GEMINI_API_KEY = "{FAKE_KEY}"\n', encoding="utf-8")
    monkeypatch.setattr(vision, "_secrets_file_candidates", lambda: (secrets,))
    overview = AppTest.from_string("from dashboard.pages import overview\noverview.render()", default_timeout=60).run()
    info = AppTest.from_string("from dashboard.pages import system_info\nsystem_info.render()", default_timeout=60).run()
    assert not overview.exception and not info.exception
    assert any("**Gemini:** configured" in item.value for item in overview.markdown)
    tables = [frame.value for frame in info.dataframe if "Configuration Status" in frame.value.columns]
    status = dict(zip(tables[0]["Provider"], tables[0]["Configuration Status"]))
    assert status["Google Gemini"].startswith("Configured")
    assert status["OpenAI"].startswith("Unconfigured")


# --- the real pages, driven through Streamlit's test runner ----------------------------------

def _everything_visible(app: AppTest) -> str:
    # The state object behind the test wrapper; filtered_state leaves out Streamlit internals.
    return str(app) + json.dumps(app.session_state._state.filtered_state, default=str)


def test_chat_page_failure_shows_an_error_without_the_key(offline, all_logs, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("SILICONPILOT_VISION_PROVIDER", "gemini")
    app = AppTest.from_string("from dashboard.pages import ai_assistant\nai_assistant.render()", default_timeout=60).run()
    app.chat_input[0].set_value(QUESTION).run()
    assert not app.exception
    last = app.session_state["chat_history"][-1]
    assert (last["role"], last["status"], last["source"]) == ("assistant", "error", "gemini")
    assert app.error, "the failure must be visible"
    assert any("Retry" in button.label for button in app.button)
    assert FAKE_KEY not in _everything_visible(app) + "\n".join(all_logs)


def test_diagnostics_page_failure_does_not_show_the_key(offline, all_logs, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("SILICONPILOT_VISION_PROVIDER", "gemini")
    app = AppTest.from_string("from dashboard.pages import system_info\nsystem_info.render()", default_timeout=60).run()
    app.button(key="btn_test_provider").click().run()
    assert not app.exception
    assert app.session_state["diag_provider_test_result"][1]["status"] == "failed"
    assert FAKE_KEY not in _everything_visible(app) + "\n".join(all_logs)


# --- the safety guards themselves -----------------------------------------------------------

def test_guard_blocks_the_internet(safety_violations):
    with pytest.raises(OSError):
        socket.create_connection(("192.0.2.1", 443), timeout=1)
    with pytest.raises(OSError):
        socket.getaddrinfo("generativelanguage.googleapis.com", 443)
    assert len(safety_violations) == 2
    safety_violations.clear()


def test_guard_blocks_real_secrets_and_keys(safety_violations):
    root = Path(__file__).resolve().parents[1]
    with pytest.raises(PermissionError):
        open(root / ".streamlit" / "secrets.toml", "rb")
    with pytest.raises(PermissionError):
        (root / ".streamlit" / "secrets.toml").read_text(encoding="utf-8")
    with pytest.raises(PermissionError):
        os.open(root / ".streamlit" / "secrets.toml", os.O_RDONLY)
    assert safety_violations
    safety_violations.clear()
    assert not [name for name in os.environ if name.upper().endswith("_API_KEY")]


def test_app_listens_only_on_this_computer():
    import tomllib
    root = Path(__file__).resolve().parents[1]
    settings = tomllib.loads((root / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert settings["server"]["address"] == "127.0.0.1"
