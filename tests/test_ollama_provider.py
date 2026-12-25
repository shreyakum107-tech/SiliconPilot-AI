"""Ollama chat against a small stand-in server on this computer. No real model runs in these tests."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import socket
import threading

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.chat import SiliconPilotChatbot
from src.assistant.provider_settings import ProviderSelection
from src.assistant.providers import ollama_provider
from src.assistant.providers.base import ProviderError
from src.assistant.providers.ollama_provider import OllamaProvider, installed_models, local_address
from src.assistant.vision import ImageInput, resolve_provider_config

TEXT_MODEL, IMAGE_MODEL = "text-model:7b", "image-model:4b"
QUESTION = "Why does this mirror need a cascode?"
MODELS = {
    TEXT_MODEL: {"capabilities": ["completion", "tools"], "model_info": {"qwen2.context_length": 32768}},
    IMAGE_MODEL: {"capabilities": ["completion", "vision"], "model_info": {"qwen3vl.context_length": 4096}},
    "embedder:latest": {"capabilities": ["embedding"], "model_info": {}},
    "big:cloud": {"capabilities": ["completion", "vision"], "model_info": {}},
    "renamed:latest": {"capabilities": ["completion"], "remote_host": "https://ollama.com", "model_info": {}},
    "old:latest": {"model_info": {}},
}


def _line(text="", **extra) -> bytes:
    return json.dumps({"message": {"role": "assistant", "content": text}, "done": False, **extra}).encode() + b"\n"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _reply(self, status, data: bytes, **headers):
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.server.seen.append((self.path, None))
        rows = [{"name": name, "size": 4_700_000_000, **({"remote_host": "x"} if "remote_host" in info else {})} for name, info in MODELS.items()]
        self._reply(200, json.dumps({"models": rows}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, body))
        if self.path == "/api/show":
            info = MODELS.get(body["model"])
            return self._reply(200, json.dumps(info).encode()) if info else self._reply(404, b'{"error":"model not found"}')
        reply = self.server.reply
        if isinstance(reply, tuple):
            return self._reply(*reply)
        return self._reply(200, reply)


@pytest.fixture
def ollama(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    server.seen = []
    server.reply = _line("Higher ") + _line("output resistance.") + _line(done=True, done_reason="stop")
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    monkeypatch.setenv("SILICONPILOT_OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def stopped(monkeypatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv("SILICONPILOT_OLLAMA_URL", f"http://127.0.0.1:{port}")


def _bot(model=TEXT_MODEL) -> SiliconPilotChatbot:
    return SiliconPilotChatbot(secrets={}, selection=ProviderSelection("ollama", model))


def _chats(server) -> list[dict]:
    return [body for path, body in server.seen if path == "/api/chat"]


def _image(mime="image/png", fmt="PNG") -> ImageInput:
    stream = BytesIO()
    Image.new("RGB", (16, 16)).save(stream, format=fmt)
    return ImageInput("i", "a." + fmt.lower(), mime, stream.getvalue(), 16, 16)


def test_a_question_is_answered_by_one_local_request_without_a_key(ollama):
    bot = _bot()
    parts = list(bot.respond_stream(QUESTION))
    assert parts == ["Higher ", "output resistance."]
    telemetry = bot.last_turn_telemetry
    assert (telemetry["source"], telemetry["status"], telemetry["api_call_count"], telemetry["retry_count"]) == ("ollama", "success", 1, 0)
    (body,) = _chats(ollama)
    assert body["model"] == TEXT_MODEL and body["messages"][-1] == {"role": "user", "content": QUESTION}
    assert body["truncate"] is False and body["shift"] is False
    assert body["options"]["num_ctx"] == 8192
    assert "Never claim that optical inspection guarantees DRC/LVS pass" in body["messages"][0]["content"]


def test_the_reply_is_passed_on_while_it_is_still_arriving(ollama):
    stream = _bot().respond_stream(QUESTION)
    assert next(stream) == "Higher "
    stream.close()
    assert len(_chats(ollama)) == 1


def test_small_talk_does_not_contact_ollama(ollama):
    assert _bot().respond("Thanks!").source == "local"
    assert not ollama.seen


def test_an_uninstalled_model_is_reported_and_never_downloaded(ollama):
    result = _bot("missing:1b").respond(QUESTION)
    assert result.status == "error" and "not installed" in result and "never downloads" in result
    assert result.api_call_count == 0
    assert {path for path, _ in ollama.seen} == {"/api/show"}


@pytest.mark.parametrize("model", ["big:cloud", "renamed:latest"])
def test_models_on_ollama_cloud_are_refused(ollama, model):
    bot = _bot(model)
    result = bot.respond(QUESTION)
    assert result.status == "error" and "cloud servers" in result
    assert bot.test_connection()["status"] == "failed"
    assert not _chats(ollama)


def test_cloud_models_are_marked_in_the_installed_list(ollama):
    marked = {item.name for item in installed_models(resolve_provider_config(provider="ollama").endpoint) if item.runs_in_cloud}
    assert marked == {"big:cloud", "renamed:latest"}


def test_a_model_that_cannot_chat_is_refused(ollama):
    assert "cannot chat" in _bot("embedder:latest").respond(QUESTION)
    assert not _chats(ollama)


@pytest.mark.parametrize("model", [TEXT_MODEL, "old:latest"])
def test_images_are_refused_unless_the_model_reports_image_support(ollama, model):
    bot = _bot(model)
    assert bot.provider.capabilities().images is False
    result = bot.respond("What is this?", attachments=[_image()])
    assert result.status == "error" and "images were not sent" in result
    assert not _chats(ollama)


@pytest.mark.parametrize("mime,fmt", [("image/png", "PNG"), ("image/webp", "WEBP")])
def test_an_image_model_receives_the_image(ollama, mime, fmt):
    import base64
    bot = _bot(IMAGE_MODEL)
    assert bot.provider.capabilities().images is True
    assert bot.respond("What is this?", attachments=[_image(mime, fmt)]).status == "success"
    (body,) = _chats(ollama)
    data = base64.b64decode(body["messages"][-1]["images"][0])
    assert Image.open(BytesIO(data)).format == "PNG"
    assert body["options"]["num_ctx"] == 4096, "never above the model's own limit"


def test_capabilities_come_from_ollama(ollama):
    abilities = _bot().provider.capabilities()
    assert abilities.context_tokens == 8192 and "32,768" in abilities.source


def test_old_messages_are_dropped_openly_when_the_context_is_full(ollama):
    history = [{"role": "user", "content": f"{n} " + "x" * 9000} for n in range(4)]
    bot = _bot()
    bot.respond(QUESTION, history=history)
    sent = _chats(ollama)[0]["messages"][1:-1]
    assert 0 < len(sent) < 4 and sent[-1]["content"].startswith("3 ")
    assert f"{4 - len(sent)} earlier message(s) were left out" in bot.last_turn_telemetry["notice"]


def test_netlists_are_not_underestimated():
    # Prompt sizes measured with qwen2.5-coder:7b, including about 30 tokens of chat template.
    table = "\n".join(f"| M{i} | {i * 1.37:.4f} | {i * 2.1e-6:.3e} |" for i in range(90))
    netlist = "\n".join(f"M{i} out{i} in{i} vss vss nmos W={i * 1.5}u L=0.18u m=2" for i in range(70))
    assert ollama_provider._estimate_tokens(table) >= 2278
    assert ollama_provider._estimate_tokens(netlist) >= 2304


def test_failed_replies_are_not_sent_as_context(ollama):
    history = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "❌ failed", "status": "error"}]
    _bot().respond(QUESTION, history=history)
    assert "failed" not in json.dumps(_chats(ollama)[0]["messages"][1:], ensure_ascii=False)


@pytest.mark.parametrize("reply,status,expected", [
    (_line("Half") + _line(done=True, done_reason="length"), "truncated", "Cut off"),
    (_line(done=True, done_reason="length"), "error", "length limit before any answer"),
    (_line(done=True, done_reason="stop"), "error", "empty reply"),
    (_line("Half"), "error", "Incomplete reply"),
    (_line("Half") + b'{"error":"secret detail: out of memory"}\n', "error", "not enough free memory"),
    (_line("Half") + b"{broken\n", "error", "could not be read"),
    ((400, b'{"error":"the input length exceeds the context length"}'), "error", "too long for this model"),
    ((404, b'{"error":"model not found"}'), "error", "not installed"),
    ((500, b'{"error":"secret detail"}'), "error", "reported an error"),
    ((500, b"secret detail"), "error", "HTTP 500"),
])
def test_problems_are_reported_honestly_after_one_request(ollama, reply, status, expected):
    ollama.reply = reply
    result = _bot().respond(QUESTION)
    assert result.status == status and expected in result
    assert "secret detail" not in result
    assert len(_chats(ollama)) == 1


@pytest.mark.parametrize("path", ["/api/chat", "/api/show"])
def test_redirects_are_not_followed(ollama, path):
    original = _Handler._reply
    try:
        _Handler._reply = lambda self, status, data, **h: original(self, 302 if self.path == path else status, data, **({"Location": "/elsewhere"} if self.path == path else {}))
        assert _bot().respond(QUESTION).status == "error"
    finally:
        _Handler._reply = original
    assert "/elsewhere" not in {path for path, _ in ollama.seen}


def test_ollama_not_running_is_explained(stopped):
    bot = _bot()
    result = bot.respond(QUESTION)
    assert result.status == "error" and "Start the Ollama app" in result and result.api_call_count == 0
    assert "Knowledge Engine" not in result, "no local answer in its place"
    assert bot.test_connection()["status"] == "failed"
    abilities = bot.provider.capabilities()
    assert abilities.images is None and "Start the Ollama app" in abilities.problem


def test_connection_test_does_not_run_the_model(ollama):
    result = _bot().test_connection()
    assert result["status"] == "verified_operational" and "was not run" in result["message"]
    assert not _chats(ollama)


@pytest.mark.parametrize("url", [
    "http://192.168.1.5:11434", "http://example.com:11434", "http://0.0.0.0:11434", "https://ollama.com", "file:///c:/x",
    "http://127.0.0.1.example.com", "http://user:pw@127.0.0.1:11434", "http://127.0.0.1@example.com", "http://127.0.0.1:99999", "",
])
def test_an_address_on_another_computer_is_refused(monkeypatch, url):
    with pytest.raises(ProviderError):
        local_address(url)
    if url:
        monkeypatch.setenv("SILICONPILOT_OLLAMA_URL", url)
        bot = _bot()
        assert not bot.is_ai_active and "Nothing was sent" in bot.respond(QUESTION)


def test_local_addresses_are_accepted():
    assert local_address("http://localhost") == "http://127.0.0.1:11434"
    assert local_address("http://[::1]:5000/") == "http://[::1]:5000"


def test_a_proxy_never_carries_local_messages(ollama, monkeypatch):
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    assert ollama_provider._SESSION.trust_env is False
    assert _bot().respond(QUESTION).status == "success"


def test_a_missing_model_choice_sends_nothing():
    bot = SiliconPilotChatbot(secrets={"provider": "ollama"})
    assert "No Ollama model is chosen" in bot.respond(QUESTION)


# --- the real page ---------------------------------------------------------------------------

def _run(app):
    app.run()
    assert not app.exception
    return app


def test_choose_ollama_and_chat_on_the_page(ollama):
    app = _run(AppTest.from_string("from dashboard.pages import ai_assistant\nai_assistant.render()", default_timeout=60))
    assert not ollama.seen, "nothing is contacted before Ollama is picked"
    app.selectbox(key="provider_choice").select("ollama")
    _run(app)
    box = app.selectbox(key="provider_model_ollama")
    assert box.value is None and not any("cloud" in option or "renamed" in option for option in box.options)
    box.select(TEXT_MODEL)
    _run(app)
    shown = " ".join(item.value for item in [*app.markdown, *app.caption])
    assert "images: no, text only" in shown and "ollama pull" in shown
    assert app.session_state["ai_selection"].provider is None, "still nothing selected"
    app.button(key="provider_use").click()
    _run(app)
    assert any("Runs on this computer" in item.value for item in app.success)
    app.chat_input[0].set_value(QUESTION)
    _run(app)
    last = app.session_state["chat_history"][-1]
    assert (last["content"], last["source"], last["status"]) == ("Higher output resistance.", "ollama", "success")
    assert len(_chats(ollama)) == 1


def test_a_text_only_model_blocks_attached_images_on_the_page(ollama):
    app = AppTest.from_string("from dashboard.pages import ai_assistant\nai_assistant.render()", default_timeout=60)
    app.session_state["ai_selection"] = ProviderSelection("ollama", TEXT_MODEL)
    _run(app)
    next(item for item in app.file_uploader if str(item.key).startswith("composer_uploader_")).set_value([("a.png", _image().data, "image/png")])
    _run(app)
    assert any("cannot read images" in item.value for item in app.warning)
    assert not app.checkbox and app.chat_input[0].disabled
    assert not _chats(ollama)
