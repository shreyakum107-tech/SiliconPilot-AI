"""Phase 2: image uploads, question routing, image consent and redirect safety. No real key or network."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import threading
import time
import traceback

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.chat import SiliconPilotChatbot, is_local_conversational_turn
from src.assistant.provider_settings import ProviderSelection
from src.assistant.providers import base
from src.assistant.providers.gemini_provider import GeminiVisionProvider, is_conversational_greeting
from src.assistant.routing import is_small_talk
from src.assistant.vision import ImageInput, VisionAnalysisError, VisionProviderConfig

FAKE_KEY = "FAKE-KEY-do-not-leak-0123456789"
GEMINI = {"provider": "gemini"}  # nothing is selected by default, so these tests choose Gemini
PAGE = "from dashboard.pages import ai_assistant\nai_assistant.render()"


def _png(color: int = 0) -> bytes:
    stream = BytesIO()
    Image.new("RGB", (16, 16), (color, 0, 0)).save(stream, format="PNG")
    return stream.getvalue()


class _Calls(list):
    status = "success"


@pytest.fixture
def sent(monkeypatch):
    """Replace only the network step of the provider and record what would have been sent."""
    calls = _Calls()

    def fake_stream(self, history, user_text, attachments=(), *, telemetry_out=None, **_):
        calls.append({"text": user_text, "images": [item.filename for item in attachments], "history": list(history)})
        text = "MODEL ANSWER" if calls.status == "success" else "Gemini API Request Failed"
        telemetry_out.update({"text": text, "status": calls.status, "actual_model": self.model_name, "api_call_count": 1, "error": None})
        yield text

    monkeypatch.setattr(GeminiVisionProvider, "stream_chat_turn", fake_stream)
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    return calls


# --- question routing -----------------------------------------------------------------------

QUESTIONS = [
    "Hi, how do I size the tail device?",
    "Hello, what sets the input range of this stage?",
    "hey can you check my bias network",
    "Good morning, which topology suits 1.2 V?",
    "Thanks, now what about the second stage?",
    "Thank you. And if the load doubles?",
    "ok why does it ring",
    "okay and the tail source?",
    "Got it, how wide then?",
    "bye the way what is Cc",
    "help me choose a compensation cap",
    "What is an OTA?",
    "yes",
    "运放的增益是多少",
    "डिफरेंशियल पेयर क्या है",
    "gm/Id?",
]
SMALL_TALK = [
    "Hi", "HELLO!", "Hello there!", "Good morning", "How are you doing today?", "How\u2019s it going?", "Thanks!",
    "Thank you so much", "Perfect, thanks!", "Great, bye", "good day", "fine", "Ok, got it", "Ok, thanks", "Hi, how are you?", "Thanks, bye", "help", "What can you do?", "who are you?",
]


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_question_reaches_the_provider_once_with_its_text_unchanged(sent, question):
    bot = SiliconPilotChatbot(secrets=GEMINI)
    assert bot.respond(question).source == "gemini"
    assert "".join(bot.respond_stream(question)) == "MODEL ANSWER"
    assert [call["text"] for call in sent] == [question, question]


@pytest.mark.parametrize("message", [*SMALL_TALK, "", "  ", "👍", "?"])
def test_small_talk_stays_local(sent, message):
    bot = SiliconPilotChatbot(secrets=GEMINI)
    assert bot.respond(message).source == "local"
    list(bot.respond_stream(message))
    assert not sent


@pytest.mark.parametrize("message", [*SMALL_TALK, "👍", "???"])
def test_small_talk_gets_a_short_reply_even_after_a_technical_question(sent, message):
    history = [{"role": "user", "content": "How do I match a current mirror?"}]
    assert "Knowledge Engine" not in SiliconPilotChatbot(secrets=GEMINI).respond(message, history=history)
    assert not sent


def test_the_chat_and_the_provider_agree_on_what_small_talk_is():
    for text in QUESTIONS + SMALL_TALK:
        assert is_local_conversational_turn(text) == is_conversational_greeting(text) == is_small_talk(text)


def test_a_question_that_starts_with_a_greeting_gets_the_full_answer_length():
    provider = GeminiVisionProvider(VisionProviderConfig("gemini", "m", "https://example.invalid", FAKE_KEY))
    question = provider._prepare_payload([], "Hi, how do I size the tail device?")[0]
    greeting = provider._prepare_payload([], "Hi")[0]
    assert question["generationConfig"]["maxOutputTokens"] > greeting["generationConfig"]["maxOutputTokens"]


def test_offline_question_with_a_greeting_gets_a_knowledge_answer():
    answer = SiliconPilotChatbot(secrets={}).respond("Hi, how do I lay out a differential pair?")
    assert answer.source == "local" and "Differential Pair" in answer


def test_routing_time_stays_short_for_long_messages():
    started = time.perf_counter()
    assert not is_small_talk("ok got it all right good morning " * 5000 + "question")
    assert time.perf_counter() - started < 1


# --- no silent switch to another provider ----------------------------------------------------

@pytest.mark.parametrize("name", ["openai", "openai-compatible", "ollama", "claude"])
def test_another_selected_provider_is_never_replaced_by_gemini(sent, name):
    bot = SiliconPilotChatbot(secrets={"vision_assistant": {"provider": name}})
    image = ImageInput("i", "a.png", "image/png", _png(), 16, 16)
    for result in (bot.respond("What is an OTA?"), bot.respond("Hi", attachments=[image])):
        assert result.source == "local" and result.status == "warning"
        assert "Nothing was sent" in result
    assert "Nothing was sent" in "".join(bot.respond_stream("What is an OTA?"))
    assert bot.respond("Hi").status == "success"
    assert not bot.is_ai_active and not sent


@pytest.mark.parametrize("name", ["gemini", "Google"])
def test_gemini_is_used_when_selected(sent, name):
    assert SiliconPilotChatbot(secrets={"provider": name}).respond("What is an OTA?").source == "gemini"


def test_a_gemini_key_alone_does_not_select_gemini(sent):
    assert SiliconPilotChatbot(secrets={"provider": ""}).respond("What is an OTA?").source == "local"
    assert not sent


def test_an_image_without_a_provider_is_not_reported_as_inspected():
    image = ImageInput("i", "a.png", "image/png", _png(), 16, 16)
    result = SiliconPilotChatbot(secrets={}).respond("Check the current mirror", attachments=[image])
    assert result.status == "warning" and "not inspected" in result


# --- the real chat page ----------------------------------------------------------------------

def _page(provider: str | None = "gemini") -> AppTest:
    app = AppTest.from_string(PAGE, default_timeout=60)
    if provider:
        app.session_state["ai_selection"] = ProviderSelection(provider, "gemini-test-model")
    app.run()
    assert not app.exception
    return app


def _composer(app):
    return next(item for item in app.file_uploader if str(item.key).startswith("composer_uploader_"))


def _attach(app, *files):
    _composer(app).set_value([(name, data, "image/png") for name, data in files]).run()
    assert not app.exception


def _consent_boxes(app):
    return [box for box in app.checkbox if "I agree to send" in box.label]


def _consent(app):
    boxes = _consent_boxes(app)
    assert len(boxes) == 1
    return boxes[0]


def _button(app, text):
    return next(button for button in app.button if text in button.label)


def _force(widget):
    """Press a control although it is disabled, as a tampered browser could."""
    widget._assert_can_interact = lambda: None
    return widget


def test_an_upload_is_processed_once_and_the_uploader_is_emptied(sent):
    app = _page()
    _attach(app, ("a.png", _png(1)), ("b.png", _png(2)))
    assert [item["filename"] for item in app.session_state["staged_attachments"]] == ["a.png", "b.png"]
    nonce = app.session_state["uploader_key_nonce"]
    assert not _composer(app).value
    app.run()
    assert app.session_state["uploader_key_nonce"] == nonce, "a plain rerun must not process the upload again"
    _button(app, "Remove").click().run()
    app.run()
    assert [item["filename"] for item in app.session_state["staged_attachments"]] == ["b.png"], "a removed image must stay removed"
    assert not sent


def test_upload_problems_are_shown_and_do_not_block_good_files(sent):
    app = _page()
    _attach(app, ("bad.png", b"not an image"), *[(f"{n}.png", _png(n)) for n in range(5)])
    assert len(app.session_state["staged_attachments"]) == 4
    shown = " ".join(item.value for item in app.error)
    assert "bad.png" in shown and "Maximum of 4" in shown


def test_same_name_and_size_but_different_pixels_are_both_kept(sent):
    app = _page()
    first, second = _png(1), _png(2)
    assert len(first) == len(second)
    _attach(app, ("a.png", first))
    _attach(app, ("a.png", second), ("a.png", first))
    assert len(app.session_state["staged_attachments"]) == 2


def test_images_cannot_be_sent_without_consent(sent):
    app = _page()
    _attach(app, ("a.png", _png()))
    assert _consent(app).value is False
    assert _button(app, "Send Images").disabled and app.chat_input[0].disabled
    _force(_button(app, "Send Images")).click().run()
    _force(app.chat_input[0]).set_value("What is this?").run()
    assert not sent
    assert app.session_state["staged_attachments"], "the images are kept"


def test_the_send_step_itself_refuses_images_without_consent(sent):
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from dashboard.chat import SiliconPilotChatbot\n"
        "from src.assistant.provider_settings import ProviderSelection\n"
        "from dashboard.pages import ai_assistant as page\n"
        "page._initialise_state()\n"
        "st.session_state.staged_attachments = [{'image_id': 'i'}]\n"
        "page._submit_chat_turn('question', SiliconPilotChatbot(selection=ProviderSelection('gemini', 'm')), False)\n", default_timeout=60).run()
    assert not app.exception and not sent
    assert "Nothing was sent" in app.warning[0].value and app.session_state["staged_attachments"]


def test_images_stay_attached_while_no_provider_is_active():
    app = _page(None)
    _attach(app, ("a.png", _png()))
    assert app.chat_input[0].disabled and _button(app, "Send Images").disabled
    assert app.session_state["staged_attachments"]
    _button(app, "Remove").click().run()
    assert not app.chat_input[0].disabled


def test_two_failed_image_messages_have_separate_consent(sent):
    sent.status = "error"
    app = _page()
    for _ in range(2):
        _attach(app, ("a.png", _png()))
        _consent_boxes(app)[-1].check().run()
        app.chat_input[0].set_value("Same question").run()
    assert len(sent) == 2 and len(_consent_boxes(app)) == 2
    _consent_boxes(app)[0].check().run()
    assert [button.disabled for button in app.button if "Retry" in button.label] == [False, True]
    _button(app, "Retry").click().run()
    assert len(sent) == 3
    assert "Same question" not in [item["content"] for item in sent[-1]["history"]], "the question is sent only once"


def test_consent_covers_one_request_with_exactly_these_images(sent):
    app = _page()
    _attach(app, ("a.png", _png(1)))
    _consent(app).check().run()
    _attach(app, ("b.png", _png(2)))
    assert _consent(app).value is False, "adding an image needs new consent"
    _consent(app).check().run()
    app.chat_input[0].set_value("Compare the two").run()
    assert [call["images"] for call in sent] == [["a.png", "b.png"]]
    _attach(app, ("a.png", _png(1)), ("b.png", _png(2)))
    assert _consent(app).value is False, "the next request needs new consent"
    _force(app.chat_input[0]).set_value("Again").run()
    assert len(sent) == 1


def test_retry_with_images_needs_consent_every_time(sent):
    sent.status = "error"
    app = _page()
    _attach(app, ("a.png", _png()))
    _consent(app).check().run()
    _button(app, "Send Images").click().run()
    assert len(sent) == 1
    for expected in (2, 3):
        assert _consent(app).value is False and _button(app, "Retry").disabled
        _force(_button(app, "Retry")).click().run()
        assert len(sent) == expected - 1, "no consent, no request"
        _consent(app).check().run()
        _button(app, "Retry").click().run()
        assert len(sent) == expected
    assert sent[-1]["images"] == ["a.png"]


def test_retry_of_a_text_question_sends_one_request_without_a_consent_box(sent):
    sent.status = "error"
    app = _page()
    app.chat_input[0].set_value("What is an OTA?").run()
    assert not app.checkbox
    sent.status = "success"
    _button(app, "Retry").click().run()
    assert [call["text"] for call in sent] == ["What is an OTA?"] * 2
    assert app.session_state["chat_history"][-1]["status"] == "success"


def test_a_text_question_after_an_image_does_not_resend_the_image(sent):
    app = _page()
    _attach(app, ("a.png", _png()))
    _consent(app).check().run()
    _button(app, "Send Images").click().run()
    app.chat_input[0].set_value("And the guard ring?").run()
    assert [call["images"] for call in sent] == [["a.png"], []]


def test_page_names_an_unsupported_provider(sent, monkeypatch):
    monkeypatch.setenv("SILICONPILOT_VISION_PROVIDER", "claude")
    app = _page(None)
    assert any("not available in chat yet" in item.value for item in app.warning)
    app.chat_input[0].set_value("What is an OTA?").run()
    assert not sent
    assert "Nothing was sent" in app.session_state["chat_history"][-1]["content"]


# --- the older image-analysis helper ----------------------------------------------------------

@pytest.mark.parametrize("provider", ["gemini", "openai"])
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_image_helper_does_not_follow_redirects(provider, status):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("Location", f"http://localhost:{self.server.server_port}/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/start"
        config = VisionProviderConfig(provider, "m", url, FAKE_KEY)
        with pytest.raises(VisionAnalysisError, match=f"HTTP {status}"):
            base.post_json(url, api_key=FAKE_KEY, provider=provider, payload={}, config=config)
    finally:
        server.shutdown()
        server.server_close()
    assert seen == ["/start"]


@pytest.mark.parametrize("key", ["FAKE-KEY\nsecond-line", "FAKE-KEY-\u2026", " FAKE-KEY"])
def test_image_helper_hides_a_malformed_key(key):
    config = VisionProviderConfig("gemini", "m", "http://127.0.0.1:9", key, timeout_seconds=2)
    with pytest.raises(VisionAnalysisError) as caught:
        base.post_json("http://127.0.0.1:9", api_key=key, provider="gemini", payload={}, config=config)
    assert "FAKE-KEY" not in "".join(traceback.format_exception(caught.value))
