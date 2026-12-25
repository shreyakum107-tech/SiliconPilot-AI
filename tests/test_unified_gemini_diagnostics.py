"""Unit tests for the unified Gemini conversational assistant, diagnostics telemetry, streaming, and isolation."""
from __future__ import annotations

from base64 import b64encode
from io import BytesIO
import json
from unittest.mock import MagicMock, patch
import uuid

import pytest
from PIL import Image

from dashboard.chat import (
    ChatTurnResult,
    SiliconPilotChatbot,
    is_local_conversational_turn,
)
from src.assistant.providers.gemini_provider import (
    GeminiVisionProvider,
    is_conversational_greeting,
    CONVERSATIONAL_GREETING_SYSTEM_INSTRUCTION,
    ANALOG_ENGINEERING_SYSTEM_INSTRUCTION,
)
from src.assistant.vision import (
    ImageInput,
    SUPPORTED_FORMATS,
    SUPPORTED_SUFFIXES,
    VisionProviderConfig,
    validate_uploaded_image,
    DEFAULT_GEMINI_MODEL,
    resolve_provider_config,
)
from dashboard.pages.system_info import (
    _detect_gpu,
    get_system_diagnostics,
)
from src.models.model_policy import ModelTrustPolicy


def _make_image_bytes(fmt: str = "PNG") -> bytes:
    stream = BytesIO()
    Image.new("RGB", (32, 32), color=(50, 100, 150)).save(stream, format=fmt)
    return stream.getvalue()


class _MockUpload:
    def __init__(self, name: str, data: bytes, mime_type: str = ""):
        self.name = name
        self._data = data
        self.type = mime_type

    def getvalue(self) -> bytes:
        return self._data


def test_webp_format_support_and_normalization():
    assert "WEBP" in SUPPORTED_FORMATS
    assert "image/webp" in SUPPORTED_FORMATS.values()
    assert ".webp" in SUPPORTED_SUFFIXES

    webp_bytes = _make_image_bytes("WEBP")
    upload = _MockUpload("layout_snapshot.webp", webp_bytes, "image/webp")
    image_input = validate_uploaded_image(upload)
    assert image_input.mime_type == "image/webp"
    assert image_input.filename == "layout_snapshot.webp"
    assert image_input.width == 32
    assert image_input.height == 32


def test_authoritative_model_configuration():
    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash"
    cfg_default = resolve_provider_config(environ={"GEMINI_API_KEY": "test"}, provider="gemini")
    assert cfg_default.model == "gemini-3.5-flash"
    assert cfg_default.thinking_level == "low"

    cfg_custom = resolve_provider_config(
        environ={"GEMINI_API_KEY": "test", "SILICONPILOT_GEMINI_MODEL": "gemini-3-flash-preview", "SILICONPILOT_GEMINI_THINKING_LEVEL": "medium"},
        provider="gemini"
    )
    assert cfg_custom.model == "gemini-3-flash-preview"
    assert cfg_custom.thinking_level == "medium"


def test_greeting_versus_technical_routing():
    # Pure conversational greetings and acknowledgements
    assert is_conversational_greeting("Hi") is True
    assert is_conversational_greeting("Hello there!") is True
    assert is_conversational_greeting("Good morning") is True
    assert is_conversational_greeting("How are you doing today?") is True
    assert is_conversational_greeting("Thanks") is True
    assert is_conversational_greeting("Ok, got it") is True

    # Critical requirement: Short technical questions MUST NOT be classified as greetings
    assert is_conversational_greeting("What is an OTA?") is False
    assert is_conversational_greeting("Explain CMRR") is False
    assert is_conversational_greeting("Why dummy poly?") is False
    assert is_conversational_greeting("MOSFET triode vs saturation") is False
    assert is_conversational_greeting("Explain the operation of an analog differential pair in exactly 3 sentences.") is False
    assert is_conversational_greeting("differential pair matching") is False


def test_gemini_provider_test_connection_unconfigured():
    config = VisionProviderConfig(
        provider="gemini",
        model="gemini-3.5-flash",
        endpoint="https://generativelanguage.googleapis.com",
        api_key=None,
    )
    with pytest.raises(Exception) as exc_info:
        GeminiVisionProvider(config)
    assert "Gemini configuration requires GEMINI_API_KEY" in str(exc_info.value)


def test_gemini_provider_test_connection_success():
    config = VisionProviderConfig(
        provider="gemini",
        model="gemini-3.5-flash",
        endpoint="https://generativelanguage.googleapis.com",
        api_key="test-key",
    )
    provider = GeminiVisionProvider(config)

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "PONG"}]
                }
            }
        ]
    }

    with patch.object(provider.session, "post", return_value=fake_resp):
        res = provider.test_connection()
        assert res["status"] == "verified_operational"
        assert res["model"] == "gemini-3.5-flash"
        assert res["latency_ms"] is not None
        assert res["error"] is None
        assert "Successfully connected" in res["message"]


def test_streaming_and_complete_response_preservation():
    config = VisionProviderConfig(
        provider="gemini",
        model="gemini-3.5-flash",
        endpoint="https://generativelanguage.googleapis.com",
        api_key="test-key",
    )
    provider = GeminiVisionProvider(config)

    sse_lines = [
        b'data: {"candidates": [{"content": {"parts": [{"text": "Hello "}]}}]}',
        b'data: {"candidates": [{"content": {"parts": [{"text": "from "}]}}]}',
        b'data: {"candidates": [{"content": {"parts": [{"text": "SiliconPilot!"}]}, "finishReason": "STOP"}]}',
    ]

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.iter_lines.return_value = sse_lines

    telemetry = {}
    with patch.object(provider.session, "post", return_value=fake_resp):
        chunks = list(provider.stream_chat_turn(
            history=[],
            user_text="Hi",
            attachments=[],
            telemetry_out=telemetry,
        ))

        assert chunks == ["Hello ", "from ", "SiliconPilot!"]
        assert "".join(chunks) == "Hello from SiliconPilot!"
        assert telemetry["actual_model"] == "gemini-3.5-flash"
        assert telemetry["status"] == "success"
        assert telemetry["ttft_ms"] is not None
        assert telemetry["total_turn_ms"] is not None
        assert telemetry["api_call_count"] == 1
        assert telemetry["retry_count"] == 0


def test_gemini_provider_503_sends_one_request_and_no_second_model():
    config = VisionProviderConfig(
        provider="gemini",
        model="gemini-3.5-flash",
        endpoint="https://generativelanguage.googleapis.com",
        api_key="test-key",
    )
    provider = GeminiVisionProvider(config)

    fail_503 = MagicMock()
    fail_503.status_code = 503
    fail_503.text = "Model overloaded"

    with patch.object(provider.session, "post", return_value=fail_503) as mock_post:
        res = provider.send_chat_turn(
            history=[],
            user_text="What is an OTA?",
            attachments=[],
        )
        assert mock_post.call_count == 1
        assert res["status"] == "error"
        assert "HTTP 503" in res["text"]
        assert "Model overloaded" not in res["text"]
        assert res["actual_model"] == "gemini-3.5-flash"
        assert res["api_call_count"] == 1
        assert res["retry_count"] == 0


def test_chat_turn_result_is_string_compatible():
    res = ChatTurnResult(
        "Response text",
        model="gemini-3.5-flash",
        source="gemini",
        status="success",
        latency_ms=120,
        ttft_ms=45.2,
        actual_model="gemini-3.5-flash",
        requested_model="gemini-3.5-flash",
        thinking_level="low",
    )
    assert isinstance(res, str)
    assert res == "Response text"
    assert "Response" in res
    assert res.startswith("Response")
    assert res.model == "gemini-3.5-flash"
    assert res.source == "gemini"
    assert res.status == "success"
    assert res.latency_ms == 120
    assert res.ttft_ms == 45.2
    assert res.error is None


def test_chatbot_responds_with_local_kb_when_no_credentials():
    with patch.dict("os.environ", {}, clear=True):
        chatbot = SiliconPilotChatbot(secrets={})
        ans = chatbot.respond("What is the common-centroid layout rule?")
        assert isinstance(ans, ChatTurnResult)
        assert ans.source in {"local", "offline_knowledge_base"}
        assert len(ans) > 0


def test_system_diagnostics_passive_telemetry():
    diagnostics = get_system_diagnostics()
    assert "python_version" in diagnostics
    assert "platform" in diagnostics
    assert "cpu_logical_cores" in diagnostics
    assert "total_ram_gb" in diagnostics
    assert diagnostics["total_ram_gb"] > 0

    gpu = _detect_gpu()
    assert "name" in gpu
    assert "driver" in gpu


def test_model_trust_classifications_remain_unchanged():
    policy = ModelTrustPolicy()

    lvc = policy.get_status("layout_verification_classifier")
    assert lvc["trust_label"] == "quarantined"
    assert lvc["permitted_uses"] == []

    iclr = policy.get_status("iclr_layout_geometry_predictor")
    assert iclr["trust_label"] == "restricted"

    oepp = policy.get_status("osiris_electrical_performance_predictor")
    assert oepp["trust_label"] == "exploratory"

    oapp = policy.get_status("osiris_area_pex_predictor")
    assert oapp["trust_label"] == "exploratory"


def test_greetings_produce_zero_provider_calls():
    """Verify that greetings, pleasantries, and acknowledgements produce exactly 0 Gemini calls."""
    chatbot = SiliconPilotChatbot(secrets={})
    fake_provider = MagicMock()
    chatbot.provider = fake_provider

    greeting_queries = ["Hi", "HI", "Good morning", "Thanks", "thank you", "Ok, got it", "help"]
    for q in greeting_queries:
        # Non-streaming
        res = chatbot.respond(q)
        assert res.source == "local"
        assert res.model == "SiliconPilot Assistant (Local)"
        assert chatbot.last_turn_telemetry["api_call_count"] == 0
        fake_provider.send_chat_turn.assert_not_called()
        fake_provider.stream_chat_turn.assert_not_called()

        # Streaming
        stream_chunks = list(chatbot.respond_stream(q))
        assert len(stream_chunks) > 0
        assert chatbot.last_turn_telemetry["api_call_count"] == 0
        fake_provider.send_chat_turn.assert_not_called()
        fake_provider.stream_chat_turn.assert_not_called()


def test_technical_queries_and_images_invoke_gemini():
    """Verify that actual reasoning and multimodal layout queries invoke Gemini."""
    chatbot = SiliconPilotChatbot(secrets={})
    fake_provider = MagicMock()
    fake_provider.provider_id = "gemini"
    fake_provider.model_name = "gemini-3.5-flash"
    fake_provider.send_chat_turn.return_value = {
        "text": "Gemini response",
        "model": "gemini-3.5-flash",
        "actual_model": "gemini-3.5-flash",
        "status": "success",
        "latency_ms": 100.0,
        "api_call_count": 1,
        "retry_count": 0,
    }
    fake_provider.stream_chat_turn.return_value = iter(["Gemini ", "streamed ", "response"])
    chatbot.provider = fake_provider

    # Technical query 1: MOSFET triode vs saturation
    res1 = chatbot.respond("Explain MOSFET triode versus saturation")
    assert fake_provider.send_chat_turn.called
    assert res1.source == "gemini"
    fake_provider.send_chat_turn.reset_mock()

    # Technical query 2: Differential pair
    res2 = chatbot.respond("What is a differential pair?")
    assert fake_provider.send_chat_turn.called
    fake_provider.send_chat_turn.reset_mock()

    # Multimodal query: image attached
    img = ImageInput("img1", "layout.png", "image/png", b"fake", 100, 100)
    res3 = chatbot.respond("Hi", attachments=[img])
    assert fake_provider.send_chat_turn.called
    assert fake_provider.send_chat_turn.call_args[1]["attachments"] == [img]


def test_http_429_quota_exhausted_stops_immediately_without_retry():
    """Verify HTTP 429 stops immediately without retrying or fallback loops."""
    config = VisionProviderConfig(
        provider="gemini",
        model="gemini-3.5-flash",
        endpoint="https://generativelanguage.googleapis.com",
        api_key="test-key",
    )
    provider = GeminiVisionProvider(config)

    fail_429 = MagicMock()
    fail_429.status_code = 429
    fail_429.text = "RESOURCE_EXHAUSTED"

    with patch.object(provider.session, "post", return_value=fail_429) as mock_post:
        res = provider.send_chat_turn(
            history=[],
            user_text="Explain OTA topology",
            attachments=[],
        )
        assert res["status"] == "quota_exhausted"
        assert "Quota Exceeded" in res["text"] or "429" in res["text"]
        assert res["api_call_count"] == 1
        assert res["retry_count"] == 0
        # CRITICAL: exactly 1 call was made to session.post (no retry loop on 429!)
        assert mock_post.call_count == 1


def test_local_greetings_work_even_when_gemini_quota_exhausted():
    """Verify local greetings, acknowledgements, and help remain fully functional if quota is exhausted."""
    chatbot = SiliconPilotChatbot(secrets={})
    failing_provider = MagicMock()
    failing_provider.send_chat_turn.side_effect = Exception("Quota Exhausted HTTP 429")
    chatbot.provider = failing_provider

    # Greeting should succeed without ever calling failing_provider
    res = chatbot.respond("Hi")
    assert res.source == "local"
    assert "Hey" in res or "Hello" in res
    assert chatbot.last_turn_telemetry["api_call_count"] == 0
    failing_provider.send_chat_turn.assert_not_called()
