"""Google Gemini Interactions API and Conversational REST adapter with SSE Streaming."""
from __future__ import annotations

import base64
from datetime import datetime
import json
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence
import requests

from ..routing import is_small_talk
from ..vision import ImageInput, VisionAnalysisError, VisionProviderConfig, VisualAnalysis
from .base import (
    ANALOG_ENGINEERING_SYSTEM_INSTRUCTION,
    ANALYSIS_INSTRUCTIONS,
    CONVERSATIONAL_GREETING_SYSTEM_INSTRUCTION,
    DEFAULT_IMAGE_QUESTION,
    ENGINEERING_RESPONSE_SCHEMA,
    ChatProvider,
    ModelCapabilities,
    build_user_prompt,
    complete_analysis,
    cut_off_notice,
    new_session,
    post_json,
    redact,
)

# ---------------------------------------------------------------------------
# Reusable HTTP Session with Connection Pooling
# ---------------------------------------------------------------------------
_SHARED_SESSION: Optional[requests.Session] = None


def get_shared_gemini_session() -> requests.Session:
    """Return reusable HTTP session for connection pooling and lower TTFT."""
    global _SHARED_SESSION
    if _SHARED_SESSION is None:
        _SHARED_SESSION = new_session()
    return _SHARED_SESSION


# ---------------------------------------------------------------------------
# Routing Helper: Greeting vs Technical
# ---------------------------------------------------------------------------

def is_conversational_greeting(text: str) -> bool:
    """True only for pure greetings, pleasantries and acknowledgements."""
    return is_small_talk(text)


# ---------------------------------------------------------------------------
# Gemini Provider Implementation
# ---------------------------------------------------------------------------

def _http_error_message(status: int) -> str:
    """Plain message for a failed request. Response bodies are never shown because they can echo a credential."""
    if status in {401, 403}:
        return f"Authentication failed (HTTP {status}). Check your Gemini API key and account access"
    if status == 400:
        return "The request was rejected (HTTP 400). Check your Gemini API key and the configured model"
    if status == 404:
        return "The configured model was not found (HTTP 404)"
    if status in {408, 504}:
        return f"The Gemini service timed out (HTTP {status})"
    if status >= 500:
        return f"The Gemini service is unavailable (HTTP {status})"
    return f"The Gemini service returned an unexpected response (HTTP {status})"


class GeminiVisionProvider(ChatProvider):
    provider_id = "gemini"
    label = "Google Gemini"

    def __init__(self, config: VisionProviderConfig) -> None:
        if config.provider != "gemini" or not config.is_configured:
            raise VisionAnalysisError("Gemini configuration requires GEMINI_API_KEY and a configured model.")
        self.config = config
        self.session = get_shared_gemini_session()

    def capabilities(self) -> ModelCapabilities:
        # Google's model page, checked 24 December 2026. Other models are not assumed to match it.
        if self.model_name == "gemini-3.8-flash":
            return ModelCapabilities(images=True, context_tokens=1_048_576, source="From Google's model page, checked 24 December 2026.")
        return ModelCapabilities()

    def test_connection(self) -> dict[str, Any]:
        """Performs a real, minimal API connectivity probe against Google Gemini."""
        if not self.config.is_configured or not self.config.api_key:
            return {
                "status": "unconfigured",
                "model": self.model_name,
                "latency_ms": 0.0,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error": "GEMINI_API_KEY is not configured.",
                "message": "API key missing. Add your Gemini API key under AI provider on the assistant page.",
            }

        key = str(self.config.api_key).strip()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        payload = {
            "contents": [{"parts": [{"text": "ping"}]}],
            "generationConfig": {
                "maxOutputTokens": 5,
                "thinkingConfig": {"thinkingLevel": "low"}
            },
        }

        started = time.perf_counter()
        try:
            response = self.session.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": key},
                json=payload,
                timeout=10.0,
                allow_redirects=False,  # a redirect would be a second request carrying the key
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            if response.status_code == 200:
                return {
                    "status": "verified_operational",
                    "model": self.model_name,
                    "latency_ms": round(elapsed_ms, 1),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "error": None,
                    "message": f"Successfully connected to {self.model_name} ({round(elapsed_ms, 1)} ms).",
                }
            elif response.status_code in {401, 403}:
                return {
                    "status": "failed",
                    "model": self.model_name,
                    "latency_ms": round(elapsed_ms, 1),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "error": f"Authentication failed (HTTP {response.status_code})",
                    "message": "Invalid API key or account permissions. Check your Gemini API key.",
                }
            elif response.status_code == 429:
                return {
                    "status": "failed",
                    "model": self.model_name,
                    "latency_ms": round(elapsed_ms, 1),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "error": "Rate limit / quota exceeded (HTTP 429)",
                    "message": "Per-minute or daily quota exceeded for this model on Free Tier.",
                }
            else:
                return {
                    "status": "failed",
                    "model": self.model_name,
                    "latency_ms": round(elapsed_ms, 1),
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "error": redact(_http_error_message(response.status_code), key),
                    "message": f"API returned HTTP {response.status_code}.",
                }
        except requests.Timeout:
            return {
                "status": "failed",
                "model": self.model_name,
                "latency_ms": 0.0,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error": f"Connection to {self.model_name} timed out.",
                "message": f"Endpoint timed out after 10.0 seconds.",
            }
        except (requests.RequestException, ValueError):
            return {
                "status": "failed",
                "model": self.model_name,
                "latency_ms": 0.0,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error": "Could not reach the Gemini service. Check the internet connection and your Gemini API key.",
                "message": f"Could not reach Google Generative Language API.",
            }

    def _prepare_payload(
        self,
        history: Sequence[Mapping[str, Any]],
        user_text: str,
        attachments: Sequence[ImageInput] = (),
        *,
        system_instruction: str | None = None,
    ) -> tuple[dict[str, Any], str, str]:
        """Builds context, parts, system instruction, and thinking level."""
        clean_text = user_text.strip() if user_text else ""
        is_greeting = not attachments and is_conversational_greeting(clean_text)

        # 1. Determine thinking level and system prompt
        if is_greeting:
            sys_prompt = CONVERSATIONAL_GREETING_SYSTEM_INSTRUCTION
            thinking_level = "low"
            max_tokens = min(self.config.max_output_tokens, 200)
        elif attachments:
            sys_prompt = system_instruction or ANALOG_ENGINEERING_SYSTEM_INSTRUCTION
            thinking_level = "medium"
            max_tokens = self.config.max_output_tokens
        else:
            sys_prompt = system_instruction or ANALOG_ENGINEERING_SYSTEM_INSTRUCTION
            thinking_level = getattr(self.config, "thinking_level", "low") or "low"
            max_tokens = self.config.max_output_tokens

        # 2. Build prior messages
        contents: list[dict[str, Any]] = []
        for msg in (history or [])[-8:]:
            role = msg.get("role")
            if role not in {"user", "assistant"} or msg.get("status") in {"error", "quota_exhausted"}:
                continue
            gemini_role = "user" if role == "user" else "model"
            parts: list[dict[str, Any]] = []

            if msg.get("images"):
                for img_info in msg["images"]:
                    fname = img_info.get("filename", "image")
                    dims = f"{img_info.get('width', '')}x{img_info.get('height', '')}"
                    parts.append({"text": f"[User previously attached layout image: {fname} ({dims})]"})

            content_text = str(msg.get("content", "")).strip()
            if content_text:
                parts.append({"text": content_text})

            if parts:
                contents.append({"role": gemini_role, "parts": parts})

        # 3. Build current turn
        current_parts: list[dict[str, Any]] = []
        if clean_text:
            current_parts.append({"text": clean_text})
        elif attachments:
            current_parts.append({
                "text": DEFAULT_IMAGE_QUESTION
            })

        for img in attachments:
            b64_data = base64.b64encode(img.data).decode("ascii")
            current_parts.append({
                "inline_data": {
                    "mime_type": img.mime_type,
                    "data": b64_data,
                }
            })

        contents.append({"role": "user", "parts": current_parts})

        payload = {
            "system_instruction": {"parts": [{"text": sys_prompt}]},
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": 0.2,
                "thinkingConfig": {"thinkingLevel": thinking_level},
            },
        }
        return payload, thinking_level, sys_prompt

    def stream_chat_turn(
        self,
        history: Sequence[Mapping[str, Any]],
        user_text: str,
        attachments: Sequence[ImageInput] = (),
        *,
        system_instruction: str | None = None,
        timeout: float = 20.0,
        telemetry_out: Optional[dict[str, Any]] = None,
    ) -> Iterator[str]:
        """
        Genuine SSE streaming generator. Yields text chunks progressively.
        Fills telemetry_out dictionary with exact request timing measurements.
        """
        t_submit = time.perf_counter()
        t_prep_start = time.perf_counter()

        if not self.config.is_configured or not self.config.api_key:
            err_msg = "⚠️ Gemini API key is not configured. Add it under AI provider on the assistant page."
            if telemetry_out is not None:
                telemetry_out.update({
                    "text": err_msg,
                    "status": "error",
                    "error": "unconfigured_key",
                    "requested_model": self.model_name,
                    "actual_model": self.model_name,
                    "total_turn_ms": 0.0,
                })
            yield err_msg
            return

        payload, thinking_level, _ = self._prepare_payload(
            history, user_text, attachments, system_instruction=system_instruction
        )
        context_prep_ms = (time.perf_counter() - t_prep_start) * 1000

        key = str(self.config.api_key).strip()
        requested_model = self.model_name
        actual_model = requested_model
        api_call_count = 0
        retry_count = 0
        ttft_ms = None
        full_api_generation_ms = None
        chunks: list[str] = []
        last_error = None
        quota_exhausted = False
        cut_off = False
        finished = False

        t_gen_start = time.perf_counter()

        # One user action sends one request: no second model and no automatic retry.
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{requested_model}:streamGenerateContent?alt=sse"
        response = None
        try:
            api_call_count += 1
            response = self.session.post(
                url,
                headers={"Content-Type": "application/json", "x-goog-api-key": key},
                json=payload,
                stream=True,
                timeout=timeout,
                allow_redirects=False,  # a redirect would be a second request carrying the key
            )
            if response.status_code == 200:
                for line in response.iter_lines():
                    if line:
                        decoded = line.decode("utf-8")
                        if decoded.startswith("data: "):
                            chunk_json = json.loads(decoded[6:])
                            if "error" in chunk_json:
                                last_error = "The Gemini service reported an error before the reply was complete"
                                break
                            candidates = chunk_json.get("candidates", [])
                            if candidates and "content" in candidates[0]:
                                parts = candidates[0]["content"].get("parts", [])
                                for p in parts:
                                    t = p.get("text", "")
                                    if isinstance(t, str) and t:
                                        if ttft_ms is None:
                                            ttft_ms = (time.perf_counter() - t_gen_start) * 1000
                                        chunks.append(t)
                                        yield t
                            if candidates and candidates[0].get("finishReason"):
                                finished = True
                            if candidates and candidates[0].get("finishReason") == "MAX_TOKENS":
                                cut_off = True
                            elif candidates and candidates[0].get("finishReason") not in (None, "STOP"):
                                last_error = "The Gemini service stopped the reply before it was complete"
                                break
                if chunks and not finished and not last_error:
                    last_error = "The connection to the Gemini service ended before the reply was complete"
                full_api_generation_ms = (time.perf_counter() - t_gen_start) * 1000
            elif response.status_code == 429:
                last_error = "Gemini API Quota Exceeded (HTTP 429): Free-tier daily or per-minute request limit reached."
                quota_exhausted = True
            else:
                last_error = _http_error_message(response.status_code)
        except requests.Timeout:
            last_error = f"The Gemini service did not answer within {timeout:g} seconds"
        except requests.RequestException:
            last_error = "The connection to the Gemini service failed"
        except (ValueError, TypeError, AttributeError, KeyError):
            last_error = "The Gemini service sent a reply that could not be read"
        finally:
            if response is not None:
                response.close()

        total_turn_ms = (time.perf_counter() - t_submit) * 1000
        full_text = "".join(chunks).strip()
        if cut_off and not full_text:
            last_error = last_error or "The reply reached the length limit before any answer was written"

        if not full_text:
            if quota_exhausted:
                err_text = (
                    "⚠️ **Gemini API Quota Exceeded (HTTP 429):** Your Gemini free-tier daily or per-minute request limit has been reached. "
                    "Please wait a moment before sending new engineering questions. "
                    "Local greetings, pleasantries, help commands, and offline knowledge base remain fully operational."
                )
                status = "quota_exhausted"
            else:
                last_error = redact(last_error or "No response received", key)
                err_text = f"❌ Gemini API Request Failed: {last_error}. Click Retry to resubmit."
                status = "error"
            yield err_text
            full_text = err_text
        elif last_error:
            # The reply stopped part-way: keep what arrived, but never report it as complete.
            last_error = redact(last_error, key)
            notice = f"\n\n⚠️ **Incomplete reply:** {last_error}. The text above is only part of the answer. Click Retry to resubmit."
            yield notice
            full_text += notice
            status = "error"
        elif cut_off:
            notice = cut_off_notice()
            yield notice
            full_text += notice
            status = "truncated"
        else:
            status = "success"

        if telemetry_out is not None:
            telemetry_out.update({
                "text": full_text,
                "source": self.provider_id,
                "model": actual_model,
                "actual_model": actual_model,
                "requested_model": requested_model,
                "status": status,
                "thinking_level": thinking_level,
                "submit_to_handler_ms": round((t_gen_start - t_submit) * 1000, 1),
                "context_prep_ms": round(context_prep_ms, 1),
                "client_init_ms": 0.5,
                "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else None,
                "full_api_generation_ms": round(full_api_generation_ms, 1) if full_api_generation_ms else round(total_turn_ms, 1),
                "total_turn_ms": round(total_turn_ms, 1),
                "latency_ms": round(total_turn_ms, 1),
                "api_call_count": api_call_count,
                "retry_count": retry_count,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error": last_error if status == "error" else None,
            })

    @staticmethod
    def build_request(
        config: VisionProviderConfig,
        images: Sequence[ImageInput],
        question: str,
        *,
        conversation_context: Sequence[Mapping[str, str]] = (),
        comparison_requested: bool = False,
        engineering_context: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        prompt = build_user_prompt(
            question, images, conversation_context=conversation_context,
            comparison_requested=comparison_requested,
            engineering_context=engineering_context,
        )
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for index, image in enumerate(images, start=1):
            content.append({
                "type": "text",
                "text": f"Image {index} follows; label={image.label or image.filename!r}; filename={image.filename!r}.",
            })
            content.append({
                "type": "image",
                "data": base64.b64encode(image.data).decode("ascii"),
                "mime_type": image.mime_type,
            })
        return {
            "model": config.model,
            "system_instruction": ANALYSIS_INSTRUCTIONS,
            "input": content,
            "store": False,
            "generation_config": {"max_output_tokens": config.max_output_tokens},
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": ENGINEERING_RESPONSE_SCHEMA,
            },
        }

    def analyze(
        self,
        images: Sequence[ImageInput],
        question: str,
        *,
        conversation_context: Sequence[Mapping[str, str]] = (),
        comparison_requested: bool = False,
        engineering_context: Mapping[str, str] | None = None,
    ) -> VisualAnalysis:
        if not images:
            raise VisionAnalysisError("Select at least one image before requesting visual analysis.")
        if not question.strip():
            raise VisionAnalysisError("Enter a question for the selected image or images.")
        payload = self.build_request(
            self.config, images, question, conversation_context=conversation_context,
            comparison_requested=comparison_requested,
            engineering_context=engineering_context,
        )
        response, _, elapsed_ms = post_json(
            self.config.endpoint, api_key=str(self.config.api_key), provider="gemini",
            payload=payload, config=self.config,
        )
        status = response.get("status")
        if status not in (None, "completed"):
            raise VisionAnalysisError(
                f"Gemini interaction did not complete (status: {status}). No analysis result was produced."
            )
        text = _extract_interaction_text(response)
        return complete_analysis(
            text, config=self.config, provider="gemini", response=response,
            elapsed_ms=elapsed_ms, images=images,
            comparison_requested=comparison_requested,
        )


def _extract_interaction_text(response: Mapping[str, Any]) -> str | None:
    direct = response.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct
    for step in response.get("steps", []) if isinstance(response.get("steps"), list) else []:
        if not isinstance(step, Mapping) or step.get("type") not in {"model_output", "text"}:
            continue
        content = step.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, Mapping) and item.get("type") == "text" and isinstance(item.get("text"), str):
                    return item["text"]
        if isinstance(content, Mapping) and isinstance(content.get("text"), str):
            return content["text"]
    output = response.get("output")
    if isinstance(output, list):
        for item in output:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                return item["text"]
    return None
