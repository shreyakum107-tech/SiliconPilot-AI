"""OpenAI Responses API REST adapter for chat and image analysis."""
from __future__ import annotations

import base64
import json
import time
from typing import Any, Iterator, Mapping, Sequence
from urllib.parse import quote

import requests

from ..vision import ImageInput, VisionAnalysisError, VisionProviderConfig, VisualAnalysis
from .base import (
    ANALOG_ENGINEERING_SYSTEM_INSTRUCTION,
    ANALYSIS_INSTRUCTIONS,
    DEFAULT_IMAGE_QUESTION,
    ENGINEERING_RESPONSE_SCHEMA,
    ChatProvider,
    ModelCapabilities,
    build_user_prompt,
    complete_analysis,
    history_messages,
    new_session,
    post_json,
)

_SESSION = new_session()


class OpenAIVisionProvider(ChatProvider):
    provider_id = "openai"
    label = "OpenAI"

    def __init__(self, config: VisionProviderConfig) -> None:
        if config.provider != "openai" or not config.is_configured:
            raise VisionAnalysisError("OpenAI configuration requires OPENAI_API_KEY and a configured model.")
        self.config = config
        self.session = _SESSION
        self.chat_timeout = config.timeout_seconds

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {str(self.config.api_key).strip()}"}

    def capabilities(self) -> ModelCapabilities:
        # OpenAI's model page, checked 24 December 2026. Other models are not assumed to match it.
        if self.model_name == "gpt-6-astra":
            return ModelCapabilities(images=True, context_tokens=1_050_000, source="From OpenAI's model page, checked 24 December 2026.")
        return ModelCapabilities()

    def test_connection(self) -> dict[str, Any]:
        """Look up the model with the user's key. The model is not run."""
        started = time.perf_counter()
        url = self.config.endpoint.rsplit("/", 1)[0] + "/models/" + quote(self.model_name, safe=":")
        try:
            response = self.session.get(url, headers=self._headers(), timeout=10.0, allow_redirects=False)
        except (requests.RequestException, ValueError):
            return self._test_result(started, error="Could not reach OpenAI. Check the internet connection and the API key")
        if response.status_code != 200:
            return self._test_result(started, error=self._http_error(response))
        return self._test_result(started, message=f"OpenAI accepted the key and offers {self.model_name}. The model was not run.")

    def _request(
        self, history: Sequence[Mapping[str, Any]], user_text: str, attachments: Sequence[ImageInput],
        system_instruction: str | None, telemetry: dict[str, Any],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        content: list[dict[str, Any]] = [{"type": "input_text", "text": user_text.strip() or DEFAULT_IMAGE_QUESTION}]
        for image in attachments:
            encoded = base64.b64encode(image.data).decode("ascii")
            content.append({
                "type": "input_image", "image_url": f"data:{image.mime_type};base64,{encoded}", "detail": self.config.image_detail,
            })
        return self.config.endpoint, self._headers(), {
            "model": self.model_name,
            "instructions": system_instruction or ANALOG_ENGINEERING_SYSTEM_INSTRUCTION,
            "input": [
                *({"role": role, "content": text} for role, text in history_messages(history)),
                {"role": "user", "content": content},
            ],
            "max_output_tokens": self.config.max_output_tokens,
            "store": False,
            "stream": True,
        }

    def _events(self, response: requests.Response) -> Iterator[tuple[str, str]]:
        for line in response.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            kind = event.get("type")
            if kind in {"response.output_text.delta", "response.refusal.delta"}:
                if event.get("delta"):
                    yield "text", str(event["delta"])
            elif kind == "response.completed":
                yield "done", ""
                return
            elif kind == "response.incomplete":
                reason = ((event.get("response") or {}).get("incomplete_details") or {}).get("reason")
                yield ("cut_off", "") if reason == "max_output_tokens" else ("error", "OpenAI stopped the reply before it was complete")
                return
            elif kind in {"response.failed", "error"}:
                yield "error", "OpenAI reported an error before the reply was complete"
                return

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
        content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        for index, image in enumerate(images, start=1):
            content.append({
                "type": "input_text",
                "text": f"Image {index} follows; label={image.label or image.filename!r}; filename={image.filename!r}.",
            })
            encoded = base64.b64encode(image.data).decode("ascii")
            content.append({
                "type": "input_image",
                "image_url": f"data:{image.mime_type};base64,{encoded}",
                "detail": config.image_detail,
            })
        return {
            "model": config.model,
            "instructions": ANALYSIS_INSTRUCTIONS,
            "input": [{"role": "user", "content": content}],
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "siliconpilot_layout_analysis",
                    "strict": True,
                    "schema": ENGINEERING_RESPONSE_SCHEMA,
                }
            },
            "max_output_tokens": config.max_output_tokens,
            "store": False,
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
            self.config.endpoint, api_key=str(self.config.api_key), provider="openai",
            payload=payload, config=self.config,
        )
        if response.get("status") == "incomplete":
            raise VisionAnalysisError("OpenAI returned an incomplete response. No analysis result was produced.")
        text = _extract_responses_text(response)
        return complete_analysis(
            text, config=self.config, provider="openai", response=response,
            elapsed_ms=elapsed_ms, images=images,
            comparison_requested=comparison_requested,
        )


def _extract_responses_text(response: Mapping[str, Any]) -> str | None:
    direct = response.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct
    output = response.get("output")
    if not isinstance(output, list):
        return None
    for item in output:
        if not isinstance(item, Mapping) or item.get("type") != "message":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, Mapping):
                continue
            if part.get("type") == "refusal":
                raise VisionAnalysisError("OpenAI declined the image-analysis request. No analysis result was produced.")
            if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                return part["text"]
    return None
