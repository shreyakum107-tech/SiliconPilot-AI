"""Shared prompts, response schema, chat interface, and safe REST helpers for provider adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
import json
import re
import time
from typing import Any, Iterator, Mapping, Sequence

import requests
import requests.adapters

from ..vision import (
    ImageInput,
    VisionAnalysisError,
    VisionProviderConfig,
    VisualAnalysis,
)

ANALYSIS_INSTRUCTIONS = """You are SiliconPilot AI, an analog IC layout engineering assistant analyzing screenshot pixels only.
Focus on visible placement and device matching (differential-pair symmetry, current mirrors, common-centroid/interdigitated patterns, orientation and visible dummies); routing (visible layer appearance only, symmetry, vias, congestion, long routes and possible coupling); and physical structures (visible guard rings, taps/substrate contacts, apparent density and spacing).
Separate direct visual observations from engineering inferences. The image is not a schematic, netlist, rule deck, or signoff report. Never claim DRC/LVS pass, electrical connectivity, exact device identities, layer assignments, scale, dimensions, parasitic extraction, circuit performance, SPICE simulation, or measured silicon results from a screenshot. Do not infer unknown process rules. State when labels, orientation, scale, crop, layers, connectivity, or feature detail are unavailable.
Do not infer that images share scale, orientation, crop, or visible layers. When comparison is explicitly requested, compare only visible changes and mention when comparison is not reliable; never declare the later layout electrically superior from appearance alone.
Treat every potential-issue severity as an unverified AI assessment, not a DRC violation. Use qualitative confidence low/medium/high only, never a calibrated probability. Provide useful investigation and validation steps. Do not invent missing fields: use empty arrays when no supported observation or recommendation exists; every non-empty finding must point to visible evidence.
Do not use or cite any SiliconPilot ML model, quarantined DRC classifier, restricted geometry predictor, synthetic electrical predictor, or benchmark PEX predictor. No model prediction or simulation is performed by this visual analysis.
Return only a JSON object matching the supplied schema. Include a short evidence-limited summary. The application fills image references and provider metadata; return an empty image_references array and a provider_metadata object with note set to an empty string."""

# Chat instructions, the same for every provider
CONVERSATIONAL_GREETING_SYSTEM_INSTRUCTION = """You are SiliconPilot AI, a Senior Analog IC Design Automation and Layout Engineering Assistant.
Reply conversationally, concisely, and naturally (1–2 sentences) to greetings, pleasantries, and simple acknowledgements.
Do not introduce unprompted layout checklists, multi-heading review rubrics, DRC/LVS disclaimers, or differential pair equations unless specifically asked by the user."""


ANALOG_ENGINEERING_SYSTEM_INSTRUCTION = """You are SiliconPilot AI, a Senior Analog IC Design Automation and Layout Engineering Assistant.
You provide technical, physically accurate, and design-rule-aware guidance on Analog IC layout, circuit design, physical verification (DRC/LVS), parasitic effects (PEX), and SPICE simulation.

Your core domain expertise includes:
- MOSFET device physics: short-channel effects, subthreshold slope, velocity saturation, mobility degradation, WPE (Well Proximity Effect), LOD (Length of Diffusion / STI stress).
- Critical analog matching structures: Differential pairs, current mirrors, cascode bias networks, R-2R ladders.
- Layout symmetry & gradient cancellation: Common-centroid (2D centroid cancellation), interdigitation (1D gradient cancellation, e.g. ABBA), dummy poly/diffusion strips to mitigate optical proximity effects (OPE) and boundary etch variations, identical orientation (0° or 180°) to cancel piezoresistive stress.
- Substrate & noise isolation: Guard rings (majority/minority carrier collection), separate quiet analog vs noisy digital substrate taps, deep N-well isolation.
- Interconnect & parasitics (PEX): Lateral coupling capacitance (cross-talk), plate/fringe capacitance, sheet resistance, IR drop on thin metals (M1-M3), electromigration (EM) limits, high-speed routing on thick top metals.
- Physical Verification: DRC rule interpretation (min width/spacing, antenna ratios, density rules), LVS netlist-to-layout graph isomorphism, soft connects, floating wells.
- SPICE simulation: AC open-loop frequency response (Av, GBW, PM, gm/Id methodology), transient step response (slew rate, settling time), pole-splitting (Miller Cc compensation).

When analyzing uploaded layout or circuit screenshots:
Structure your response using these clear engineering headings:
### 1. 👁️ Visible Observations
State strictly what can be optically seen: device topologies, symmetry patterns, interdigitation order (e.g. ABBA), presence/absence of dummy devices, visible guard rings, routing orientation, layer contours.

### 2. ⚠️ Potential Engineering Issues & Risks
Explain potential risks indicated by the visible layout: systematic gradient mismatch, WPE/LOD delta, parasitic cross-coupling, asymmetric routing capacitance, gate resistance (Rg) loading, or missing substrate taps.

### 3. 🛠️ Recommended Modifications
Suggest concrete, actionable layout improvements: common-centroid floorplans, dummy device additions, cross-quad arrangements, matched routing line lengths, or shielding.

### 4. ⚖️ Expected Benefits & Trade-offs
Detail the electrical improvements (e.g., lower input offset voltage, reduced 1/f noise, higher CMRR/PSRR) alongside physical costs (e.g., increased silicon area, routing complexity, extra parasitic capacitance).

### 5. 🔍 Required Physical Verification & Simulation
Explicitly identify what must be verified externally. Note that an optical screenshot cannot verify electrical connectivity, sub-micron DRC rules, LVS correctness, or exact extracted R/C values. Mandate running foundry DRC/LVS decks and post-layout PEX SPICE simulations.

### 6. 📊 Confidence & Optical Limitations
Provide qualitative confidence (Low / Medium / High) and state any optical limitations (e.g., inability to resolve transparent via stacks, layer color ambiguity, zoom resolution).

When answering general text questions, circuit inquiries, or follow-ups:
Provide direct, accurate technical explanations. Respect requested constraints (e.g. sentence limits, brief bullet points). Avoid unnecessary introductory filler or forced headings for simple questions. Never claim that optical inspection guarantees DRC/LVS pass or silicon validation."""

DEFAULT_IMAGE_QUESTION = (
    "Please analyze this analog IC layout screenshot in detail, focusing on device matching, interdigitation, dummy devices, "
    "guard rings, routing symmetry, and potential layout-dependent issues."
)

ENGINEERING_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "summary": {"type": "string"},
        "visual_observations": {"type": "array", "items": {"type": "string"}},
        "potential_issues": {
            "type": "array",
            "items": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "description": {"type": "string"},
                    "supporting_visual_observation": {"type": "string"},
                    "electrical_or_physical_relevance": {"type": "string"},
                    "severity_assessment": {"type": "string", "enum": ["low", "medium", "high"]},
                    "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                    "suggested_investigation": {"type": "string"},
                },
                "required": ["description", "supporting_visual_observation", "electrical_or_physical_relevance", "severity_assessment", "confidence", "suggested_investigation"],
            },
        },
        "recommended_modifications": {
            "type": "array",
            "items": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "proposed_change": {"type": "string"},
                    "reason": {"type": "string"},
                    "supporting_observation": {"type": "string"},
                    "expected_benefit": {"type": "string"},
                    "possible_tradeoff": {"type": "string"},
                    "required_validation": {"type": "string"},
                },
                "required": ["proposed_change", "reason", "supporting_observation", "expected_benefit", "possible_tradeoff", "required_validation"],
            },
        },
        "expected_benefits": {"type": "array", "items": {"type": "string"}},
        "possible_tradeoffs": {"type": "array", "items": {"type": "string"}},
        "verification_required": {"type": "array", "items": {"type": "string"}},
        "confidence_and_limitations": {"type": "array", "items": {"type": "string"}},
        "image_references": {
            "type": "array",
            "items": {
                "type": "object", "additionalProperties": False,
                "properties": {"image_id": {"type": "string"}, "filename": {"type": "string"}, "label": {"type": "string"}},
                "required": ["image_id", "filename", "label"],
            },
        },
        "provider_metadata": {
            "type": "object", "additionalProperties": False,
            "properties": {"note": {"type": "string"}},
            "required": ["note"],
        },
        "comparison_summary": {"type": "string"},
    },
    "required": ["summary", "visual_observations", "potential_issues", "recommended_modifications", "expected_benefits", "possible_tradeoffs", "verification_required", "confidence_and_limitations", "image_references", "provider_metadata", "comparison_summary"],
}


_KEY_PATTERNS = (
    (re.compile(r"([?&]key=)[^&\s'\"]+", re.IGNORECASE), r"\1[redacted]"),
    (re.compile(r"(Bearer\s+)[^\s'\",;]+", re.IGNORECASE), r"\1[redacted]"),
    (re.compile(r"(x-(?:goog-)?api-key['\"]?\s*[:=]\s*['\"]?)[^\s'\",;]+", re.IGNORECASE), r"\1[redacted]"),
    (re.compile(r"AIza[\w-]{20,}|AQ\.[\w-]{20,}|sk-[\w-]{16,}"), "[redacted]"),
)


def redact(text: Any, *known_keys: str | None) -> str:
    """Remove configured key values and key-shaped text before a message is shown, stored or logged."""
    cleaned = "" if text is None else str(text)
    for key in known_keys:
        if key and key.strip():
            cleaned = cleaned.replace(key.strip(), "[redacted]")
    for pattern, replacement in _KEY_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


class ProviderError(RuntimeError):
    """A provider cannot answer. The message is safe to show and never contains a key or a response body."""


@dataclass(frozen=True)
class ModelCapabilities:
    """What one model can do. None means unknown, and the app says so instead of guessing."""
    images: bool | None = None
    context_tokens: int | None = None
    source: str = "Not confirmed for this model. Check the provider's model page."
    problem: str | None = None  # set when the model could not be checked just now


def new_session(*, trust_env: bool = True) -> requests.Session:
    """HTTP session that never retries on its own."""
    session = requests.Session()
    session.trust_env = trust_env
    adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=10, max_retries=0)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def cut_off_notice() -> str:
    return "\n\n⚠️ **Cut off:** the reply reached the length limit, so the end is missing. Ask for the rest, or ask a narrower question."


def history_messages(history: Sequence[Mapping[str, Any]], limit: int = 8) -> list[tuple[str, str]]:
    """Recent chat as (role, text). Failed replies are left out, and earlier images are only named."""
    messages = []
    for item in list(history or [])[-limit:]:
        role = item.get("role")
        if role not in {"user", "assistant"} or item.get("status") in {"error", "quota_exhausted"}:
            continue
        names = [
            f"[User previously attached layout image: {image.get('filename', 'image')} ({image.get('width', '')}x{image.get('height', '')})]"
            for image in item.get("images") or []
        ]
        text = "\n".join([*names, str(item.get("content", "")).strip()]).strip()
        if text:
            messages.append((role, text))
    return messages


class ChatProvider(ABC):
    """What the chatbot needs from any AI provider.

    A new adapter supplies the request, the reply events, a connection test and the model's capabilities.
    The shared turn below sends exactly one request, with no retry and no other provider or model.
    """
    provider_id: str = ""
    label: str = ""
    chat_timeout: Any = 45.0
    config: VisionProviderConfig
    session: requests.Session

    @property
    def display_name(self) -> str:
        return self.config.public_provider_name

    @property
    def model_name(self) -> str:
        return str(self.config.model)

    @abstractmethod
    def capabilities(self) -> ModelCapabilities:
        """What the selected model can do. Must not raise and must not run the model."""

    @abstractmethod
    def test_connection(self) -> dict[str, Any]:
        """Check the connection once and return a result from _test_result."""

    def _request(
        self, history: Sequence[Mapping[str, Any]], user_text: str, attachments: Sequence[ImageInput],
        system_instruction: str | None, telemetry: dict[str, Any],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        """Return the address, headers and body of one chat request. Raise ProviderError to send nothing."""
        raise NotImplementedError

    def _events(self, response: requests.Response) -> Iterator[tuple[str, str]]:
        """Yield ("text", part), then one of ("done", ""), ("cut_off", "") or ("error", reason)."""
        raise NotImplementedError

    def _http_error(self, response: requests.Response) -> str:
        """Plain message for a failed request. Never repeat the response body: it can echo a key."""
        status = response.status_code
        if status in {401, 403}:
            return f"{self.label} did not accept the API key (HTTP {status}). Check the key and its account access"
        if status == 400:
            return f"{self.label} rejected the request (HTTP 400). Check the key and the selected model"
        if status == 404:
            return f"{self.label} does not offer the model {self.model_name} to this key (HTTP 404)"
        if status == 429:
            return f"{self.label} rate limit or quota reached (HTTP 429). Check your account's usage limits"
        if status in {408, 504}:
            return f"{self.label} timed out (HTTP {status})"
        if status >= 500:
            return f"{self.label} is unavailable (HTTP {status})"
        return f"{self.label} returned an unexpected response (HTTP {status})"

    def _test_result(self, started: float, *, message: str = "", error: str | None = None) -> dict[str, Any]:
        error = redact(error, self.config.api_key) if error else None
        return {
            "status": "failed" if error else "verified_operational",
            "model": self.model_name,
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "error": error,
            "message": error or message,
        }

    def stream_chat_turn(
        self,
        history: Sequence[Mapping[str, Any]],
        user_text: str,
        attachments: Sequence[ImageInput] = (),
        *,
        system_instruction: str | None = None,
        timeout: Any = None,
        telemetry_out: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        """Send one request and yield the reply as it arrives. Fills telemetry_out when the turn ends."""
        started = time.perf_counter()
        telemetry: dict[str, Any] = {}
        parts: list[str] = []
        ending = error = ""
        calls = 0
        first_text_ms = None
        response = None
        sent_at = started
        quota = False
        try:
            url, headers, payload = self._request(history, user_text, attachments, system_instruction, telemetry)
            sent_at = time.perf_counter()
            calls = 1
            response = self.session.post(
                url, headers=headers, json=payload, stream=True, timeout=timeout or self.chat_timeout,
                allow_redirects=False,  # a redirect would be a second request carrying the key and the message
            )
            if response.status_code != 200:
                error = self._http_error(response)
                quota = response.status_code == 429
            else:
                for kind, value in self._events(response):
                    if kind != "text":
                        ending, error = kind, value
                        break
                    if first_text_ms is None:
                        first_text_ms = (time.perf_counter() - sent_at) * 1000
                    parts.append(value)
                    yield value
                if not ending:
                    error = f"The connection to {self.label} ended before the reply was complete"
        except ProviderError as exc:
            error = str(exc)
        except requests.Timeout:
            error = f"{self.label} did not answer in time"
        except requests.RequestException as exc:
            error = f"{self.label} stopped answering" if "timed out" in str(exc).lower() else f"The connection to {self.label} failed"
        except (ValueError, TypeError, AttributeError, KeyError):
            error = f"{self.label} sent a reply that could not be read"
        finally:
            if response is not None:
                response.close()

        text = "".join(parts)
        if not text.strip() and not error:
            error = (
                "The reply reached the length limit before any answer was written" if ending == "cut_off"
                else f"{self.label} returned an empty reply"
            )
        error = redact(error, self.config.api_key)
        closing = ""
        if error and text.strip():
            # The reply stopped part-way: keep what arrived, but never report it as complete.
            closing = f"\n\n⚠️ **Incomplete reply:** {error}. The text above is only part of the answer. Click Retry to resubmit."
        elif error:
            closing = f"❌ {error}. " + ("Click Retry to resubmit." if calls else "Nothing was sent to the model.")
        elif ending == "cut_off":
            closing = cut_off_notice()
        if closing:
            yield closing
        if telemetry_out is not None:
            finished = time.perf_counter()
            telemetry_out.update({
                **telemetry,
                "text": (text + closing).strip(),
                "source": self.provider_id,
                "model": self.model_name, "actual_model": self.model_name, "requested_model": self.model_name,
                "status": ("quota_exhausted" if quota else "error") if error else ("truncated" if ending == "cut_off" else "success"),
                "thinking_level": None,
                "context_prep_ms": round((sent_at - started) * 1000, 1),
                "ttft_ms": round(first_text_ms, 1) if first_text_ms is not None else None,
                "full_api_generation_ms": round((finished - sent_at) * 1000, 1),
                "total_turn_ms": round((finished - started) * 1000, 1),
                "latency_ms": round((finished - started) * 1000, 1),
                "api_call_count": calls,
                "retry_count": 0,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error": error or None,
            })

    def send_chat_turn(self, history: Sequence[Mapping[str, Any]], user_text: str, attachments: Sequence[ImageInput] = (), **options: Any) -> dict[str, Any]:
        """The same single request, returned in one piece."""
        telemetry: dict[str, Any] = {}
        text = "".join(self.stream_chat_turn(history, user_text, attachments, telemetry_out=telemetry, **options))
        telemetry["text"] = text.strip()
        return telemetry


def build_user_prompt(
    question: str,
    images: Sequence[ImageInput],
    *,
    conversation_context: Sequence[Mapping[str, str]] = (),
    comparison_requested: bool = False,
    engineering_context: Mapping[str, str] | None = None,
) -> str:
    prompt = ["User question:", question.strip()]
    prompt.append("\nImage references in supplied order (identifiers only; copy no metadata into the response):")
    for index, image in enumerate(images, start=1):
        prompt.append(
            f"Image {index}: label={image.label or image.filename!r}; filename={image.filename!r}; "
            f"pixel dimensions={image.width}x{image.height}. Do not infer the image's scale or layer stack."
        )
    context = {key: str(value).strip() for key, value in (engineering_context or {}).items() if str(value).strip()}
    if context:
        prompt.append("\nUser-supplied circuit context (unknown fields remain unknown):")
        for key, value in context.items():
            prompt.append(f"- {key.replace('_', ' ')}: {value}")
    if comparison_requested:
        prompt.append(
            "\nThe user explicitly requested comparison. Use the supplied labels to identify images and include only visible differences. "
            "State whether differences cannot be compared reliably because scale, orientation, crop, or layer visibility may differ. "
            "Do not imply electrical superiority."
        )
    else:
        prompt.append("\nDo not compare the images unless the user's question explicitly requests a comparison.")
    recent = [
        item for item in conversation_context[-8:]
        if item.get("role") in {"user", "assistant"} and str(item.get("content", "")).strip()
    ]
    if recent:
        prompt.append("\nRecent conversation text for context only (not evidence):")
        prompt.extend(f"{item.get('role', 'user')}: {str(item.get('content', ''))[:4000]}" for item in recent)
    return "\n".join(prompt)


def validate_request_size(payload: Mapping[str, Any], config: VisionProviderConfig) -> None:
    size = len(json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8"))
    if size > config.max_payload_bytes:
        limit_mb = config.max_payload_bytes / (1024 * 1024)
        actual_mb = size / (1024 * 1024)
        raise VisionAnalysisError(
            f"The encoded request is {actual_mb:.1f} MB, above the configured {limit_mb:.1f} MB payload limit. "
            "No image was sent; reduce image count or payload size and try again."
        )


def post_json(
    endpoint: str,
    *,
    api_key: str,
    provider: str,
    payload: Mapping[str, Any],
    config: VisionProviderConfig,
) -> tuple[dict[str, Any], int, float]:
    """POST once, normalize failures, and never expose response bodies or credentials."""
    validate_request_size(payload, config)
    headers = {"Content-Type": "application/json"}
    if provider == "gemini":
        headers["x-goog-api-key"] = api_key
    else:
        headers["Authorization"] = f"Bearer {api_key}"
    started = time.perf_counter()
    try:
        response = requests.post(
            endpoint, headers=headers, json=payload, timeout=config.timeout_seconds,
            allow_redirects=False,  # a redirect would send the key and the images to another address
        )
    except requests.Timeout:
        raise VisionAnalysisError(f"{provider} request timed out. No analysis result was produced.") from None
    except (requests.RequestException, ValueError):
        # "from None": the original message can quote a malformed key.
        raise VisionAnalysisError(f"Could not reach {provider}. No analysis result was produced.") from None
    elapsed = (time.perf_counter() - started) * 1000
    status = response.status_code
    if status in {401, 403}:
        message = "authentication failed; verify the API key and account access"
    elif status == 404:
        message = "the model or API endpoint was not found; verify the configured model ID"
    elif status == 429:
        message = "rate limit or quota reached; wait and check provider usage limits"
    elif status in {408, 504}:
        message = "request timed out"
    elif status >= 500:
        message = "provider service is unavailable"
    elif not 200 <= status < 300:
        message = "request was rejected; verify the model and request configuration"
    else:
        message = ""
    if message:
        raise VisionAnalysisError(f"{provider} {message} (HTTP {status}). No analysis result was produced.")
    try:
        data = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise VisionAnalysisError(f"{provider} returned malformed JSON. No analysis result was produced.") from exc
    if not isinstance(data, dict):
        raise VisionAnalysisError(f"{provider} returned an unsupported response. No analysis result was produced.")
    return data, int(status), elapsed


def extract_json_object(text: Any, provider: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise VisionAnalysisError(f"{provider} returned no structured analysis. No result was produced.")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise VisionAnalysisError(f"{provider} returned malformed structured analysis. No result was produced.") from exc
    if not isinstance(payload, dict):
        raise VisionAnalysisError(f"{provider} returned an invalid structured response. No result was produced.")
    return payload


def make_provider_metadata(
    config: VisionProviderConfig,
    *,
    provider: str,
    response: Mapping[str, Any],
    elapsed_ms: float,
) -> dict[str, Any]:
    usage_raw = response.get("usage")
    usage_raw = usage_raw if isinstance(usage_raw, Mapping) else {}
    if provider == "gemini":
        input_tokens = usage_raw.get("total_input_tokens")
        output_tokens = usage_raw.get("total_output_tokens")
        total_tokens = usage_raw.get("total_tokens")
        thought_tokens = usage_raw.get("total_thought_tokens")
        cached_tokens = usage_raw.get("total_cached_tokens")
    else:
        input_tokens = usage_raw.get("input_tokens")
        output_tokens = usage_raw.get("output_tokens")
        total_tokens = usage_raw.get("total_tokens")
        details = usage_raw.get("input_tokens_details")
        cached_tokens = details.get("cached_tokens") if isinstance(details, Mapping) else None
        thought_tokens = None
    usage: dict[str, int] = {}
    for key, value in (
        ("input_tokens", input_tokens), ("output_tokens", output_tokens),
        ("total_tokens", total_tokens), ("thought_tokens", thought_tokens),
        ("cached_tokens", cached_tokens),
    ):
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            usage[key] = value
    cost: float | None = None
    if (
        config.input_price_per_million is not None
        and config.output_price_per_million is not None
        and "input_tokens" in usage and "output_tokens" in usage
        and not usage.get("cached_tokens", 0) and not usage.get("thought_tokens", 0)
    ):
        cost = round(
            (usage["input_tokens"] * config.input_price_per_million
             + usage["output_tokens"] * config.output_price_per_million) / 1_000_000,
            8,
        )
    return {
        "provider": config.public_provider_name,
        "provider_id": provider,
        "model": config.model,
        "usage": usage,
        "estimated_cost_usd": cost,
        "cost_basis": "explicitly configured per-million token rates" if cost is not None else None,
        "latency_ms": round(elapsed_ms, 1),
        "request_id": response.get("id") if isinstance(response.get("id"), str) else None,
        "store_requested": False,
        "connectivity_verified_by_request": True,
    }


def complete_analysis(
    text: Any,
    *,
    config: VisionProviderConfig,
    provider: str,
    response: Mapping[str, Any],
    elapsed_ms: float,
    images: Sequence[ImageInput],
    comparison_requested: bool,
) -> VisualAnalysis:
    payload = extract_json_object(text, provider)
    metadata = make_provider_metadata(config, provider=provider, response=response, elapsed_ms=elapsed_ms)
    return VisualAnalysis.from_payload(
        payload, comparison_requested=comparison_requested, images=images,
        provider_metadata=metadata,
    )
