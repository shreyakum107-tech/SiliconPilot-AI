"""
AI Engineering Assistant Page — SiliconPilot AI
Unified Conversational Assistant that uses the AI provider the user selects,
persistent chat history, in-composer image attachments, and read-only EDA artifact inspection.
"""
from __future__ import annotations

import base64
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from PIL import Image
import streamlit as st

from dashboard.chat import SiliconPilotChatbot
from dashboard.components.header import render_header
from dashboard.components.provider_panel import current_selection, render_provider_panel
from src.assistant.providers.base import DEFAULT_IMAGE_QUESTION
from src.assistant.providers.provider_factory import CHAT_PROVIDERS
from src.assistant.vision import (
    DEFAULT_MAX_IMAGES,
    ImageInput,
    ImageValidationError,
    VisionAnalysisError,
    VisionAnalysisService,
    VisionProviderConfig,
    VisualAnalysis,
    clear_image_selection,
    load_provider_secrets,
    remove_image_from_selection,
    resolve_configured_provider_configs,
    resolve_provider_config,
    validate_uploaded_image,
)
from src.eda.inspection import (
    ArtifactInspectionError,
    inspect_artifact,
)

MAX_UPLOAD_MB = 10
COMPARISON_REQUEST = re.compile(r"\b(compare|comparison|difference|differences|versus|vs\.?)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Backward-Compatible Helper Functions (Preserved for Unit Test Contracts)
# ---------------------------------------------------------------------------

def is_comparison_request(query: str) -> bool:
    return bool(COMPARISON_REQUEST.search(query or ""))


def artifact_report_key(filename: str, data: bytes, artifact_kind: str) -> str:
    digest = hashlib.sha256(data).hexdigest()
    return f"{artifact_kind}:{filename}:{digest}"


def image_request_consent_key(
    provider: str,
    model: str,
    question: str,
    image_ids: list[str],
    image_labels: dict[str, str],
    engineering_context: dict[str, str],
    compare_mode: bool,
    nonce: int,
) -> str:
    payload = json.dumps({
        "provider": provider, "model": model, "question": question,
        "image_ids": image_ids, "image_labels": image_labels,
        "engineering_context": engineering_context, "compare_mode": compare_mode,
        "nonce": nonce,
    }, sort_keys=True, ensure_ascii=False)
    return f"assistant_consent_{provider}_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def image_request_is_authorized(
    explicit_submit: bool,
    image_ids: list[str],
    provider_ids: list[str],
    consented_provider_ids: set[str],
) -> bool:
    return bool(
        explicit_submit and image_ids and provider_ids
        and set(provider_ids).issubset(consented_provider_ids)
    )


def provider_findings_context(provider_results: dict[str, dict[str, Any]]) -> str:
    sections = ["Unverified AI visual findings from the prior image request:"]
    for provider_id, result in provider_results.items():
        analysis = result.get("analysis")
        if analysis is None:
            if result.get("error"):
                sections.append(f"{provider_id} ({result.get('status', 'unknown')}): {result['error']}")
            continue
        sections.append(f"{provider_id} ({result.get('model') or 'model unavailable'}): {analysis.summary}")
        sections.extend(f"Visible observation: {value}" for value in analysis.visual_observations[:4])
        sections.extend(
            f"Potential issue: {issue.description} (qualitative confidence {issue.confidence})"
            for issue in analysis.potential_issues[:3]
        )
        sections.extend(
            f"Recommendation: {item.proposed_change}; validate with: {item.required_validation}"
            for item in analysis.recommended_modifications[:3]
        )
    sections.append("These are image-based hypotheses, not DRC/LVS, connectivity, measurement, or signoff evidence.")
    return "\n".join(sections)


def compare_provider_findings(results: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    completed = {name: item["analysis"] for name, item in results.items() if item.get("analysis") is not None}
    if len(completed) < 2:
        return {"agreements": [], "provider_specific": []}
    observation_sets = {
        name: {value.strip().casefold(): value for value in analysis.visual_observations}
        for name, analysis in completed.items()
    }
    common = set.intersection(*(set(values) for values in observation_sets.values()))
    agreements = [observation_sets[next(iter(observation_sets))][key] for key in sorted(common)]
    provider_specific = []
    for name, analysis in completed.items():
        for value in analysis.visual_observations:
            if value.strip().casefold() not in common:
                provider_specific.append(f"{name}: {value}")
        for item in analysis.recommended_modifications:
            provider_specific.append(f"{name} recommendation: {item.proposed_change}")
    return {"agreements": agreements, "provider_specific": provider_specific}


def build_analysis_report(
    question: str,
    images: list[ImageInput],
    provider_results: dict[str, dict[str, Any]],
    *,
    comparison: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "images": [
            {"image_id": image.image_id, "filename": image.filename, "label": image.label,
             "width": image.width, "height": image.height, "mime_type": image.mime_type}
            for image in images
        ],
        "provider_results": {
            provider: {
                "model": item.get("model"), "status": item.get("status"), "error": item.get("error"),
                "analysis": asdict(item["analysis"]) if item.get("analysis") is not None else None,
            }
            for provider, item in provider_results.items()
        },
        "provider_comparison": comparison,
        "limitations": [
            "A screenshot cannot establish DRC/LVS, connectivity, exact dimensions, parasitic extraction, electrical behavior, or measured silicon results.",
            "Provider findings are AI-generated visual assessments and are not calibrated engineering verification.",
        ],
    }


def analysis_report_markdown(report: dict[str, Any]) -> str:
    lines = ["# SiliconPilot AI image analysis", "", f"- Created (UTC): `{report['created_at_utc']}`", f"- Question: {report['question']}", "", "## Images"]
    lines.extend(f"- `{item['label'] or item['filename']}` — `{item['filename']}` ({item['width']} × {item['height']} px)" for item in report["images"])
    for provider, item in report["provider_results"].items():
        lines.extend(["", f"## {provider}: {item.get('model') or 'model unavailable'}", f"Status: {item.get('status', 'unknown')}"])
        if item.get("error"):
            lines.append(f"Error: {item['error']}")
        analysis = item.get("analysis")
        if analysis:
            lines.append(analysis.get("summary", "Summary unavailable."))
            lines.append("### Visual observations")
            lines.extend(f"- {value}" for value in analysis.get("visual_observations", []))
            lines.append("### Potential issues")
            lines.extend(f"- {issue['description']} (qualitative confidence: {issue['confidence']}; unverified AI assessment)" for issue in analysis.get("potential_issues", []))
            lines.append("### Recommendations")
            lines.extend(f"- {value['proposed_change']} — validate: {value['required_validation']}" for value in analysis.get("recommended_modifications", []))
            lines.append("### Verification required")
            lines.extend(f"- {value}" for value in analysis.get("verification_required", []))
            lines.append("### Confidence and limitations")
            lines.extend(f"- {value}" for value in analysis.get("confidence_and_limitations", []))
            lines.append(f"Provider metadata: `{json.dumps(analysis.get('provider_metadata', {}), ensure_ascii=False)}`")
    if report.get("provider_comparison"):
        lines.extend(["", "## Provider comparison", "Exact text overlap is descriptive only; it is not a correctness score or a provider winner."])
        lines.extend(f"- Agreement: {value}" for value in report["provider_comparison"].get("agreements", []))
        lines.extend(f"- Provider-specific: {value}" for value in report["provider_comparison"].get("provider_specific", []))
    if report.get("limitations"):
        lines.extend(["", "## Limitations", *(f"- {value}" for value in report["limitations"])])
    return "\n".join(lines)


PROVIDER_CHANGED = "The provider was changed here. Messages above this line are not sent to the new provider."

PROVIDER_LABELS = {
    "gemini": "Google Gemini",
    "openai": "OpenAI",
    "openai_compatible": "OpenAI-compatible endpoint",
}


def _privacy_text(provider: str) -> str:
    if provider == "gemini":
        return (
            "Google Gemini receives the selected image bytes, filenames and labels, your question, the circuit context below, "
            "and up to eight recent conversation messages, including prior assistant findings. SiliconPilot sets `store=false` on each request. The account tier is not detected: "
            "Google says content submitted on the free Gemini API tier may be used to improve its products; paid-tier content is not used for that purpose. "
            "This setting does not promise zero retention or override provider policy."
        )
    if provider == "openai":
        return (
            "OpenAI receives the selected image bytes, filenames and labels, your question, the circuit context below, "
            "and up to eight recent conversation messages, including prior assistant findings. SiliconPilot sets `store=false`. OpenAI states API inputs and outputs are not used for training by default; "
            "standard abuse-monitoring logs may retain content for up to 30 days unless different organization controls apply. "
            "Those controls and your account settings are not verified here; this does not promise zero retention."
        )
    return (
        "The configured compatible endpoint receives selected image bytes, filenames and labels, your question, the circuit context below, "
        "and up to eight recent conversation messages, including prior assistant findings. SiliconPilot cannot verify this endpoint's data use or retention policy; review it before sending proprietary layouts."
    )


def _provider_controls(secrets: dict[str, Any]) -> tuple[VisionAnalysisService | None, str | None]:
    configs = resolve_configured_provider_configs(secrets=secrets)
    preferred = resolve_provider_config(secrets=secrets).provider
    stored_choice = st.session_state.get("assistant_selected_provider")
    if stored_choice not in configs:
        stored_choice = None

    if len(configs) == 1 and not preferred and stored_choice is None:
        initial = next(iter(configs))
    elif preferred in configs and stored_choice is None:
        initial = preferred
    elif stored_choice:
        initial = stored_choice
    else:
        initial = None

    selected_provider: str | None = None
    if configs:
        options: list[str | None] = [None, *configs.keys()]
        index = options.index(initial) if initial in options else 0
        selected_provider = st.selectbox(
            "Vision provider",
            options,
            index=index,
            format_func=lambda value: "Choose a configured provider" if value is None else f"{PROVIDER_LABELS.get(value, value)} · {configs[value].model}",
            key="assistant_provider_choice_widget",
            help="Switching providers preserves chat and uploaded images. A failed request never switches providers automatically.",
        )
    st.session_state.assistant_selected_provider = selected_provider

    if selected_provider is None:
        return None, None

    config = configs[selected_provider]
    service = VisionAnalysisService(config)
    return service, selected_provider


def _render_request_consents(
    configs: dict[str, Any],
    selected_provider: str | None,
    compare_mode: bool,
    question: str,
    image_ids: list[str],
    labels: dict[str, str],
    engineering_context: dict[str, str],
) -> dict[str, bool]:
    targets = ["gemini", "openai"] if compare_mode else ([selected_provider] if selected_provider else [])
    consented: dict[str, bool] = {}
    if not targets:
        st.caption("Choose a configured provider before sending an image request.")
        return consented
    st.markdown("**Confirm this specific image request**")
    nonce = getattr(st.session_state, "assistant_request_nonce", 0)
    for provider_id in targets:
        if provider_id not in configs:
            consented[provider_id] = False
            continue
        config = configs[provider_id]
        key = image_request_consent_key(
            provider_id, config.model, question, image_ids, labels, engineering_context,
            compare_mode, nonce,
        )
        consented[provider_id] = st.checkbox(
            f"I consent to send this question, selected image(s), and listed context to {PROVIDER_LABELS.get(provider_id, provider_id)} ({config.model}).",
            value=False,
            key=key,
        )
    return consented


def run_vision_analysis_for_providers(
    configs: dict[str, Any],
    provider_ids: list[str],
    images: list[ImageInput],
    question: str,
    *,
    consented_provider_ids: set[str],
    conversation_context: list[dict[str, str]],
    comparison_requested: bool,
    engineering_context: dict[str, str],
    service_factory=None,
) -> dict[str, dict[str, Any]]:
    factory = service_factory or VisionAnalysisService
    results: dict[str, dict[str, Any]] = {}
    for provider_id in provider_ids:
        config = configs.get(provider_id)
        if provider_id not in consented_provider_ids:
            results[provider_id] = {
                "model": getattr(config, "model", None), "status": "not_sent",
                "analysis": None, "error": "No request sent because provider-specific consent was not granted.",
            }
            continue
        if config is None:
            results[provider_id] = {
                "model": None, "status": "unavailable", "analysis": None,
                "error": "No request sent because this provider is not configured.",
            }
            continue
        provider_service = factory(config)
        try:
            analysis = provider_service.analyze(
                images, question, conversation_context=conversation_context,
                comparison_requested=comparison_requested,
                engineering_context=engineering_context,
            )
            results[provider_id] = {
                "model": provider_service.model_name, "status": "completed",
                "analysis": analysis, "error": None,
            }
        except VisionAnalysisError as exc:
            results[provider_id] = {
                "model": getattr(config, "model", None), "status": "failed",
                "analysis": None, "error": str(exc),
            }
    return results


# ---------------------------------------------------------------------------
# State Initialization
# ---------------------------------------------------------------------------

def _initialise_state() -> None:
    if "conversation_id" not in st.session_state:
        import uuid
        st.session_state.conversation_id = uuid.uuid4().hex[:12]
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = [
            {
                "role": "assistant",
                "content": (
                    "👋 **Hello! I am SiliconPilot AI**, your Analog IC Layout Engineering Assistant.\n\n"
                    "Ask me about **transistor sizing, matching, common-centroid floorplans, differential pairs, current mirrors, DRC/LVS debugging, or SPICE simulation**.\n\n"
                    "💡 *Tip: Click **➕ Attach** beside the composer to attach layout screenshots for instant visual analysis!*"
                ),
                "images": [],
                "model": "SiliconPilot AI",
                "timestamp": datetime.now().strftime("%H:%M"),
                "status": "success",
            }
        ]
    if "staged_attachments" not in st.session_state:
        st.session_state.staged_attachments = []
    if "attachment_errors" not in st.session_state:
        st.session_state.attachment_errors = []
    if "uploader_key_nonce" not in st.session_state:
        st.session_state.uploader_key_nonce = 0
    if "last_failed_turn" not in st.session_state:
        st.session_state.last_failed_turn = None
    if "prefilled_prompt" not in st.session_state:
        st.session_state.prefilled_prompt = ""
    if "last_turn_telemetry" not in st.session_state:
        st.session_state.last_turn_telemetry = None
    if "chat_context_start" not in st.session_state:
        st.session_state.chat_context_start = 0


def _context(end: int) -> list[dict[str, Any]]:
    """Messages before position end that belong to the selected provider. A change of provider starts afresh."""
    return st.session_state.chat_history[min(st.session_state.chat_context_start, end):end]


# ---------------------------------------------------------------------------
# Image Attachments and Consent
# ---------------------------------------------------------------------------

def _stage_uploads(uploader_key: str) -> None:
    """Runs once per upload: move the files to the staged list, then start a new, empty uploader."""
    staged = st.session_state.staged_attachments
    errors: list[str] = []
    for upload in st.session_state.get(uploader_key) or []:
        try:
            image = validate_uploaded_image(upload)
        except ImageValidationError as err:
            errors.append(f"{upload.name}: {err}")
            continue
        if any(item["image_id"] == image.image_id for item in staged):
            continue
        if len(staged) >= DEFAULT_MAX_IMAGES:
            errors.append(f"{image.filename}: not attached. Maximum of {DEFAULT_MAX_IMAGES} images per message.")
            continue
        staged.append({
            "image_id": image.image_id,
            "filename": image.filename,
            "mime_type": image.mime_type,
            "data": image.data,
            "width": image.width,
            "height": image.height,
        })
    st.session_state.attachment_errors = errors
    st.session_state.uploader_key_nonce += 1


def _image_consent(
    chatbot: SiliconPilotChatbot, images: Sequence[Mapping[str, Any]], question: str, nonce: int
) -> bool:
    """Ask for consent for exactly these images and this provider. Always starts unticked."""
    if not chatbot.is_ai_active:
        st.caption("🔒 No AI provider is active, so these images cannot be inspected or sent.")
        return False
    provider = chatbot.provider
    info = CHAT_PROVIDERS[provider.provider_id]
    model = provider.model_name
    abilities = provider.capabilities()
    can_read_images = abilities.images
    if abilities.problem:
        st.warning(f"🔒 {abilities.problem} Nothing will be sent.")
        return False
    if can_read_images is False:
        st.warning(f"🔒 {info.label} ({model}) cannot read images, so nothing will be sent. Remove the images, or choose a model that supports them.")
        return False
    key = image_request_consent_key(
        provider.provider_id, model, question, [str(item.get("image_id")) for item in images], {}, {}, False, nonce,
    )
    return st.checkbox(
        f"🔒 I agree to send {len(images)} image(s), my question and recent chat messages to {info.label} ({model})"
        + (" on this computer" if info.is_local else "")
        + ("" if can_read_images else ". Image support is not confirmed for this model"),
        value=False,
        key=key,
        help="Applies to this one request only. " + (
            "The images stay on this computer." if info.is_local
            else "Images leave this computer when you send. Check the provider's data policy before sending proprietary layouts."
        ),
    )


def _images_blocked(chatbot: SiliconPilotChatbot, images: Sequence[Any], consented: bool) -> bool:
    """True when images must not be sent now: no consent, or no active provider to send them to."""
    return bool(images) and not (chatbot.is_ai_active and consented)


# ---------------------------------------------------------------------------
# Main Page Renderer
# ---------------------------------------------------------------------------

def render() -> None:
    _initialise_state()
    secrets = load_provider_secrets()
    chatbot = SiliconPilotChatbot(secrets=secrets, selection=current_selection(secrets))
    active = CHAT_PROVIDERS[chatbot.provider.provider_id] if chatbot.is_ai_active else None

    # 1. Header & Live Status Bar
    col_head, col_status = st.columns([7, 3])
    with col_head:
        render_header(
            "AI Engineering Assistant",
            "Conversational Analog IC Design Automation & Multimodal Layout Verification",
        )
    with col_status:
        if active:
            where = "Runs on this computer" if active.is_local else "Questions leave this computer"
            st.success(f"**{active.label} selected** (`{chatbot.provider.model_name}`). {where}.")
        elif chatbot.provider_problem:
            st.warning(f"⚠️ {chatbot.provider_problem} Questions are not sent to any AI provider.")
        else:
            st.info("**No AI provider selected.** Answers come from the built-in notes.")

    render_provider_panel(secrets)

    # 2. Control Bar (Consent, Quick Clear, Active Diagnostics Link)
    col_c1, col_c2, col_c3 = st.columns([5, 3, 2])
    with col_c1:
        st.caption("🔒 Images are sent only after you agree, separately for each request.")
    with col_c2:
        st.caption(f"Session: `{st.session_state.get('conversation_id', 'init')}` · Visual hypotheses only")
    with col_c3:
        if st.button("🗑️ New Chat", key="btn_clear_chat", help="Start a clean conversation session with new session ID"):
            import uuid
            st.session_state.conversation_id = uuid.uuid4().hex[:12]
            st.session_state.chat_history = []
            st.session_state.staged_attachments = []
            st.session_state.attachment_errors = []
            st.session_state.last_failed_turn = None
            st.session_state.uploader_key_nonce = st.session_state.get("uploader_key_nonce", 0) + 1
            st.session_state.assistant_artifact_report = None
            st.session_state.assistant_artifact_report_key = None
            st.session_state.last_turn_telemetry = None
            st.session_state.chat_context_start = 0
            _initialise_state()
            st.rerun()

    # 3. Read-Only EDA Artifact Inspector (Collapsible Drawer)
    with st.expander("📁 Inspect EDA Artifacts (DRC/LVS Logs, SPICE Netlists, GDSII/OASIS)", expanded=False):
        st.caption("Read-only inspection only. Imported netlists are never executed automatically; uploaded files are not stored permanently.")
        col_art_upload, col_art_kind = st.columns([7, 3])
        with col_art_upload:
            artifact = st.file_uploader(
                "Upload engineering file",
                type=["txt", "log", "out", "rpt", "drc", "lvs", "spef", "csv", "json", "html", "htm", "cir", "sp", "spice", "net", "gds", "gdsii", "oas", "oasis", "def", "lef"],
                accept_multiple_files=False, max_upload_size=25, key="assistant_engineering_artifact",
            )
        with col_art_kind:
            artifact_kind = st.selectbox(
                "Artifact type", ["EDA report", "SPICE netlist", "Native layout metadata"],
                key="assistant_artifact_kind",
            )
        if artifact is not None:
            artifact_bytes = artifact.getvalue()
            current_key = artifact_report_key(artifact.name, artifact_bytes, artifact_kind)
            if st.button("Inspect Artifact", key="assistant_inspect_artifact", type="secondary"):
                try:
                    rep = inspect_artifact(artifact.name, artifact_bytes, artifact_kind)
                    st.session_state.assistant_artifact_report = rep
                    st.session_state.assistant_artifact_report_key = current_key
                except Exception as exc:
                    st.session_state.assistant_artifact_report = {
                        "status": "unsupported", "source_filename": artifact.name, "message": str(exc),
                    }
            rep = st.session_state.get("assistant_artifact_report")
            if rep:
                st.json(rep)
                col_dl, col_ask = st.columns([1, 1])
                with col_dl:
                    st.download_button(
                        "Download Inspection JSON",
                        data=json.dumps(rep, indent=2, ensure_ascii=False, default=str),
                        file_name="siliconpilot_artifact_inspection.json",
                        mime="application/json",
                    )
                with col_ask:
                    if st.button("💬 Discuss this report with Assistant", key="btn_discuss_report"):
                        summary_snippet = f"I inspected EDA artifact '{rep.get('source_filename')}'. It has {rep.get('error_count', 0)} errors and {rep.get('warning_count', 0)} warnings. Rule violations: {rep.get('rule_names', [])}. Can you explain these errors and suggest fixes?"
                        st.session_state.chat_history.append({"role": "user", "content": summary_snippet, "images": []})
                        res = chatbot.respond(summary_snippet, history=_context(len(st.session_state.chat_history) - 1))
                        st.session_state.chat_history.append({
                            "role": "assistant", "content": res.text if hasattr(res, "text") else str(res),
                            "images": [], "model": getattr(res, "model", "SiliconPilot AI"),
                            "status": getattr(res, "status", "success"),
                            "source": getattr(res, "source", "local"),
                            "notice": (chatbot.last_turn_telemetry or {}).get("notice"),
                            "timestamp": datetime.now().strftime("%H:%M"),
                        })
                        st.rerun()

    st.markdown("---")

    # 4. Conversation History Transcript
    for idx, msg in enumerate(st.session_state.chat_history):
        if idx and idx == st.session_state.chat_context_start:
            st.caption(PROVIDER_CHANGED)
        with st.chat_message(msg["role"]):
            # If user message had images, render them
            if msg.get("images"):
                img_cols = st.columns(min(len(msg["images"]), 4))
                for c_idx, img_rec in enumerate(msg["images"]):
                    with img_cols[c_idx]:
                        if "data" in img_rec:
                            st.image(img_rec["data"], caption=f"{img_rec.get('filename')} ({img_rec.get('width')}x{img_rec.get('height')})", use_container_width=True)
            # Message content
            if msg.get("status") in {"error", "quota_exhausted"}:
                st.error(msg["content"])
                user_idx = next((i for i in range(idx - 1, -1, -1) if st.session_state.chat_history[i]["role"] == "user"), None)
                last_user_turn = st.session_state.chat_history[user_idx] if user_idx is not None else None
                if idx < st.session_state.chat_context_start:
                    st.caption("The provider was changed after this question, so it cannot be retried here. To ask the new provider, type it again.")
                    continue
                retry_images = last_user_turn.get("images", []) if last_user_turn else []
                attempt = msg.get("attempt", 0)
                retry_consent = bool(retry_images) and _image_consent(chatbot, retry_images, f"retry {idx}: {last_user_turn['content']}", attempt)
                blocked = _images_blocked(chatbot, retry_images, retry_consent)
                if st.button("🔄 Retry", key=f"retry_msg_{idx}", disabled=blocked):
                    if last_user_turn and not blocked:
                        with st.spinner(f"Retrying with {active.label}..." if active else "Retrying..."):
                            att_objs = [
                                ImageInput(
                                    image_id=im.get("image_id", "id"),
                                    filename=im.get("filename", "img"),
                                    mime_type=im.get("mime_type", "image/png"),
                                    data=im.get("data", b""),
                                    width=im.get("width", 100),
                                    height=im.get("height", 100),
                                )
                                for im in retry_images
                            ]
                            new_res = chatbot.respond(
                                last_user_turn["content"],
                                history=_context(user_idx),
                                attachments=att_objs,
                            )
                            st.session_state.chat_history[idx] = {
                                "role": "assistant",
                                "content": new_res.text if hasattr(new_res, "text") else str(new_res),
                                "images": [],
                                "model": getattr(new_res, "model", "SiliconPilot AI"),
                                "source": getattr(new_res, "source", "local"),
                                "notice": (chatbot.last_turn_telemetry or {}).get("notice"),
                                "latency_ms": getattr(new_res, "latency_ms", 0.0),
                                "timestamp": datetime.now().strftime("%H:%M"),
                                "status": getattr(new_res, "status", "success"),
                                "error": getattr(new_res, "error", None),
                                "attempt": attempt + 1,
                            }
                            if getattr(new_res, "status", "success") in {"error", "quota_exhausted"}:
                                st.session_state.last_failed_turn = last_user_turn["content"]
                            else:
                                st.session_state.last_failed_turn = None
                            st.rerun()
            else:
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    model_name = msg.get("model", "")
                    if msg.get("source") == "local" or "Local" in model_name:
                        st.caption(f"💬 `SiliconPilot Assistant (Local)` · {msg.get('timestamp', '')}")
                    elif model_name:
                        ttft = msg.get("ttft_ms")
                        ttft_str = f" · TTFT: {ttft/1000:.2f}s" if isinstance(ttft, (int, float)) else ""
                        dur = msg.get("latency_ms")
                        dur_str = f" · Total: {dur/1000:.2f}s" if isinstance(dur, (int, float)) and dur > 0 else ""
                        th = msg.get("thinking_level")
                        th_str = f" · Thinking: {th}" if th else ""
                        source = CHAT_PROVIDERS.get(msg.get("source", ""))
                        source_str = f"{source.label} " if source else ""
                        note_str = " · AI answer, not verified. Check formulas and values before using them." if source else ""
                        st.caption(f"🤖 {source_str}`{model_name}`{ttft_str}{dur_str}{th_str} · {msg.get('timestamp', '')}{note_str}")
                    if msg.get("notice"):
                        st.caption(msg["notice"])

    if st.session_state.chat_history and st.session_state.chat_context_start == len(st.session_state.chat_history):
        st.caption(PROVIDER_CHANGED)

    # 5. Staged Attachments Preview Strip
    staged_consent = False
    if st.session_state.staged_attachments:
        st.markdown("##### 📎 Staged Layout Attachments (Ready to send):")
        att_cols = st.columns(len(st.session_state.staged_attachments) + 2)
        for att_idx, att in enumerate(st.session_state.staged_attachments):
            with att_cols[att_idx]:
                st.image(att["data"], caption=f"{att['filename']} ({att['width']}×{att['height']})", width=120)
                if st.button("✖ Remove", key=f"btn_rem_att_{att_idx}"):
                    st.session_state.staged_attachments.pop(att_idx)
                    st.rerun()
        staged_consent = _image_consent(
            chatbot, st.session_state.staged_attachments, "", st.session_state.uploader_key_nonce,
        )
        with att_cols[-2]:
            if st.button("🗑️ Clear All", key="btn_clear_staged", help="Discard all staged attachments"):
                st.session_state.staged_attachments.clear()
                st.session_state.attachment_errors = []
                st.session_state.uploader_key_nonce += 1
                st.rerun()
        with att_cols[-1]:
            if st.button("🚀 Send Images", key="btn_send_staged", type="primary", disabled=_images_blocked(chatbot, st.session_state.staged_attachments, staged_consent), help="Send staged images with default analog review prompt"):
                _submit_chat_turn(DEFAULT_IMAGE_QUESTION, chatbot, staged_consent)

    for attachment_error in st.session_state.attachment_errors:
        st.error(attachment_error)

    # 6. Persistent Composer with Adjacent ➕ Attachment Button
    col_attach, col_input = st.columns([1.2, 9.8])
    with col_attach:
        with st.popover("➕ Attach", help="Attach layout screenshots (PNG, JPG, JPEG, WEBP)"):
            st.markdown("**Attach Layout Screenshots**")
            st.caption("PNG, JPG, JPEG, WEBP up to 10 MB. Max 4 images per turn.")
            uploader_key = f"composer_uploader_{st.session_state.uploader_key_nonce}"
            st.file_uploader(
                "Upload images",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key=uploader_key,
                label_visibility="collapsed",
                on_change=_stage_uploads,
                args=(uploader_key,),
            )

    with col_input:
        # With images attached, sending waits for consent so that no typed question is lost.
        blocked = _images_blocked(chatbot, st.session_state.staged_attachments, staged_consent)
        user_text = st.chat_input(
            ("See the note about the images above, or remove them, to continue" if chatbot.is_ai_active
             else "Remove the images to continue. No AI provider is active.") if blocked
            else "Ask an analog IC question or describe your attached layout...",
            key="assistant_chat_input",
            disabled=blocked,
        )
        if user_text:
            _submit_chat_turn(user_text, chatbot, staged_consent)


def _submit_chat_turn(prompt: str, chatbot: SiliconPilotChatbot, image_consent: bool) -> None:
    staged = list(st.session_state.staged_attachments)
    if _images_blocked(chatbot, staged, image_consent):
        st.warning("⚠️ Nothing was sent. Agree to send these images, or remove them, then try again.")
        return
    st.session_state.staged_attachments.clear()
    st.session_state.attachment_errors = []
    st.session_state.uploader_key_nonce += 1

    # Add user message to history
    st.session_state.chat_history.append({
        "role": "user",
        "content": prompt,
        "images": staged,
        "timestamp": datetime.now().strftime("%H:%M"),
    })

    # Prepare ImageInput objects
    att_inputs = [
        ImageInput(
            image_id=item["image_id"],
            filename=item["filename"],
            mime_type=item["mime_type"],
            data=item["data"],
            width=item["width"],
            height=item["height"],
        )
        for item in staged
    ]

    # Render user turn immediately in UI
    with st.chat_message("user"):
        if staged:
            cols = st.columns(min(len(staged), 4))
            for c_idx, im_rec in enumerate(staged):
                with cols[c_idx]:
                    st.image(im_rec["data"], caption=im_rec["filename"], width=120)
        st.markdown(prompt)

    # Stands in the history until the reply is complete, so an interrupted reply is never lost without a trace
    context = _context(len(st.session_state.chat_history) - 1)
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": "⚠️ The reply was interrupted before it was complete. The request may already have been sent. Click Retry to ask again.",
        "images": [],
        "timestamp": datetime.now().strftime("%H:%M"),
        "status": "error",
        "error": "interrupted",
    })

    # Stream assistant response progressively
    with st.chat_message("assistant"):
        stream = chatbot.respond_stream(
            prompt,
            history=context,
            attachments=att_inputs,
        )
        with st.spinner("Working on the reply..."):
            full_text = st.write_stream(stream)
        telemetry = chatbot.last_turn_telemetry or {}

    # Store assistant message in persistent session state
    actual_source = telemetry.get("source", "local")
    st.session_state.chat_history[-1] = {
        "role": "assistant",
        "content": full_text,
        "images": [],
        "model": telemetry.get("actual_model", "SiliconPilot Assistant (Local)"),
        "source": actual_source,
        "latency_ms": telemetry.get("total_turn_ms", telemetry.get("latency_ms", 0.0)),
        "ttft_ms": telemetry.get("ttft_ms"),
        "thinking_level": telemetry.get("thinking_level"),
        "timestamp": datetime.now().strftime("%H:%M"),
        "status": telemetry.get("status", "success"),
        "error": telemetry.get("error"),
        "notice": telemetry.get("notice"),
    }
    st.session_state.last_turn_telemetry = telemetry
    if telemetry.get("status") in {"error", "quota_exhausted"}:
        st.session_state.last_failed_turn = prompt
    else:
        st.session_state.last_failed_turn = None
    st.rerun()
