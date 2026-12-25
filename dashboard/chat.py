"""
AI Engineering Assistant Engine — SiliconPilot AI
Provides domain-specific technical explanations for Analog IC Layout,
MOSFET design, DRC/LVS, parasitics, and inspects live trained models and optimization results.
Uses the AI provider the user selects. With none selected, it answers from a local knowledge base.
"""
from __future__ import annotations

from datetime import datetime
import os
import re
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from src.assistant.provider_settings import ProviderSelection, connect, load_selection
from src.assistant.routing import is_small_talk, normalize
from src.assistant.vision import ImageInput, load_provider_secrets
from src.models.model_registry import ModelRegistry
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Local Conversational Routing & Classification
# ---------------------------------------------------------------------------

def is_local_conversational_turn(query: str, attachments: Sequence[Any] = ()) -> bool:
    """
    True when a message is handled locally with ZERO network/API calls: an empty message, or one
    made up entirely of greetings, thanks, acknowledgements, farewells or help commands.
    A message with images, or with anything else in it, is a question for the selected AI provider.
    """
    if attachments:
        return False
    return not normalize(query) or is_small_talk(query)


# Compatibility alias
is_conversational_greeting = is_local_conversational_turn


class ChatTurnResult(str):
    """
    String subclass holding response text and comprehensive engineering telemetry.
    Preserves backwards compatibility with string assertions in legacy tests.
    """
    text: str
    model: str
    source: str
    status: str
    latency_ms: float
    timestamp: str
    error: Optional[str]
    requested_model: str
    actual_model: str
    thinking_level: str
    ttft_ms: Optional[float]
    full_api_generation_ms: float
    total_turn_ms: float
    api_call_count: int
    retry_count: int

    def __new__(cls, text: str, **kwargs: Any) -> ChatTurnResult:
        obj = super().__new__(cls, text)
        obj.text = text
        obj.model = kwargs.get("model", "local-knowledge-base")
        obj.source = kwargs.get("source", "local")
        obj.status = kwargs.get("status", "success")
        obj.latency_ms = kwargs.get("latency_ms", 0.0)
        obj.timestamp = kwargs.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        obj.error = kwargs.get("error", None)
        obj.requested_model = kwargs.get("requested_model", obj.model)
        obj.actual_model = kwargs.get("actual_model", obj.model)
        obj.thinking_level = kwargs.get("thinking_level", "low")
        obj.ttft_ms = kwargs.get("ttft_ms", None)
        obj.full_api_generation_ms = kwargs.get("full_api_generation_ms", obj.latency_ms)
        obj.total_turn_ms = kwargs.get("total_turn_ms", obj.latency_ms)
        obj.api_call_count = kwargs.get("api_call_count", 0 if obj.source == "local" else 1)
        obj.retry_count = kwargs.get("retry_count", 0)
        return obj

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "source": self.source,
            "status": self.status,
            "latency_ms": self.latency_ms,
            "timestamp": self.timestamp,
            "error": self.error,
            "requested_model": self.requested_model,
            "actual_model": self.actual_model,
            "thinking_level": self.thinking_level,
            "ttft_ms": self.ttft_ms,
            "full_api_generation_ms": self.full_api_generation_ms,
            "total_turn_ms": self.total_turn_ms,
            "api_call_count": self.api_call_count,
            "retry_count": self.retry_count,
        }


# ---------------------------------------------------------------------------
# Analog IC Engineering Offline Knowledge Base
# ---------------------------------------------------------------------------

ANALOG_KNOWLEDGE_BASE: Dict[str, Dict[str, str]] = {
    "differential_pair": {
        "title": "Differential Pair Layout & Matching",
        "keywords": ["differential", "pair", "diff pair", "mismatch", "offset", "common centroid", "matching"],
        "content": (
            "**Differential Pair Layout Guidelines:**\n"
            "- **Common-Centroid Placement:** Transistors M1 and M2 must be interdigitated (e.g., ABBA or ABBA-BAAB) "
            "to cancel linear process gradients (oxide thickness tox, threshold voltage Vth, doping concentration).\n"
            "- **Dummy Devices:** Place dummy poly strips at the array boundaries to prevent optical proximity effects (OPE) "
            "and etch rate variation from altering the outer transistor edge dimensions.\n"
            "- **Routing Symmetry:** Keep gate, drain, and source interconnects geometrically identical. "
            "Unequal parasitic capacitance (Cp) to ground on either branch converts common-mode noise into differential offset.\n"
            "- **Well Enclosure:** Enclose both devices inside a single deep uniform well to avoid well-proximity effect (WPE) delta."
        ),
    },
    "current_mirror": {
        "title": "Current Mirror Layout & Systematic Error Mitigation",
        "keywords": ["current mirror", "mirror", "cascode", "channel length modulation", "wpe"],
        "content": (
            "**Current Mirror Layout Guidelines:**\n"
            "- **Unit Transistor Sizing:** Always construct mirror ratios using identical unit transistors (e.g. 1:4 ratio = 1 unit vs 4 parallel units). "
            "Never implement ratios by simply drawing a 4x wider transistor due to differing fringe capacitance and edge conduction.\n"
            "- **Orientation Alignment:** All transistors in the current mirror must share the exact same orientation (0° or 180°). "
            "Silicon substrate piezoresistive stress varies significantly between orthogonal crystal axes.\n"
            "- **VDS Matching (Cascode):** High output resistance mirrors (e.g., Wilson or Wide-Swing Cascode) maintain identical Vds "
            "across the reference and output branch, eliminating channel-length modulation errors (early voltage)."
        ),
    },
    "drc_lvs": {
        "title": "Physical Verification (DRC & LVS)",
        "keywords": ["drc", "lvs", "design rule", "verification", "short", "open", "antenna"],
        "content": (
            "**Physical Verification Fundamentals:**\n"
            "- **DRC (Design Rule Checking):** Validates geometric constraints imposed by the foundry process design kit (PDK), "
            "including minimum metal width, minimum spacing, metal density rules, enclosure rules, and antenna diode ratios.\n"
            "- **LVS (Layout Versus Schematic):** Extracts the electrical connectivity and device geometry directly from polygon layers "
            "and performs graph isomorphism comparison against the SPICE schematic to guarantee topological and sizing equivalence.\n"
            "- **Antenna Rule:** Long metal tracks connected solely to transistor gates during manufacturing collect plasma charge, "
            "leading to gate oxide breakdown. Solved by routing to higher metal layers via jumpers or tying reverse-biased antenna diodes."
        ),
    },
    "parasitics": {
        "title": "Parasitic Resistance and Capacitance (PEX / RC Extraction)",
        "keywords": ["parasitic", "pex", "capacitance", "resistance", "rc", "interconnect", "coupling"],
        "content": (
            "**Parasitic Interconnect & Device Effects:**\n"
            "- **Parasitic Capacitance (C_para):** Comprises plate capacitance (area to substrate/lower layers), fringe capacitance (sidewall to adjacent layers), "
            "and lateral coupling capacitance between adjacent wires. Lateral coupling between switching signals and high-impedance analog nodes causes cross-talk.\n"
            "- **Parasitic Resistance (R_para):** Thin lower-metal layers (e.g., M1, M2) exhibit non-negligible sheet resistance (0.1–1.0 Ω/sq). "
            "High DC bias currents across thin metal produce IR drops that starve headroom; high AC signals suffer RC bandwidth degradation.\n"
            "- **Mitigation:** Use top thick metal layers (e.g., M5, M6, TopMetal) for power rails and critical high-speed signal paths."
        ),
    },
    "mosfet_layout": {
        "title": "Transistor Fingering, Multiplicity and Sizing",
        "keywords": ["mosfet", "finger", "fingers", "multiplicity", "gate resistance", "rg", "width"],
        "content": (
            "**MOSFET Fingering & Multiplicity:**\n"
            "- **Fingering:** Splitting a wide transistor into N parallel fingers reduces gate resistance Rg by a factor of N² (or N²/3 for double-ended contact), "
            "significantly improving maximum oscillation frequency (fmax) and noise figure.\n"
            "- **Drain/Source Sharing:** Alternating drain and source diffusions (S-G-D-G-S) halves the total junction capacitance (Cdb and Csb), "
            "substantially boosting circuit bandwidth.\n"
            "- **Multiplicity (M):** Used when devices are separated physically or placed across multiple common-centroid cells."
        ),
    },
    "opamp_architectures": {
        "title": "Operational Amplifier Topologies & Trade-offs",
        "keywords": ["opamp", "ota", "miller", "folded cascode", "telescopic", "gain", "gbw", "phase margin"],
        "content": (
            "**Operational Amplifier Topologies Comparison:**\n"
            "- **Miller Two-Stage:** High DC gain (Av ~ 60–80 dB) and wide output voltage swing. Requires Miller compensation capacitor (Cc) "
            "for pole-splitting stability. Sensitive to capacitive load loading.\n"
            "- **Folded Cascode:** High input common-mode range, superior frequency response (single dominant pole at output), "
            "moderate gain (Av ~ 50–70 dB). Lower output swing than two-stage.\n"
            "- **Telescopic Cascode:** Highest speed and power efficiency, high gain, but restricted voltage swing due to stacked transistors."
        ),
    },
}


def _format_model_registry(registry: ModelRegistry) -> str | None:
    models = registry.list_models()
    if not models:
        return None
    lines = ["### SiliconPilot AI — Trained Model Registry Status and Provenance\n"]
    for name, info in models.items():
        status = registry.get_model_status(name)
        trust = status.get("trust_label", "unapproved")
        lines.extend([
            f"- **Model:** `{name}`",
            f"  - **Trust status:** `{trust}` · **Data origin:** `{status.get('data_origin', 'unknown')}`",
            f"  - **Training data:** {status.get('training_data', 'Unknown')}",
            f"  - **What its score means:** {status.get('evaluation_basis', 'Not recorded')}",
        ])
        if trust == "quarantined":
            lines.append("  - **Engineering use:** quarantined; excluded from recommendations and ranking.")
        elif trust == "restricted":
            lines.append("  - **Engineering use:** restricted; not a trusted ranking signal.")
        elif trust == "exploratory":
            lines.append("  - **Engineering use:** exploratory estimate only; not validation evidence.")
        elif trust != "approved":
            lines.append("  - **Engineering use:** unapproved; do not use as an engineering decision signal.")
        limitations = status.get("evaluation_limitations", [])
        if limitations:
            lines.append("  - **Evaluation limitations:** " + " ".join(limitations))
        metrics = info.get("metrics", {})
        if trust in {"approved", "exploratory"} and "overall" in metrics:
            overall = metrics["overall"]
            value = overall.get("mean_R2", overall.get("R2"))
            if isinstance(value, (int, float)):
                lines.append(f"  - **Saved evaluation R²:** `{value:.4f}` (historical report; not independently reproduced here)")
        elif trust in {"approved", "exploratory"} and isinstance(metrics.get("Accuracy"), (int, float)):
            lines.append(f"  - **Saved evaluation accuracy:** `{metrics['Accuracy'] * 100:.2f}%` (historical report; not independent verification)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# SiliconPilotChatbot Class
# ---------------------------------------------------------------------------

class SiliconPilotChatbot:
    """
    Conversational AI Engineering Assistant. It sends questions only to the AI provider the user
    selected. It never picks a provider itself and never switches to another one after a failure.
    """

    def __init__(
        self,
        registry: ModelRegistry | None = None,
        secrets: Mapping[str, Any] | None = None,
        selection: ProviderSelection | None = None,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.secrets = load_provider_secrets() if secrets is None else secrets
        self.selection = load_selection(self.secrets) if selection is None else selection
        # provider_problem explains why the selected provider cannot be used. No other provider takes its place.
        self.provider, self.provider_problem = connect(self.selection, self.secrets)
        self.last_turn_telemetry: dict[str, Any] = {}

    @property
    def is_ai_active(self) -> bool:
        return self.provider is not None

    def test_connection(self) -> dict[str, Any]:
        """Checks the selected provider once."""
        if self.provider is None:
            message = self.provider_problem or "No AI provider is selected."
            return {
                "status": "unconfigured",
                "model": self.selection.model or "None",
                "latency_ms": 0.0,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "error": message,
                "message": message,
            }
        return self.provider.test_connection()

    def respond_stream(
        self,
        query: str,
        history: list[dict[str, Any]] | None = None,
        attachments: Sequence[ImageInput] = (),
        *,
        force_local: bool = False,
    ) -> Iterator[str]:
        """
        Streaming response generator. Yields incremental string chunks.
        Strictly routes conversational greetings and pleasantries locally with ZERO API calls.
        Populates self.last_turn_telemetry upon completion.
        """
        q = (query or "").strip()
        self.last_turn_telemetry = {}

        # 1. Deterministic Local Routing: Zero API calls for conversational turns
        if force_local or is_local_conversational_turn(q, attachments):
            local_result = self._respond_local(q, history=history, attachments=attachments)
            self.last_turn_telemetry = local_result.to_dict()
            yield local_result.text
            return

        # 2. The selected AI provider. A failed request is reported as an error, never replaced by a local answer.
        if self.is_ai_active:
            telemetry: dict[str, Any] = {}
            yield from self.provider.stream_chat_turn(
                history=history or [],
                user_text=q,
                attachments=attachments,
                telemetry_out=telemetry,
            )
            self.last_turn_telemetry = telemetry
            return

        # No usable AI provider: answer from the local knowledge base and label it as local
        local_result = self._respond_local(q, history=history, attachments=attachments)
        self.last_turn_telemetry = local_result.to_dict()
        yield local_result.text

    def respond(
        self,
        query: str,
        history: list[dict[str, Any]] | None = None,
        attachments: Sequence[ImageInput] = (),
        *,
        force_local: bool = False,
    ) -> ChatTurnResult:
        """
        Unified non-streaming response method returning ChatTurnResult.
        Strictly routes conversational greetings and pleasantries locally with ZERO API calls.
        """
        q = (query or "").strip()

        # 1. Deterministic Local Routing: Zero API calls for conversational turns
        if force_local or is_local_conversational_turn(q, attachments):
            local_res = self._respond_local(q, history=history, attachments=attachments)
            self.last_turn_telemetry = local_res.to_dict()
            return local_res

        # 2. The selected AI provider
        if self.is_ai_active:
            result = self.provider.send_chat_turn(
                history=history or [],
                user_text=q,
                attachments=attachments,
            )
            self.last_turn_telemetry = result
            return ChatTurnResult(
                result["text"],
                model=result.get("actual_model", result.get("model", self.provider.model_name)),
                source=self.provider.provider_id,
                status=result.get("status", "success"),
                latency_ms=result.get("latency_ms", 0.0),
                timestamp=result.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                error=result.get("error"),
                requested_model=result.get("requested_model", self.provider.model_name),
                actual_model=result.get("actual_model", self.provider.model_name),
                thinking_level=result.get("thinking_level"),
                ttft_ms=result.get("ttft_ms"),
                full_api_generation_ms=result.get("full_api_generation_ms", result.get("latency_ms", 0.0)),
                total_turn_ms=result.get("total_turn_ms", result.get("latency_ms", 0.0)),
                api_call_count=result.get("api_call_count", 1),
                retry_count=result.get("retry_count", 0),
            )

        local_res = self._respond_local(q, history=history, attachments=attachments)
        self.last_turn_telemetry = local_res.to_dict()
        return local_res

    def _respond_local(
        self,
        q: str,
        history: list[dict[str, Any]] | None = None,
        attachments: Sequence[ImageInput] = (),
    ) -> ChatTurnResult:
        """Local deterministic fallback for conversational pleasantries, offline navigation, and help."""
        local_model_name = "SiliconPilot Assistant (Local)"
        small_talk = is_small_talk(q)

        if self.provider_problem and (attachments or (q and not small_talk)):
            text = f"⚠️ {self.provider_problem} Nothing was sent to any AI provider. Open **AI provider and model** above to fix this or choose another option."
            return ChatTurnResult(text, model=local_model_name, source="local", status="warning", api_call_count=0)

        if attachments:
            text = (
                "⚠️ The attached image was not inspected and was not sent anywhere, because no AI provider is selected. "
                "Choose one that supports images under **AI provider and model** above."
            )
            return ChatTurnResult(text, model=local_model_name, source="local", status="warning", api_call_count=0)

        if not normalize(q):
            return ChatTurnResult(
                "Type an analog IC question (e.g. matching, differential pairs, MOSFET regions) or attach a layout screenshot.",
                model=local_model_name, source="local", status="success", api_call_count=0,
            )

        clean = normalize(q)

        # 1. Greetings (Hi, hello, hey, good morning, etc.)
        if small_talk and (clean in {"hi", "hello", "hey", "hiya", "howdy", "heya", "yo", "good morning", "good afternoon", "good evening", "morning", "afternoon", "evening"} or any(clean.startswith(g + " ") for g in ("hi", "hello", "hey", "good morning", "good afternoon", "good evening"))):
            return ChatTurnResult(
                "Hey! Welcome to SiliconPilot AI. How can I assist you with your analog IC design, layout matching, or simulation today?",
                model=local_model_name, source="local", status="success", api_call_count=0,
            )

        # 2. Pleasantries (How are you...)
        if small_talk and (clean in {"how are you", "how are you doing", "how are you doing today", "how's it going", "hows it going", "how are things", "how do you do"}):
            return ChatTurnResult(
                "Doing well, thanks! Ready to help with your analog layout, matching structures, or simulation analysis. What are you working on?",
                model=local_model_name, source="local", status="success", api_call_count=0,
            )

        # 3. Gratitude (Thanks, thank you)
        if small_talk and (clean in {"thanks", "thank you", "thx", "many thanks", "thank you very much", "thanks a lot", "appreciate it"} or re.search(r"\b(thanks|thank you|thx|appreciate it)\b", clean)):
            return ChatTurnResult(
                "You're welcome! Let me know if you need any further circuit or layout guidance.",
                model=local_model_name, source="local", status="success", api_call_count=0,
            )

        # 4. Acknowledgements (Ok, got it, understood, alright, sure)
        if small_talk and (clean in {"ok", "okay", "got it", "ok got it", "okay got it", "understood", "all right", "alright", "sure", "sounds good", "great", "cool", "nice", "fine", "perfect", "noted", "roger", "clear", "yep", "yes", "no", "nope"} or any(clean.startswith(a + " ") for a in ("ok", "okay", "alright", "all right", "got it"))):
            return ChatTurnResult(
                "Understood. Let me know when you're ready for the next design step or analysis.",
                model=local_model_name, source="local", status="success", api_call_count=0,
            )

        # 5. Farewells (Bye, goodbye)
        if small_talk and (clean in {"bye", "goodbye", "see you", "see you later", "take care", "have a good day", "have a nice day", "talk to you later"} or any(clean.startswith(f + " ") for f in ("bye", "goodbye", "see you"))):
            return ChatTurnResult(
                "Goodbye! I'll be here whenever you want to continue your analog design or verification discussion.",
                model=local_model_name, source="local", status="success", api_call_count=0,
            )

        # 6. Capabilities & Help
        if small_talk and any(phrase in clean for phrase in ("what can you do", "what do you do", "your capabilities", "help me get started", "help", "commands", "menu")):
            return ChatTurnResult(
                "I am SiliconPilot AI, your Analog IC Layout and Design Automation Assistant. "
                "I can explain analog layout concepts, inspect uploaded layout screenshots when you select an AI model that supports images, "
                "compare labelled alternatives, review model provenance, inspect supported EDA reports and netlists, and run explicit ngspice analyses.\n\n"
                "Key capabilities:\n"
                "- **Analog Layout Guidance:** Common-centroid matching, interdigitation, dummy devices, guard rings, and WPE/LOD mitigation.\n"
                "- **Circuit Physics:** MOSFET operating regions (triode vs saturation), subthreshold slope, velocity saturation, and small-signal parameters.\n"
                "- **Multimodal Layout Review:** Inspect uploaded layout screenshots for symmetry, gradient cancellation, and parasitic risks.\n"
                "- **Physical Verification & Simulation:** DRC/LVS concepts, trained model provenance, and SPICE validation workflows.\n\n"
                "*Note: Visual inspections provide engineering hypotheses; foundry DRC/LVS and signoff extraction are required for tapeout.*",
                model=local_model_name, source="local", status="success", api_call_count=0,
            )

        if clean in {"who are you", "what is siliconpilot", "what is siliconpilot ai"}:
            return ChatTurnResult(
                "SiliconPilot AI is an AI-assisted Analog IC Layout Engineering workbench providing design guidance, "
                "exploratory model evaluation, multimodal layout inspection, and SPICE verification.",
                model=local_model_name, source="local", status="success", api_call_count=0,
            )

        # Any other small talk, and a bare yes or no, gets a short acknowledgement and never a knowledge article
        if small_talk or clean in {"yes", "yep", "no", "nope"}:
            return ChatTurnResult(
                "Understood. Let me know when you're ready for the next design step or analysis.",
                model=local_model_name, source="local", status="success", api_call_count=0,
            )

        if re.search(r"\b(analy[sz]e|inspect|review)\b.*\b(layout|screenshot|image)\b", clean):
            return ChatTurnResult(
                "Upload a PNG, JPG, or WEBP layout screenshot using the ➕ Attach button, then ask a specific question. "
                "I can only make visual observations; screenshots do not establish DRC/LVS or electrical behavior.",
                model=local_model_name, source="local", status="success", api_call_count=0,
            )

        # Model Registry inquiry
        if any(w in clean for w in ["model", "trained", "accuracy", "r2", "performance", "metric", "registry"]):
            registry_response = _format_model_registry(self.registry)
            if registry_response:
                return ChatTurnResult(registry_response, model="local-registry", source="local", status="success", api_call_count=0)

        # History-aware topic matching for offline knowledge base
        recent_user_text = " ".join(
            str(item.get("content", ""))
            for item in (history or [])[-8:]
            if item.get("role") == "user" and str(item.get("content", "")).strip()
        )
        effective_query = f"{recent_user_text} {clean}" if len(clean.split()) <= 5 else clean

        best_match = None
        best_score = 0
        for topic_key, topic_data in ANALOG_KNOWLEDGE_BASE.items():
            score = sum(1 for kw in topic_data["keywords"] if kw in effective_query)
            if score > best_score:
                best_score = score
                best_match = topic_data

        if best_match and best_score > 0:
            content = f"### 📘 {best_match['title']}\n\n{best_match['content']}\n\n*Source: SiliconPilot Engineering Knowledge Engine*"
            return ChatTurnResult(content, model=local_model_name, source="local", status="success", api_call_count=0)

        return ChatTurnResult(
            "I can help with analog layout, matching, routing, model provenance, imported EDA evidence, and ngspice workflows. "
            "Tell me the circuit or design issue you are working on, and I'll keep the answer focused.",
            model=local_model_name, source="local", status="success", api_call_count=0,
        )
