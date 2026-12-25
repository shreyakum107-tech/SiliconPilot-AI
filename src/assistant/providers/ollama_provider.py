"""Ollama adapter: chat with a model that runs on this computer. No key, no internet, no downloads."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
import ipaddress
import json
import re
import time
from typing import Any, Iterator, Mapping, Sequence
from urllib.parse import urlsplit

from PIL import Image
import requests

from ..vision import ImageInput, VisionProviderConfig
from .base import (
    ANALOG_ENGINEERING_SYSTEM_INSTRUCTION, DEFAULT_IMAGE_QUESTION, ChatProvider, ModelCapabilities,
    ProviderError, history_messages, new_session,
)

_LOOKUP_TIMEOUT = 5.0
_TOKENS_PER_IMAGE = 1500  # a rough reserve; Ollama itself rejects a request that does not fit

# trust_env=False: a proxy setting must not carry local messages off this computer.
_SESSION = new_session(trust_env=False)


@dataclass(frozen=True)
class InstalledModel:
    name: str
    size_gb: float
    runs_in_cloud: bool


def local_address(url: str) -> str:
    """Return the Ollama address, or raise when it is not on this computer."""
    try:
        parts = urlsplit((url or "").strip())
        host, port = parts.hostname or "", parts.port or 11434
    except ValueError:
        raise ProviderError("The Ollama address is not valid") from None
    if host.lower() == "localhost":
        host = "127.0.0.1"
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        is_loopback = False
    if parts.scheme != "http" or not is_loopback or parts.username or parts.password or parts.path not in {"", "/"} or parts.query:
        raise ProviderError("The Ollama address must be on this computer, for example http://127.0.0.1:11434")
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def _is_cloud(name: str, record: Mapping[str, Any]) -> bool:
    tag = name.rpartition(":")[2] if ":" in name else ""
    return bool(record.get("remote_model") or record.get("remote_host") or tag == "cloud" or tag.endswith("-cloud"))


def _lookup(method: str, url: str, **kwargs: Any) -> dict[str, Any]:
    """Read information from Ollama. This never runs a model."""
    try:
        response = _SESSION.request(method, url, timeout=_LOOKUP_TIMEOUT, allow_redirects=False, **kwargs)
    except requests.RequestException:
        raise ProviderError("Ollama is not answering. Start the Ollama app, then try again") from None
    if response.status_code == 404:
        raise ProviderError("not found")
    if response.status_code != 200:
        raise ProviderError(f"Ollama returned an unexpected response (HTTP {response.status_code})")
    try:
        data = response.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise ProviderError("Ollama sent a reply that could not be read")
    return data


def installed_models(address: str) -> list[InstalledModel]:
    """The models already installed in Ollama on this computer."""
    rows = _lookup("GET", local_address(address) + "/api/tags").get("models")
    found = []
    for row in rows if isinstance(rows, list) else []:
        name = row.get("name") if isinstance(row, Mapping) else None
        if isinstance(name, str) and name:
            size = row.get("size")
            found.append(InstalledModel(name, round(size / 1e9, 1) if isinstance(size, (int, float)) else 0.0, _is_cloud(name, row)))
    return sorted(found, key=lambda item: item.name)


class OllamaProvider(ChatProvider):
    provider_id = "ollama"
    label = "Ollama"
    chat_timeout = (_LOOKUP_TIMEOUT, 300.0)  # loading a model from disk can take minutes

    def __init__(self, config: VisionProviderConfig) -> None:
        if config.provider != "ollama" or not config.model:
            raise ProviderError("Ollama needs an installed model.")
        self.config = config
        self.address = local_address(config.endpoint)
        self.session = _SESSION
        if config.timeout_seconds:
            self.chat_timeout = (_LOOKUP_TIMEOUT, config.timeout_seconds)

    def _describe(self) -> tuple[set[str], int | None]:
        """What the installed model can do and how much text it can handle, as reported by Ollama."""
        try:
            data = _lookup("POST", self.address + "/api/show", json={"model": self.model_name})
        except ProviderError as exc:
            if str(exc) == "not found":
                raise ProviderError(
                    f"The model {self.model_name} is not installed in Ollama. SiliconPilot never downloads models. "
                    "Choose an installed model, or install it yourself"
                ) from None
            raise
        if _is_cloud(self.model_name, data):
            raise ProviderError(f"{self.model_name} runs on Ollama's cloud servers, not on this computer, so it is not used")
        reported = data.get("capabilities")
        abilities = {str(item) for item in reported} if isinstance(reported, list) else {"completion"}
        if "completion" not in abilities:
            raise ProviderError(f"{self.model_name} cannot chat")
        details = data.get("model_info")
        limits = [
            value for key, value in (details.items() if isinstance(details, Mapping) else ())
            if str(key).endswith(".context_length") and isinstance(value, int) and value > 0
        ]
        return abilities, limits[0] if limits else None

    def _context_size(self, model_limit: int | None) -> int:
        return min(self.config.local_context_tokens, model_limit or self.config.local_context_tokens)

    def capabilities(self) -> ModelCapabilities:
        try:
            abilities, limit = self._describe()
        except ProviderError as exc:
            return ModelCapabilities(images=None, context_tokens=None, source="", problem=f"{exc}.")
        size = self._context_size(limit)
        return ModelCapabilities(
            images="vision" in abilities, context_tokens=size,
            source=f"Reported by Ollama. The model's own limit is {limit:,} tokens; SiliconPilot uses {size:,}." if limit
            else "Ollama did not report the model's own context limit.",
        )

    def test_connection(self) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            self._describe()
        except ProviderError as exc:
            return self._test_result(started, error=str(exc))
        return self._test_result(started, message=f"Ollama is running and {self.model_name} is installed. The model was not run.")

    def _request(
        self, history: Sequence[Mapping[str, Any]], user_text: str, attachments: Sequence[ImageInput],
        system_instruction: str | None, telemetry: dict[str, Any],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        abilities, limit = self._describe()
        if attachments and "vision" not in abilities:
            raise ProviderError(f"{self.model_name} reads text only, so the images were not sent")
        size = self._context_size(limit)
        reply_tokens = min(self.config.max_output_tokens, size // 3)
        system = system_instruction or ANALOG_ENGINEERING_SYSTEM_INSTRUCTION
        question: dict[str, Any] = {"role": "user", "content": user_text.strip() or DEFAULT_IMAGE_QUESTION}
        if attachments:
            question["images"] = [_encode(image) for image in attachments]

        # Keep the newest messages that fit; the estimate is on the high side.
        room = size - reply_tokens - _estimate_tokens(system) - _estimate_tokens(question["content"]) - _TOKENS_PER_IMAGE * len(attachments)
        earlier = history_messages(history)
        kept: list[dict[str, str]] = []
        for role, text in reversed(earlier):
            room -= _estimate_tokens(text)
            if room < 0:
                break
            kept.insert(0, {"role": role, "content": text})
        dropped = len(earlier) - len(kept)
        if dropped:
            telemetry["notice"] = f"{dropped} earlier message(s) were left out to fit this model's {size:,}-token context."
        return self.address + "/api/chat", {}, {
            "model": self.model_name,
            "messages": [{"role": "system", "content": system}, *kept, question],
            "stream": True,
            # Ask for an error instead of silently dropping the start of a conversation that is too long.
            "truncate": False, "shift": False,
            "options": {"num_ctx": size, "num_predict": reply_tokens, "temperature": 0.2},
        }

    def _events(self, response: requests.Response) -> Iterator[tuple[str, str]]:
        for line in response.iter_lines():
            if not line:
                continue
            data = json.loads(line)
            if data.get("error"):
                yield "error", self._explain(str(data["error"]))
                return
            text = (data.get("message") or {}).get("content")
            if isinstance(text, str) and text:
                yield "text", text
            if data.get("done"):
                yield ("cut_off" if data.get("done_reason") == "length" else "done"), ""
                return

    def _http_error(self, response: requests.Response) -> str:
        if response.status_code == 404:
            return f"The model {self.model_name} is not installed in Ollama"
        try:
            detail = str(response.json().get("error", ""))
        except (ValueError, AttributeError, requests.RequestException):
            detail = ""
        return self._explain(detail) if detail else f"Ollama returned an error (HTTP {response.status_code})"

    @staticmethod
    def _explain(detail: str) -> str:
        lowered = detail.lower()
        if "context length" in lowered or "context size" in lowered:
            return "The message and the recent chat are too long for this model. Shorten the message, or start a new chat"
        if "memory" in lowered:
            return "There is not enough free memory to run this model. Close other programs or choose a smaller model"
        return "Ollama reported an error while running the model"


def _estimate_tokens(text: str) -> int:
    """A high-side estimate. Digits and symbols cost about one token each, so netlists and tables use far more than prose."""
    words = re.findall(r"[A-Za-z]+", text)
    symbols = len(re.findall(r"[0-9]|[!-/:-@\[-`{-~]|\n| (?=[0-9])", text))
    other = sum(len(char.encode("utf-8")) for char in text if ord(char) > 127)
    return sum(len(word) // 3 + 1 for word in words) + symbols + other // 2 + 8


def _encode(image: ImageInput) -> str:
    data = image.data
    if image.mime_type not in {"image/png", "image/jpeg"}:
        stream = BytesIO()
        with Image.open(BytesIO(data)) as opened:
            opened.convert("RGB").save(stream, format="PNG")
        data = stream.getvalue()
    return base64.b64encode(data).decode("ascii")
