"""Safety guards for the whole test suite.

Tests must never use a real API key, read a real secrets file, or reach the internet.
The guards are installed when pytest loads this file, before any test module is imported.
"""
from __future__ import annotations

import ipaddress
import os
from pathlib import Path
import socket
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --- 1. No real credentials or provider settings from the environment ----------------------
for _name in list(os.environ):
    _upper = _name.upper()
    if _upper.endswith("_API_KEY") or _upper.startswith(("SILICONPILOT_VISION_", "SILICONPILOT_GEMINI_", "SILICONPILOT_OPENAI_", "SILICONPILOT_OLLAMA_")):
        del os.environ[_name]

# A proxy on this computer could forward traffic, so ignore every configured proxy.
for _name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_name, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

# --- 2. No real secrets files --------------------------------------------------------------
_PROTECTED_FILES = {
    os.path.normcase(str(path))
    for path in (
        PROJECT_ROOT / ".streamlit" / "secrets.toml",
        PROJECT_ROOT / ".env",
        Path.home() / ".streamlit" / "secrets.toml",
    )
}
_violations: list[str] = []


def _guard_file_access(event, args):
    """Audit hook: sees every way Python opens a file, including pathlib and os.open."""
    if event == "open" and args and isinstance(args[0], (str, bytes)):
        if os.path.normcase(os.path.abspath(os.fsdecode(args[0]))) in _PROTECTED_FILES:
            _violations.append("a test tried to open a real secrets file")
            raise PermissionError("Tests must not open real secrets files.")


sys.addaudithook(_guard_file_access)

# --- 3. No connections outside this computer -----------------------------------------------
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex
_real_getaddrinfo = socket.getaddrinfo


def _is_local(host) -> bool:
    if host is None:
        return True
    name = host.decode("ascii", "replace") if isinstance(host, bytes) else str(host)
    if name.lower() in {"", "localhost"}:
        return True
    try:
        return ipaddress.ip_address(name.split("%")[0]).is_loopback
    except ValueError:
        return False


def _check(host, port=None) -> None:
    if port == 11434:
        _violations.append("a test tried to use the real Ollama on this computer")
        raise ConnectionRefusedError("Tests must not use the real Ollama.")
    if not _is_local(host):
        _violations.append(f"a test tried to connect to {host!r}")
        raise ConnectionRefusedError("Tests must not connect outside this computer.")


def _guarded_connect(self, address):
    if isinstance(address, tuple):
        _check(*address[:2])
    return _real_connect(self, address)


def _guarded_connect_ex(self, address):
    if isinstance(address, tuple):
        _check(*address[:2])
    return _real_connect_ex(self, address)


def _guarded_getaddrinfo(host, *args, **kwargs):
    _check(host)
    return _real_getaddrinfo(host, *args, **kwargs)


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect_ex
socket.getaddrinfo = _guarded_getaddrinfo


@pytest.fixture(autouse=True)
def no_real_provider_settings(monkeypatch):
    """The app finds no settings file unless a test supplies its own."""
    from src.assistant import vision
    monkeypatch.setattr(vision, "_secrets_file_candidates", lambda: ())


@pytest.fixture(autouse=True)
def saved_keys(monkeypatch, tmp_path_factory):
    """Keep the user's saved provider choice and saved API keys out of the tests. Returns the stand-in key store."""
    from src.assistant import credential_store, provider_settings
    keys: dict[str, str] = {}
    choice = tmp_path_factory.mktemp("choice") / "ai_provider.json"
    monkeypatch.setattr(provider_settings, "_choice_file", lambda: choice)
    monkeypatch.setattr(credential_store, "is_available", lambda: True)
    monkeypatch.setattr(credential_store, "save_key", lambda name, key: keys.__setitem__(name, credential_store.check_key(key)))
    monkeypatch.setattr(credential_store, "read_key", keys.get)
    monkeypatch.setattr(credential_store, "delete_key", lambda name: keys.pop(name, None) is not None)
    return keys


@pytest.fixture(autouse=True)
def safety_violations():
    """Fail a test that tried to use the internet or a real secrets file, even if the app hid the error."""
    yield _violations  # not cleared first, so anything recorded while loading tests is reported too
    found = list(_violations)
    _violations.clear()
    if found:
        pytest.fail("Blocked by the test safety guard: " + "; ".join(sorted(set(found))))
