"""Keep each user's own API keys in Windows Credential Manager, outside the project folder.

Windows encrypts the entries for the signed-in Windows account. Nothing here writes a key to a
project file, a log or an error message.
"""
from __future__ import annotations

import sys

_PREFIX = "SiliconPilotAI/api-key/"
_TYPE_GENERIC = 1
_PERSIST_THIS_COMPUTER = 2
_NOT_FOUND = 1168
_MAX_KEY_LENGTH = 1024


class CredentialStoreError(RuntimeError):
    """A key could not be saved, read or removed. The message never contains the key."""


def is_available() -> bool:
    return sys.platform == "win32"


def check_key(key: str) -> str:
    """Return the trimmed key, or raise when the text cannot be an API key."""
    cleaned = (key or "").strip()
    if not cleaned:
        raise CredentialStoreError("Enter an API key first.")
    if len(cleaned) > _MAX_KEY_LENGTH or not cleaned.isascii() or not cleaned.isprintable() or " " in cleaned:
        raise CredentialStoreError("That does not look like an API key. Paste only the key, with no spaces or line breaks.")
    return cleaned


def _api():
    if not is_available():
        raise CredentialStoreError("Saving keys in the app needs Windows. Use an environment variable instead.")
    import ctypes
    from ctypes import wintypes

    class Credential(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD), ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR), ("Comment", wintypes.LPWSTR),
            ("LastWritten", wintypes.FILETIME),
            ("CredentialBlobSize", wintypes.DWORD), ("CredentialBlob", ctypes.POINTER(ctypes.c_char)),
            ("Persist", wintypes.DWORD), ("AttributeCount", wintypes.DWORD), ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR), ("UserName", wintypes.LPWSTR),
        ]

    library = ctypes.WinDLL("advapi32", use_last_error=True)
    library.CredWriteW.argtypes = [ctypes.POINTER(Credential), wintypes.DWORD]
    library.CredWriteW.restype = wintypes.BOOL
    library.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.POINTER(Credential))]
    library.CredReadW.restype = wintypes.BOOL
    library.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    library.CredDeleteW.restype = wintypes.BOOL
    library.CredFree.argtypes = [ctypes.c_void_p]
    library.CredFree.restype = None
    return ctypes, library, Credential


def save_key(provider: str, key: str) -> None:
    """Save or replace the key for one provider."""
    data = check_key(key).encode("ascii")
    ctypes, library, Credential = _api()
    blob = ctypes.create_string_buffer(data, len(data))
    entry = Credential(
        Type=_TYPE_GENERIC, TargetName=_PREFIX + provider, Comment="API key entered in SiliconPilot AI",
        CredentialBlobSize=len(data), CredentialBlob=ctypes.cast(blob, ctypes.POINTER(ctypes.c_char)),
        Persist=_PERSIST_THIS_COMPUTER, UserName=provider,
    )
    if not library.CredWriteW(ctypes.byref(entry), 0):
        raise CredentialStoreError(f"Windows could not save the key (error {ctypes.get_last_error()}).")


def read_key(provider: str) -> str | None:
    """Return the saved key, or None when there is none."""
    if not is_available():
        return None
    ctypes, library, Credential = _api()
    found = ctypes.POINTER(Credential)()
    if not library.CredReadW(_PREFIX + provider, _TYPE_GENERIC, 0, ctypes.byref(found)):
        code = ctypes.get_last_error()
        if code == _NOT_FOUND:
            return None
        raise CredentialStoreError(f"Windows could not read the saved key (error {code}).")
    try:
        data = ctypes.string_at(found.contents.CredentialBlob, found.contents.CredentialBlobSize)
    finally:
        library.CredFree(found)
    return data.decode("ascii", "replace") or None


def delete_key(provider: str) -> bool:
    """Remove the saved key. False when there was none."""
    if not is_available():
        return False
    ctypes, library, _ = _api()
    if library.CredDeleteW(_PREFIX + provider, _TYPE_GENERIC, 0):
        return True
    code = ctypes.get_last_error()
    if code == _NOT_FOUND:
        return False
    raise CredentialStoreError(f"Windows could not remove the key (error {code}).")
