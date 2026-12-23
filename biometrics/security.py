"""Security, credential hashing, input validation, path safety, and rate limiting."""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

EMPLOYEE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")
SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,96}$")
SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")

ALLOWED_AUDIO_HEADERS = {
    "wav": (b"RIFF",),
    "flac": (b"fLaC",),
    "ogg": (b"OggS",),
    "webm": (b"\x1a\x45\xdf\xa3",),
}


# ---------------------------------------------------------------------------
# Password & PIN Hashing (stdlib scrypt with per-secret random salt)
# Backward-compatible verification for legacy unsalted SHA-256 admin hashes
# and legacy plaintext kiosk PINs (upgraded lazily on successful login).
# ---------------------------------------------------------------------------
def hash_secret(secret: str) -> str:
    """Hash a password or PIN using salted scrypt."""
    salt = secrets.token_bytes(16)
    n, r, p = 16384, 8, 1
    derived = hashlib.scrypt(secret.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=32)
    return f"scrypt${n}${r}${p}${base64.b64encode(salt).decode('ascii')}${base64.b64encode(derived).decode('ascii')}"


def _legacy_sha256(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def verify_secret(secret: str, stored_hash: str) -> Tuple[bool, bool]:
    """Verify secret against stored hash.

    Returns:
        (is_valid, needs_upgrade)
    """
    if not secret or not stored_hash:
        return False, False

    if stored_hash.startswith("scrypt$"):
        try:
            parts = stored_hash.split("$")
            if len(parts) != 6:
                return False, False
            _, n_s, r_s, p_s, salt_b64, dk_b64 = parts
            salt = base64.b64decode(salt_b64)
            expected = base64.b64decode(dk_b64)
            actual = hashlib.scrypt(
                secret.encode("utf-8"),
                salt=salt,
                n=int(n_s),
                r=int(r_s),
                p=int(p_s),
                dklen=len(expected),
            )
            return hmac.compare_digest(actual, expected), False
        except Exception:
            return False, False

    # Legacy unsalted SHA-256 fallback (64 hex chars)
    if len(stored_hash) == 64 and all(c in "0123456789abcdefABCDEF" for c in stored_hash):
        ok = hmac.compare_digest(_legacy_sha256(secret), stored_hash.lower())
        return ok, ok

    return False, False


def verify_pin(pin: str, pin_hash: Optional[str], legacy_plain_pin: Optional[str]) -> Tuple[bool, bool]:
    """Verify kiosk PIN supporting scrypt hash and legacy plaintext migration."""
    if pin_hash:
        return verify_secret(pin, pin_hash)
    if legacy_plain_pin:
        ok = hmac.compare_digest(pin, legacy_plain_pin)
        return ok, ok
    return False, False


# ---------------------------------------------------------------------------
# Input & Path Safety Validators
# ---------------------------------------------------------------------------
def validate_employee_id(employee_id: str) -> str:
    emp = (employee_id or "").strip()
    if not EMPLOYEE_ID_RE.match(emp):
        raise ValueError(
            "Invalid employee_id: use 1-48 alphanumeric characters, '.', '_' or '-'."
        )
    return emp


def validate_session_id(session_id: str) -> str:
    sid = (session_id or "").strip()
    if not SESSION_ID_RE.match(sid):
        raise ValueError("Invalid session identifier.")
    return sid


def generate_token_id(prefix: str = "sess") -> str:
    return f"{prefix}_{secrets.token_urlsafe(18)}"


def safe_resolve_under(base_dir: Path, filename: str) -> Path:
    """Resolve a filename safely beneath base_dir, blocking path traversal."""
    clean = os.path.basename(filename)
    if not SAFE_FILENAME_RE.match(clean) or clean != filename:
        raise ValueError(f"Unsafe filename rejected: {filename!r}")
    base_resolved = base_dir.resolve()
    target = (base_resolved / clean).resolve()
    if base_resolved not in target.parents:
        raise ValueError("Path traversal attempt blocked.")
    return target


def validate_image_base64_size(data_uri_or_b64: str, max_bytes: int) -> None:
    if not data_uri_or_b64 or not isinstance(data_uri_or_b64, str):
        raise ValueError("Empty image payload.")
    payload = data_uri_or_b64.split(",", 1)[1] if "," in data_uri_or_b64 else data_uri_or_b64
    # Rough decoded size upper bound
    est_bytes = (len(payload) * 3) // 4
    if est_bytes > max_bytes:
        raise ValueError(f"Image payload exceeds maximum allowed size ({max_bytes} bytes).")


def validate_audio_bytes(data: bytes, filename: str, max_bytes: int) -> str:
    """Validate uploaded audio bytes size and container magic header."""
    if not data:
        raise ValueError("Uploaded audio file is empty.")
    if len(data) > max_bytes:
        raise ValueError(f"Audio file exceeds maximum allowed size ({max_bytes} bytes).")
    header = data[:16]
    if header[:4] == b"RIFF":
        return "wav"
    if header[:4] == b"fLaC":
        return "flac"
    if header[:4] == b"OggS":
        return "ogg"
    if header[:4] == b"\x1a\x45\xdf\xa3":
        return "webm"
    if header[:3] == b"ID3" or (len(header) >= 2 and header[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
        return "mp3"
    if len(header) >= 8 and header[4:8] in (b"ftyp", b"moov", b"mdat"):
        return "mp4"
    ext = Path(filename or "").suffix.lower().lstrip(".")
    if ext in ("wav", "flac", "mp3", "ogg", "webm", "m4a", "mp4"):
        return ext
    raise ValueError("Unsupported or unrecognized audio container format.")


# ---------------------------------------------------------------------------
# Lightweight In-Memory Sliding-Window Rate Limiter
# ---------------------------------------------------------------------------
class SlidingWindowRateLimiter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def allow(self, key: str, max_requests: int, window_sec: float) -> bool:
        now = time.monotonic()
        cutoff = now - window_sec
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= max_requests:
                return False
            q.append(now)
            return True

    def reset(self, key: Optional[str] = None) -> None:
        with self._lock:
            if key is None:
                self._hits.clear()
            else:
                self._hits.pop(key, None)


rate_limiter = SlidingWindowRateLimiter()
