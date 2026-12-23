"""Offline voice challenge-response generator & near-match STT verifier.

Uses `faster-whisper` (`tiny.en`, INT8 CTranslate2 CPU) lazily loaded once and
reused across kiosk sessions. Runs 100% locally after initial model download.
"""
from __future__ import annotations

import difflib
import io
import os
import random
import re
import secrets
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from biometrics.config import settings

_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "o": "0",
    "one": "1", "won": "1",
    "two": "2", "to": "2", "too": "2",
    "three": "3", "tree": "3",
    "four": "4", "for": "4", "fore": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8", "ate": "8",
    "nine": "9", "niner": "9",
}

_NATURAL_PHRASES: List[str] = [
    "Good morning, verify my check in",
    "I am present here today",
    "Clear sky over green hills",
    "Open the gate for attendance",
    "Please verify my voice now",
    "Bright sun and fresh air",
    "Ready to start my day",
    "Safe check in with voice",
    "Hello, confirm my attendance",
    "Quiet room, clear speech today",
]


@dataclass
class VoiceChallenge:
    challenge_id: str
    challenge_type: str  # "digits" or "phrase"
    prompt_label: str
    expected_text: str
    expected_display: str
    created_at: float
    expires_at: float
    used: bool = False

    def is_expired(self) -> bool:
        return time.time() > self.expires_at

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "challenge_id": self.challenge_id,
            "type": self.challenge_type,
            "prompt_label": self.prompt_label,
            "expected_display": self.expected_display,
            "expires_in_sec": max(0, int(self.expires_at - time.time())),
        }


def generate_voice_challenge(ttl_sec: int = 90) -> VoiceChallenge:
    """Create a fresh random single-use voice question bound to one kiosk session."""
    now = time.time()
    cid = f"chg_{secrets.token_urlsafe(8)}"
    if random.random() < 0.55:
        digits = [str(secrets.randbelow(10)) for _ in range(4)]
        expected = "".join(digits)
        display = "  ".join(digits)
        return VoiceChallenge(
            challenge_id=cid,
            challenge_type="digits",
            prompt_label="Read this 4-digit code aloud",
            expected_text=expected,
            expected_display=display,
            created_at=now,
            expires_at=now + ttl_sec,
        )
    phrase = secrets.choice(_NATURAL_PHRASES)
    return VoiceChallenge(
        challenge_id=cid,
        challenge_type="phrase",
        prompt_label="Speak this short sentence aloud",
        expected_text=phrase,
        expected_display=phrase,
        created_at=now,
        expires_at=now + ttl_sec,
    )


def _normalize_text(text: str) -> str:
    s = (text or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_digits(text: str) -> str:
    norm = _normalize_text(text)
    out: List[str] = []
    for tok in norm.split():
        if tok.isdigit():
            out.extend(list(tok))
        elif tok in _DIGIT_WORDS:
            out.append(_DIGIT_WORDS[tok])
    return "".join(out)


def verify_transcript_near_match(
    challenge: VoiceChallenge,
    transcript: str,
) -> Dict[str, Any]:
    """Verify the spoken transcript against the session challenge with fair near-match tolerance."""
    heard_clean = _normalize_text(transcript)
    if not heard_clean:
        return {
            "passed": False,
            "match_score": 0.0,
            "transcript": "",
            "reason": "Could not hear clear words. Please speak a bit louder.",
        }

    if challenge.challenge_type == "digits":
        exp_digits = challenge.expected_text
        heard_digits = _extract_digits(transcript)
        seq_ratio = difflib.SequenceMatcher(None, exp_digits, heard_digits).ratio() if heard_digits else 0.0
        # Allow exact match OR 3-of-4 digits matching cleanly (handles minor STT slips like "two"/"three")
        matches_in_order = 0
        j = 0
        for ch in exp_digits:
            pos = heard_digits.find(ch, j)
            if pos != -1:
                matches_in_order += 1
                j = pos + 1
        token_recall = matches_in_order / max(len(exp_digits), 1)
        score = round(max(seq_ratio, token_recall), 3)
        passed = (exp_digits in heard_digits) or (seq_ratio >= 0.75) or (matches_in_order >= 3 and len(heard_digits) <= 6)
        return {
            "passed": passed,
            "match_score": score,
            "transcript": transcript.strip(),
            "heard_normalized": heard_digits or heard_clean,
            "reason": "Code verified." if passed else "Spoken code didn't match. Please read the digits on screen.",
        }

    exp_clean = _normalize_text(challenge.expected_text)
    exp_tokens = set(exp_clean.split())
    heard_tokens = set(heard_clean.split())
    char_ratio = difflib.SequenceMatcher(None, exp_clean, heard_clean).ratio()
    word_recall = len(exp_tokens & heard_tokens) / max(len(exp_tokens), 1)
    combined = round(0.55 * char_ratio + 0.45 * word_recall, 3)
    passed = (combined >= 0.62) or (word_recall >= 0.67)
    return {
        "passed": passed,
        "match_score": combined,
        "transcript": transcript.strip(),
        "heard_normalized": heard_clean,
        "reason": "Answer verified." if passed else "Spoken answer didn't match. Please say the sentence shown on screen.",
    }


class OfflineWhisperSTT:
    """Lazy singleton wrapper around faster-whisper tiny.en (INT8 CPU)."""

    def __init__(self, model_size: str = "tiny.en") -> None:
        self.model_size = model_size
        self.download_root = settings.voice_models_dir / "whisper_tiny_en"
        self._model = None
        self._lock = threading.Lock()
        self._error = ""

    @property
    def is_available(self) -> bool:
        return self._model is not None

    def load(self) -> bool:
        with self._lock:
            if self._model is not None:
                return True
            try:
                from faster_whisper import WhisperModel
                self.download_root.mkdir(parents=True, exist_ok=True)
                self._model = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=max(1, min(4, int(os.environ.get("BIFEDS_STT_THREADS", "2")))),
                    download_root=str(self.download_root),
                )
                self._error = ""
                return True
            except Exception as exc:
                self._error = str(exc)
                return False

    def transcribe(self, raw_audio_bytes: bytes, filename: str = "probe.wav") -> Tuple[bool, str, float, str]:
        """Return (ok, transcript, latency_ms, error)."""
        if not self.load():
            return False, "", 0.0, self._error or "Speech-to-text unavailable."

        t0 = time.perf_counter()
        suffix = Path(filename or "probe.wav").suffix or ".wav"
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                tf.write(raw_audio_bytes)
                tmp_path = tf.name
            with self._lock:
                segments, _info = self._model.transcribe(
                    tmp_path,
                    language="en",
                    beam_size=1,
                    vad_filter=True,
                    without_timestamps=True,
                )
                text = " ".join(seg.text.strip() for seg in segments).strip()
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return True, text, lat_ms, ""
        except Exception as exc:
            return False, "", (time.perf_counter() - t0) * 1000.0, str(exc)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass


_stt_instance: Optional[OfflineWhisperSTT] = None


def get_stt() -> OfflineWhisperSTT:
    global _stt_instance
    if _stt_instance is None:
        _stt_instance = OfflineWhisperSTT()
    return _stt_instance
