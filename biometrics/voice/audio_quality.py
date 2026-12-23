"""Real-world acoustic audio quality diagnostics for ordinary microphones.

Strictly separates audio quality failures from spoof detection:
  - INVALID_AUDIO
  - LOW_VOLUME
  - EXCESSIVE_NOISE
  - INSUFFICIENT_SPEECH
  - TOO_SHORT / TOO_LONG
  - OK

Designed for everyday environments (classrooms, offices, fan/AC noise, laptop mics,
budget headsets, quiet speakers) while still rejecting silence and unusable distortion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

import numpy as np


@dataclass(frozen=True)
class AudioQualityReport:
    ok: bool
    status: str  # OK | INVALID_AUDIO | TOO_SHORT | TOO_LONG | LOW_VOLUME | EXCESSIVE_NOISE | INSUFFICIENT_SPEECH
    user_message: str
    admin_detail: str
    duration_sec: float
    peak: float
    rms: float
    clipping_ratio: float
    noise_floor_rms: float
    speech_level_rms: float
    estimated_snr_db: float
    estimated_speech_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "user_message": self.user_message,
            "admin_detail": self.admin_detail,
            "duration_sec": round(self.duration_sec, 3),
            "peak": round(self.peak, 5),
            "rms": round(self.rms, 5),
            "clipping_ratio": round(self.clipping_ratio, 4),
            "noise_floor_rms": round(self.noise_floor_rms, 5),
            "speech_level_rms": round(self.speech_level_rms, 5),
            "estimated_snr_db": round(self.estimated_snr_db, 2),
            "estimated_speech_ratio": round(self.estimated_speech_ratio, 3),
        }


def analyze_audio_quality(
    audio: np.ndarray,
    sr: int = 16000,
    *,
    min_duration_sec: float = 1.0,
    max_duration_sec: float = 30.0,
    min_peak: float = 0.008,
    min_rms: float = 0.0018,
    min_snr_db: float = 3.0,
    max_clipping_ratio: float = 0.35,
) -> AudioQualityReport:
    """Measure adaptive noise floor, SNR, volume, clipping, and duration without modifying audio."""
    if audio is None or audio.size == 0 or not np.all(np.isfinite(audio)):
        return AudioQualityReport(
            ok=False, status="INVALID_AUDIO",
            user_message="Could not read microphone audio. Please try again.",
            admin_detail="Empty or non-finite waveform.",
            duration_sec=0.0, peak=0.0, rms=0.0, clipping_ratio=0.0,
            noise_floor_rms=0.0, speech_level_rms=0.0, estimated_snr_db=0.0,
            estimated_speech_ratio=0.0,
        )

    wav = np.asarray(audio, dtype=np.float32)
    wav = wav - float(np.mean(wav))
    duration = float(len(wav)) / max(int(sr), 1)
    peak = float(np.max(np.abs(wav)))
    rms = float(np.sqrt(np.mean(wav ** 2)))
    clip_ratio = float(np.mean(np.abs(wav) >= 0.99))

    # Frame-based energy profile (30 ms frames, 15 ms hop) for adaptive noise-floor & SNR
    frame_len = max(1, int(0.03 * sr))
    hop = max(1, int(0.015 * sr))
    if len(wav) >= frame_len:
        starts = range(0, len(wav) - frame_len + 1, hop)
        frame_rms = np.array([np.sqrt(np.mean(wav[s : s + frame_len] ** 2)) for s in starts], dtype=np.float32)
    else:
        frame_rms = np.array([rms], dtype=np.float32)

    noise_floor = float(np.percentile(frame_rms, 15))
    speech_level = float(np.percentile(frame_rms, 90))
    snr_db = float(20.0 * np.log10((speech_level + 1e-8) / (noise_floor + 1e-8)))

    # Adaptive frame activity threshold:
    # - When pauses exist (normal SNR), require 2x noise floor.
    # - When speech is continuous with no silence gaps, fall back to absolute min_rms*2
    #   so a steady clear speaker is not misclassified as silent/noisy.
    act_thresh = max(min_rms * 0.85, noise_floor * 2.0) if snr_db >= min_snr_db else (min_rms * 2.0)
    speech_ratio = float(np.mean(frame_rms >= act_thresh)) if frame_rms.size else 0.0

    # Zero-crossing check distinguishes flat broadband static noise from continuous voiced speech
    zcr = float(np.mean(np.abs(np.diff(np.signbit(wav))))) if wav.size > 1 else 0.0
    looks_like_broadband_noise = (snr_db < min_snr_db) and (noise_floor > 0.03) and (zcr > 0.25)

    def _fail(status: str, user_msg: str, admin_msg: str) -> AudioQualityReport:
        return AudioQualityReport(
            ok=False, status=status, user_message=user_msg, admin_detail=admin_msg,
            duration_sec=duration, peak=peak, rms=rms, clipping_ratio=clip_ratio,
            noise_floor_rms=noise_floor, speech_level_rms=speech_level,
            estimated_snr_db=snr_db, estimated_speech_ratio=speech_ratio,
        )

    if duration < min_duration_sec:
        return _fail("TOO_SHORT", "Please speak for a little longer.", f"dur={duration:.2f}s < {min_duration_sec:.1f}s")
    if duration > max_duration_sec:
        return _fail("TOO_LONG", "Recording was too long. Please speak for 3–5 seconds.", f"dur={duration:.2f}s > {max_duration_sec:.1f}s")
    if peak < min_peak or rms < min_rms:
        return _fail("LOW_VOLUME", "Your voice is too quiet. Please move slightly closer and speak naturally.", f"peak={peak:.4f}, rms={rms:.4f}")
    if clip_ratio > max_clipping_ratio:
        return _fail("EXCESSIVE_NOISE", "Audio was heavily distorted. Please move slightly back from the microphone.", f"clip_ratio={clip_ratio:.3f} > {max_clipping_ratio:.2f}")
    if speech_ratio < 0.06 and snr_db < min_snr_db:
        return _fail("INSUFFICIENT_SPEECH", "Could not hear clear speech. Please try again in a slightly quieter spot.", f"speech_ratio={speech_ratio:.3f}, snr={snr_db:.1f}dB")
    if looks_like_broadband_noise:
        return _fail("EXCESSIVE_NOISE", "Please try again in a quieter location.", f"snr={snr_db:.1f}dB < {min_snr_db:.1f}dB, noise_floor={noise_floor:.4f}, zcr={zcr:.3f}")

    return AudioQualityReport(
        ok=True, status="OK",
        user_message="Audio quality acceptable.",
        admin_detail=f"dur={duration:.2f}s rms={rms:.4f} snr={snr_db:.1f}dB speech_ratio={speech_ratio:.2f}",
        duration_sec=duration, peak=peak, rms=rms, clipping_ratio=clip_ratio,
        noise_floor_rms=noise_floor, speech_level_rms=speech_level,
        estimated_snr_db=snr_db, estimated_speech_ratio=speech_ratio,
    )
