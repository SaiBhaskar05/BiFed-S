"""Legacy AASIST ONNX provider retained strictly as an optional comparison baseline."""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from biometrics.voice.aasist import AASISTAdapter
from biometrics.voice.audio_standardization import write_wav_pcm16
from .base import AntiSpoofResult, VoiceAntiSpoofProvider


class AASISTBaselineProvider(VoiceAntiSpoofProvider):
    """Wraps the preserved AASISTAdapter without altering its original math."""

    def __init__(self, adapter: AASISTAdapter | None = None) -> None:
        self._adapter = adapter or AASISTAdapter()

    @property
    def is_available(self) -> bool:
        return self._adapter.is_available

    def load(self) -> bool:
        return self._adapter.load(allow_download=False)

    def unload(self) -> None:
        self._adapter.session = None

    def predict(
        self,
        waveform_16k: np.ndarray,
        sample_rate: int = 16000,
        *,
        audio_quality_status: str = "OK",
    ) -> AntiSpoofResult:
        if sample_rate != 16000:
            return AntiSpoofResult(
                model_name="SpeechAntiSpoofingBenchmarks/AASIST",
                model_version="asvspoof2019_la",
                available=self.is_available,
                decision="PROCESSING_ERROR",
                audio_quality_status=audio_quality_status,
                failure_reason=f"Expected 16000 Hz waveform, got {sample_rate} Hz.",
            )
        if not self.is_available and not self.load():
            return AntiSpoofResult(
                model_name="SpeechAntiSpoofingBenchmarks/AASIST",
                model_version="asvspoof2019_la",
                available=False,
                decision="MODEL_UNAVAILABLE",
                audio_quality_status=audio_quality_status,
                failure_reason=self._adapter.get_status().get("error"),
            )
        fd, tmp_wav = tempfile.mkstemp(suffix=".wav", prefix="aasist_cmp_")
        os.close(fd)
        try:
            write_wav_pcm16(tmp_wav, np.asarray(waveform_16k, dtype=np.float32), 16000)
            is_bonafide, _cls, bp, sp, inf_ms = self._adapter.predict(tmp_wav)
            return AntiSpoofResult(
                model_name="SpeechAntiSpoofingBenchmarks/AASIST",
                model_version="asvspoof2019_la",
                available=True,
                genuine_score=bp,
                synthetic_score=sp,
                decision="GENUINE" if is_bonafide else "SPOOF_DETECTED",
                applied_threshold=0.50,
                temperature=1.0,
                latency_ms=inf_ms,
                audio_quality_status=audio_quality_status,
                failure_reason=None if is_genuine_val(is_bonafide) else "synthetic_or_spoof_detected",
            )
        except Exception as exc:
            return AntiSpoofResult(
                model_name="SpeechAntiSpoofingBenchmarks/AASIST",
                model_version="asvspoof2019_la",
                available=True,
                decision="PROCESSING_ERROR",
                audio_quality_status=audio_quality_status,
                failure_reason=str(exc),
            )
        finally:
            try:
                Path(tmp_wav).unlink(missing_ok=True)
            except Exception:
                pass

    def health_check(self) -> Dict[str, Any]:
        return self._adapter.get_status()

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "provider": "aasist_baseline",
            "repo_id": "SpeechAntiSpoofingBenchmarks/AASIST",
            "note": "Offline comparison baseline (ASVspoof 2019 LA studio-trained).",
        }


def is_genuine_val(flag: bool) -> bool:
    return bool(flag)
