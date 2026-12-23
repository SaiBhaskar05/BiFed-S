"""Stage 4: Silero VAD adapter (exact port from Krishna Vamsi's VoiceModule)."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Tuple

import numpy as np

from biometrics.config import settings
from biometrics.monitoring import monitor
from .audio_standardization import read_wav_float32, write_wav_pcm16

log = logging.getLogger("bifeds.voice.vad")

TARGET_SR = 16000
MIN_SPEECH_SAMPLES = int(TARGET_SR * settings.voice_min_speech_sec)  # 8000 samples (0.5s)


class SileroVADAdapter:
    def __init__(self) -> None:
        self._vad_model = None
        self._lock = threading.Lock()
        self._error_message = "silero-vad not loaded."

    @property
    def is_available(self) -> bool:
        return self._vad_model is not None

    def load(self) -> bool:
        with self._lock:
            if self._vad_model is not None:
                return True
            t0 = time.perf_counter()
            try:
                from silero_vad import load_silero_vad  # type: ignore
                self._vad_model = load_silero_vad()
                self._vad_model.eval()
                self._error_message = ""
                monitor.record_model_load("silero_vad", (time.perf_counter() - t0) * 1000)
                return True
            except ImportError as e:
                self._error_message = f"silero-vad package not installed ({e})."
                return False
            except Exception as e:
                self._error_message = f"Silero VAD load failed: {e}"
                return False

    def process(self, audio_path: str) -> Tuple[bool, float, float, float, float]:
        """Trim silence in-place.

        Returns:
            (has_sufficient_speech, original_duration_sec, speech_duration_sec, silence_removed_sec, proc_ms)
        """
        if not self.is_available and not self.load():
            raise RuntimeError(f"Silero VAD unavailable: {self._error_message}")

        import torch
        from silero_vad import get_speech_timestamps  # type: ignore

        audio, sr = read_wav_float32(audio_path)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != TARGET_SR:
            raise ValueError(f"Expected {TARGET_SR} Hz, got {sr}")
        if not np.isfinite(audio).all():
            raise ValueError("Audio contains NaN or Inf values")

        audio = audio.astype(np.float32)
        original_duration = len(audio) / sr

        t0 = time.perf_counter()
        waveform = torch.from_numpy(audio.copy())
        with self._lock:
            timestamps = get_speech_timestamps(
                waveform,
                self._vad_model,
                sampling_rate=TARGET_SR,
                threshold=0.5,
                min_speech_duration_ms=100,
                min_silence_duration_ms=200,
                speech_pad_ms=100,
            )
        proc_ms = (time.perf_counter() - t0) * 1000
        monitor.record_latency("voice_silero_vad", proc_ms)

        if not timestamps:
            return False, original_duration, 0.0, original_duration, proc_ms

        segments = [audio[item["start"] : item["end"]] for item in timestamps]
        speech_audio = np.concatenate(segments).astype(np.float32)
        speech_duration = len(speech_audio) / sr
        silence_removed = max(0.0, original_duration - speech_duration)
        has_sufficient = len(speech_audio) >= MIN_SPEECH_SAMPLES

        if has_sufficient:
            write_wav_pcm16(audio_path, speech_audio, sr)

        return has_sufficient, original_duration, speech_duration, silence_removed, proc_ms

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "Silero VAD",
            "available": self.is_available,
            "threshold": 0.5,
            "min_speech_sec": settings.voice_min_speech_sec,
            "error": "" if self.is_available else self._error_message,
        }
