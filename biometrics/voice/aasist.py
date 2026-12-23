"""Stage 2: AASIST ONNX anti-spoofing adapter (exact port from Krishna Vamsi's VoiceModule).

Preserves:
  - Fixed length: 64,600 samples @ 16,000 Hz (4.0375s)
  - Short audio: periodic repeat padding via np.tile
  - Long audio: 100ms-hop maximum-energy window selection
  - Input shape: [1, 64600] float32
  - Numerically stable softmax over 2-class logits: [spoof_prob, bona_fide_prob]
  - Decision: is_bonafide = bona_fide_prob > spoof_prob
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from biometrics.config import settings
from biometrics.monitoring import monitor
from .audio_standardization import read_wav_float32

log = logging.getLogger("bifeds.voice.aasist")

AASIST_REPO_ID = "SpeechAntiSpoofingBenchmarks/AASIST"
AASIST_FILENAME = "aasist.onnx"
AASIST_REQUIRED_SAMPLES = 64600


class AASISTAdapter:
    def __init__(self, weight_path: Optional[str] = None) -> None:
        self.expected_weight_path = weight_path or str(settings.voice_models_dir / "aasist" / AASIST_FILENAME)
        self.session = None
        self._input_name: Optional[str] = None
        self._lock = threading.Lock()
        self._error_message = (
            "AASIST not loaded yet (lazy-load on first use)."
            if os.path.isfile(self.expected_weight_path)
            else "AASIST ONNX weights not found locally."
        )

    @property
    def is_available(self) -> bool:
        return self.session is not None

    def load(self, allow_download: bool = False) -> bool:
        with self._lock:
            if self.session is not None:
                return True
            t0 = time.perf_counter()
            model_path = self.expected_weight_path
            if not os.path.isfile(model_path):
                if not allow_download:
                    self._error_message = (
                        f"AASIST model missing at {model_path}. Run scripts/download_models.py --aasist."
                    )
                    return False
                try:
                    from huggingface_hub import hf_hub_download  # type: ignore
                    os.makedirs(os.path.dirname(model_path), exist_ok=True)
                    model_path = hf_hub_download(
                        repo_id=AASIST_REPO_ID,
                        filename=AASIST_FILENAME,
                        local_dir=os.path.dirname(model_path),
                    )
                except Exception as e:
                    self._error_message = f"AASIST download failed: {e}"
                    return False

            try:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = settings.onnx_intra_op_threads
                self.session = ort.InferenceSession(
                    model_path,
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._input_name = self.session.get_inputs()[0].name
                self._error_message = ""
                monitor.record_model_load("aasist_onnx", (time.perf_counter() - t0) * 1000)
                return True
            except Exception as e:
                self._error_message = f"Failed to initialize AASIST ONNX session: {e}"
                return False

    def predict(self, audio_path: str) -> Tuple[bool, str, float, float, float]:
        """Return (is_bonafide, predicted_class, bona_fide_prob, spoof_prob, inference_time_ms)."""
        if not self.is_available and not self.load(allow_download=False):
            raise RuntimeError(f"AASIST unavailable: {self._error_message}")

        audio, sr = read_wav_float32(audio_path)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 16000:
            raise ValueError(f"Expected 16000 Hz standardized audio, got {sr}")

        audio = audio.astype(np.float32)
        total_samples = len(audio)
        if total_samples == 0:
            raise ValueError("Empty audio input for AASIST.")

        if total_samples < AASIST_REQUIRED_SAMPLES:
            repeats = int(np.ceil(AASIST_REQUIRED_SAMPLES / total_samples))
            audio_input = np.tile(audio, repeats)[:AASIST_REQUIRED_SAMPLES]
        elif total_samples == AASIST_REQUIRED_SAMPLES:
            audio_input = audio
        else:
            hop = int(sr * 0.1)
            best_energy = -1.0
            best_start = 0
            for start in range(0, total_samples - AASIST_REQUIRED_SAMPLES + 1, hop):
                energy = float(np.sum(audio[start : start + AASIST_REQUIRED_SAMPLES] ** 2))
                if energy > best_energy:
                    best_energy = energy
                    best_start = start
            audio_input = audio[best_start : best_start + AASIST_REQUIRED_SAMPLES]

        t0 = time.perf_counter()
        with self._lock:
            logits = self.session.run(
                None,
                {self._input_name: audio_input[np.newaxis, :]},
            )[0][0]
        inf_ms = (time.perf_counter() - t0) * 1000
        monitor.record_latency("voice_aasist", inf_ms)

        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / exp_logits.sum()
        spoof_prob = float(probs[0])
        bona_fide_prob = float(probs[1])
        is_bonafide = bona_fide_prob > spoof_prob
        predicted_class = "bona_fide" if is_bonafide else "spoof"

        # Non-PII acoustic summary to diagnose Bluetooth/codec band-limiting false spoofs
        try:
            spec = np.abs(np.fft.rfft(audio_input))
            freqs = np.fft.rfftfreq(len(audio_input), d=1.0 / sr)
            total_e = float(spec.sum()) + 1e-12
            e_gt4k = float(spec[freqs > 4000].sum()) / total_e
            e_gt6k = float(spec[freqs > 6000].sum()) / total_e
            rms = float(np.sqrt(np.mean(audio_input ** 2)))
            print(
                f"[AASIST] pred={predicted_class} logits=({float(logits[0]):.3f},{float(logits[1]):.3f}) "
                f"bona={bona_fide_prob:.4f} spoof={spoof_prob:.4f} samples={total_samples} "
                f"rms={rms:.4f} e>4k={e_gt4k:.4f} e>6k={e_gt6k:.4f}",
                flush=True,
            )
        except Exception:
            pass

        return is_bonafide, predicted_class, bona_fide_prob, spoof_prob, inf_ms

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "AASIST Anti-Spoofing (ONNX)",
            "available": self.is_available,
            "weight_file_found": os.path.isfile(self.expected_weight_path),
            "expected_weight_path": self.expected_weight_path,
            "hf_repo": AASIST_REPO_ID,
            "required_samples": AASIST_REQUIRED_SAMPLES,
            "error": "" if self.is_available else self._error_message,
        }
