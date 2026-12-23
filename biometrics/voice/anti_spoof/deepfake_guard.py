"""Primary CPU-optimized voice anti-spoofing provider: Tamarillo/voice-deepfake-guard-base.

Official repository metadata (verified @ revision dad704ad2a29702fed8fb88a33a1c40ea5f28143):
  - Backbone: facebook/wav2vec2-xls-r-300m (multilingual XLS-R, Apache 2.0)
  - Artifact: onnx/model_quantized.onnx (INT8 quantized, 355,476,066 bytes)
  - Input:    16 kHz mono float32 waveform, zero-mean unit-variance normalized
              per preprocessor_config.json (do_normalize=true)
  - Labels:   id2label = {"0": "fake", "1": "real"}
  - Temp:     calibration.json -> temperature = 0.9314 (logits / T before softmax)

Runs on PATH A (original decoded 16 kHz waveform BEFORE DeepFilterNet3 enhancement)
using a single reusable ONNX Runtime CPUExecutionProvider session.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from biometrics.config import settings
from biometrics.monitoring import monitor
from .base import AntiSpoofResult, VoiceAntiSpoofProvider

REPO_ID = "Tamarillo/voice-deepfake-guard-base"
PINNED_REVISION = "dad704ad2a29702fed8fb88a33a1c40ea5f28143"
QUANT_REL_PATH = Path("onnx") / "model_quantized.onnx"
MAX_SAMPLES_DEFAULT = 16000 * 6  # Cap at 6s centered/max-energy window for fast predictable CPU latency


class DeepfakeGuardProvider(VoiceAntiSpoofProvider):
    """INT8 ONNX Runtime wrapper for Tamarillo/voice-deepfake-guard-base."""

    def __init__(
        self,
        model_dir: Optional[Path] = None,
        *,
        genuine_threshold: Optional[float] = None,
        max_samples: int = MAX_SAMPLES_DEFAULT,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else (settings.voice_models_dir / "deepfake_guard_base")
        self.onnx_path = self.model_dir / QUANT_REL_PATH
        self.calibration_path = self.model_dir / "calibration.json"
        self.config_path = self.model_dir / "config.json"
        self.max_samples = int(max_samples)
        # Default operational threshold: genuine_prob >= 0.50 (unless overridden by local calibration)
        self._explicit_threshold = genuine_threshold
        self.temperature = 1.0
        self.fake_idx = 0
        self.real_idx = 1
        self.session = None
        self._input_names: list[str] = []
        self._lock = threading.Lock()
        self._error = (
            "DeepfakeGuard not loaded yet (will auto-load)."
            if self.onnx_path.is_file()
            else f"DeepfakeGuard ONNX missing at {self.onnx_path}. Run scripts/download_models.py."
        )
        self._load_metadata_files()

    def _load_metadata_files(self) -> None:
        if self.config_path.is_file():
            try:
                cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
                id2label = cfg.get("id2label", {})
                for k, v in id2label.items():
                    if str(v).lower() in ("fake", "spoof", "synthetic"):
                        self.fake_idx = int(k)
                    elif str(v).lower() in ("real", "bona_fide", "bonafide", "genuine"):
                        self.real_idx = int(k)
            except Exception:
                pass
        if self.calibration_path.is_file():
            try:
                cal = json.loads(self.calibration_path.read_text(encoding="utf-8"))
                if "temperature" in cal and float(cal["temperature"]) > 0:
                    self.temperature = float(cal["temperature"])
            except Exception:
                pass

    @property
    def is_available(self) -> bool:
        return self.session is not None

    @property
    def applied_threshold(self) -> float:
        if self._explicit_threshold is not None:
            return float(self._explicit_threshold)
        # Check optional local calibrated override file created by calibration.py
        local_cal = self.model_dir / "local_calibration.json"
        if local_cal.is_file():
            try:
                d = json.loads(local_cal.read_text(encoding="utf-8"))
                if "genuine_threshold" in d:
                    return float(d["genuine_threshold"])
            except Exception:
                pass
        # Conservative balanced default (real_prob >= 0.50); refine via local calibration tool
        return 0.50

    def load(self) -> bool:
        with self._lock:
            if self.session is not None:
                return True
            if not self.onnx_path.is_file():
                self._error = f"DeepfakeGuard ONNX missing at {self.onnx_path}."
                return False
            self._load_metadata_files()
            t0 = time.perf_counter()
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.intra_op_num_threads = max(1, min(4, int(settings.onnx_intra_op_threads)))
                opts.inter_op_num_threads = 1
                self.session = ort.InferenceSession(
                    str(self.onnx_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._input_names = [i.name for i in self.session.get_inputs()]
                self._error = ""
                monitor.record_model_load("voice_deepfake_guard_base_int8", (time.perf_counter() - t0) * 1000.0)
                return True
            except Exception as exc:
                self._error = f"Failed to initialize DeepfakeGuard ONNX session: {exc}"
                return False

    def unload(self) -> None:
        with self._lock:
            self.session = None
            self._input_names = []

    @staticmethod
    def _select_window(wav: np.ndarray, max_samples: int, sr: int = 16000) -> np.ndarray:
        if len(wav) <= max_samples:
            return wav
        hop = max(1, int(sr * 0.25))
        best_e = -1.0
        best_start = 0
        for s in range(0, len(wav) - max_samples + 1, hop):
            e = float(np.sum(wav[s : s + max_samples] ** 2))
            if e > best_e:
                best_e = e
                best_start = s
        return wav[best_start : best_start + max_samples]

    @staticmethod
    def _normalize_wav2vec2(wav: np.ndarray) -> np.ndarray:
        """Exact HuggingFace Wav2Vec2FeatureExtractor zero-mean unit-variance normalization."""
        mean = float(np.mean(wav))
        var = float(np.var(wav))
        return ((wav - mean) / np.sqrt(var + 1e-7)).astype(np.float32)

    def predict(
        self,
        waveform_16k: np.ndarray,
        sample_rate: int = 16000,
        *,
        audio_quality_status: str = "OK",
    ) -> AntiSpoofResult:
        if sample_rate != 16000:
            return AntiSpoofResult(
                model_name=REPO_ID,
                model_version=PINNED_REVISION[:12],
                available=self.is_available,
                decision="PROCESSING_ERROR",
                audio_quality_status=audio_quality_status,
                failure_reason=f"Expected 16000 Hz waveform, got {sample_rate} Hz.",
            )
        if not self.is_available and not self.load():
            return AntiSpoofResult(
                model_name=REPO_ID,
                model_version=PINNED_REVISION[:12],
                available=False,
                decision="MODEL_UNAVAILABLE",
                audio_quality_status=audio_quality_status,
                failure_reason=self._error,
            )

        wav = np.asarray(waveform_16k, dtype=np.float32)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if wav.size < 1600 or not np.all(np.isfinite(wav)):
            return AntiSpoofResult(
                model_name=REPO_ID,
                model_version=PINNED_REVISION[:12],
                available=True,
                decision="PROCESSING_ERROR",
                audio_quality_status=audio_quality_status,
                failure_reason="Waveform too short or non-finite for anti-spoofing.",
            )

        wav = self._select_window(wav, self.max_samples, sample_rate)
        norm_wav = self._normalize_wav2vec2(wav)
        input_values = norm_wav[np.newaxis, :]
        feeds: Dict[str, np.ndarray] = {self._input_names[0]: input_values}
        if len(self._input_names) > 1 and "attention_mask" in self._input_names[1]:
            feeds[self._input_names[1]] = np.ones_like(input_values, dtype=np.int64)

        t0 = time.perf_counter()
        try:
            with self._lock:
                logits = self.session.run(None, feeds)[0][0]
            latency_ms = (time.perf_counter() - t0) * 1000.0
            monitor.record_latency("voice_deepfake_guard", latency_ms)
        except Exception as exc:
            return AntiSpoofResult(
                model_name=REPO_ID,
                model_version=PINNED_REVISION[:12],
                available=True,
                decision="PROCESSING_ERROR",
                audio_quality_status=audio_quality_status,
                failure_reason=f"ONNX inference error: {exc}",
            )

        scaled = np.asarray(logits, dtype=np.float64) / max(self.temperature, 1e-4)
        exp_l = np.exp(scaled - np.max(scaled))
        probs = exp_l / exp_l.sum()
        fake_prob = float(probs[self.fake_idx])
        real_prob = float(probs[self.real_idx])
        thresh = self.applied_threshold
        is_genuine = real_prob >= thresh

        print(
            f"[DEEPFAKE_GUARD] decision={'GENUINE' if is_genuine else 'SPOOF'} "
            f"real={real_prob:.4f} fake={fake_prob:.4f} thr={thresh:.2f} "
            f"temp={self.temperature:.4f} dur={len(wav)/sample_rate:.2f}s "
            f"lat={latency_ms:.1f}ms",
            flush=True,
        )

        return AntiSpoofResult(
            model_name=REPO_ID,
            model_version=PINNED_REVISION[:12],
            available=True,
            genuine_score=real_prob,
            synthetic_score=fake_prob,
            decision="GENUINE" if is_genuine else "SPOOF_DETECTED",
            applied_threshold=thresh,
            temperature=self.temperature,
            latency_ms=latency_ms,
            audio_quality_status=audio_quality_status,
            failure_reason=None if is_genuine else "synthetic_or_spoof_detected",
            raw_logits=[float(x) for x in logits],
        )

    def health_check(self) -> Dict[str, Any]:
        return {
            "name": "DeepfakeGuard Base (XLS-R INT8 ONNX)",
            "repo_id": REPO_ID,
            "revision": PINNED_REVISION,
            "available": self.is_available,
            "weight_file_found": self.onnx_path.is_file(),
            "expected_weight_path": str(self.onnx_path),
            "threshold": self.applied_threshold,
            "temperature": self.temperature,
            "license": "apache-2.0",
            "error": "" if self.is_available else self._error,
        }

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "provider": "deepfake_guard_base",
            "repo_id": REPO_ID,
            "revision": PINNED_REVISION,
            "backbone": "facebook/wav2vec2-xls-r-300m (multilingual)",
            "quantization": "INT8 ONNX",
            "sample_rate": 16000,
            "id2label": {str(self.fake_idx): "fake", str(self.real_idx): "real"},
            "temperature": self.temperature,
            "applied_threshold": self.applied_threshold,
        }
