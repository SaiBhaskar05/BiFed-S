"""Stage 3: DeepFilterNet3 enhancement adapter (exact port from Krishna Vamsi's VoiceModule)."""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, Tuple

import numpy as np

from biometrics.config import settings
from biometrics.monitoring import monitor
from .audio_standardization import read_wav_float32, write_wav_pcm16

log = logging.getLogger("bifeds.voice.df3")


class DeepFilterNet3Adapter:
    def __init__(self) -> None:
        self.expected_weight_path = str(settings.voice_models_dir / "deepfilternet3")
        self._df_model = None
        self._df_state = None
        self._df_sr = 48000
        self._lock = threading.Lock()
        self._error_message = "DeepFilterNet3 not loaded."

    @property
    def is_available(self) -> bool:
        return self._df_model is not None and self._df_state is not None

    def load(self) -> bool:
        with self._lock:
            if self.is_available:
                return True
            t0 = time.perf_counter()
            try:
                from df.enhance import init_df  # type: ignore
                if os.path.isdir(self.expected_weight_path) and os.listdir(self.expected_weight_path):
                    self._df_model, self._df_state, _ = init_df(model_base_dir=self.expected_weight_path)
                else:
                    self._df_model, self._df_state, _ = init_df()
                self._df_sr = int(self._df_state.sr())
                self._error_message = ""
                monitor.record_model_load("deepfilternet3", (time.perf_counter() - t0) * 1000)
                return True
            except ImportError as e:
                self._error_message = f"deepfilternet package not installed ({e})."
                return False
            except Exception as e:
                self._error_message = f"DeepFilterNet3 init failed: {e}"
                return False

    def enhance(self, input_path: str, output_path: str) -> Tuple[bool, float]:
        if not self.is_available and not self.load():
            raise RuntimeError(f"DeepFilterNet3 unavailable: {self._error_message}")

        import scipy.signal
        import torch
        from df.enhance import enhance as df_enhance  # type: ignore

        audio, sr = read_wav_float32(input_path)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != 16000:
            raise ValueError(f"Expected 16000 Hz input, got {sr}")

        t0 = time.perf_counter()
        gcd_up = int(np.gcd(self._df_sr, 16000))
        audio_48k = scipy.signal.resample_poly(audio, self._df_sr // gcd_up, 16000 // gcd_up).astype(np.float32)
        tensor = torch.from_numpy(audio_48k).unsqueeze(0)

        with self._lock, torch.no_grad():
            enhanced_tensor = df_enhance(self._df_model, self._df_state, tensor)

        enhanced_48k = enhanced_tensor.squeeze().cpu().numpy().astype(np.float32)
        enhanced_16k = scipy.signal.resample_poly(
            enhanced_48k, 16000 // gcd_up, self._df_sr // gcd_up
        ).astype(np.float32)
        proc_ms = (time.perf_counter() - t0) * 1000
        monitor.record_latency("voice_deepfilternet3", proc_ms)

        write_wav_pcm16(output_path, enhanced_16k, 16000)
        return True, proc_ms

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "DeepFilterNet3 Enhancement",
            "available": self.is_available,
            "internal_sr": self._df_sr,
            "error": "" if self.is_available else self._error_message,
        }
