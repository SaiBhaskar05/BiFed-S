"""Stage 5: ECAPA-TDNN speaker embedding provider (speechbrain/spkrec-ecapa-voxceleb)."""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from biometrics.config import settings
from biometrics.embeddings import (
    ENCODER_ECAPA_VOXCELEB,
    cosine_similarity,
    l2_normalize,
    validate_embedding,
)
from biometrics.monitoring import monitor
from .audio_standardization import read_wav_float32

log = logging.getLogger("bifeds.voice.ecapa")

ECAPA_REPO = "speechbrain/spkrec-ecapa-voxceleb"
EMBEDDING_DIM = 192


class ECAPAEmbeddingProvider:
    encoder_name = ENCODER_ECAPA_VOXCELEB
    encoder_version = "speechbrain_spkrec_ecapa_voxceleb"
    embedding_dim = EMBEDDING_DIM

    def __init__(self) -> None:
        self.savedir = str(settings.voice_models_dir / "ecapa_tdnn")
        self._encoder = None
        self._lock = threading.Lock()
        self._error_message = "SpeechBrain ECAPA-TDNN not loaded."

    @property
    def is_available(self) -> bool:
        return self._encoder is not None

    def load(self) -> bool:
        with self._lock:
            if self._encoder is not None:
                return True
            t0 = time.perf_counter()
            try:
                from speechbrain.inference.speaker import EncoderClassifier  # type: ignore
                from speechbrain.utils.fetching import LocalStrategy  # type: ignore

                os.makedirs(self.savedir, exist_ok=True)
                self._encoder = EncoderClassifier.from_hparams(
                    source=ECAPA_REPO,
                    savedir=self.savedir,
                    run_opts={"device": "cpu"},
                    local_strategy=LocalStrategy.COPY,
                )
                self._error_message = ""
                monitor.record_model_load("ecapa_tdnn", (time.perf_counter() - t0) * 1000)
                return True
            except ImportError as e:
                self._error_message = f"speechbrain package not installed ({e})."
                return False
            except Exception as e:
                self._error_message = f"ECAPA-TDNN load failed: {e}"
                return False

    def extract_embedding(self, audio_path: str) -> Tuple[np.ndarray, float]:
        if not self.is_available and not self.load():
            raise RuntimeError(f"ECAPA-TDNN unavailable: {self._error_message}")

        import torch

        audio, sr = read_wav_float32(audio_path)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != 16000:
            raise ValueError(f"Expected 16000 Hz, got {sr}")

        waveform = torch.tensor(audio.astype(np.float32), dtype=torch.float32).unsqueeze(0)
        t0 = time.perf_counter()
        with self._lock, torch.no_grad():
            embedding = self._encoder.encode_batch(waveform)
        proc_ms = (time.perf_counter() - t0) * 1000
        monitor.record_latency("voice_ecapa_extract", proc_ms)

        emb = embedding.squeeze().cpu().numpy().astype(np.float32)
        emb = validate_embedding(l2_normalize(emb), EMBEDDING_DIM, encoder_name=self.encoder_name)
        return emb, proc_ms

    @staticmethod
    def compute_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        return cosine_similarity(emb_a, emb_b)

    def get_status(self) -> Dict[str, Any]:
        return {
            "name": "ECAPA-TDNN Speaker Embedding",
            "encoder_name": self.encoder_name,
            "encoder_version": self.encoder_version,
            "embedding_dim": EMBEDDING_DIM,
            "hf_repo": ECAPA_REPO,
            "savedir": self.savedir,
            "available": self.is_available,
            "error": "" if self.is_available else self._error_message,
        }
