"""Inference-only projection service generating 128-d L2-normalized embeddings."""
from __future__ import annotations

import threading
import time
from typing import Dict, Optional, Tuple
import numpy as np
import torch

from biometrics.embeddings import l2_normalize, validate_embedding
from biometrics.monitoring import monitor
from .model_loader import LoadedFederatedModel


class ProjectionService:
    """Runs BiometricProjectionNet.encode() in eval mode with no_grad & versioned cache."""

    def __init__(self, loaded_model: Optional[LoadedFederatedModel] = None) -> None:
        self._model = loaded_model
        self._lock = threading.Lock()
        # Versioned cache: (model_version, modality, template_id) -> 128-d float32 vector
        self._cache: Dict[Tuple[str, str, str], np.ndarray] = {}

    def set_model(self, loaded_model: Optional[LoadedFederatedModel]) -> None:
        with self._lock:
            self._model = loaded_model
            self._cache.clear()

    def invalidate_cache(self, template_id: Optional[str] = None) -> None:
        with self._lock:
            if template_id is None:
                self._cache.clear()
            else:
                stale = [k for k in self._cache if k[2] == template_id]
                for k in stale:
                    self._cache.pop(k, None)

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def project_face(self, embedding: np.ndarray, *, cache_key: Optional[str] = None) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("No active federated model loaded.")
        c = self._model.contract
        vec = validate_embedding(embedding, c.face_in_dim, encoder_name=c.face_encoder_required)
        if cache_key:
            ck = (c.model_version, "face", cache_key)
            with self._lock:
                if ck in self._cache:
                    return self._cache[ck].copy()

        t0 = time.perf_counter()
        with self._lock, torch.no_grad():
            t = torch.from_numpy(vec).unsqueeze(0).to(self._model.device)
            z = self._model.face_model.encode(t).squeeze(0).cpu().numpy().astype(np.float32)
        z = validate_embedding(l2_normalize(z), c.projection_dim, encoder_name="projected_face")
        monitor.record_latency("fl_project_face", (time.perf_counter() - t0) * 1000)
        if cache_key:
            with self._lock:
                self._cache[(c.model_version, "face", cache_key)] = z.copy()
        return z

    def project_voice(self, embedding: np.ndarray, *, cache_key: Optional[str] = None) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("No active federated model loaded.")
        c = self._model.contract
        vec = validate_embedding(embedding, c.voice_in_dim, encoder_name=c.voice_encoder_required)
        if cache_key:
            ck = (c.model_version, "voice", cache_key)
            with self._lock:
                if ck in self._cache:
                    return self._cache[ck].copy()

        t0 = time.perf_counter()
        with self._lock, torch.no_grad():
            t = torch.from_numpy(vec).unsqueeze(0).to(self._model.device)
            z = self._model.voice_model.encode(t).squeeze(0).cpu().numpy().astype(np.float32)
        z = validate_embedding(l2_normalize(z), c.projection_dim, encoder_name="projected_voice")
        monitor.record_latency("fl_project_voice", (time.perf_counter() - t0) * 1000)
        if cache_key:
            with self._lock:
                self._cache[(c.model_version, "voice", cache_key)] = z.copy()
        return z
