"""Adapter over existing face_system.FaceEngine preserving SCRFD detection & quality logic."""
from __future__ import annotations

import threading
import time
from typing import Optional
import numpy as np

from face_system import Config, FaceEngine, Observation
from biometrics.monitoring import monitor


class FaceDetectorAdapter:
    """Thread-safe wrapper around existing InsightFace buffalo_l FaceEngine."""

    def __init__(self, cfg: Config, lock: Optional[threading.Lock] = None) -> None:
        self.cfg = cfg
        self._lock = lock or threading.Lock()
        self._engine: Optional[FaceEngine] = None
        self._load_error: Optional[str] = None

    @property
    def is_available(self) -> bool:
        return self._engine is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def load(self) -> bool:
        with self._lock:
            if self._engine is not None:
                return True
            t0 = time.perf_counter()
            try:
                self._engine = FaceEngine(self.cfg)
                self._load_error = None
                monitor.record_model_load("insightface_buffalo_l", (time.perf_counter() - t0) * 1000)
                return True
            except Exception as e:
                self._load_error = str(e)
                return False

    def analyze(self, frame: np.ndarray) -> Observation:
        if not self.load() or self._engine is None:
            raise RuntimeError(f"FaceEngine unavailable: {self._load_error}")
        t0 = time.perf_counter()
        with self._lock:
            obs = self._engine.analyze(frame)
        monitor.record_latency("face_detect_and_quality", (time.perf_counter() - t0) * 1000)
        return obs

    def get_status(self) -> dict:
        return {
            "name": "InsightFace SCRFD + ArcFace (buffalo_l)",
            "available": self.is_available,
            "det_size": list(self.cfg.det_size),
            "error": self._load_error,
        }
