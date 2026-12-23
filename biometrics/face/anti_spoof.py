"""Adapter over existing face_system.SpoofDetector (MiniFASNet V2 + V1SE ensemble)."""
from __future__ import annotations

import threading
import time
from typing import Optional
import numpy as np

from face_system import Config, SpoofDetector
from biometrics.monitoring import monitor


class FaceAntiSpoofAdapter:
    """Preserves exact MiniFASNet V2 + V1SE ensemble scoring from face_system.py."""

    def __init__(self, cfg: Config, lock: Optional[threading.Lock] = None) -> None:
        self.cfg = cfg
        self._lock = lock or threading.Lock()
        self._detector: Optional[SpoofDetector] = None
        self._load_error: Optional[str] = None

    @property
    def is_available(self) -> bool:
        return self._detector is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def load(self) -> bool:
        with self._lock:
            if self._detector is not None:
                return True
            t0 = time.perf_counter()
            try:
                self._detector = SpoofDetector(self.cfg)
                self._load_error = None
                monitor.record_model_load("minifasnet_ensemble", (time.perf_counter() - t0) * 1000)
                return True
            except Exception as e:
                self._load_error = str(e)
                return False

    def score(self, frame: np.ndarray, bbox_xyxy) -> float:
        """Return exact mean real-face probability (class 1) in [0, 1]."""
        if not self.load() or self._detector is None:
            raise RuntimeError(f"SpoofDetector unavailable: {self._load_error}")
        t0 = time.perf_counter()
        with self._lock:
            val = float(self._detector.score(frame, bbox_xyxy))
        monitor.record_latency("face_anti_spoof", (time.perf_counter() - t0) * 1000)
        return val

    def is_live(self, score: float) -> bool:
        return float(score) >= float(self.cfg.live_score_thresh)

    def get_status(self) -> dict:
        return {
            "name": "MiniFASNet V2 + V1SE Ensemble",
            "available": self.is_available,
            "models": list(self.cfg.spoof_models),
            "threshold": float(self.cfg.live_score_thresh),
            "error": self._load_error,
        }
