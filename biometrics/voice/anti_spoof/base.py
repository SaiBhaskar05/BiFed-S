"""Abstract interface and standard result contract for voice anti-spoofing providers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class AntiSpoofResult:
    model_name: str
    model_version: str
    available: bool
    genuine_score: Optional[float] = None
    synthetic_score: Optional[float] = None
    decision: str = "MODEL_UNAVAILABLE"  # GENUINE | SPOOF_DETECTED | MODEL_UNAVAILABLE | PROCESSING_ERROR | SKIPPED
    applied_threshold: Optional[float] = None
    temperature: Optional[float] = None
    latency_ms: float = 0.0
    audio_quality_status: str = "OK"
    failure_reason: Optional[str] = None
    raw_logits: Optional[list[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_genuine(self) -> bool:
        return self.decision == "GENUINE"

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "available": self.available,
            "genuine_score": round(self.genuine_score, 4) if self.genuine_score is not None else None,
            "synthetic_score": round(self.synthetic_score, 4) if self.synthetic_score is not None else None,
            "decision": self.decision,
            "applied_threshold": round(self.applied_threshold, 4) if self.applied_threshold is not None else None,
            "temperature": self.temperature,
            "latency_ms": round(self.latency_ms, 2),
            "audio_quality_status": self.audio_quality_status,
            "failure_reason": self.failure_reason,
        }


class VoiceAntiSpoofProvider(ABC):
    @abstractmethod
    def load(self) -> bool:
        ...

    @abstractmethod
    def predict(self, waveform_16k: np.ndarray, sample_rate: int = 16000, *, audio_quality_status: str = "OK") -> AntiSpoofResult:
        ...

    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def unload(self) -> None:
        ...
