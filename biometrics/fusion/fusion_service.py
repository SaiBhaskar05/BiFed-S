"""Exact score-level multimodal fusion matching Sai Teja's CentralBiometricModel.verify()."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from biometrics.embeddings import cosine_similarity
from biometrics.federated.model_contract import ModelContract
from biometrics.federated.projection_service import ProjectionService
from biometrics.monitoring import monitor
from .calibration import calibrate_minmax


@dataclass(frozen=True)
class FusionResult:
    face_cosine: float
    voice_cosine: float
    face_normalized: float
    voice_normalized: float
    face_weight: float
    voice_weight: float
    fused_score: float
    fused_threshold: float
    model_genuine: bool
    model_version: str
    decision_label: str  # "genuine" | "impostor"
    latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "face_cosine": self.face_cosine,
            "voice_cosine": self.voice_cosine,
            "face_normalized": self.face_normalized,
            "voice_normalized": self.voice_normalized,
            "face_weight": self.face_weight,
            "voice_weight": self.voice_weight,
            "fused_score": self.fused_score,
            "fused_threshold": self.fused_threshold,
            "model_genuine": self.model_genuine,
            "model_version": self.model_version,
            "decision": self.decision_label,
            "latency_ms": round(self.latency_ms, 3),
        }


def fuse_calibrated_scores(
    face_cosine: float,
    voice_cosine: float,
    *,
    face_min: float,
    face_max: float,
    voice_min: float,
    voice_max: float,
    face_weight: float,
    voice_weight: float,
    fused_threshold: float,
    model_version: str = "fixture",
) -> FusionResult:
    """Pure mathematical score calibration + weighted fusion (identical to reference repo)."""
    t0 = time.perf_counter()
    wf = float(face_weight)
    wv = float(voice_weight)
    total_w = wf + wv
    if wf < 0 or wv < 0 or total_w <= 0 or not math.isfinite(total_w):
        raise ValueError(f"Invalid fusion weights: face={wf}, voice={wv}")
    if not math.isfinite(float(fused_threshold)):
        raise ValueError(f"Invalid fused threshold: {fused_threshold}")

    f_norm = calibrate_minmax(face_cosine, face_min, face_max, label="face")
    v_norm = calibrate_minmax(voice_cosine, voice_min, voice_max, label="voice")
    fused = (wf * f_norm + wv * v_norm) / total_w
    genuine = bool(fused >= float(fused_threshold))
    elapsed_ms = (time.perf_counter() - t0) * 1000
    monitor.record_latency("fusion_math", elapsed_ms)

    return FusionResult(
        face_cosine=float(face_cosine),
        voice_cosine=float(voice_cosine),
        face_normalized=float(f_norm),
        voice_normalized=float(v_norm),
        face_weight=wf,
        voice_weight=wv,
        fused_score=float(fused),
        fused_threshold=float(fused_threshold),
        model_genuine=genuine,
        model_version=model_version,
        decision_label="genuine" if genuine else "impostor",
        latency_ms=elapsed_ms,
    )


class FusionService:
    """Runs compatible federated projection + exact calibration + weighted fusion."""

    def __init__(self, projection: ProjectionService) -> None:
        self.projection = projection

    def verify(
        self,
        face_reference: np.ndarray,
        face_probe: np.ndarray,
        voice_reference: np.ndarray,
        voice_probe: np.ndarray,
        *,
        contract: ModelContract,
        face_ref_cache_key: Optional[str] = None,
        voice_ref_cache_key: Optional[str] = None,
    ) -> FusionResult:
        if not self.projection.is_ready:
            raise RuntimeError("Federated projection model is not loaded.")

        zf_ref = self.projection.project_face(face_reference, cache_key=face_ref_cache_key)
        zf_probe = self.projection.project_face(face_probe)
        zv_ref = self.projection.project_voice(voice_reference, cache_key=voice_ref_cache_key)
        zv_probe = self.projection.project_voice(voice_probe)

        face_cos = cosine_similarity(zf_ref, zf_probe)
        voice_cos = cosine_similarity(zv_ref, zv_probe)

        cal = contract.calibration
        return fuse_calibrated_scores(
            face_cos,
            voice_cos,
            face_min=cal["face_min"],
            face_max=cal["face_max"],
            voice_min=cal["voice_min"],
            voice_max=cal["voice_max"],
            face_weight=contract.fusion_weights["face"],
            voice_weight=contract.fusion_weights["voice"],
            fused_threshold=contract.thresholds["fused_eer"],
            model_version=contract.model_version,
        )
