"""InsightFace ArcFace 512-d embedding provider (legacy face recognition space)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from biometrics.embeddings import (
    ENCODER_INSIGHTFACE_ARCFACE,
    PREPROC_FACE_INSIGHTFACE_SCRFD_V1,
    validate_embedding,
)
from .detector import FaceDetectorAdapter


@dataclass(frozen=True)
class FaceEmbeddingResult:
    embedding: np.ndarray
    encoder_name: str
    encoder_version: str
    preprocessing_profile: str
    dim: int


class InsightFaceEmbeddingProvider:
    """Extracts 512-d L2-normalized ArcFace embeddings from existing FaceEngine."""

    encoder_name = ENCODER_INSIGHTFACE_ARCFACE
    encoder_version = "buffalo_l"
    preprocessing_profile = PREPROC_FACE_INSIGHTFACE_SCRFD_V1
    embedding_dim = 512

    def __init__(self, detector: FaceDetectorAdapter) -> None:
        self.detector = detector

    @property
    def is_available(self) -> bool:
        return self.detector.is_available or self.detector.load()

    def extract_from_observation(self, obs) -> FaceEmbeddingResult:
        if obs is None or obs.face is None:
            raise ValueError("No face present in observation.")
        raw = np.asarray(obs.face.normed_embedding, dtype=np.float32)
        emb = validate_embedding(
            raw,
            self.embedding_dim,
            encoder_name=self.encoder_name,
            require_unit_norm=True,
        )
        return FaceEmbeddingResult(
            embedding=emb,
            encoder_name=self.encoder_name,
            encoder_version=self.encoder_version,
            preprocessing_profile=self.preprocessing_profile,
            dim=self.embedding_dim,
        )

    def extract(self, frame: np.ndarray) -> Optional[FaceEmbeddingResult]:
        obs = self.detector.analyze(frame)
        if obs.face is None or not obs.usable:
            return None
        return self.extract_from_observation(obs)

    def get_status(self) -> dict:
        return {
            "encoder_name": self.encoder_name,
            "encoder_version": self.encoder_version,
            "preprocessing_profile": self.preprocessing_profile,
            "embedding_dim": self.embedding_dim,
            "available": self.detector.is_available,
            "error": self.detector.load_error,
        }
