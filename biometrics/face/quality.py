"""Face quality gate adapter delegating verbatim to FaceEngine observation checks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from face_system import Observation


@dataclass(frozen=True)
class FaceQualityResult:
    usable: bool
    frontal: bool
    reason: str
    turn_ratio: float
    bbox_xyxy: Optional[tuple[int, int, int, int]]


class FaceQualityChecker:
    """Preserves exact quality rules computed by face_system.FaceEngine.analyze()."""

    @staticmethod
    def evaluate(obs: Observation, frame_shape: tuple[int, ...]) -> FaceQualityResult:
        if obs.face is None:
            return FaceQualityResult(
                usable=False,
                frontal=False,
                reason=obs.reason,
                turn_ratio=0.0,
                bbox_xyxy=None,
            )
        H, W = frame_shape[:2]
        x1, y1, x2, y2 = [int(v) for v in obs.face.bbox]
        bbox = (max(0, x1), max(0, y1), min(W, x2), min(H, y2))
        return FaceQualityResult(
            usable=bool(obs.usable),
            frontal=bool(obs.frontal),
            reason=str(obs.reason),
            turn_ratio=float(obs.turn_ratio),
            bbox_xyxy=bbox,
        )

    @staticmethod
    def is_diverse_sample(
        new_embedding: np.ndarray,
        existing_embeddings: list[np.ndarray],
        max_cosine_similarity: float = 0.992,
    ) -> bool:
        """Prevent storing nearly identical consecutive frames during enrollment."""
        if not existing_embeddings:
            return True
        mat = np.stack(existing_embeddings, axis=0)
        sims = mat @ new_embedding
        return float(np.max(sims)) < max_cosine_similarity
