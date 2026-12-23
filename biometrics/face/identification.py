"""Side-effect-free 1:N face candidate identification keyed by immutable employee_uid.

Preserves the exact scoring rule from face_system.Gallery.identify():
  - Cosine similarity between normalized 512-d InsightFace ArcFace embeddings
  - Score per identity = mean of top-2 reference similarities
  - Accepted iff best >= match_thresh AND (if >=2 identities) best - second >= margin
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from biometrics.embeddings import ENCODER_INSIGHTFACE_ARCFACE, l2_normalize


@dataclass(frozen=True)
class CandidateMatch:
    accepted: bool
    employee_uid: Optional[str]
    employee_id: Optional[str]
    name: str
    score: float
    second_score: float
    reason: str
    source: str = "template_registry"


class FaceCandidateIdentifier:
    """Identifies candidate employee_uid using native ArcFace top-2 cosine rule."""

    @staticmethod
    def identify_from_templates(
        probe_embedding: np.ndarray,
        gallery_entries: List[Tuple[str, str, str, np.ndarray]],
        *,
        match_thresh: float,
        margin: float,
    ) -> CandidateMatch:
        """Identify candidate from list of (employee_uid, employee_id, name, embedding).

        Never modifies database state or logs attendance.
        """
        if not gallery_entries:
            return CandidateMatch(False, None, None, "Unknown", 0.0, -1.0, "gallery is empty")

        probe = l2_normalize(probe_embedding)
        embs = np.stack([l2_normalize(item[3]) for item in gallery_entries], axis=0)
        sims = embs @ probe

        per_uid: Dict[str, List[float]] = {}
        meta_by_uid: Dict[str, Tuple[str, str]] = {}
        for (uid, emp_id, name, _), s in zip(gallery_entries, sims):
            per_uid.setdefault(uid, []).append(float(s))
            meta_by_uid[uid] = (emp_id, name)

        scored = []
        for uid, vals in per_uid.items():
            vals.sort(reverse=True)
            scored.append((uid, float(np.mean(vals[:2]))))
        scored.sort(key=lambda x: -x[1])

        best_uid, best_score = scored[0]
        second_score = scored[1][1] if len(scored) > 1 else -1.0
        best_emp_id, best_name = meta_by_uid[best_uid]

        if best_score < float(match_thresh):
            return CandidateMatch(
                False, None, None, "Unknown", best_score, second_score, "below threshold"
            )
        if len(scored) > 1 and (best_score - second_score) < float(margin):
            return CandidateMatch(
                False, None, None, "Unknown", best_score, second_score,
                "ambiguous: runner-up too close"
            )
        return CandidateMatch(
            True, best_uid, best_emp_id, best_name, best_score, second_score, "ok"
        )

    @staticmethod
    def is_duplicate_face(
        mean_embedding: np.ndarray,
        gallery_entries: List[Tuple[str, str, str, np.ndarray]],
        *,
        exclude_employee_uid: Optional[str],
        match_thresh: float,
        margin: float,
    ) -> Optional[CandidateMatch]:
        filtered = [e for e in gallery_entries if e[0] != exclude_employee_uid]
        if not filtered:
            return None
        m = FaceCandidateIdentifier.identify_from_templates(
            mean_embedding, filtered, match_thresh=match_thresh, margin=margin
        )
        if m.score >= float(match_thresh) and m.employee_uid is not None:
            return m
        return None
