"""Canonical embedding contracts, validation, serialization, and template selection."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

# Canonical Encoder Identifiers (never cross-compare across identifiers)
ENCODER_INSIGHTFACE_ARCFACE = "insightface_buffalo_l_arcface"
ENCODER_FACENET_VGGFACE2 = "facenet_vggface2_inceptionresnetv1"
ENCODER_ECAPA_VOXCELEB = "speechbrain_spkrec_ecapa_voxceleb"
ENCODER_PROJECTED_FACE_FL = "bifed_s_fl_proj_face"
ENCODER_PROJECTED_VOICE_FL = "bifed_s_fl_proj_voice"

# Canonical Preprocessing Profile Identifiers
PREPROC_FACE_INSIGHTFACE_SCRFD_V1 = "scrfd_112_aligned_buffalo_l_v1"
PREPROC_FACE_FACENET_MTCNN_V1 = "mtcnn_160_margin20_rgb_postproc_v1"
PREPROC_VOICE_KRISHNA_ENHANCED_VAD_V1 = "voice_krishna_v1_enhanced_vad"
PREPROC_VOICE_KRISHNA_STD_VAD_V1 = "voice_krishna_v1_std_vad_no_df"
PREPROC_VOICE_FL_RAW_16K_V1 = "voice_fl_raw_16k_v1"

EXPECTED_DIMS: Dict[str, int] = {
    ENCODER_INSIGHTFACE_ARCFACE: 512,
    ENCODER_FACENET_VGGFACE2: 512,
    ENCODER_ECAPA_VOXCELEB: 192,
    ENCODER_PROJECTED_FACE_FL: 128,
    ENCODER_PROJECTED_VOICE_FL: 128,
}


class EmbeddingValidationError(ValueError):
    """Raised when a biometric embedding violates its contract."""


@dataclass(frozen=True)
class EmbeddingContract:
    encoder_name: str
    encoder_version: str
    preprocessing_profile: str
    dim: int
    require_unit_norm: bool = True
    norm_tol: float = 1e-3


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise EmbeddingValidationError("Embedding is empty or contains NaN/Inf values.")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise EmbeddingValidationError("Embedding has zero norm.")
    return (arr / norm).astype(np.float32)


def validate_embedding(
    vec: np.ndarray,
    expected_dim: int,
    *,
    encoder_name: str | None = None,
    require_unit_norm: bool = True,
    norm_tol: float = 1e-2,
) -> np.ndarray:
    """Validate shape, dtype, finiteness, nonzero norm, and optional L2 normalization."""
    if vec is None:
        raise EmbeddingValidationError("Embedding is None.")
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1:
        raise EmbeddingValidationError(f"Expected 1-D embedding, got shape {arr.shape}.")
    if arr.shape[0] != expected_dim:
        raise EmbeddingValidationError(
            f"Dimension mismatch for {encoder_name or 'embedding'}: "
            f"expected {expected_dim}, got {arr.shape[0]}."
        )
    if not np.all(np.isfinite(arr)):
        raise EmbeddingValidationError("Embedding contains NaN or infinite values.")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise EmbeddingValidationError("Embedding norm is zero.")
    if require_unit_norm and abs(norm - 1.0) > norm_tol:
        raise EmbeddingValidationError(
            f"Embedding is not L2-normalized (norm={norm:.6f}, tol={norm_tol})."
        )
    return arr.astype(np.float32, copy=False)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Exact cosine similarity between two 1-D float32 vectors."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.shape != vb.shape:
        raise EmbeddingValidationError(f"Cannot compute cosine similarity: {va.shape} vs {vb.shape}.")
    if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
        raise EmbeddingValidationError("Non-finite embedding values in cosine similarity.")
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-12 or nb <= 1e-12:
        raise EmbeddingValidationError("Zero-norm vector in cosine similarity.")
    return float(np.dot(va, vb) / (na * nb))


def check_template_compatibility(
    encoder_name: str,
    encoder_version: str,
    preprocessing_profile: str,
    dim: int,
    *,
    required_encoder: str,
    required_dim: int,
    required_version: str | None = None,
    required_preprocessing: str | None = None,
) -> Tuple[bool, str]:
    if encoder_name != required_encoder:
        return False, f"Encoder mismatch: template uses '{encoder_name}', required '{required_encoder}'."
    if int(dim) != int(required_dim):
        return False, f"Dimension mismatch: template has {dim}-d, required {required_dim}-d."
    if required_version and encoder_version != required_version:
        return False, f"Encoder version mismatch: template='{encoder_version}', required='{required_version}'."
    if required_preprocessing and preprocessing_profile != required_preprocessing:
        return False, (
            f"Preprocessing profile mismatch: template='{preprocessing_profile}', "
            f"required='{required_preprocessing}'."
        )
    return True, "compatible"


def serialize_embedding(vec: np.ndarray, expected_dim: int) -> bytes:
    validated = validate_embedding(vec, expected_dim, require_unit_norm=True)
    return validated.astype(np.float32).tobytes()


def deserialize_embedding(blob: bytes, expected_dim: int) -> np.ndarray:
    arr = np.frombuffer(blob, dtype=np.float32).copy()
    return validate_embedding(arr, expected_dim, require_unit_norm=True)


def select_representative_template(
    embeddings: Sequence[np.ndarray],
    policy: str = "medoid",
) -> Tuple[np.ndarray, int]:
    """Deterministically select a single reference template from enrolled samples.

    Default 'medoid' picks the actual enrolled vector maximizing mean cosine similarity
    to all other enrolled vectors of the same person/session (no synthetic averaging).
    """
    if not embeddings:
        raise EmbeddingValidationError("Cannot select representative template from empty list.")
    if len(embeddings) == 1:
        return l2_normalize(embeddings[0]), 0

    mat = np.stack([l2_normalize(e) for e in embeddings], axis=0)
    if policy == "medoid":
        sim_matrix = mat @ mat.T
        mean_sims = sim_matrix.mean(axis=1)
        idx = int(np.argmax(mean_sims))
        return mat[idx], idx
    if policy == "first":
        return mat[0], 0
    raise ValueError(f"Unsupported template selection policy: {policy!r}")
