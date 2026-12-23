"""End-to-end encrypted cross-client biometric probe transport & exact local cosine matching.

Design (uses real primitives from `cryptography`, zero fake hashing of float embeddings):
  - Each branch owns a persistent X25519 private key (never leaves the branch) and
    advertises its X25519 public key in its authenticated heartbeat.
  - When a person is NOT found in the current branch's local DB, the probe embedding is
    encrypted directly to EACH peer branch's X25519 public key using:
      ephemeral X25519 ECDH -> HKDF-SHA256 -> ChaCha20-Poly1305 AEAD
    so neither the central hub relay nor any other peer can inspect the ciphertext.
  - The target branch decrypts the probe ONLY in volatile memory, runs exact preserved
    cosine matching (top-2 mean, threshold, margin) against its local enrolled vectors,
    immediately discards the probe, and returns ONLY a match decision (never raw vectors).

Honest security note:
  - Protects probes in transit and from the hub relay (zero-knowledge relay).
  - Does NOT claim FHE (CKKS/BFV) against a malicious recipient branch holding the private key.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_HKDF_INFO = b"bifeds-encrypted-probe-v1"


def load_or_create_branch_keypair(key_path: Path) -> Tuple[X25519PrivateKey, str]:
    """Load or generate a branch's persistent X25519 keypair. Returns (priv_key, pub_b64)."""
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if key_path.is_file():
        raw = key_path.read_bytes()
        priv = X25519PrivateKey.from_private_bytes(raw)
    else:
        priv = X25519PrivateKey.generate()
        raw = priv.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )
        key_path.write_bytes(raw)
    pub_raw = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return priv, base64.b64encode(pub_raw).decode("ascii")


def _derive_aead_key(shared_secret: bytes, ephem_pub: bytes, recipient_pub: bytes) -> bytes:
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=ephem_pub + recipient_pub,
        info=_HKDF_INFO,
    ).derive(shared_secret)


def encrypt_probe_for_branch(
    embedding: np.ndarray,
    recipient_pub_b64: str,
    *,
    modality: str,
    encoder_name: str,
    requester_client_id: str,
) -> Dict[str, Any]:
    """Encrypt a float32 unit-normalized embedding directly to a recipient branch's X25519 key."""
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(vec)) or float(np.linalg.norm(vec)) <= 1e-8:
        raise ValueError("Cannot encrypt invalid or zero-norm embedding.")

    recipient_pub_raw = base64.b64decode(recipient_pub_b64.encode("ascii"))
    recipient_pub = X25519PublicKey.from_public_bytes(recipient_pub_raw)

    ephem_priv = X25519PrivateKey.generate()
    ephem_pub_raw = ephem_priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    shared = ephem_priv.exchange(recipient_pub)
    key = _derive_aead_key(shared, ephem_pub_raw, recipient_pub_raw)

    ts = int(time.time())
    aad_obj = {
        "modality": modality,
        "encoder": encoder_name,
        "dim": int(vec.shape[0]),
        "from": requester_client_id,
        "ts": ts,
    }
    aad = json.dumps(aad_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    nonce = os.urandom(12)
    ct = ChaCha20Poly1305(key).encrypt(nonce, vec.tobytes(), aad)

    return {
        "cipher": "X25519-HKDF-SHA256-ChaCha20Poly1305",
        "ephem_pub_b64": base64.b64encode(ephem_pub_raw).decode("ascii"),
        "nonce_b64": base64.b64encode(nonce).decode("ascii"),
        "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
        "aad": aad_obj,
        "probe_digest": hashlib.sha256(ct).hexdigest()[:16],
    }


def decrypt_probe(
    envelope: Dict[str, Any],
    recipient_priv: X25519PrivateKey,
    *,
    max_age_sec: int = 120,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decrypt an AEAD-protected probe embedding in memory; enforces freshness & integrity."""
    aad_obj = envelope.get("aad") or {}
    ts = int(aad_obj.get("ts", 0))
    if abs(int(time.time()) - ts) > max_age_sec:
        raise ValueError("Encrypted probe expired.")

    ephem_pub_raw = base64.b64decode(envelope["ephem_pub_b64"].encode("ascii"))
    nonce = base64.b64decode(envelope["nonce_b64"].encode("ascii"))
    ct = base64.b64decode(envelope["ciphertext_b64"].encode("ascii"))
    recipient_pub_raw = recipient_priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    ephem_pub = X25519PublicKey.from_public_bytes(ephem_pub_raw)
    shared = recipient_priv.exchange(ephem_pub)
    key = _derive_aead_key(shared, ephem_pub_raw, recipient_pub_raw)

    aad = json.dumps(aad_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    pt = ChaCha20Poly1305(key).decrypt(nonce, ct, aad)

    vec = np.frombuffer(pt, dtype=np.float32).copy()
    expected_dim = int(aad_obj.get("dim", 0))
    if expected_dim and vec.shape[0] != expected_dim:
        raise ValueError(f"Decrypted embedding dimension mismatch: {vec.shape[0]} != {expected_dim}")
    if not np.all(np.isfinite(vec)) or float(np.linalg.norm(vec)) <= 1e-8:
        raise ValueError("Decrypted embedding invalid or zero-norm.")
    return vec, aad_obj


def cosine_top2_mean(probe: np.ndarray, refs: np.ndarray) -> float:
    """Preserved exact InsightFace matching rule: mean of top-2 cosine similarities."""
    p = np.asarray(probe, dtype=np.float32).reshape(-1)
    p = p / (np.linalg.norm(p) + 1e-12)
    r = np.asarray(refs, dtype=np.float32)
    if r.ndim == 1:
        r = r.reshape(1, -1)
    r_norms = np.linalg.norm(r, axis=1, keepdims=True) + 1e-12
    sims = (r / r_norms) @ p
    if sims.size >= 2:
        top2 = np.sort(sims)[-2:]
        return float(np.mean(top2))
    return float(sims[0])


def match_encrypted_face_against_gallery(
    probe: np.ndarray,
    gallery: List[Tuple[str, np.ndarray]],
    *,
    threshold: float = 0.45,
    margin: float = 0.08,
) -> Dict[str, Any]:
    """Run exact preserved top-2 cosine + runner-up margin matching locally inside a branch."""
    if not gallery:
        return {"matched": False, "reason": "empty_local_gallery"}

    scores: List[Tuple[str, float]] = []
    for emp_id, refs in gallery:
        if refs is None or len(refs) == 0:
            continue
        scores.append((emp_id, cosine_top2_mean(probe, refs)))

    if not scores:
        return {"matched": False, "reason": "no_compatible_refs"}

    scores.sort(key=lambda x: x[1], reverse=True)
    best_id, best_sim = scores[0]
    runner_sim = scores[1][1] if len(scores) >= 2 else -1.0

    if best_sim < threshold:
        return {"matched": False, "reason": "below_threshold"}
    if len(scores) >= 2 and (best_sim - runner_sim) < margin:
        return {"matched": False, "reason": "ambiguous_margin"}
    return {
        "matched": True,
        "employee_id": best_id,
        "similarity": round(best_sim, 4),
    }


def match_encrypted_voice_1to1(
    probe: np.ndarray,
    refs: np.ndarray,
    *,
    threshold: float = 0.65,
) -> Dict[str, Any]:
    """Run 1:1 speaker cosine verification strictly inside the home branch."""
    if refs is None or len(refs) == 0:
        return {"matched": False, "similarity": None, "reason": "no_voice_refs"}
    p = np.asarray(probe, dtype=np.float32).reshape(-1)
    p = p / (np.linalg.norm(p) + 1e-12)
    r = np.asarray(refs, dtype=np.float32)
    if r.ndim == 1:
        r = r.reshape(1, -1)
    r_norms = np.linalg.norm(r, axis=1, keepdims=True) + 1e-12
    sims = (r / r_norms) @ p
    best_sim = float(np.max(sims))
    return {
        "matched": best_sim >= threshold,
        "similarity": round(best_sim, 4),
        "threshold": threshold,
    }


def select_medoid_embedding(refs: np.ndarray) -> np.ndarray:
    """Deterministically pick the L2-normalized medoid from a set of reference embeddings."""
    arr = np.asarray(refs, dtype=np.float32)
    if arr.ndim == 1:
        v = arr / (np.linalg.norm(arr) + 1e-12)
        return v.astype(np.float32)
    if arr.shape[0] == 1:
        v = arr[0] / (np.linalg.norm(arr[0]) + 1e-12)
        return v.astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    unit = arr / norms
    sim_mat = unit @ unit.T
    idx = int(np.argmax(sim_mat.mean(axis=1)))
    return unit[idx].astype(np.float32)


_FUSION_MODEL_CACHE: Dict[Tuple[str, float, float], Tuple[Dict[str, Any], Any, Any]] = {}


def _get_cached_fusion_models(model_npz_path: Path, model_meta_path: Path) -> Tuple[Dict[str, Any], Any, Any]:
    """Load & cache (meta, face_net, voice_net) keyed by file mtimes so requests skip disk & init."""
    import torch
    from shared.fl_trainer import build_projection_model, ndarrays_to_encoder

    key = (str(model_npz_path), model_npz_path.stat().st_mtime, model_meta_path.stat().st_mtime)
    cached = _FUSION_MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    meta = json.loads(model_meta_path.read_text(encoding="utf-8"))
    npz = np.load(model_npz_path)
    f_arrs = [npz[f"f_{i}"] for i in range(6)]
    v_arrs = [npz[f"v_{i}"] for i in range(6)]

    f_net = build_projection_model("face")
    v_net = build_projection_model("voice")
    ndarrays_to_encoder(f_net, f_arrs)
    ndarrays_to_encoder(v_net, v_arrs)
    f_net.eval()
    v_net.eval()

    # Keep cache bounded to recent models only
    if len(_FUSION_MODEL_CACHE) > 6:
        _FUSION_MODEL_CACHE.clear()
    _FUSION_MODEL_CACHE[key] = (meta, f_net, v_net)
    return meta, f_net, v_net


def run_local_fusion_verification(
    face_ref: np.ndarray,
    face_probe: np.ndarray,
    voice_ref: np.ndarray,
    voice_probe: np.ndarray,
    *,
    model_npz_path: Path,
    model_meta_path: Path,
) -> Dict[str, Any]:
    """Run exact BiometricProjectionNet (512->128, 192->128) + calibrated score-level fusion locally.

    Requires BOTH face and voice references & probes, and enforces:
      - fused_score >= fused_threshold      (model_genuine)
      - face_cosine >= face_projected_eer   (when present in model metadata)
      - voice_cosine >= voice_projected_eer (when present in model metadata)
    so neither modality can silently pass on its own.
    """
    import torch
    from biometrics.fusion.fusion_service import fuse_calibrated_scores

    if not model_npz_path.is_file() or not model_meta_path.is_file():
        raise FileNotFoundError("Active federated fusion model artifacts are missing locally.")

    meta, f_net, v_net = _get_cached_fusion_models(model_npz_path, model_meta_path)

    f_ref_v = select_medoid_embedding(face_ref).reshape(1, -1)
    f_prb_v = select_medoid_embedding(face_probe).reshape(1, -1)
    v_ref_v = select_medoid_embedding(voice_ref).reshape(1, -1)
    v_prb_v = select_medoid_embedding(voice_probe).reshape(1, -1)

    with torch.no_grad():
        zf_ref = f_net.encode(torch.from_numpy(f_ref_v)).squeeze(0).numpy()
        zf_prb = f_net.encode(torch.from_numpy(f_prb_v)).squeeze(0).numpy()
        zv_ref = v_net.encode(torch.from_numpy(v_ref_v)).squeeze(0).numpy()
        zv_prb = v_net.encode(torch.from_numpy(v_prb_v)).squeeze(0).numpy()

    face_cos = float(np.dot(zf_ref, zf_prb))
    voice_cos = float(np.dot(zv_ref, zv_prb))

    cal = meta["calibration"]
    thr = meta["thresholds"]
    fw = meta["fusion_weights"]
    ver = str(meta.get("model_version") or model_npz_path.stem)

    fres = fuse_calibrated_scores(
        face_cos,
        voice_cos,
        face_min=float(cal["face_min"]),
        face_max=float(cal["face_max"]),
        voice_min=float(cal["voice_min"]),
        voice_max=float(cal["voice_max"]),
        face_weight=float(fw["face"]),
        voice_weight=float(fw["voice"]),
        fused_threshold=float(thr["fused_eer"]),
        model_version=ver,
    )

    face_proj_thr = float(thr["face_projected_eer"]) if "face_projected_eer" in thr else None
    voice_proj_thr = float(thr["voice_projected_eer"]) if "voice_projected_eer" in thr else None
    face_proj_ok = True if face_proj_thr is None else bool(face_cos >= face_proj_thr)
    voice_proj_ok = True if voice_proj_thr is None else bool(voice_cos >= voice_proj_thr)
    both_ok = bool(fres.model_genuine and face_proj_ok and voice_proj_ok)

    return {
        **fres.to_dict(),
        "face_projected_threshold": face_proj_thr,
        "voice_projected_threshold": voice_proj_thr,
        "face_projected_passed": face_proj_ok,
        "voice_projected_passed": voice_proj_ok,
        "both_passed": both_ok,
    }
