"""Real PyTorch FedProx projection-network trainer & identity-aligned evaluator for BiFed-S.

Preserves Sai Teja's exact architecture from scripts/fl_models.py & train_federated_flower_clean.py:
  - Face projection:  512 -> 256 -> 128 (Linear, LayerNorm, GELU, Dropout 0.2, Linear, L2 norm)
  - Voice projection: 192 -> 192 -> 128 (Linear, LayerNorm, GELU, Dropout 0.2, Linear, L2 norm)
  - Decoupled private ArcFace heads (scale=30, margin=0.20) stay LOCAL at each client
  - Only shared encoder parameters are transmitted and aggregated
  - Strictly identity-aligned multimodal fusion evaluation on held-out val/test IDs
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import auc, roc_curve
from torch.utils.data import DataLoader, TensorDataset

MODALITY_CFG: Dict[str, Dict[str, int]] = {
    "face": {"in_dim": 512, "hidden_dim": 256, "emb_dim": 128},
    "voice": {"in_dim": 192, "hidden_dim": 192, "emb_dim": 128},
}


class ArcFaceHead(nn.Module):
    def __init__(self, emb_dim: int, num_classes: int, scale: float = 30.0, margin: float = 0.20) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.empty(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cos_theta = F.linear(embeddings, w_norm).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        if labels is None or self.margin <= 0.0:
            return cos_theta * self.scale
        sin_theta = torch.sqrt((1.0 - cos_theta.pow(2)).clamp(min=1e-8))
        phi = cos_theta * self.cos_m - sin_theta * self.sin_m
        phi = torch.where(cos_theta > self.th, phi, cos_theta - self.mm)
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        return torch.where(one_hot.bool(), phi, cos_theta) * self.scale


class BiometricProjectionNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        emb_dim: int = 128,
        dropout: float = 0.2,
        scale: float = 30.0,
        margin: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.emb_dim = emb_dim
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.head = ArcFaceHead(emb_dim=emb_dim, num_classes=num_classes, scale=scale, margin=margin)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, p=2, dim=-1)
        return F.normalize(self.encoder(x), p=2, dim=-1)

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.head(z, labels=labels), z


def build_projection_model(modality: str, num_classes: int = 2, dropout: float = 0.2, scale: float = 30.0, margin: float = 0.20) -> BiometricProjectionNet:
    cfg = MODALITY_CFG[modality]
    return BiometricProjectionNet(
        in_dim=cfg["in_dim"],
        num_classes=max(2, int(num_classes)),
        hidden_dim=cfg["hidden_dim"],
        emb_dim=cfg["emb_dim"],
        dropout=dropout,
        scale=scale,
        margin=margin,
    )


def encoder_to_ndarrays(model: BiometricProjectionNet) -> List[np.ndarray]:
    return [v.detach().cpu().numpy().astype(np.float32, copy=True) for v in model.encoder.state_dict().values()]


def ndarrays_to_encoder(model: BiometricProjectionNet, arrays: Sequence[np.ndarray]) -> None:
    items = list(model.encoder.state_dict().items())
    if len(items) != len(arrays):
        raise ValueError(f"Encoder tensor count mismatch: expected {len(items)}, got {len(arrays)}")
    new_sd = {}
    for (k, ref), arr in zip(items, arrays):
        t = torch.from_numpy(np.asarray(arr, dtype=np.float32))
        if tuple(t.shape) != tuple(ref.shape):
            raise ValueError(f"Shape mismatch for {k}: {tuple(ref.shape)} vs {tuple(t.shape)}")
        new_sd[k] = t.to(dtype=ref.dtype, device=ref.device)
    model.encoder.load_state_dict(new_sd, strict=True)


def init_shared_encoder_arrays(modality: str, seed: int = 42) -> List[np.ndarray]:
    torch.manual_seed(seed)
    return encoder_to_ndarrays(build_projection_model(modality, num_classes=2))


def train_local_fedprox(
    modality: str,
    global_encoder_arrays: Sequence[np.ndarray],
    X: np.ndarray,
    y_raw: np.ndarray,
    *,
    head_path: Optional[Path] = None,
    epochs: int = 2,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    fedprox_mu: float = 0.01,
    ldp_clip: float = 0.0,
    ldp_sigma: float = 0.0,
    dropout: float = 0.2,
    scale: float = 30.0,
    margin: float = 0.20,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Train one modality's projection network locally using FedProx with a private ArcFace head."""
    t0 = time.perf_counter()
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    classes = np.unique(y_raw)
    if len(classes) < 2:
        raise ValueError(f"Client needs >= 2 distinct identities for local {modality} training (found {len(classes)}).")

    cls_to_idx = {int(c): i for i, c in enumerate(classes)}
    y = np.array([cls_to_idx[int(v)] for v in y_raw], dtype=np.int64)
    n_cls = len(classes)

    model = build_projection_model(modality, num_classes=n_cls, dropout=dropout, scale=scale, margin=margin)
    ndarrays_to_encoder(model, global_encoder_arrays)

    # Restore persistent private client classification head if compatible with current local identity count
    if head_path is not None and head_path.is_file():
        try:
            saved_head = torch.load(str(head_path), map_location="cpu", weights_only=True)
            if tuple(saved_head["weight"].shape) == tuple(model.head.weight.shape):
                model.head.load_state_dict(saved_head, strict=True)
        except Exception:
            pass

    global_enc_tensors = [p.detach().clone() for p in model.encoder.parameters()]
    global_enc_arrs_f32 = [np.asarray(a, dtype=np.float32) for a in global_encoder_arrays]

    # Balanced class weights (matches Sai Teja's script)
    counts = np.bincount(y, minlength=n_cls).astype(np.float32)
    weights = counts.max() / np.maximum(counts, 1.0)
    weights /= max(weights.mean(), 1e-12)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))

    ds = TensorDataset(torch.from_numpy(X.astype(np.float32, copy=False)), torch.from_numpy(y))
    loader = DataLoader(ds, batch_size=max(8, min(int(batch_size), len(ds))), shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    model.train()
    losses: List[float] = []
    for _ in range(max(1, int(epochs))):
        ep_loss, steps = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits, _ = model(xb, labels=yb)
            loss = criterion(logits, yb)
            if fedprox_mu > 0.0:
                prox = sum(torch.sum((p - gp) ** 2) for p, gp in zip(model.encoder.parameters(), global_enc_tensors))
                loss = loss + 0.5 * float(fedprox_mu) * prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            ep_loss += float(loss.item())
            steps += 1
        losses.append(ep_loss / max(steps, 1))

    # Persist decoupled private classification head locally (NEVER sent to server!)
    if head_path is not None:
        head_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}, str(head_path))

    out_arrays = encoder_to_ndarrays(model)
    deltas = [o - g for o, g in zip(out_arrays, global_enc_arrs_f32)]
    raw_delta_norm = float(np.sqrt(sum(float(np.sum(d.astype(np.float64) ** 2)) for d in deltas)))

    # Optional client-side LDP clipping + Gaussian noise on encoder delta ONLY
    dp_applied = False
    if ldp_clip > 0.0 or ldp_sigma > 0.0:
        scale_f = min(1.0, float(ldp_clip) / max(raw_delta_norm, 1e-12)) if ldp_clip > 0.0 else 1.0
        std = float(ldp_sigma) * (float(ldp_clip) if ldp_clip > 0.0 else raw_delta_norm)
        out_arrays = []
        for g, d in zip(global_enc_arrs_f32, deltas):
            clipped = d * scale_f
            if ldp_sigma > 0.0:
                clipped = clipped + np.random.normal(0.0, std, size=clipped.shape).astype(np.float32)
            out_arrays.append((g + clipped).astype(np.float32))
        dp_applied = ldp_sigma > 0.0

    # Local accuracy estimate (on local shard after update — training diagnostic only)
    model.eval()
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(X.astype(np.float32, copy=False)), labels=None)
        local_acc = float((logits.argmax(1).numpy() == y).mean())

    return out_arrays, {
        "modality": modality,
        "n_samples": int(len(X)),
        "n_ids": int(n_cls),
        "epochs": int(epochs),
        "train_loss": round(float(losses[-1]), 5),
        "loss_curve": [round(float(x), 5) for x in losses],
        "local_acc": round(local_acc, 4),
        "delta_norm": round(raw_delta_norm, 5),
        "dp_applied": dp_applied,
        "train_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def project_embeddings(modality: str, encoder_arrays: Sequence[np.ndarray], X: np.ndarray) -> np.ndarray:
    model = build_projection_model(modality, num_classes=2)
    ndarrays_to_encoder(model, encoder_arrays)
    model.eval()
    with torch.no_grad():
        return model.encode(torch.from_numpy(X.astype(np.float32, copy=False))).cpu().numpy().astype(np.float32)


def compute_verification_metrics(genuine_scores: np.ndarray, impostor_scores: np.ndarray) -> Dict[str, float]:
    y_true = np.concatenate([np.ones_like(genuine_scores), np.zeros_like(impostor_scores)])
    y_scores = np.concatenate([genuine_scores, impostor_scores])
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_thresh = float(thresholds[eer_idx])
    roc_auc = float(auc(fpr, tpr))

    def _tar_at_far(target: float) -> float:
        valid = np.where(fpr <= target)[0]
        return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0

    gm, gs = float(np.mean(genuine_scores)), float(np.std(genuine_scores))
    im, istd = float(np.mean(impostor_scores)), float(np.std(impostor_scores))
    d_prime = abs(gm - im) / (math.sqrt(0.5 * (gs ** 2 + istd ** 2)) + 1e-12)
    return {
        "roc_auc": round(roc_auc, 6),
        "eer": round(eer, 6),
        "eer_threshold": round(eer_thresh, 6),
        "tar_at_far_1pct": round(_tar_at_far(0.01), 6),
        "tar_at_far_01pct": round(_tar_at_far(0.001), 6),
        "tar_at_far_001pct": round(_tar_at_far(0.0001), 6),
        "d_prime": round(float(d_prime), 4),
        "n_gen": int(len(genuine_scores)),
        "n_imp": int(len(impostor_scores)),
    }


def _norm_rows(arr: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(arr, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return arr / n


def sample_identity_aligned_pairs(
    face_embs: np.ndarray,
    face_labels: np.ndarray,
    voice_embs: np.ndarray,
    voice_labels: np.ndarray,
    *,
    n_genuine: int = 1500,
    impostor_ratio: int = 3,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly identity-aligned genuine & impostor score pairs (same person across modalities!)."""
    rng = np.random.default_rng(seed)
    fe = _norm_rows(face_embs.astype(np.float64))
    ve = _norm_rows(voice_embs.astype(np.float64))
    f_by = {int(p): fe[face_labels == p] for p in np.unique(face_labels)}
    v_by = {int(p): ve[voice_labels == p] for p in np.unique(voice_labels)}
    common = sorted(set(f_by) & set(v_by))
    eligible = [p for p in common if len(f_by[p]) >= 2 and len(v_by[p]) >= 2]
    if len(eligible) < 2:
        raise ValueError("Need >= 2 common identities with >= 2 samples in both modalities.")

    gen_f, gen_v = [], []
    for _ in range(n_genuine):
        pid = int(rng.choice(eligible))
        fi = rng.choice(len(f_by[pid]), size=2, replace=False)
        vi = rng.choice(len(v_by[pid]), size=2, replace=False)
        gen_f.append(float(np.dot(f_by[pid][fi[0]], f_by[pid][fi[1]])))
        gen_v.append(float(np.dot(v_by[pid][vi[0]], v_by[pid][vi[1]])))

    imp_f, imp_v = [], []
    for _ in range(n_genuine * impostor_ratio):
        p1, p2 = rng.choice(eligible, size=2, replace=False)
        p1, p2 = int(p1), int(p2)
        f1 = f_by[p1][rng.integers(len(f_by[p1]))]
        f2 = f_by[p2][rng.integers(len(f_by[p2]))]
        v1 = v_by[p1][rng.integers(len(v_by[p1]))]
        v2 = v_by[p2][rng.integers(len(v_by[p2]))]
        imp_f.append(float(np.dot(f1, f2)))
        imp_v.append(float(np.dot(v1, v2)))

    return (
        np.asarray(gen_f, dtype=np.float64),
        np.asarray(imp_f, dtype=np.float64),
        np.asarray(gen_v, dtype=np.float64),
        np.asarray(imp_v, dtype=np.float64),
    )


def evaluate_and_calibrate_multimodal(
    face_enc: Sequence[np.ndarray],
    voice_enc: Sequence[np.ndarray],
    face_val: Tuple[np.ndarray, np.ndarray],
    voice_val: Tuple[np.ndarray, np.ndarray],
    face_test: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    voice_test: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    *,
    w_face_fixed: float = 0.85,
    w_voice_fixed: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate projected face/voice/fusion on held-out val IDs (and optional test IDs).

    Uses strictly identity-aligned pairs and fits min-max calibration + EER threshold
    ONLY on the validation split (never on test).
    """
    zf_val = project_embeddings("face", face_enc, face_val[0])
    zv_val = project_embeddings("voice", voice_enc, voice_val[0])
    fg, fi, vg, vi = sample_identity_aligned_pairs(
        zf_val, face_val[1], zv_val, voice_val[1], n_genuine=1200, impostor_ratio=3, seed=seed
    )
    face_val_m = compute_verification_metrics(fg, fi)
    voice_val_m = compute_verification_metrics(vg, vi)

    f_all = np.concatenate([fg, fi])
    v_all = np.concatenate([vg, vi])
    f_min, f_max = float(f_all.min()), float(f_all.max())
    v_min, v_max = float(v_all.min()), float(v_all.max())
    f_span = max(f_max - f_min, 1e-12)
    v_span = max(v_max - v_min, 1e-12)

    def _fuse(f_arr, v_arr, wf=w_face_fixed, wv=w_voice_fixed):
        fn = (f_arr - f_min) / f_span
        vn = (v_arr - v_min) / v_span
        return (wf * fn + wv * vn) / (wf + wv)

    fusion_val_m = compute_verification_metrics(_fuse(fg, vg), _fuse(fi, vi))
    out: Dict[str, Any] = {
        "face_val": face_val_m,
        "voice_val": voice_val_m,
        "fusion_val": fusion_val_m,
        "calibration": {
            "face_min": f_min,
            "face_max": f_max,
            "voice_min": v_min,
            "voice_max": v_max,
        },
        "fusion_weights": {"face": float(w_face_fixed), "voice": float(w_voice_fixed)},
        "thresholds": {
            "face_projected_eer": face_val_m["eer_threshold"],
            "voice_projected_eer": voice_val_m["eer_threshold"],
            "fused_eer": fusion_val_m["eer_threshold"],
        },
    }

    if face_test is not None and voice_test is not None:
        zf_te = project_embeddings("face", face_enc, face_test[0])
        zv_te = project_embeddings("voice", voice_enc, voice_test[0])
        tfg, tfi, tvg, tvi = sample_identity_aligned_pairs(
            zf_te, face_test[1], zv_te, voice_test[1], n_genuine=1200, impostor_ratio=3, seed=seed + 100
        )
        out["face_test"] = compute_verification_metrics(tfg, tfi)
        out["voice_test"] = compute_verification_metrics(tvg, tvi)
        fused_tg = _fuse(tfg, tvg)
        fused_ti = _fuse(tfi, tvi)
        te_m = compute_verification_metrics(fused_tg, fused_ti)
        th = fusion_val_m["eer_threshold"]
        te_m["at_val_threshold"] = {
            "threshold": th,
            "tar": round(float((fused_tg >= th).mean()), 6),
            "far": round(float((fused_ti >= th).mean()), 6),
            "frr": round(float(1.0 - (fused_tg >= th).mean()), 6),
        }
        out["fusion_test"] = te_m
    return out


def export_federated_checkpoint_bundle(
    out_path: Path,
    *,
    model_version: str,
    face_enc: Sequence[np.ndarray],
    voice_enc: Sequence[np.ndarray],
    eval_result: Dict[str, Any],
    protocol: str = "real_same_person_paired_98id_3client_demo_fedprox",
) -> Path:
    """Export a checkpoint compatible with BiFed-S biometrics/federated/model_loader.py."""
    face_model = build_projection_model("face", num_classes=2)
    voice_model = build_projection_model("voice", num_classes=2)
    ndarrays_to_encoder(face_model, face_enc)
    ndarrays_to_encoder(voice_model, voice_enc)

    bundle = {
        "bundle_type": "bifed_s_central_paired_clean_model",
        "protocol": protocol,
        "modalities": {
            "face": {
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in face_model.state_dict().items()},
                "classes": [],
                "config": {
                    "in_dim": 512, "hidden_dim": 256, "emb_dim": 128,
                    "dropout": 0.2, "arcface_scale": 30.0, "arcface_margin": 0.20, "num_classes": 2,
                    "model_version": model_version,
                    "encoder_required": "facenet_vggface2_inceptionresnetv1",
                },
                "val_metrics": eval_result.get("face_val"),
                "test_metrics": eval_result.get("face_test"),
            },
            "voice": {
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in voice_model.state_dict().items()},
                "classes": [],
                "config": {
                    "in_dim": 192, "hidden_dim": 192, "emb_dim": 128,
                    "dropout": 0.2, "arcface_scale": 30.0, "arcface_margin": 0.20, "num_classes": 2,
                    "model_version": model_version,
                    "encoder_required": "speechbrain_spkrec_ecapa_voxceleb",
                },
                "val_metrics": eval_result.get("voice_val"),
                "test_metrics": eval_result.get("voice_test"),
            },
        },
        "fusion": {
            "weights": {
                "face": float(eval_result["fusion_weights"]["face"]),
                "voice": float(eval_result["fusion_weights"]["voice"]),
            },
            "calibration": dict(eval_result["calibration"]),
            "thresholds": {
                "fused_eer": float(eval_result["thresholds"]["fused_eer"]),
                "face_eer": float(eval_result["thresholds"]["face_projected_eer"]),
                "voice_eer": float(eval_result["thresholds"]["voice_projected_eer"]),
            },
            "val_metrics": eval_result.get("fusion_val"),
            "test_metrics": eval_result.get("fusion_test"),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, str(out_path))
    return out_path
