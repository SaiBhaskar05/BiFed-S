"""Calibration and ISO/IEC 30107-3 PAD evaluation utility (APCER, BPCER, EER, ROC-AUC)."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.metrics import auc, roc_curve


def compute_pad_metrics(
    genuine_scores: Sequence[float],
    spoof_scores: Sequence[float],
    threshold: float = 0.50,
) -> Dict[str, float]:
    """Compute APCER, BPCER, EER, and ROC-AUC on genuine-probability scores in [0, 1].

    Convention: higher score = more likely GENUINE; accept when score >= threshold.
      - BPCER (Bona Fide Presentation Classification Error Rate) = genuine rejected / total genuine
      - APCER (Attack Presentation Classification Error Rate)     = spoof accepted  / total spoof
    """
    gen = np.asarray(genuine_scores, dtype=np.float64)
    spf = np.asarray(spoof_scores, dtype=np.float64)
    if gen.size == 0 or spf.size == 0:
        raise ValueError("Both genuine and spoof score lists must be non-empty.")

    bpcer = float(np.mean(gen < threshold))
    apcer = float(np.mean(spf >= threshold))

    y_true = np.concatenate([np.ones_like(gen), np.zeros_like(spf)])
    y_score = np.concatenate([gen, spf])
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    eer_thresh = float(thresholds[eer_idx])
    roc_auc = float(auc(fpr, tpr))

    return {
        "threshold": round(float(threshold), 6),
        "apcer": round(apcer, 6),
        "bpcer": round(bpcer, 6),
        "genuine_rejection_rate": round(bpcer, 6),
        "spoof_acceptance_rate": round(apcer, 6),
        "eer": round(eer, 6),
        "eer_threshold": round(eer_thresh, 6),
        "roc_auc": round(roc_auc, 6),
        "n_genuine": int(gen.size),
        "n_spoof": int(spf.size),
    }


def select_validation_threshold(
    genuine_scores: Sequence[float],
    spoof_scores: Sequence[float],
    *,
    max_apcer: float = 0.05,
) -> Tuple[float, Dict[str, float]]:
    """Select the lowest threshold meeting APCER <= max_apcer on validation data."""
    gen = np.asarray(genuine_scores, dtype=np.float64)
    spf = np.asarray(spoof_scores, dtype=np.float64)
    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.95, 181), spf]))
    best_thr = 0.50
    best_metrics = compute_pad_metrics(gen, spf, best_thr)
    for thr in sorted(float(c) for c in candidates):
        m = compute_pad_metrics(gen, spf, thr)
        if m["apcer"] <= max_apcer:
            best_thr = thr
            best_metrics = m
            break
    return best_thr, best_metrics
