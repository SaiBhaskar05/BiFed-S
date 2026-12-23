"""Exact min-max calibration from Sai Teja's central_multimodal.py (no clipping/sigmoid)."""
from __future__ import annotations

import math


def calibrate_minmax(raw_score: float, lo: float, hi: float, *, label: str = "score") -> float:
    """Compute (raw_score - lo) / (hi - lo) exactly as in CentralBiometricModel._normalize_score().

    Raises ValueError on invalid or missing calibration ranges (strict operational contract).
    """
    raw_f = float(raw_score)
    lo_f = float(lo)
    hi_f = float(hi)
    if not (math.isfinite(raw_f) and math.isfinite(lo_f) and math.isfinite(hi_f)):
        raise ValueError(f"Non-finite calibration input for {label}.")
    if hi_f <= lo_f:
        raise ValueError(f"Invalid calibration range for {label}: min={lo_f}, max={hi_f}.")
    return float((raw_f - lo_f) / (hi_f - lo_f))
