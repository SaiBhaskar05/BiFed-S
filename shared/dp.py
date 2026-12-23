"""Rényi Differential Privacy (RDP) Moments Accountant for BiFed-S.

Exact analytical port of Sai Teja's scripts/dp_accountant.py (commit 10c2b01).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List

import numpy as np
from scipy import special


def rdp_gaussian_full(alpha: float, sigma: float) -> float:
    if sigma <= 0.0:
        return float("inf")
    return alpha / (2.0 * (sigma ** 2))


def rdp_gaussian_subsampled(alpha: int, q: float, sigma: float) -> float:
    if sigma <= 0.0:
        return float("inf")
    if q >= 1.0:
        return rdp_gaussian_full(float(alpha), sigma)
    if q <= 0.0:
        return 0.0

    log_terms = []
    log_q = math.log(q)
    log_1mq = math.log(1.0 - q)
    for k in range(alpha + 1):
        log_comb = float(special.gammaln(alpha + 1) - special.gammaln(k + 1) - special.gammaln(alpha - k + 1))
        log_pk = log_comb + (alpha - k) * log_1mq + k * log_q
        log_ek = (k * (k - 1)) / (2.0 * (sigma ** 2))
        log_terms.append(log_pk + log_ek)
    return max(0.0, float(special.logsumexp(log_terms)) / (alpha - 1))


def rdp_to_dp(orders: Iterable[float], rdp_values: Iterable[float], delta: float) -> Dict[str, float]:
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    log_1_delta = math.log(1.0 / delta)
    best_eps = float("inf")
    best_alpha = float("nan")
    for alpha, rdp in zip(orders, rdp_values):
        if alpha <= 1.0 or math.isinf(rdp):
            continue
        eps_balle = rdp + (
            log_1_delta + (alpha - 1.0) * math.log(1.0 - 1.0 / alpha) - math.log(alpha)
        ) / (alpha - 1.0)
        eps_mironov = rdp + log_1_delta / (alpha - 1.0)
        eps = max(0.0, min(eps_balle, eps_mironov))
        if eps < best_eps:
            best_eps = eps
            best_alpha = float(alpha)
    return {"epsilon": float(best_eps), "delta": float(delta), "opt_alpha": best_alpha}


def compute_fl_epsilon(
    sigma: float,
    steps: int,
    sample_rate: float = 1.0,
    delta: float = 1e-5,
) -> Dict[str, Any]:
    """Return exact (epsilon, delta)-DP guarantee; returns None for epsilon when sigma==0."""
    if sigma <= 0.0:
        return {
            "dp_enabled": False,
            "sigma": 0.0,
            "steps": int(steps),
            "sample_rate": float(sample_rate),
            "delta": float(delta),
            "epsilon": None,
            "opt_alpha": None,
            "note": "No Gaussian noise applied (DP disabled; epsilon = infinity).",
        }
    if sample_rate >= 1.0:
        orders = np.concatenate([
            np.linspace(1.01, 2.0, 50),
            np.linspace(2.05, 64.0, 200),
            np.linspace(65.0, 512.0, 100),
        ])
        rdps = [steps * rdp_gaussian_full(float(a), sigma) for a in orders]
    else:
        orders = list(range(2, 129))
        rdps = [steps * rdp_gaussian_subsampled(int(a), sample_rate, sigma) for a in orders]
    res = rdp_to_dp(orders, rdps, delta=delta)
    return {
        "dp_enabled": True,
        "sigma": float(sigma),
        "steps": int(steps),
        "sample_rate": float(sample_rate),
        "delta": float(delta),
        "epsilon": round(float(res["epsilon"]), 4),
        "opt_alpha": round(float(res["opt_alpha"]), 2),
    }


def format_privacy_table(
    sigmas: List[float], steps: int, sample_rate: float = 1.0, delta: float = 1e-5
) -> List[Dict[str, object]]:
    return [compute_fl_epsilon(s, steps=steps, sample_rate=sample_rate, delta=delta) for s in sigmas]
