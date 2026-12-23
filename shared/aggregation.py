"""Byzantine-robust server aggregation primitives for BiFed-S.

Exact pure-NumPy port of Sai Teja's scripts/byzantine_aggregation.py (commit 10c2b01),
decoupled from flwr.server runtime classes so independent HTTP/process clients can
participate directly with identical mathematics.

Supported strategies:
  - fedavg / fedprox (sample-weighted averaging)
  - norm_clip (L2 delta norm clipping before averaging)
  - centered_clipping (Karimireddy et al., ICML 2021)
  - rfa (Weiszfeld geometric median, Pillutla et al., 2022)
  - trimmed_mean (coordinate-wise trimmed mean, Yin et al., ICML 2018)
  - krum / multi_krum (Blanchard et al., 2017)
  - flame (cosine HDBSCAN + median clipping + noise, Nguyen et al., USENIX 2022)
  - dnc (Divide-and-Conquer spectral outlier filter, Shejwalkar & Houmansadr, NDSS 2021)
  - cosine_krum (cosine-screened + norm-clipped dynamic Multi-Krum)
  - fltrust (server-root directional trust + normalization, Cao et al., NDSS 2021)
"""
from __future__ import annotations

import base64
import io
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import HDBSCAN

NDArrays = List[np.ndarray]

SUPPORTED_STRATEGIES = (
    "fedavg",
    "fedprox",
    "norm_clip",
    "centered_clipping",
    "rfa",
    "trimmed_mean",
    "krum",
    "multi_krum",
    "flame",
    "dnc",
    "cosine_krum",
    "fltrust",
)


def validate_strategy_for_clients(
    strategy: str, n_clients: int, byzantine_f: int = 0
) -> Tuple[bool, str]:
    """Validate mathematical preconditions before running an aggregation strategy."""
    if strategy not in SUPPORTED_STRATEGIES:
        return False, f"Unsupported strategy '{strategy}'. Expected one of {SUPPORTED_STRATEGIES}."
    if n_clients < 1:
        return False, "At least 1 participating client is required."
    f = max(0, int(byzantine_f))
    if strategy in ("krum", "multi_krum"):
        min_req = 2 * f + 3
        if n_clients < min_req:
            return (
                False,
                f"{strategy} with f={f} Byzantine assumption requires at least {min_req} "
                f"clients (2f+3); got {n_clients}. Use fedprox, norm_clip, or rfa for 3 clients.",
            )
    if strategy == "trimmed_mean" and n_clients < 2 * f + 1:
        return (
            False,
            f"trimmed_mean with f={f} requires at least {2 * f + 1} clients (2f+1); got {n_clients}.",
        )
    if strategy == "flame" and n_clients < 4:
        return (
            True,
            f"FLAME clustering activates at n>=4 clients; with n={n_clients} it applies median-norm clipping + smoothing.",
        )
    if strategy == "dnc" and f >= n_clients:
        return False, f"dnc requires f < n_clients (got f={f}, n={n_clients})."
    return True, "ok"


def flatten_ndarrays(arrays: Sequence[np.ndarray]) -> np.ndarray:
    if not arrays:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays])


def unflatten_like(vec: np.ndarray, template: Sequence[np.ndarray]) -> NDArrays:
    out: NDArrays = []
    offset = 0
    for ref in template:
        size = int(np.prod(ref.shape))
        part = vec[offset : offset + size].reshape(ref.shape).astype(ref.dtype, copy=False)
        out.append(part)
        offset += size
    return out


def validate_tensors(arrays: Sequence[np.ndarray], template: Sequence[np.ndarray]) -> Tuple[bool, str]:
    """Validate tensor count, shapes, dtypes compatibility, and finiteness."""
    if len(arrays) != len(template):
        return False, f"Tensor count mismatch: expected {len(template)}, got {len(arrays)}."
    for idx, (arr, ref) in enumerate(zip(arrays, template)):
        if tuple(arr.shape) != tuple(ref.shape):
            return False, f"Tensor[{idx}] shape mismatch: expected {tuple(ref.shape)}, got {tuple(arr.shape)}."
        if not np.all(np.isfinite(arr)):
            return False, f"Tensor[{idx}] contains NaN or Inf values."
    return True, "ok"


def ndarrays_to_b64(arrays: Sequence[np.ndarray]) -> Dict[str, Any]:
    """Serialize float32 tensor list into a compact JSON-safe base64 payload."""
    buf = io.BytesIO()
    arr_dict = {f"t_{i}": np.asarray(a, dtype=np.float32) for i, a in enumerate(arrays)}
    np.savez(buf, **arr_dict)
    raw = buf.getvalue()
    return {
        "n_tensors": len(arrays),
        "bytes": len(raw),
        "payload_b64": base64.b64encode(raw).decode("ascii"),
    }


def b64_to_ndarrays(payload_b64: str) -> NDArrays:
    raw = base64.b64decode(payload_b64.encode("ascii"))
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        keys = sorted(data.files, key=lambda k: int(k.split("_")[1]))
        return [data[k].astype(np.float32, copy=True) for k in keys]


def _norm_weights(sample_counts: Sequence[int], n: int) -> np.ndarray:
    w = np.asarray(sample_counts, dtype=np.float64)
    if len(w) != n or w.sum() <= 0:
        w = np.ones(n, dtype=np.float64)
    return w / w.sum()


def aggregate_fedavg(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
) -> Tuple[NDArrays, Dict[str, Any]]:
    n = len(client_weights)
    if n == 0:
        raise ValueError("No client weights provided")
    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    norms = np.linalg.norm(deltas, axis=1)
    weights = _norm_weights(sample_counts, n)
    agg_delta = np.sum(deltas * weights[:, None], axis=0)
    stats = {
        "method": "fedprox",
        "selected_indices": list(range(n)),
        "client_weights": [float(w) for w in weights],
        "update_norms": [float(nm) for nm in norms],
        "median_norm": float(np.median(norms)),
        "max_norm": float(np.max(norms)),
    }
    return unflatten_like(g_vec + agg_delta, global_weights), stats


def aggregate_norm_clip(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    clip_norm: float = 2.0,
) -> Tuple[NDArrays, Dict[str, Any]]:
    n = len(client_weights)
    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    norms = np.linalg.norm(deltas, axis=1)
    tau = float(np.median(norms)) if clip_norm <= 0.0 else float(clip_norm)
    scales = np.minimum(1.0, tau / np.maximum(norms, 1e-12))
    clipped_deltas = deltas * scales[:, None]
    weights = _norm_weights(sample_counts, n)
    agg_delta = np.sum(clipped_deltas * weights[:, None], axis=0)
    return unflatten_like(g_vec + agg_delta, global_weights), {
        "method": "norm_clip",
        "clip_threshold": float(tau),
        "num_clipped": int(np.sum(norms > tau + 1e-12)),
        "max_norm": float(norms.max()),
        "median_norm": float(np.median(norms)),
        "update_norms": [float(nm) for nm in norms],
        "selected_indices": list(range(n)),
    }


def aggregate_centered_clipping(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    prev_momentum: Optional[np.ndarray] = None,
    clip_norm: float = 2.0,
    cc_iters: int = 3,
) -> Tuple[NDArrays, np.ndarray, Dict[str, Any]]:
    n = len(client_weights)
    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    weights = _norm_weights(sample_counts, n)
    v = (
        np.zeros_like(g_vec, dtype=np.float64)
        if prev_momentum is None
        else np.asarray(prev_momentum, dtype=np.float64).copy()
    )
    tau = float(clip_norm)
    last_clipped = 0
    for _ in range(max(1, int(cc_iters))):
        diffs = deltas - v[None, :]
        norms = np.linalg.norm(diffs, axis=1)
        cur_tau = max(float(np.median(norms)), 1e-6) if clip_norm <= 0.0 else float(clip_norm)
        tau = cur_tau
        scales = np.minimum(1.0, cur_tau / np.maximum(norms, 1e-12))
        last_clipped = int(np.sum(norms > cur_tau + 1e-12))
        v = v + np.sum((diffs * scales[:, None]) * weights[:, None], axis=0)
    return unflatten_like(g_vec + v, global_weights), v, {
        "method": "centered_clipping",
        "clip_threshold": float(tau),
        "num_clipped": last_clipped,
        "cc_norm": float(np.linalg.norm(v)),
        "selected_indices": list(range(n)),
    }


def aggregate_rfa(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    weiszfeld_iters: int = 5,
    eps: float = 1e-5,
) -> Tuple[NDArrays, Dict[str, Any]]:
    n = len(client_weights)
    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    alphas = _norm_weights(sample_counts, n)
    v = np.median(deltas, axis=0)
    final_weights = alphas.copy()
    for _ in range(max(1, int(weiszfeld_iters))):
        dists = np.linalg.norm(deltas - v[None, :], axis=1)
        betas = alphas / np.maximum(float(eps), dists)
        denom = float(np.sum(betas))
        if denom <= 0.0:
            break
        final_weights = betas / denom
        v = np.sum(deltas * final_weights[:, None], axis=0)
    return unflatten_like(g_vec + v, global_weights), {
        "method": "rfa",
        "weiszfeld_iters": int(weiszfeld_iters),
        "min_weiszfeld_weight": float(final_weights.min()),
        "max_weiszfeld_weight": float(final_weights.max()),
        "selected_indices": list(range(n)),
        "client_weights": [float(w) for w in final_weights],
    }


def aggregate_trimmed_mean(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    trim_beta: int = 1,
) -> Tuple[NDArrays, Dict[str, Any]]:
    n = len(client_weights)
    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    beta = max(0, min(int(trim_beta), (n - 1) // 2))
    sorted_deltas = np.sort(deltas, axis=0)
    kept = sorted_deltas[beta : n - beta] if beta > 0 else sorted_deltas
    return unflatten_like(g_vec + np.mean(kept, axis=0), global_weights), {
        "method": "trimmed_mean",
        "beta": int(beta),
        "kept_per_coord": int(n - 2 * beta),
        "selected_indices": list(range(n)),
    }


def compute_krum_scores(deltas: np.ndarray, f: int) -> np.ndarray:
    n = deltas.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    sq_norms = np.sum(deltas ** 2, axis=1, keepdims=True)
    dist_sq = np.maximum(0.0, sq_norms + sq_norms.T - 2.0 * (deltas @ deltas.T))
    np.fill_diagonal(dist_sq, np.inf)
    k_nn = max(1, min(n - 1, n - int(f) - 2))
    return np.sum(np.sort(dist_sq, axis=1)[:, :k_nn], axis=1)


def aggregate_krum(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    f: int = 0,
    multi_m: int = 1,
) -> Tuple[NDArrays, Dict[str, Any]]:
    n = len(client_weights)
    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    scores = compute_krum_scores(deltas, f=f)
    m = max(1, min(n, int(multi_m)))
    selected_idx = np.argsort(scores)[:m].tolist()
    sel_weights = _norm_weights([sample_counts[i] for i in selected_idx], len(selected_idx))
    agg_delta = np.sum(deltas[selected_idx] * sel_weights[:, None], axis=0)
    return unflatten_like(g_vec + agg_delta, global_weights), {
        "method": "krum" if m == 1 else "multi_krum",
        "f": int(f),
        "m": int(m),
        "selected_indices": selected_idx,
        "scores": [float(s) for s in scores],
    }


def aggregate_flame(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    noise_lambda: float = 1e-4,
    seed: int = 42,
) -> Tuple[NDArrays, Dict[str, Any]]:
    n = len(client_weights)
    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    norms = np.linalg.norm(deltas, axis=1)
    if n >= 4:
        unit = deltas / np.maximum(norms[:, None], 1e-12)
        dist_mat = np.maximum(0.0, 1.0 - np.clip(unit @ unit.T, -1.0, 1.0))
        np.fill_diagonal(dist_mat, 0.0)
        min_cs = max(2, n // 2 + 1)
        labels = HDBSCAN(
            min_cluster_size=min_cs,
            min_samples=1,
            metric="precomputed",
            allow_single_cluster=True,
            copy=False,
        ).fit_predict(dist_mat)
        valid_c = [c for c in set(labels.tolist()) if c >= 0]
        if valid_c:
            best_c = max(valid_c, key=lambda c: int(np.sum(labels == c)))
            selected_idx = [i for i, lab in enumerate(labels.tolist()) if lab == best_c]
        else:
            selected_idx = []
        if len(selected_idx) < min_cs:
            med = np.median(deltas, axis=0)
            cos_med = (deltas @ med) / (np.maximum(norms, 1e-12) * max(float(np.linalg.norm(med)), 1e-12))
            selected_idx = np.argsort(-cos_med)[:min_cs].tolist()
    else:
        selected_idx = list(range(n))

    s_t = float(np.median(norms))
    scales = np.minimum(1.0, s_t / np.maximum(norms[selected_idx], 1e-12))
    clipped = deltas[selected_idx] * scales[:, None]
    sel_weights = _norm_weights([sample_counts[i] for i in selected_idx], len(selected_idx))
    agg_delta = np.sum(clipped * sel_weights[:, None], axis=0)
    if noise_lambda > 0.0 and s_t > 0.0:
        agg_delta = agg_delta + np.random.default_rng(seed).normal(0.0, noise_lambda * s_t, size=agg_delta.shape)
    return unflatten_like(g_vec + agg_delta, global_weights), {
        "method": "flame",
        "median_norm": s_t,
        "selected_indices": sorted(selected_idx),
    }


def aggregate_dnc(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    f: int = 1,
    niters: int = 3,
    sub_dim: int = 10000,
    seed: int = 42,
) -> Tuple[NDArrays, Dict[str, Any]]:
    n = len(client_weights)
    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    D = deltas.shape[1]
    keep_k = max(1, n - max(1, int(f)))
    if keep_k >= n:
        selected_idx = list(range(n))
    else:
        rng = np.random.default_rng(seed)
        scores_acc = np.zeros(n, dtype=np.float64)
        k_sub = min(D, max(128, int(sub_dim)))
        for _ in range(max(1, int(niters))):
            cols = rng.choice(D, size=k_sub, replace=False) if k_sub < D else np.arange(D)
            sub = deltas[:, cols]
            centered = sub - np.mean(sub, axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            scores_acc += (centered @ vt[0]) ** 2
        selected_idx = sorted(np.argsort(scores_acc)[:keep_k].tolist())
    sel_weights = _norm_weights([sample_counts[i] for i in selected_idx], len(selected_idx))
    agg_delta = np.sum(deltas[selected_idx] * sel_weights[:, None], axis=0)
    return unflatten_like(g_vec + agg_delta, global_weights), {
        "method": "dnc",
        "f": int(f),
        "selected_indices": selected_idx,
    }


def aggregate_cosine_krum(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    f: int = 1,
    cos_min: float = 0.0,
) -> Tuple[NDArrays, Dict[str, Any]]:
    n = len(client_weights)
    g_vec = flatten_ndarrays(global_weights)
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    norms = np.linalg.norm(deltas, axis=1)
    med = np.median(deltas, axis=0)
    med_norm = max(float(np.linalg.norm(med)), 1e-12)
    tau = max(2.0 * float(np.median(norms)), 1e-6)
    clipped = deltas * np.minimum(1.0, tau / np.maximum(norms, 1e-12))[:, None]
    cos_to_med = (deltas @ med) / (np.maximum(norms, 1e-12) * med_norm)
    med_c = float(np.median(cos_to_med))
    mad_c = float(np.median(np.abs(cos_to_med - med_c)))
    dyn_thresh = max(float(cos_min), med_c - max(2.5 * mad_c, 0.15))
    cand_idx = [i for i, c in enumerate(cos_to_med.tolist()) if c >= dyn_thresh]
    if len(cand_idx) < max(2, n - int(f)):
        cand_idx = np.argsort(-cos_to_med)[: max(2, n - int(f))].tolist()
    target_k = max(1, n - int(f))
    if len(cand_idx) > target_k:
        sub_scores = compute_krum_scores(clipped[cand_idx], f=max(0, int(f) - (n - len(cand_idx))))
        selected_idx = sorted(cand_idx[int(o)] for o in np.argsort(sub_scores)[:target_k])
    else:
        selected_idx = sorted(cand_idx)
    sel_weights = _norm_weights([sample_counts[i] for i in selected_idx], len(selected_idx))
    agg_delta = np.sum(clipped[selected_idx] * sel_weights[:, None], axis=0)
    return unflatten_like(g_vec + agg_delta, global_weights), {
        "method": "cosine_krum",
        "f": int(f),
        "dyn_cos_thresh": float(dyn_thresh),
        "selected_indices": selected_idx,
    }


def aggregate_fltrust(
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    root_weights: NDArrays,
) -> Tuple[NDArrays, Dict[str, Any]]:
    n = len(client_weights)
    g_vec = flatten_ndarrays(global_weights)
    d0 = flatten_ndarrays(root_weights) - g_vec
    d0_norm = float(np.linalg.norm(d0))
    deltas = np.stack([flatten_ndarrays(w) - g_vec for w in client_weights], axis=0)
    norms = np.linalg.norm(deltas, axis=1)
    if d0_norm <= 1e-12:
        return list(global_weights), {"method": "fltrust", "d0_norm": 0.0, "trust_scores": [0.0] * n, "selected_indices": []}
    cos_sims = (deltas @ d0) / (np.maximum(norms, 1e-12) * d0_norm)
    trust_scores = np.maximum(0.0, cos_sims)
    norm_deltas = deltas * (d0_norm / np.maximum(norms, 1e-12))[:, None]
    total_trust = float(np.sum(trust_scores))
    agg_delta = np.sum(norm_deltas * (trust_scores / total_trust)[:, None], axis=0) if total_trust > 1e-12 else d0
    return unflatten_like(g_vec + agg_delta, global_weights), {
        "method": "fltrust",
        "d0_norm": float(d0_norm),
        "trust_scores": [float(ts) for ts in trust_scores],
        "selected_indices": [i for i, ts in enumerate(trust_scores) if ts > 0.0],
    }


def run_aggregation(
    strategy: str,
    client_weights: List[NDArrays],
    global_weights: NDArrays,
    sample_counts: Sequence[int],
    *,
    server_clip_norm: float = 2.0,
    byzantine_f: int = 0,
    cc_momentum: Optional[np.ndarray] = None,
    root_weights: Optional[NDArrays] = None,
    seed: int = 42,
) -> Tuple[NDArrays, Dict[str, Any], Optional[np.ndarray]]:
    """Unified dispatch for all supported aggregation strategies."""
    if strategy in ("fedavg", "fedprox"):
        agg, stats = aggregate_fedavg(client_weights, global_weights, sample_counts)
        stats["method"] = strategy
        return agg, stats, cc_momentum
    if strategy == "norm_clip":
        agg, stats = aggregate_norm_clip(client_weights, global_weights, sample_counts, clip_norm=server_clip_norm)
        return agg, stats, cc_momentum
    if strategy == "centered_clipping":
        agg, new_mom, stats = aggregate_centered_clipping(
            client_weights, global_weights, sample_counts, prev_momentum=cc_momentum, clip_norm=server_clip_norm
        )
        return agg, stats, new_mom
    if strategy == "rfa":
        agg, stats = aggregate_rfa(client_weights, global_weights, sample_counts)
        return agg, stats, cc_momentum
    if strategy == "trimmed_mean":
        agg, stats = aggregate_trimmed_mean(client_weights, global_weights, trim_beta=max(0, int(byzantine_f)))
        return agg, stats, cc_momentum
    if strategy == "krum":
        agg, stats = aggregate_krum(client_weights, global_weights, sample_counts, f=byzantine_f, multi_m=1)
        return agg, stats, cc_momentum
    if strategy == "multi_krum":
        m = max(1, len(client_weights) - byzantine_f - 2)
        agg, stats = aggregate_krum(client_weights, global_weights, sample_counts, f=byzantine_f, multi_m=m)
        return agg, stats, cc_momentum
    if strategy == "flame":
        agg, stats = aggregate_flame(client_weights, global_weights, sample_counts, seed=seed)
        return agg, stats, cc_momentum
    if strategy == "dnc":
        agg, stats = aggregate_dnc(client_weights, global_weights, sample_counts, f=byzantine_f, seed=seed)
        return agg, stats, cc_momentum
    if strategy == "cosine_krum":
        agg, stats = aggregate_cosine_krum(client_weights, global_weights, sample_counts, f=byzantine_f)
        return agg, stats, cc_momentum
    if strategy == "fltrust":
        if root_weights is None:
            raise ValueError("FLTrust requires server root_weights")
        agg, stats = aggregate_fltrust(client_weights, global_weights, root_weights)
        return agg, stats, cc_momentum
    raise ValueError(f"Unsupported aggregation strategy: {strategy}")
