"""Prepare isolated 3-client identity-disjoint shards from the clean 98-ID paired dataset.

Reads strictly from .ref_repos/fl_module/embeddings/clean_paired/ (NEVER modifies source files)
and writes:
  - runtime/client_01/local_shard/{face_train,voice_train}.npz + shard_manifest.json
  - runtime/client_02/local_shard/{face_train,voice_train}.npz + shard_manifest.json
  - runtime/client_03/local_shard/{face_train,voice_train}.npz + shard_manifest.json
  - runtime/server/eval_data/{face_val,voice_val,face_test,voice_test}.npz + split_manifest.json

Zero identity overlap between clients, and zero overlap with held-out val/test splits.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / ".ref_repos" / "fl_module" / "embeddings" / "clean_paired"
CLIENTS = ["client_01", "client_02", "client_03"]


def _partition_ids_balanced(y_face: np.ndarray, y_voice: np.ndarray, n_clients: int) -> List[List[int]]:
    ids = sorted(set(int(v) for v in np.unique(y_face)) & set(int(v) for v in np.unique(y_voice)))
    counts = {pid: int((y_face == pid).sum() + (y_voice == pid).sum()) for pid in ids}
    order = sorted(ids, key=lambda pid: (-counts[pid], pid))
    assigned: List[List[int]] = [[] for _ in range(n_clients)]
    sizes = [0] * n_clients
    for pid in order:
        k = min(range(n_clients), key=lambda i: (sizes[i], len(assigned[i]), i))
        assigned[k].append(pid)
        sizes[k] += counts[pid]
    return [sorted(a) for a in assigned]


def main() -> int:
    if not SRC_DIR.is_dir():
        print(f"ERROR: Clean paired embeddings not found at {SRC_DIR}", file=sys.stderr)
        return 1

    f_tr = np.load(SRC_DIR / "face_train.npz")
    v_tr = np.load(SRC_DIR / "voice_train.npz")
    Xf, yf = f_tr["X"].astype(np.float32), f_tr["y"].astype(np.int64)
    Xv, yv = v_tr["X"].astype(np.float32), v_tr["y"].astype(np.int64)

    # Verify val/test IDs never appear in train
    fv_y = np.load(SRC_DIR / "face_val.npz")["y"]
    ft_y = np.load(SRC_DIR / "face_test.npz")["y"]
    train_set = set(int(x) for x in np.unique(yf))
    assert train_set.isdisjoint(set(int(x) for x in np.unique(fv_y))), "Train/val leakage!"
    assert train_set.isdisjoint(set(int(x) for x in np.unique(ft_y))), "Train/test leakage!"

    id_groups = _partition_ids_balanced(yf, yv, len(CLIENTS))
    summary: Dict[str, dict] = {}
    for cname, pids in zip(CLIENTS, id_groups):
        out_dir = BASE_DIR / "runtime" / cname / "local_shard"
        out_dir.mkdir(parents=True, exist_ok=True)
        f_mask = np.isin(yf, pids)
        v_mask = np.isin(yv, pids)
        np.savez(out_dir / "face_train.npz", X=Xf[f_mask], y=yf[f_mask])
        np.savez(out_dir / "voice_train.npz", X=Xv[v_mask], y=yv[v_mask])
        manifest = {
            "client_dir": cname,
            "source_dataset": "BiFed-S Clean 98-ID Real Same-Person Paired (DEMO RESEARCH SHARD)",
            "real_employee_data": False,
            "n_identities": len(pids),
            "identity_ids": pids,
            "face_samples": int(f_mask.sum()),
            "voice_samples": int(v_mask.sum()),
            "face_dim": int(Xf.shape[1]),
            "voice_dim": int(Xv.shape[1]),
        }
        (out_dir / "shard_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        summary[cname] = {
            "n_ids": manifest["n_identities"],
            "face_samples": manifest["face_samples"],
            "voice_samples": manifest["voice_samples"],
        }

    # Copy strictly held-out val/test embeddings to server eval directory
    eval_dir = BASE_DIR / "runtime" / "server" / "eval_data"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("face_val.npz", "voice_val.npz", "face_test.npz", "voice_test.npz", "split_manifest.json"):
        shutil.copy2(SRC_DIR / fn, eval_dir / fn)

    # Assert disjointness across all 3 clients
    for i in range(len(id_groups)):
        for j in range(i + 1, len(id_groups)):
            assert set(id_groups[i]).isdisjoint(set(id_groups[j])), "Client ID overlap!"

    print(json.dumps({
        "status": "ok",
        "disjoint_verified": True,
        "clients": summary,
        "server_eval_dir": str(eval_dir),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
