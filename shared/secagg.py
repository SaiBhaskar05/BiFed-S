"""Cryptographic 4-round Secure Aggregation (Bonawitz et al., ACM CCS 2017) for BiFed-S.

Exact port of Sai Teja's scripts/secure_aggregation.py (commit 10c2b01), decoupled
from flwr.server runtime classes so verification & demonstrations run standalone.
Uses X25519 ECDH + HKDF-SHA256 + Shamir (t, n) over F_{2^127-1} + ChaCha20Poly1305.
"""
from __future__ import annotations

import os
import secrets
import struct
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

SHAMIR_PRIME: int = (1 << 127) - 1
QUANT_SCALE: float = float(1 << 20)
SECAGG_MOD: int = 1 << 44
SECAGG_HALF_MOD: int = SECAGG_MOD >> 1


def _poly_eval(coeffs: Sequence[int], x: int, p: int) -> int:
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + c) % p
    return acc


def _lagrange_at_zero(points: Sequence[Tuple[int, int]], p: int) -> int:
    total = 0
    for i, (xi, yi) in enumerate(points):
        num, den = 1, 1
        for j, (xj, _) in enumerate(points):
            if i == j:
                continue
            num = (num * (-xj % p)) % p
            den = (den * ((xi - xj) % p)) % p
        total = (total + yi * num * pow(den, p - 2, p)) % p
    return total


def shamir_share_bytes(secret32: bytes, threshold: int, n_shares: int) -> List[Tuple[int, Tuple[int, int, int, int]]]:
    chunks = struct.unpack(">4Q", secret32)
    coeffs_per_chunk = [[c] + [secrets.randbelow(SHAMIR_PRIME) for _ in range(threshold - 1)] for c in chunks]
    return [(x, tuple(_poly_eval(cc, x, SHAMIR_PRIME) for cc in coeffs_per_chunk)) for x in range(1, n_shares + 1)]


def shamir_reconstruct_bytes(shares: Sequence[Tuple[int, Tuple[int, int, int, int]]], threshold: int) -> bytes:
    if len(shares) < threshold:
        raise ValueError(f"SecAgg abort: need >= {threshold} shares, only {len(shares)} survived")
    use = shares[:threshold]
    chunks = [_lagrange_at_zero([(x, ys[k]) for x, ys in use], SHAMIR_PRIME) for k in range(4)]
    return struct.pack(">4Q", *chunks)


def _hkdf_key(raw_shared: bytes, info: bytes) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(raw_shared)


def _prg_mask_mod(seed32: bytes, length: int, round_id: int) -> np.ndarray:
    nonce = struct.pack(">Q8s", round_id, b"BiFedS01")
    enc = Cipher(algorithms.ChaCha20(seed32, nonce), mode=None).encryptor()
    raw = enc.update(b"\x00" * (length * 8)) + enc.finalize()
    return np.frombuffer(raw, dtype=np.uint64) & np.uint64(SECAGG_MOD - 1)


def _quantize_mod(vec: np.ndarray) -> np.ndarray:
    return np.mod(np.rint(vec * QUANT_SCALE).astype(np.int64), SECAGG_MOD).astype(np.uint64)


def _dequantize_mod(arr: np.ndarray) -> np.ndarray:
    signed = arr.astype(np.int64)
    signed = np.where(signed >= SECAGG_HALF_MOD, signed - SECAGG_MOD, signed)
    return signed.astype(np.float64) / QUANT_SCALE


class SecAggClientState:
    def __init__(self, cid: int, n_clients: int, threshold: int, round_id: int) -> None:
        self.cid = int(cid)
        self.n_clients = int(n_clients)
        self.threshold = int(threshold)
        self.round_id = int(round_id)
        self._sk = x25519.X25519PrivateKey.generate()
        self.sk_bytes = self._sk.private_bytes(
            serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
        )
        self.pk_bytes = self._sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        self.b_seed = os.urandom(32)
        self.peer_pks: Dict[int, bytes] = {}
        self.pairwise_keys: Dict[int, bytes] = {}

    def generate_encrypted_shares(self, all_pks: Dict[int, bytes]) -> Dict[int, bytes]:
        self.peer_pks = dict(all_pks)
        sk_shares = shamir_share_bytes(self.sk_bytes, self.threshold, self.n_clients)
        b_shares = shamir_share_bytes(self.b_seed, self.threshold, self.n_clients)
        out: Dict[int, bytes] = {}
        for j, pk_j_bytes in all_pks.items():
            pt = self._pack_share(sk_shares[j], b_shares[j])
            if j == self.cid:
                out[j] = pt
                continue
            raw_ss = self._sk.exchange(x25519.X25519PublicKey.from_public_bytes(pk_j_bytes))
            self.pairwise_keys[j] = _hkdf_key(raw_ss, f"mask-r{self.round_id}".encode())
            aead_key = _hkdf_key(raw_ss, f"aead-r{self.round_id}".encode())
            nonce = struct.pack(">II4s", self.round_id, self.cid, b"SA01")
            out[j] = nonce + ChaCha20Poly1305(aead_key).encrypt(nonce, pt, None)
        return out

    @staticmethod
    def _pack_share(sk_sh, b_sh) -> bytes:
        return int(sk_sh[0]).to_bytes(4, "big") + b"".join(int(v).to_bytes(16, "big") for v in (*sk_sh[1], *b_sh[1]))

    @staticmethod
    def _unpack_share(blob: bytes):
        x = int.from_bytes(blob[:4], "big")
        vals = tuple(int.from_bytes(blob[4 + 16 * k : 4 + 16 * (k + 1)], "big") for k in range(8))
        return (x, vals[:4]), (x, vals[4:])

    def receive_encrypted_shares(self, shares_for_me: Dict[int, bytes]) -> None:
        self.received_sk_shares = {}
        self.received_b_shares = {}
        for sender_i, blob in shares_for_me.items():
            if sender_i == self.cid:
                sk_sh, b_sh = self._unpack_share(blob)
            else:
                raw_ss = self._sk.exchange(x25519.X25519PublicKey.from_public_bytes(self.peer_pks[sender_i]))
                aead_key = _hkdf_key(raw_ss, f"aead-r{self.round_id}".encode())
                pt = ChaCha20Poly1305(aead_key).decrypt(blob[:12], blob[12:], None)
                sk_sh, b_sh = self._unpack_share(pt)
            self.received_sk_shares[sender_i] = sk_sh
            self.received_b_shares[sender_i] = b_sh

    def mask_update(self, flat_delta: np.ndarray) -> np.ndarray:
        D = len(flat_delta)
        acc = (_quantize_mod(flat_delta) + _prg_mask_mod(self.b_seed, D, self.round_id)) & np.uint64(SECAGG_MOD - 1)
        for j in sorted(self.peer_pks):
            if j == self.cid:
                continue
            pmask = _prg_mask_mod(self.pairwise_keys[j], D, self.round_id)
            acc = (acc + pmask if self.cid < j else acc - pmask) & np.uint64(SECAGG_MOD - 1)
        return acc

    def release_unmask_shares(self, alive_ids: Sequence[int], dropped_ids: Sequence[int]) -> Dict[str, Dict[int, Any]]:
        return {
            "b_shares": {aid: self.received_b_shares[aid] for aid in alive_ids if aid in self.received_b_shares},
            "sk_shares": {did: self.received_sk_shares[did] for did in dropped_ids if did in self.received_sk_shares},
        }


def run_secagg_round(
    client_deltas: Sequence[np.ndarray],
    sample_counts: Sequence[int],
    round_id: int = 1,
    threshold: Optional[int] = None,
    dropped_indices: Sequence[int] = (),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    t0 = time.perf_counter()
    n = len(client_deltas)
    t = threshold if threshold is not None else max(2, (2 * n) // 3)
    drop_set = set(int(d) for d in dropped_indices)
    u1_ids = list(range(n))
    u2_ids = [i for i in u1_ids if i not in drop_set]
    if len(u2_ids) < t:
        raise ValueError(f"SecAgg abort: {len(u2_ids)} survivors < threshold {t}")

    D = len(client_deltas[0])
    clients = {i: SecAggClientState(i, n, t, round_id) for i in u1_ids}
    all_pks = {i: clients[i].pk_bytes for i in u1_ids}
    relay_box: Dict[int, Dict[int, bytes]] = {j: {} for j in u1_ids}
    share_bytes_total = 0
    for i in u1_ids:
        for j, blob in clients[i].generate_encrypted_shares(all_pks).items():
            relay_box[j][i] = blob
            share_bytes_total += len(blob)
    for j in u1_ids:
        clients[j].receive_encrypted_shares(relay_box[j])

    masked_uploads: Dict[int, np.ndarray] = {}
    upload_cosines: List[float] = []
    for i in u2_ids:
        weighted = np.asarray(client_deltas[i], dtype=np.float64) * float(sample_counts[i])
        yi = clients[i].mask_update(weighted)
        masked_uploads[i] = yi
        y_center = yi.astype(np.float64) - (SECAGG_MOD / 2.0)
        denom = max(float(np.linalg.norm(y_center) * np.linalg.norm(weighted)), 1e-12)
        upload_cosines.append(float(abs(np.dot(y_center, weighted) / denom)))

    b_pool: Dict[int, List[Any]] = {aid: [] for aid in u2_ids}
    sk_pool: Dict[int, List[Any]] = {did: [] for did in drop_set}
    for i in u2_ids:
        rel = clients[i].release_unmask_shares(u2_ids, list(drop_set))
        for aid, sh in rel["b_shares"].items():
            b_pool[aid].append(sh)
        for did, sh in rel["sk_shares"].items():
            sk_pool[did].append(sh)

    agg = np.zeros(D, dtype=np.uint64)
    for aid in u2_ids:
        agg = (agg + masked_uploads[aid]) & np.uint64(SECAGG_MOD - 1)
    for aid in u2_ids:
        agg = (agg - _prg_mask_mod(shamir_reconstruct_bytes(b_pool[aid], t), D, round_id)) & np.uint64(SECAGG_MOD - 1)
    for did in drop_set:
        sk_d = x25519.X25519PrivateKey.from_private_bytes(shamir_reconstruct_bytes(sk_pool[did], t))
        for aid in u2_ids:
            ss_da = _hkdf_key(sk_d.exchange(x25519.X25519PublicKey.from_public_bytes(all_pks[aid])), f"mask-r{round_id}".encode())
            pmask = _prg_mask_mod(ss_da, D, round_id)
            agg = (agg - pmask if aid < did else agg + pmask) & np.uint64(SECAGG_MOD - 1)

    total_samples = max(sum(int(sample_counts[aid]) for aid in u2_ids), 1)
    avg_delta = _dequantize_mod(agg) / float(total_samples)
    plain_weighted = sum(np.asarray(client_deltas[a], dtype=np.float64) * float(sample_counts[a]) for a in u2_ids) / float(total_samples)
    max_abs_err = float(np.max(np.abs(avg_delta - plain_weighted)))
    return avg_delta, {
        "n_clients": n,
        "threshold_t": t,
        "n_survivors": len(u2_ids),
        "n_dropped": len(drop_set),
        "dim": int(D),
        "max_abs_err": max_abs_err,
        "max_single_upload_abs_cos": float(max(upload_cosines)) if upload_cosines else 0.0,
        "key_plus_share_bytes_total": int(n * 32 + share_bytes_total),
        "masked_payload_bytes_per_client": int(D * 8),
        "crypto_time_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
