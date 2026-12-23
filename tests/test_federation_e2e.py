"""Unit & end-to-end tests for BiFed-S multi-process federation, defenses, DP, and SecAgg."""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from biometrics.federated.model_loader import FederatedModelLoader
from shared.aggregation import (
    SUPPORTED_STRATEGIES,
    b64_to_ndarrays,
    ndarrays_to_b64,
    run_aggregation,
    validate_strategy_for_clients,
    validate_tensors,
)
from shared.dp import compute_fl_epsilon
from shared.fl_trainer import (
    evaluate_and_calibrate_multimodal,
    export_federated_checkpoint_bundle,
    init_shared_encoder_arrays,
    train_local_fedprox,
)
from shared.secagg import run_secagg_round

BASE_DIR = Path(__file__).resolve().parent.parent


class TestAggregationAndGuards(unittest.TestCase):
    def test_strategy_math_guards(self):
        ok, _ = validate_strategy_for_clients("krum", n_clients=3, byzantine_f=1)
        self.assertFalse(ok)
        ok, _ = validate_strategy_for_clients("krum", n_clients=5, byzantine_f=1)
        self.assertTrue(ok)
        ok, _ = validate_strategy_for_clients("trimmed_mean", n_clients=3, byzantine_f=1)
        self.assertTrue(ok)
        ok, _ = validate_strategy_for_clients("trimmed_mean", n_clients=2, byzantine_f=1)
        self.assertFalse(ok)
        ok, _ = validate_strategy_for_clients("fedprox", n_clients=3, byzantine_f=0)
        self.assertTrue(ok)

    def test_all_strategies_shape_and_finite(self):
        rng = np.random.default_rng(7)
        g = [rng.normal(0, 0.1, (16, 8)).astype(np.float32), rng.normal(0, 0.1, (8,)).astype(np.float32)]
        clients = [[a + rng.normal(0, 0.02, a.shape).astype(np.float32) for a in g] for _ in range(5)]
        root = [a + rng.normal(0, 0.01, a.shape).astype(np.float32) for a in g]
        counts = [100, 120, 90, 110, 80]

        for strat in SUPPORTED_STRATEGIES:
            agg, stats, _ = run_aggregation(
                strat,
                clients,
                g,
                counts,
                server_clip_norm=2.0,
                byzantine_f=1,
                root_weights=root if strat == "fltrust" else None,
            )
            ok, msg = validate_tensors(agg, g)
            self.assertTrue(ok, f"{strat} failed: {msg}")
            self.assertEqual(stats["method"], strat)

    def test_nan_rejected_and_b64_roundtrip(self):
        g = [np.ones((4, 4), dtype=np.float32)]
        bad = [np.array([[np.nan] * 4] * 4, dtype=np.float32)]
        ok, _ = validate_tensors(bad, g)
        self.assertFalse(ok)
        ser = ndarrays_to_b64(g)
        rec = b64_to_ndarrays(ser["payload_b64"])
        np.testing.assert_allclose(rec[0], g[0])


class TestDPAndSecAgg(unittest.TestCase):
    def test_dp_accountant_zero_vs_nonzero(self):
        off = compute_fl_epsilon(0.0, steps=5)
        self.assertFalse(off["dp_enabled"])
        self.assertIsNone(off["epsilon"])

        on = compute_fl_epsilon(1.0, steps=3, sample_rate=1.0, delta=1e-5)
        self.assertTrue(on["dp_enabled"])
        self.assertGreater(on["epsilon"], 0.0)
        self.assertLess(on["epsilon"], 50.0)

    def test_secagg_exact_recovery_and_dropout(self):
        rng = np.random.default_rng(99)
        deltas = [rng.normal(0, 0.05, size=1024) for _ in range(5)]
        counts = [100, 150, 200, 120, 180]
        _, stats = run_secagg_round(deltas, counts, round_id=1, threshold=3, dropped_indices=[4])
        self.assertEqual(stats["n_survivors"], 4)
        self.assertEqual(stats["n_dropped"], 1)
        self.assertLess(stats["max_abs_err"], 1e-5)
        self.assertLess(stats["max_single_upload_abs_cos"], 0.12)


class TestDisjointShardsAndRealFedProx(unittest.TestCase):
    def test_three_client_shards_are_identity_disjoint(self):
        id_sets = []
        for cname in ("client_01", "client_02", "client_03"):
            mf = BASE_DIR / "runtime" / cname / "local_shard" / "shard_manifest.json"
            self.assertTrue(mf.is_file(), f"Missing {mf}; run scripts/prepare_fl_demo_data.py")
            data = json.loads(mf.read_text(encoding="utf-8"))
            self.assertFalse(data["real_employee_data"])
            id_sets.append(set(data["identity_ids"]))

        for i in range(3):
            for j in range(i + 1, 3):
                self.assertTrue(id_sets[i].isdisjoint(id_sets[j]), "Client shard identity overlap!")

        val_y = set(int(x) for x in np.unique(np.load(BASE_DIR / "runtime/server/eval_data/face_val.npz")["y"]))
        test_y = set(int(x) for x in np.unique(np.load(BASE_DIR / "runtime/server/eval_data/face_test.npz")["y"]))
        for s in id_sets:
            self.assertTrue(s.isdisjoint(val_y))
            self.assertTrue(s.isdisjoint(test_y))

    def test_real_fedprox_local_training_and_bundle_contract(self):
        tmp = Path(tempfile.mkdtemp(prefix="bifeds_fl_test_"))
        try:
            g_face = init_shared_encoder_arrays("face", seed=42)
            g_voice = init_shared_encoder_arrays("voice", seed=42)
            f_d = np.load(BASE_DIR / "runtime/client_01/local_shard/face_train.npz")
            v_d = np.load(BASE_DIR / "runtime/client_01/local_shard/voice_train.npz")

            f_upd, f_m = train_local_fedprox("face", g_face, f_d["X"], f_d["y"], head_path=tmp / "hf.pt", epochs=1)
            v_upd, v_m = train_local_fedprox("voice", g_voice, v_d["X"], v_d["y"], head_path=tmp / "hv.pt", epochs=1)

            self.assertTrue((tmp / "hf.pt").is_file())
            self.assertTrue((tmp / "hv.pt").is_file())
            self.assertGreater(f_m["delta_norm"], 0.0)
            self.assertGreater(v_m["delta_norm"], 0.0)
            self.assertTrue(validate_tensors(f_upd, g_face)[0])
            self.assertTrue(validate_tensors(v_upd, g_voice)[0])

            fv = np.load(BASE_DIR / "runtime/server/eval_data/face_val.npz")
            vv = np.load(BASE_DIR / "runtime/server/eval_data/voice_val.npz")
            eval_res = evaluate_and_calibrate_multimodal(
                f_upd, v_upd, (fv["X"], fv["y"]), (vv["X"], vv["y"])
            )
            ckpt = tmp / "test_bundle.pt"
            export_federated_checkpoint_bundle(
                ckpt, model_version="v-test-e2e", face_enc=f_upd, voice_enc=v_upd, eval_result=eval_res
            )
            loaded = FederatedModelLoader(device="cpu").load(ckpt)
            self.assertTrue(loaded.compatibility.compatible, loaded.compatibility.errors)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
