"""Comprehensive regression, equivalence, contract, security, and integration tests for BiFed-S.

Uses an isolated temporary SQLite database and temp directories so existing
attendance_system.db, face_db.npz, and uploads/ are never modified.
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Configure isolated test DB BEFORE importing app/database
_TEST_TMP = Path(tempfile.mkdtemp(prefix="bifeds_test_"))
os.environ["BIFEDS_DB_PATH"] = str(_TEST_TMP / "test_attendance.db")
os.environ["BIFEDS_APP_MODE"] = "EVALUATION"
os.environ["BIFEDS_PRODUCTION_ADMISSION_ENABLED"] = "false"

import database as db  # noqa: E402
db.DB_FILE = str(_TEST_TMP / "test_attendance.db")
from biometrics.attendance import AttendanceService  # noqa: E402
from biometrics.authentication import AuthenticationService, AuthState, SessionManager  # noqa: E402
from biometrics.config import settings  # noqa: E402
object.__setattr__(settings, "db_path", _TEST_TMP / "test_attendance.db")
db.init_db()
from biometrics.embeddings import (  # noqa: E402
    ENCODER_ECAPA_VOXCELEB,
    ENCODER_FACENET_VGGFACE2,
    ENCODER_INSIGHTFACE_ARCFACE,
    PREPROC_FACE_FACENET_MTCNN_V1,
    PREPROC_FACE_INSIGHTFACE_SCRFD_V1,
    PREPROC_VOICE_KRISHNA_ENHANCED_VAD_V1,
    EmbeddingValidationError,
    check_template_compatibility,
    l2_normalize,
    select_representative_template,
    validate_embedding,
)
from biometrics.face.identification import FaceCandidateIdentifier  # noqa: E402
from biometrics.federated import (  # noqa: E402
    FederatedModelLoader,
    FederatedModelManager,
    ModelState,
    ProjectionService,
)
from biometrics.fusion import (  # noqa: E402
    AdmissionPolicyEvaluator,
    DecisionPolicy,
    FusionService,
    calibrate_minmax,
)
from biometrics.fusion.fusion_service import fuse_calibrated_scores  # noqa: E402
from biometrics.registry import EmployeeRegistry, TemplateRegistry  # noqa: E402
from biometrics.security import (  # noqa: E402
    hash_secret,
    safe_resolve_under,
    validate_audio_bytes,
    validate_employee_id,
    verify_pin,
    verify_secret,
)
from biometrics.voice.audio_standardization import standardize_audio  # noqa: E402
from biometrics.voice.pipeline import VoicePipeline, VoicePipelineResult  # noqa: E402

REF_MODEL_PATH = ROOT / ".ref_repos" / "fl_module" / "models" / "federated_clean_paired" / "central_biometric_model_paired.pt"


def _make_unit_vec(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal(dim).astype(np.float32))


def _make_wav_bytes(duration_sec: float = 2.0, sr: int = 16000, amp: float = 0.5, freq: float = 220.0) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    sig = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class TestGoldenFusionAndModelEquivalence(unittest.TestCase):
    def test_golden_numerical_fusion_regression(self):
        res = fuse_calibrated_scores(
            face_cosine=0.90,
            voice_cosine=0.00,
            face_min=-0.2558458053695824,
            face_max=0.9955267822963128,
            voice_min=-0.40582285248750266,
            voice_max=0.921934068142119,
            face_weight=0.85,
            voice_weight=0.15000000000000002,
            fused_threshold=0.7222252628317009,
            model_version="golden_ref",
        )
        self.assertAlmostEqual(res.face_normalized, 0.9236623982, places=7)
        self.assertAlmostEqual(res.voice_normalized, 0.3056454432, places=7)
        self.assertAlmostEqual(res.fused_score, 0.8309598550, places=7)
        self.assertTrue(res.model_genuine)

    def test_invalid_calibration_raises(self):
        with self.assertRaises(ValueError):
            calibrate_minmax(0.5, 0.8, 0.2)
        with self.assertRaises(ValueError):
            calibrate_minmax(float("nan"), 0.0, 1.0)

    def test_live_equivalence_with_reference_checkpoint(self):
        if not REF_MODEL_PATH.is_file():
            self.skipTest("Reference paired checkpoint not present in .ref_repos")

        # Load via Sai Teja's ORIGINAL CentralBiometricModel (stub unused sklearn.metrics if absent in venv)
        import types
        fl_scripts = str(ROOT / ".ref_repos" / "fl_module" / "scripts")
        if fl_scripts not in sys.path:
            sys.path.insert(0, fl_scripts)
        try:
            import sklearn.metrics  # noqa: F401
        except ImportError:
            fake_sk = types.ModuleType("sklearn")
            fake_metrics = types.ModuleType("sklearn.metrics")
            fake_metrics.auc = lambda *a, **kw: 0.0
            fake_metrics.roc_curve = lambda *a, **kw: ([], [], [])
            fake_sk.metrics = fake_metrics
            sys.modules["sklearn"] = fake_sk
            sys.modules["sklearn.metrics"] = fake_metrics
        from central_multimodal import CentralBiometricModel  # type: ignore

        orig_model = CentralBiometricModel.from_file(str(REF_MODEL_PATH), device="cpu")

        # Load via our safe weights_only=True FederatedModelLoader
        loader = FederatedModelLoader(device="cpu")
        loaded = loader.load(REF_MODEL_PATH)
        proj = ProjectionService(loaded)
        fusion = FusionService(proj)

        for trial_idx in range(5):
            fa = _make_unit_vec(512, 100 + trial_idx)
            fb = _make_unit_vec(512, 200 + trial_idx)
            va = _make_unit_vec(192, 300 + trial_idx)
            vb = _make_unit_vec(192, 400 + trial_idx)

            ref_out = orig_model.verify(fa, fb, va, vb)
            our_out = fusion.verify(fa, fb, va, vb, contract=loaded.contract)

            self.assertAlmostEqual(our_out.face_cosine, ref_out["face_cosine"], delta=1e-6)
            self.assertAlmostEqual(our_out.voice_cosine, ref_out["voice_cosine"], delta=1e-6)
            self.assertAlmostEqual(our_out.face_normalized, ref_out["face_normalized"], delta=1e-6)
            self.assertAlmostEqual(our_out.voice_normalized, ref_out["voice_normalized"], delta=1e-6)
            self.assertAlmostEqual(our_out.fused_score, ref_out["score"], delta=1e-6)
            self.assertAlmostEqual(our_out.fused_threshold, ref_out["threshold"], delta=1e-9)
            self.assertEqual(our_out.model_genuine, ref_out["genuine"])

    def test_model_lifecycle_missing_incompatible_activate_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            act, inc, prev = td_p / "active", td_p / "incoming", td_p / "previous"
            act.mkdir(); inc.mkdir(); prev.mkdir()
            mgr = FederatedModelManager(active_dir=act, incoming_dir=inc, previous_dir=prev)
            self.assertEqual(mgr.load_active_if_present(), ModelState.NOT_INSTALLED)

            # Reject .pkl files
            pkl = inc / "bad.pkl"
            pkl.write_bytes(b"not allowed")
            r_pkl = mgr.validate_model_file(pkl)
            self.assertFalse(r_pkl["valid"])

            # Reject 4096-d legacy bundle
            bad_pt = inc / "legacy_4096.pt"
            torch.save({
                "bundle_type": "bifed_s_central_paired_clean_model",
                "modalities": {
                    "face": {"config": {"in_dim": 4096, "emb_dim": 128}, "model_state_dict": {}},
                    "voice": {"config": {"in_dim": 192, "emb_dim": 128}, "model_state_dict": {}},
                },
                "fusion": {"weights": {"face": 0.5, "voice": 0.5}, "calibration": {}, "thresholds": {}},
            }, bad_pt)
            r_bad = mgr.validate_model_file(bad_pt)
            self.assertFalse(r_bad["valid"])

            if REF_MODEL_PATH.is_file():
                res_act = mgr.activate_model(REF_MODEL_PATH)
                self.assertTrue(res_act["success"])
                self.assertEqual(mgr.state, ModelState.READY)
                # Activate again to populate previous/, then rollback
                res_act2 = mgr.activate_model(REF_MODEL_PATH)
                self.assertTrue(res_act2["success"])
                res_rb = mgr.rollback_to_previous()
                self.assertTrue(res_rb["success"])


class TestEmbeddingContracts(unittest.TestCase):
    def test_validation_rejects_bad_vectors(self):
        with self.assertRaises(EmbeddingValidationError):
            validate_embedding(np.zeros(512, dtype=np.float32), 512)
        with self.assertRaises(EmbeddingValidationError):
            v = _make_unit_vec(512, 1); v[0] = np.nan
            validate_embedding(v, 512)
        with self.assertRaises(EmbeddingValidationError):
            validate_embedding(_make_unit_vec(192, 2), 512)
        with self.assertRaises(EmbeddingValidationError):
            validate_embedding(_make_unit_vec(512, 3) * 5.0, 512)

    def test_encoder_compatibility_rejects_insightface_for_facenet(self):
        ok, msg = check_template_compatibility(
            ENCODER_INSIGHTFACE_ARCFACE, "buffalo_l", PREPROC_FACE_INSIGHTFACE_SCRFD_V1, 512,
            required_encoder=ENCODER_FACENET_VGGFACE2, required_dim=512,
        )
        self.assertFalse(ok)
        self.assertIn("Encoder mismatch", msg)

    def test_medoid_selection_returns_real_enrolled_vector(self):
        base = _make_unit_vec(192, 7)
        s1 = l2_normalize(base + 0.05 * _make_unit_vec(192, 8))
        s2 = l2_normalize(base + 0.03 * _make_unit_vec(192, 9))
        outlier = _make_unit_vec(192, 99)
        chosen, idx = select_representative_template([outlier, s1, s2], policy="medoid")
        self.assertIn(idx, (1, 2))
        self.assertAlmostEqual(float(np.linalg.norm(chosen)), 1.0, places=5)


class TestSecurityAndFaceIdentification(unittest.TestCase):
    def test_scrypt_and_legacy_sha256_upgrade(self):
        import hashlib
        legacy = hashlib.sha256(b"admin123").hexdigest()
        ok, needs_up = verify_secret("admin123", legacy)
        self.assertTrue(ok)
        self.assertTrue(needs_up)

        modern = hash_secret("admin123")
        ok2, needs_up2 = verify_secret("admin123", modern)
        self.assertTrue(ok2)
        self.assertFalse(needs_up2)
        ok_bad, _ = verify_secret("wrong", modern)
        self.assertFalse(ok_bad)

    def test_pin_hash_and_legacy_upgrade(self):
        ok, needs_up = verify_pin("1234", None, "1234")
        self.assertTrue(ok)
        self.assertTrue(needs_up)
        ph = hash_secret("1234")
        ok2, needs_up2 = verify_pin("1234", ph, "HASHED")
        self.assertTrue(ok2)
        self.assertFalse(needs_up2)

    def test_path_traversal_and_input_validation(self):
        with self.assertRaises(ValueError):
            safe_resolve_under(Path("private_media/avatars"), "../secret.txt")
        with self.assertRaises(ValueError):
            validate_employee_id("EMP; DROP TABLE users;")
        self.assertEqual(validate_employee_id("EMP-1001"), "EMP-1001")
        wav = _make_wav_bytes(1.5)
        self.assertEqual(validate_audio_bytes(wav, "a.wav", 1024 * 1024), "wav")
        with self.assertRaises(ValueError):
            validate_audio_bytes(b"MZexecutable", "evil.exe", 1024)

    def test_identical_names_do_not_collide_in_face_identifier(self):
        e1 = _make_unit_vec(512, 11)
        e2 = _make_unit_vec(512, 22)
        entries = [
            ("uid-1", "EMP-1", "Alex Kumar", e1),
            ("uid-1", "EMP-1", "Alex Kumar", l2_normalize(e1 + 0.02 * _make_unit_vec(512, 12))),
            ("uid-2", "EMP-2", "Alex Kumar", e2),
            ("uid-2", "EMP-2", "Alex Kumar", l2_normalize(e2 + 0.02 * _make_unit_vec(512, 23))),
        ]
        m = FaceCandidateIdentifier.identify_from_templates(e2, entries, match_thresh=0.45, margin=0.08)
        self.assertTrue(m.accepted)
        self.assertEqual(m.employee_uid, "uid-2")
        self.assertEqual(m.employee_id, "EMP-2")

    def test_runner_up_margin_rejection(self):
        base = _make_unit_vec(512, 31)
        other = _make_unit_vec(512, 32)
        # Create two identities nearly equidistant from probe
        a = l2_normalize(base + 0.02 * other)
        b = l2_normalize(base - 0.02 * other)
        entries = [
            ("uid-a", "EMP-A", "Alice", a),
            ("uid-a", "EMP-A", "Alice", a),
            ("uid-b", "EMP-B", "Bob", b),
            ("uid-b", "EMP-B", "Bob", b),
        ]
        m = FaceCandidateIdentifier.identify_from_templates(base, entries, match_thresh=0.45, margin=0.08)
        self.assertFalse(m.accepted)
        self.assertIn("ambiguous", m.reason)


class TestVoiceStandardizationAndPipeline(unittest.TestCase):
    def test_standardize_valid_wav_and_reject_short_or_silent(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            raw_ok = td_p / "ok.wav"
            raw_ok.write_bytes(_make_wav_bytes(2.0, sr=16000, amp=0.3))
            res = standardize_audio(str(raw_ok), td_p)
            self.assertEqual(res.processed_sample_rate, 16000)
            self.assertAlmostEqual(res.duration_seconds, 2.0, places=1)
            self.assertTrue(os.path.isfile(res.audio_path))

            raw_short = td_p / "short.wav"
            raw_short.write_bytes(_make_wav_bytes(0.4, sr=16000, amp=0.5))
            with self.assertRaises(ValueError):
                standardize_audio(str(raw_short), td_p)

            raw_silent = td_p / "silent.wav"
            raw_silent.write_bytes(_make_wav_bytes(2.0, sr=16000, amp=0.0001))
            with self.assertRaises(ValueError):
                standardize_audio(str(raw_silent), td_p)

    def test_aasist_unavailable_blocks_auth_never_silently_passes(self):
        from biometrics.voice.anti_spoof.base import AntiSpoofResult

        mock_pad = MagicMock()
        mock_pad.is_available = False
        mock_pad.load.return_value = False
        mock_pad.predict.return_value = AntiSpoofResult(
            model_name="mock_pad",
            model_version="0",
            available=False,
            decision="MODEL_UNAVAILABLE",
            failure_reason="missing model weights",
        )
        mock_pad.health_check.return_value = {"available": False, "error": "missing model weights"}

        vp = VoicePipeline(antispoof=mock_pad)
        res = vp.run(_make_wav_bytes(2.0), "test.wav", require_aasist=True)
        self.assertFalse(res.ok)
        self.assertEqual(res.status, "MODEL_UNAVAILABLE")


class TestAdmissionPolicyAndAttendanceIdempotency(unittest.TestCase):
    def test_spoof_never_overridden_by_high_fusion_score(self):
        f_res = fuse_calibrated_scores(
            0.95, 0.90,
            face_min=-0.25, face_max=0.99,
            voice_min=-0.40, voice_max=0.92,
            face_weight=0.85, voice_weight=0.15,
            fused_threshold=0.72,
        )
        self.assertTrue(f_res.model_genuine)

        dec_f_spoof = AdmissionPolicyEvaluator.evaluate(
            policy=DecisionPolicy.REFERENCE_FUSION.value,
            face_quality_passed=True, voice_quality_passed=True,
            face_liveness_passed=False, voice_liveness_passed=True,
            same_candidate_identity=True, employee_active=True,
            enrollment_complete=True, model_compatible=True,
            fusion_result=f_res, production_admission_enabled=True,
        )
        self.assertFalse(dec_f_spoof.authenticated)
        self.assertEqual(dec_f_spoof.reason, "face_spoof_detected")

        dec_v_spoof = AdmissionPolicyEvaluator.evaluate(
            policy=DecisionPolicy.REFERENCE_FUSION.value,
            face_quality_passed=True, voice_quality_passed=True,
            face_liveness_passed=True, voice_liveness_passed=False,
            same_candidate_identity=True, employee_active=True,
            enrollment_complete=True, model_compatible=True,
            fusion_result=f_res, production_admission_enabled=True,
        )
        self.assertFalse(dec_v_spoof.authenticated)
        self.assertEqual(dec_v_spoof.reason, "voice_spoof_detected")

    def test_strict_multimodal_policy_blocks_weak_voice(self):
        f_res = fuse_calibrated_scores(
            0.90, 0.00,
            face_min=-0.2558458053695824, face_max=0.9955267822963128,
            voice_min=-0.40582285248750266, voice_max=0.921934068142119,
            face_weight=0.85, voice_weight=0.15,
            fused_threshold=0.7222252628317009,
        )
        self.assertTrue(f_res.model_genuine)

        dec = AdmissionPolicyEvaluator.evaluate(
            policy=DecisionPolicy.STRICT_MULTIMODAL.value,
            face_quality_passed=True, voice_quality_passed=True,
            face_liveness_passed=True, voice_liveness_passed=True,
            same_candidate_identity=True, employee_active=True,
            enrollment_complete=True, model_compatible=True,
            fusion_result=f_res, production_admission_enabled=True,
            strict_face_min_cosine=0.60, strict_voice_min_cosine=0.35,
        )
        self.assertFalse(dec.authenticated)
        self.assertEqual(dec.reason, "strict_voice_gate_failed")

    def test_attendance_idempotency_by_session_id(self):
        uid = EmployeeRegistry.upsert_employee(
            employee_uid=None, employee_id="EMP-IDEMP-1", name="Test User",
            department="QA", enrollment_status="ACTIVE", face_status="READY", voice_status="READY",
        )
        first = AttendanceService.register(
            employee_uid=uid, employee_id="EMP-IDEMP-1", user_name="Test User",
            department="QA", auth_session_id="auth_test_idemp_001",
            auth_mode="FEDERATED_MULTIMODAL", similarity_score=0.88, face_liveness_score=0.95,
            model_version="v1", voice_similarity=0.70, fused_score=0.85, voice_liveness_score=0.92,
            decision_policy="REFERENCE_FUSION",
        )
        second = AttendanceService.register(
            employee_uid=uid, employee_id="EMP-IDEMP-1", user_name="Test User",
            department="QA", auth_session_id="auth_test_idemp_001",
            auth_mode="FEDERATED_MULTIMODAL", similarity_score=0.88, face_liveness_score=0.95,
            model_version="v1", voice_similarity=0.70, fused_score=0.85, voice_liveness_score=0.92,
            decision_policy="REFERENCE_FUSION",
        )
        self.assertTrue(first["recorded"])
        self.assertFalse(second["recorded"])
        self.assertTrue(second["duplicate_session"])


class TestEndToEndAuthStateMachine(unittest.TestCase):
    def test_missing_fl_model_returns_model_unavailable_no_attendance(self):
        uid = EmployeeRegistry.upsert_employee(
            employee_uid=None, employee_id="EMP-E2E-1", name="E2E Subject",
            department="AI", enrollment_status="ACTIVE", face_status="READY", voice_status="READY",
        )
        if_emb = _make_unit_vec(512, 501)
        fn_emb = _make_unit_vec(512, 502)
        v_emb = _make_unit_vec(192, 503)

        TemplateRegistry.save_templates_batch(
            employee_uid=uid, employee_id="EMP-E2E-1", modality="face",
            encoder_name=ENCODER_INSIGHTFACE_ARCFACE, encoder_version="buffalo_l",
            preprocessing_profile=PREPROC_FACE_INSIGHTFACE_SCRFD_V1, embedding_dim=512,
            embeddings=[if_emb, if_emb],
        )
        TemplateRegistry.save_templates_batch(
            employee_uid=uid, employee_id="EMP-E2E-1", modality="face",
            encoder_name=ENCODER_FACENET_VGGFACE2, encoder_version="facenet_pytorch_vggface2",
            preprocessing_profile=PREPROC_FACE_FACENET_MTCNN_V1, embedding_dim=512,
            embeddings=[fn_emb, fn_emb],
        )
        TemplateRegistry.save_templates_batch(
            employee_uid=uid, employee_id="EMP-E2E-1", modality="voice",
            encoder_name=ENCODER_ECAPA_VOXCELEB, encoder_version="speechbrain_spkrec_ecapa_voxceleb",
            preprocessing_profile=PREPROC_VOICE_KRISHNA_ENHANCED_VAD_V1, embedding_dim=192,
            embeddings=[v_emb, v_emb, v_emb],
        )

        # Build mocked detector/PAD/voice with EMPTY model manager (NOT_INSTALLED)
        fake_face = MagicMock()
        fake_face.bbox = np.array([100, 100, 260, 260])
        fake_face.normed_embedding = if_emb
        fake_face.det_score = 0.99
        fake_obs = MagicMock(face=fake_face, usable=True, frontal=True, reason="ok", turn_ratio=0.0)

        det = MagicMock()
        det.cfg.match_thresh = 0.45
        det.cfg.margin = 0.08
        det.cfg.consistency_min = 0.50
        det.analyze.return_value = fake_obs

        pad = MagicMock()
        pad.score.return_value = 0.95
        pad.is_live.return_value = True

        if_prov = MagicMock()
        if_prov.extract_from_observation.return_value = MagicMock(embedding=if_emb)

        fn_prov = MagicMock()
        fn_prov.is_available = True
        fn_prov.extract.return_value = MagicMock(embedding=fn_emb)

        vp = MagicMock()
        vp.run.return_value = VoicePipelineResult(
            ok=True, status="OK", message="ok",
            preprocessing_profile=PREPROC_VOICE_KRISHNA_ENHANCED_VAD_V1,
            voice_liveness_passed=True, bona_fide_prob=0.98, embedding=v_emb,
            native_similarity=0.99, native_matched=True,
        )

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mgr = FederatedModelManager(active_dir=td_p / "a", incoming_dir=td_p / "i", previous_dir=td_p / "p")
            for p in (td_p / "a", td_p / "i", td_p / "p"):
                p.mkdir()
            mgr.load_active_if_present()
            svc = AuthenticationService(
                detector=det, anti_spoof=pad, insightface_provider=if_prov,
                facenet_provider=fn_prov, voice_pipeline=vp,
                model_manager=mgr, fusion_service=FusionService(mgr.projection),
            )
            st = svc.start_session("Test Kiosk", mode_override="FEDERATED_MULTIMODAL")
            sid = st["session_id"]
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            rf = svc.process_face(sid, frame)
            self.assertTrue(rf["success"])
            self.assertEqual(rf["state"], AuthState.VOICE_CAPTURE.value)

            rv = svc.process_voice(sid, _make_wav_bytes(2.0), "probe.wav")
            self.assertTrue(rv["success"])
            self.assertEqual(rv["state"], AuthState.EMBEDDINGS_READY.value)

            fin = svc.finalize(sid)
            self.assertFalse(fin["success"])
            self.assertEqual(fin["state"], AuthState.MODEL_UNAVAILABLE.value)

            # Confirm NO attendance was logged for this session
            with db.get_db_connection() as conn:
                cnt = conn.execute("SELECT COUNT(*) FROM attendance_logs WHERE auth_session_id = ?", (sid,)).fetchone()[0]
            self.assertEqual(cnt, 0)

            # Confirm raw embeddings never leak in public dict
            pub_str = json.dumps(fin)
            self.assertNotIn("probe_voice_emb", pub_str)
            self.assertNotIn("probe_insightface_emb", pub_str)


class TestFastAPISecurityRoutes(unittest.TestCase):
    def test_protected_endpoints_require_auth(self):
        import asyncio
        import app as app_module

        async def _call(method: str, path: str, body: bytes = b"{}"):
            messages = []
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method,
                "scheme": "http",
                "path": path,
                "raw_path": path.encode("ascii"),
                "query_string": b"",
                "headers": [(b"content-type", b"application/json")],
                "client": ("127.0.0.1", 12345),
                "server": ("testserver", 80),
            }
            sent = False

            async def receive():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(msg):
                messages.append(msg)

            await app_module.app(scope, receive, send)
            start = next(m for m in messages if m["type"] == "http.response.start")
            return start["status"]

        async def _run_all():
            self.assertEqual(await _call("GET", "/api/health"), 200)
            self.assertEqual(await _call("GET", "/api/admin/users"), 401)
            self.assertEqual(await _call("GET", "/api/admin/models/status"), 401)
            self.assertEqual(await _call("GET", "/api/admin/federated/status"), 401)
            self.assertEqual(await _call("GET", "/api/admin/performance"), 401)
            self.assertEqual(await _call("GET", "/api/kiosk/today-logs"), 401)
            self.assertEqual(await _call("POST", "/api/kiosk/process-frame", b'{"frame":"abc"}'), 401)
            self.assertEqual(await _call("POST", "/api/kiosk/verify", b'{"frames":[]}'), 401)
            self.assertEqual(await _call("POST", "/api/kiosk/session/start", b"{}"), 401)
            self.assertEqual(await _call("GET", "/uploads/avatars/test.jpg"), 401)
            self.assertEqual(await _call("GET", "/api/media/verifications/test.jpg"), 401)

        asyncio.run(_run_all())


def tearDownModule():
    shutil.rmtree(_TEST_TMP, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
