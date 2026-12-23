"""Unified face-guided multimodal authentication orchestrator.

Strict rules:
  - Face identification is 1:N and side-effect-free (NEVER writes attendance).
  - Voice verification is 1:1 against the SAME candidate employee_uid.
  - Never falls back silently to face-only or voice-only inside multimodal mode.
  - Never fabricates scores when models are missing or incompatible.
"""
from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Dict, Optional

import cv2
import numpy as np

import database as db
from biometrics.attendance.attendance_service import AttendanceService
from biometrics.config import settings
from biometrics.embeddings import (
    ENCODER_ECAPA_VOXCELEB,
    ENCODER_FACENET_VGGFACE2,
    ENCODER_INSIGHTFACE_ARCFACE,
    check_template_compatibility,
)
from biometrics.face.anti_spoof import FaceAntiSpoofAdapter
from biometrics.face.detector import FaceDetectorAdapter
from biometrics.face.facenet_provider import FaceNetEmbeddingProvider
from biometrics.face.identification import FaceCandidateIdentifier
from biometrics.face.insightface_provider import InsightFaceEmbeddingProvider
from biometrics.face.quality import FaceQualityChecker
from biometrics.federated.model_manager import FederatedModelManager
from biometrics.fusion.decision_policy import AdmissionPolicyEvaluator
from biometrics.fusion.fusion_service import FusionService
from biometrics.monitoring import monitor
from biometrics.registry.employee_registry import EmployeeRegistry
from biometrics.registry.template_registry import TemplateRegistry
from biometrics.voice.pipeline import VoicePipeline
from .session_manager import AuthSession, AuthState, SessionManager, TERMINAL_STATES

log = logging.getLogger("bifeds.auth")


class AuthenticationService:
    def __init__(
        self,
        *,
        detector: FaceDetectorAdapter,
        anti_spoof: FaceAntiSpoofAdapter,
        insightface_provider: InsightFaceEmbeddingProvider,
        facenet_provider: FaceNetEmbeddingProvider,
        voice_pipeline: VoicePipeline,
        model_manager: FederatedModelManager,
        fusion_service: FusionService,
        sessions: Optional[SessionManager] = None,
    ) -> None:
        self.detector = detector
        self.anti_spoof = anti_spoof
        self.insightface = insightface_provider
        self.facenet = facenet_provider
        self.voice = voice_pipeline
        self.model_manager = model_manager
        self.fusion = fusion_service
        self.sessions = sessions or SessionManager()

    def _current_runtime_policy(self) -> tuple[str, str, bool]:
        s = db.get_settings()
        app_mode = s.get("app_mode", settings.app_mode).upper()
        policy = s.get("decision_policy", settings.decision_policy).upper()
        prod_enabled = s.get("production_admission_enabled", str(settings.production_admission_enabled)).lower() in ("1", "true", "yes")
        return app_mode, policy, not prod_enabled

    def _is_kiosk_aasist_enforced(self) -> bool:
        return db.get_settings().get("kiosk_aasist_enforced", "true").lower() in ("1", "true", "yes")

    def start_session(self, device_name: str, *, mode_override: Optional[str] = None) -> Dict[str, Any]:
        app_mode, policy, eval_only = self._current_runtime_policy()
        mode = (mode_override or app_mode).upper()
        sess = self.sessions.create(
            device_name=device_name,
            auth_mode=mode,
            decision_policy=policy,
            evaluation_only=eval_only,
        )
        return {"success": True, **sess.to_public_dict()}

    def process_face(self, session_id: str, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """Run face quality, anti-spoofing, and side-effect-free 1:N candidate ID."""
        sess = self.sessions.get(session_id)
        if not sess:
            return {"success": False, "state": AuthState.SESSION_EXPIRED.value, "message": "Session not found or expired."}
        if sess.state in TERMINAL_STATES:
            return {"success": False, "state": sess.state.value, "message": sess.failure_reason or "Session already closed."}

        sess.state = AuthState.FACE_DETECTED
        obs = self.detector.analyze(frame_bgr)
        q = FaceQualityChecker.evaluate(obs, frame_bgr.shape)
        if obs.face is None:
            if obs.reason == "multiple faces":
                sess.state = AuthState.MULTIPLE_FACES
                sess.final_decision = "REJECTED"
                sess.failure_reason = "multiple_faces"
                self.sessions.persist(sess)
                return {"success": False, "state": sess.state.value, "message": "Multiple faces detected. Only one person at a time."}
            sess.state = AuthState.FACE_LOST
            self.sessions.persist(sess)
            return {"success": False, "state": AuthState.FACE_LOST.value, "message": "No face detected. Please look at the camera."}

        if not q.usable or not q.frontal:
            sess.state = AuthState.FACE_QUALITY_CHECK
            sess.face_quality_passed = False
            self.sessions.persist(sess)
            return {"success": False, "state": sess.state.value, "message": q.reason if not q.usable else "Look straight at the camera."}

        sess.face_quality_passed = True
        sess.state = AuthState.FACE_LIVENESS_CHECK
        live_score = self.anti_spoof.score(frame_bgr, obs.face.bbox)
        sess.face_liveness_score = round(live_score, 4)
        if not self.anti_spoof.is_live(live_score):
            sess.face_liveness_passed = False
            sess.state = AuthState.REJECTED
            sess.final_decision = "REJECTED"
            sess.failure_reason = "face_spoof_detected"
            self.sessions.persist(sess)
            monitor.inc("auth_face_spoof_rejected")
            return {"success": False, "state": sess.state.value, "message": "Face liveness check failed."}
        sess.face_liveness_passed = True

        # Side-effect-free 1:N candidate identification
        if_res = self.insightface.extract_from_observation(obs)
        gallery_entries = TemplateRegistry.get_face_gallery_entries(ENCODER_INSIGHTFACE_ARCFACE)
        match = FaceCandidateIdentifier.identify_from_templates(
            if_res.embedding,
            gallery_entries,
            match_thresh=float(self.detector.cfg.match_thresh),
            margin=float(self.detector.cfg.margin),
        )
        sess.native_face_similarity = round(match.score, 4)

        if not match.accepted or not match.employee_uid:
            sess.state = AuthState.REJECTED
            sess.final_decision = "REJECTED"
            sess.failure_reason = f"face_unrecognized:{match.reason}"
            self.sessions.persist(sess)
            return {"success": False, "state": sess.state.value, "message": "Face not recognized."}

        # Check identity continuity if candidate was already bound in this session
        if sess.candidate_employee_uid and sess.candidate_employee_uid != match.employee_uid:
            sess.state = AuthState.IDENTITY_CHANGED
            sess.final_decision = "REJECTED"
            sess.failure_reason = "identity_changed_during_session"
            self.sessions.persist(sess)
            return {"success": False, "state": sess.state.value, "message": "Identity changed during verification. Restarting."}

        emp = EmployeeRegistry.get_by_uid(match.employee_uid)
        if not emp or not emp.get("is_active", 1):
            sess.state = AuthState.REJECTED
            sess.final_decision = "REJECTED"
            sess.failure_reason = "employee_inactive"
            self.sessions.persist(sess)
            return {"success": False, "state": sess.state.value, "message": "Employee account is inactive."}

        sess.candidate_employee_uid = emp["employee_uid"]
        sess.candidate_employee_id = emp["employee_id"]
        sess.candidate_name = emp["name"]
        sess.candidate_department = emp["department"]
        sess.candidate_avatar = emp.get("avatar_path")
        sess.probe_insightface_emb = if_res.embedding
        sess.probe_frame_bgr = frame_bgr.copy()

        # Check whether voice template exists when in multimodal/evaluation modes
        bio = emp.get("biometrics", {})
        if sess.auth_mode != "LEGACY_FACE" and not bio.get("has_ecapa_voice"):
            sess.state = AuthState.INCOMPLETE_ENROLLMENT
            sess.final_decision = "INCOMPLETE_ENROLLMENT"
            sess.failure_reason = "voice_reference_missing"
            self.sessions.persist(sess)
            return {
                "success": False,
                "state": sess.state.value,
                "message": "Voice enrollment is incomplete for this employee. Please contact administrator.",
                "candidate_name": sess.candidate_name,
            }

        # Pre-extract compatible FaceNet embedding ONLY if FL mode requires it and provider is available
        if sess.auth_mode in ("FEDERATED_MULTIMODAL", "EVALUATION") and self.facenet.is_available:
            try:
                fn_res = self.facenet.extract(frame_bgr)
                if fn_res is not None:
                    sess.probe_facenet_emb = fn_res.embedding
            except Exception as e:
                log.warning("FaceNet extraction during face step failed: %s", e)

        sess.state = AuthState.VOICE_CAPTURE if sess.auth_mode != "LEGACY_FACE" else AuthState.CANDIDATE_IDENTIFIED
        self.sessions.persist(sess)
        return {
            "success": True,
            "state": sess.state.value,
            "candidate_employee_id": sess.candidate_employee_id,
            "candidate_name": sess.candidate_name,
            "candidate_department": sess.candidate_department,
            "candidate_avatar": sess.candidate_avatar,
            "next_step": "VOICE_CAPTURE" if sess.auth_mode != "LEGACY_FACE" else "FINALIZE_LEGACY",
            "message": "Please speak now." if sess.auth_mode != "LEGACY_FACE" else "Face verified.",
        }

    def check_continuity_frame(self, session_id: str, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """Lightweight face continuity check run while the user speaks."""
        sess = self.sessions.get(session_id)
        if not sess:
            return {"ok": False, "state": AuthState.SESSION_EXPIRED.value}
        if sess.state in TERMINAL_STATES:
            return {"ok": False, "state": sess.state.value}

        obs = self.detector.analyze(frame_bgr)
        if obs.face is None:
            if obs.reason == "multiple faces":
                sess.state = AuthState.MULTIPLE_FACES
                sess.final_decision = "REJECTED"
                sess.failure_reason = "multiple_faces_during_voice"
                self.sessions.persist(sess)
                return {"ok": False, "state": sess.state.value, "message": "Multiple faces detected during voice capture."}
            return {"ok": True, "warning": "face_temporarily_lost", "state": sess.state.value}

        if sess.probe_insightface_emb is not None:
            sim = float(np.dot(sess.probe_insightface_emb, obs.face.normed_embedding))
            if sim < float(self.detector.cfg.consistency_min):
                sess.state = AuthState.IDENTITY_CHANGED
                sess.final_decision = "REJECTED"
                sess.failure_reason = "identity_changed_during_voice"
                self.sessions.persist(sess)
                return {"ok": False, "state": sess.state.value, "message": "Different face detected during voice capture."}
        return {"ok": True, "state": sess.state.value}

    def process_voice(self, session_id: str, raw_audio_bytes: bytes, filename: str) -> Dict[str, Any]:
        """Run 1:1 voice pipeline strictly against the session's bound candidate employee_uid."""
        sess = self.sessions.get(session_id)
        if not sess:
            return {"success": False, "state": AuthState.SESSION_EXPIRED.value, "message": "Session expired."}
        if sess.state in TERMINAL_STATES:
            return {"success": False, "state": sess.state.value, "message": sess.failure_reason or "Session closed."}
        if not sess.candidate_employee_uid:
            return {"success": False, "state": sess.state.value, "message": "Identify face before submitting voice."}

        sess.voice_attempts += 1
        sess.state = AuthState.VOICE_QUALITY_CHECK

        voice_ref = TemplateRegistry.get_representative_template(
            sess.candidate_employee_uid,
            modality="voice",
            encoder_name=ENCODER_ECAPA_VOXCELEB,
            policy=settings.template_selection_policy,
        )
        if voice_ref is None:
            sess.state = AuthState.INCOMPLETE_ENROLLMENT
            sess.final_decision = "INCOMPLETE_ENROLLMENT"
            sess.failure_reason = "voice_reference_missing"
            self.sessions.persist(sess)
            return {"success": False, "state": sess.state.value, "message": "Enrolled voice reference missing."}

        native_thresh = float(db.get_settings().get("native_voice_thresh", settings.native_voice_threshold))
        kiosk_aasist_enforced = self._is_kiosk_aasist_enforced()
        res = self.voice.run(
            raw_audio_bytes,
            filename,
            reference_embedding=voice_ref.embedding,
            require_aasist=settings.require_aasist_for_auth if kiosk_aasist_enforced else False,
            enforce_aasist=kiosk_aasist_enforced,
            skip_aasist=not kiosk_aasist_enforced,
            native_threshold=native_thresh,
        )

        sess.voice_liveness_score = round(res.bona_fide_prob, 4) if res.bona_fide_prob is not None else None
        sess.voice_preproc_profile = res.preprocessing_profile
        sess.native_voice_similarity = round(res.native_similarity, 4) if res.native_similarity is not None else None

        if res.status == "SPOOF_DETECTED":
            sess.voice_quality_passed = True
            sess.voice_liveness_passed = False
            sess.state = AuthState.REJECTED
            sess.final_decision = "REJECTED"
            sess.failure_reason = "voice_spoof_detected"
            self.sessions.persist(sess)
            monitor.inc("auth_voice_spoof_rejected")
            return {"success": False, "state": sess.state.value, "message": res.user_message or "Voice verification failed."}

        if res.status == "MODEL_UNAVAILABLE":
            sess.state = AuthState.MODEL_UNAVAILABLE
            sess.final_decision = "MODEL_UNAVAILABLE"
            sess.failure_reason = res.message
            self.sessions.persist(sess)
            return {"success": False, "state": sess.state.value, "message": res.user_message or "Voice verification is temporarily unavailable."}

        if res.status in (
            "AUDIO_QUALITY_INSUFFICIENT",
            "INVALID_AUDIO",
            "TOO_SHORT",
            "TOO_LONG",
            "LOW_VOLUME",
            "EXCESSIVE_NOISE",
            "INSUFFICIENT_SPEECH",
        ):
            sess.voice_quality_passed = False
            if sess.voice_attempts <= settings.voice_max_retries:
                sess.state = AuthState.RETRY_REQUIRED
                self.sessions.persist(sess)
                return {
                    "success": False,
                    "state": AuthState.RETRY_REQUIRED.value,
                    "message": res.user_message or "Please speak naturally and try again.",
                    "quality_status": res.quality_status,
                    "retries_remaining": settings.voice_max_retries - sess.voice_attempts + 1,
                }
            sess.state = AuthState.REJECTED
            sess.final_decision = "REJECTED"
            sess.failure_reason = f"voice_quality:{res.quality_status}"
            self.sessions.persist(sess)
            return {"success": False, "state": sess.state.value, "message": res.user_message or "Please try again."}

        if not res.ok or res.embedding is None:
            sess.state = AuthState.SERVICE_ERROR
            sess.final_decision = "SERVICE_ERROR"
            sess.failure_reason = res.message
            self.sessions.persist(sess)
            return {"success": False, "state": sess.state.value, "message": res.user_message or "Could not verify your voice."}

        sess.voice_quality_passed = True
        sess.voice_liveness_passed = (
            None if res.voice_liveness_passed is None else bool(res.voice_liveness_passed)
        )
        sess.probe_voice_emb = res.embedding
        sess.state = AuthState.EMBEDDINGS_READY
        self.sessions.persist(sess)
        return {
            "success": True,
            "state": sess.state.value,
            "message": "Voice sample validated. Ready to finalize.",
            "voice_pipeline_status": res.status,
        }

    def finalize(self, session_id: str) -> Dict[str, Any]:
        """Execute FL projection + exact fusion + admission policy + idempotent attendance."""
        sess = self.sessions.get(session_id)
        if not sess:
            return {"success": False, "state": AuthState.SESSION_EXPIRED.value, "message": "Session expired."}
        if sess.state in TERMINAL_STATES:
            return {"success": sess.state in (AuthState.AUTHENTICATED, AuthState.COOLDOWN), **sess.to_public_dict()}
        if not sess.candidate_employee_uid or not sess.candidate_employee_id:
            return {"success": False, "state": AuthState.REJECTED.value, "message": "No candidate bound to session."}

        # Explicit legacy face-only path (strictly isolated from multimodal mode)
        if sess.auth_mode == "LEGACY_FACE":
            if not (sess.face_quality_passed and sess.face_liveness_passed and sess.native_face_similarity is not None):
                sess.state = AuthState.REJECTED
                sess.final_decision = "REJECTED"
                sess.failure_reason = "legacy_face_incomplete"
                self.sessions.persist(sess)
                return {"success": False, **sess.to_public_dict()}

            snap_rel = self._save_private_snapshot(sess)
            att = AttendanceService.register(
                employee_uid=sess.candidate_employee_uid,
                employee_id=sess.candidate_employee_id,
                user_name=sess.candidate_name or "",
                department=sess.candidate_department or "General",
                auth_session_id=sess.session_id,
                auth_mode="LEGACY_FACE",
                similarity_score=sess.native_face_similarity,
                face_liveness_score=sess.face_liveness_score or 0.0,
                device_name=sess.device_name,
                snapshot_path=snap_rel,
            )
            sess.attendance_result = att
            sess.state = AuthState.COOLDOWN if att.get("already_marked") else AuthState.AUTHENTICATED
            sess.final_decision = sess.state.value
            self.sessions.persist(sess)
            return {"success": True, **sess.to_public_dict()}

        # Multimodal path: MUST have both voice & face verified, NEVER fall back to face-only
        if sess.probe_voice_emb is None:
            sess.state = AuthState.REJECTED
            sess.final_decision = "REJECTED"
            sess.failure_reason = "voice_probe_missing"
            self.sessions.persist(sess)
            return {"success": False, **sess.to_public_dict()}

        active = self.model_manager.active_model
        if active is None:
            sess.state = AuthState.MODEL_UNAVAILABLE
            sess.final_decision = "MODEL_UNAVAILABLE"
            sess.failure_reason = "federated_model_not_installed"
            self.sessions.persist(sess)
            return {
                "success": False,
                "message": "Federated multimodal model is not installed. Native scores are available in admin diagnostics.",
                **sess.to_public_dict(include_admin_diagnostics=False),
            }

        contract = active.contract
        sess.model_version = contract.model_version

        # Fetch compatible face reference (never substitute InsightFace for FaceNet!)
        face_ref = TemplateRegistry.get_representative_template(
            sess.candidate_employee_uid,
            modality="face",
            encoder_name=contract.face_encoder_required,
            policy=contract.template_selection_policy,
        )
        voice_ref = TemplateRegistry.get_representative_template(
            sess.candidate_employee_uid,
            modality="voice",
            encoder_name=contract.voice_encoder_required,
            policy=contract.template_selection_policy,
        )
        if face_ref is None or voice_ref is None:
            sess.state = AuthState.INCOMPLETE_ENROLLMENT
            sess.final_decision = "INCOMPLETE_ENROLLMENT"
            sess.failure_reason = "compatible_reference_missing"
            self.sessions.persist(sess)
            return {"success": False, "message": "Compatible enrolled biometric templates are incomplete.", **sess.to_public_dict()}

        ok_f, msg_f = check_template_compatibility(
            face_ref.encoder_name, face_ref.encoder_version, face_ref.preprocessing_profile, face_ref.embedding_dim,
            required_encoder=contract.face_encoder_required,
            required_dim=contract.face_in_dim,
        )
        ok_v, msg_v = check_template_compatibility(
            voice_ref.encoder_name, voice_ref.encoder_version, voice_ref.preprocessing_profile, voice_ref.embedding_dim,
            required_encoder=contract.voice_encoder_required,
            required_dim=contract.voice_in_dim,
        )
        if not ok_f or not ok_v:
            sess.state = AuthState.MODEL_INCOMPATIBLE
            sess.final_decision = "MODEL_INCOMPATIBLE"
            sess.failure_reason = msg_f if not ok_f else msg_v
            self.sessions.persist(sess)
            return {"success": False, "message": sess.failure_reason, **sess.to_public_dict()}

        # Ensure live probe embedding matches required face encoder
        if contract.face_encoder_required == ENCODER_FACENET_VGGFACE2:
            if sess.probe_facenet_emb is None:
                if sess.probe_frame_bgr is not None and (self.facenet.is_available or self.facenet.load()):
                    fn_res = self.facenet.extract(sess.probe_frame_bgr)
                    if fn_res is not None:
                        sess.probe_facenet_emb = fn_res.embedding
            face_probe = sess.probe_facenet_emb
        elif contract.face_encoder_required == ENCODER_INSIGHTFACE_ARCFACE:
            face_probe = sess.probe_insightface_emb
        else:
            face_probe = None

        if face_probe is None:
            sess.state = AuthState.MODEL_UNAVAILABLE
            sess.final_decision = "MODEL_UNAVAILABLE"
            sess.failure_reason = f"live_probe_missing_for_{contract.face_encoder_required}"
            self.sessions.persist(sess)
            return {"success": False, "message": f"Required face encoder '{contract.face_encoder_required}' unavailable.", **sess.to_public_dict()}

        sess.state = AuthState.FUSION_PENDING
        fusion_res = self.fusion.verify(
            face_reference=face_ref.embedding,
            face_probe=face_probe,
            voice_reference=voice_ref.embedding,
            voice_probe=sess.probe_voice_emb,
            contract=contract,
            face_ref_cache_key=face_ref.template_id,
            voice_ref_cache_key=voice_ref.template_id,
        )
        sess.projected_face_similarity = round(fusion_res.face_cosine, 6)
        sess.projected_voice_similarity = round(fusion_res.voice_cosine, 6)
        sess.calibrated_face_score = round(fusion_res.face_normalized, 6)
        sess.calibrated_voice_score = round(fusion_res.voice_normalized, 6)
        sess.fused_score = round(fusion_res.fused_score, 6)
        sess.applied_threshold = round(fusion_res.fused_threshold, 6)

        kiosk_aasist_enforced = self._is_kiosk_aasist_enforced()
        decision = AdmissionPolicyEvaluator.evaluate(
            policy=sess.decision_policy,
            face_quality_passed=bool(sess.face_quality_passed),
            voice_quality_passed=bool(sess.voice_quality_passed),
            face_liveness_passed=bool(sess.face_liveness_passed),
            voice_liveness_passed=bool(sess.voice_liveness_passed),
            same_candidate_identity=True,
            employee_active=True,
            enrollment_complete=True,
            model_compatible=True,
            fusion_result=fusion_res,
            production_admission_enabled=not sess.evaluation_only,
            enforce_voice_liveness=kiosk_aasist_enforced,
            strict_face_min_cosine=settings.strict_face_min_cosine,
            strict_voice_min_cosine=settings.strict_voice_min_cosine,
        )

        if not decision.authenticated:
            sess.state = AuthState.REJECTED
            sess.final_decision = "REJECTED"
            sess.failure_reason = decision.reason
            self.sessions.persist(sess)
            monitor.inc("auth_multimodal_rejected")
            return {"success": False, "message": "Authentication unsuccessful.", **sess.to_public_dict()}

        if decision.evaluation_only:
            sess.state = AuthState.AUTHENTICATED
            sess.final_decision = "AUTHENTICATED_EVALUATION_ONLY"
            sess.failure_reason = None
            self.sessions.persist(sess)
            return {
                "success": True,
                "message": "Evaluation verification passed (production attendance admission disabled).",
                **sess.to_public_dict(),
            }

        snap_rel = self._save_private_snapshot(sess)
        att = AttendanceService.register(
            employee_uid=sess.candidate_employee_uid,
            employee_id=sess.candidate_employee_id,
            user_name=sess.candidate_name or "",
            department=sess.candidate_department or "General",
            auth_session_id=sess.session_id,
            auth_mode=sess.auth_mode,
            similarity_score=fusion_res.face_cosine,
            face_liveness_score=sess.face_liveness_score or 0.0,
            device_name=sess.device_name,
            snapshot_path=snap_rel,
            model_version=contract.model_version,
            voice_similarity=fusion_res.voice_cosine,
            fused_score=fusion_res.fused_score,
            voice_liveness_score=sess.voice_liveness_score,
            decision_policy=decision.policy if kiosk_aasist_enforced else f"{decision.policy}:AASIST_OFF",
        )
        sess.attendance_result = att
        sess.state = AuthState.COOLDOWN if att.get("already_marked") else AuthState.AUTHENTICATED
        sess.final_decision = sess.state.value
        self.sessions.persist(sess)
        monitor.inc("auth_multimodal_accepted")
        return {"success": True, "message": "Attendance marked." if att.get("recorded") else "Already checked in.", **sess.to_public_dict()}

    def _save_private_snapshot(self, sess: AuthSession) -> str:
        """Save verification snapshot under private_media using opaque UUID filename (no names!)."""
        if sess.probe_frame_bgr is None:
            return ""
        filename = f"{uuid.uuid4().hex}.jpg"
        path = settings.verifications_dir / filename
        cv2.imwrite(str(path), sess.probe_frame_bgr)
        return f"/api/media/verifications/{filename}"
