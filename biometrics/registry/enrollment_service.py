"""Guided, atomic multimodal employee enrollment service.

Supports session-scoped step-by-step registration:
  start_session -> submit_face -> submit_voice (retryable independently) -> complete_session
Keeps raw face/voice embeddings strictly inside server memory & SQLite BLOBs.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

import database as db
from biometrics.config import settings
from biometrics.embeddings import (
    ENCODER_ECAPA_VOXCELEB,
    ENCODER_FACENET_VGGFACE2,
    ENCODER_INSIGHTFACE_ARCFACE,
    PREPROC_FACE_FACENET_MTCNN_V1,
    PREPROC_FACE_INSIGHTFACE_SCRFD_V1,
    l2_normalize,
)
from biometrics.face.anti_spoof import FaceAntiSpoofAdapter
from biometrics.face.detector import FaceDetectorAdapter
from biometrics.face.facenet_provider import FaceNetEmbeddingProvider
from biometrics.face.identification import FaceCandidateIdentifier
from biometrics.face.insightface_provider import InsightFaceEmbeddingProvider
from biometrics.face.quality import FaceQualityChecker
from biometrics.security import generate_token_id, validate_employee_id, validate_session_id
from biometrics.voice.pipeline import VoicePipeline
from .employee_registry import EmployeeRegistry
from .template_registry import TemplateRegistry


@dataclass
class _ActiveEnrollBuffer:
    session_id: str
    employee_uid: str
    employee_id: str
    full_name: str
    department: str
    email: str
    phone: str
    designation: str
    allow_reenroll: bool
    created_by: str
    created_at: float
    expires_at: float
    insightface_embs: List[np.ndarray] = field(default_factory=list)
    insightface_quality: List[Dict[str, Any]] = field(default_factory=list)
    facenet_embs: List[np.ndarray] = field(default_factory=list)
    facenet_quality: List[Dict[str, Any]] = field(default_factory=list)
    voice_embs: List[np.ndarray] = field(default_factory=list)
    voice_quality: List[Dict[str, Any]] = field(default_factory=list)
    voice_preproc_profile: str = ""
    face_liveness_scores: List[float] = field(default_factory=list)
    voice_liveness_passed: bool = False
    avatar_crop_bgr: Optional[np.ndarray] = None
    status: str = "PENDING"
    face_captured: bool = False
    voice_captured: bool = False


class EnrollmentService:
    """Coordinates unified face + voice enrollment under authenticated admin sessions."""

    def __init__(
        self,
        *,
        detector: FaceDetectorAdapter,
        anti_spoof: FaceAntiSpoofAdapter,
        insightface_provider: InsightFaceEmbeddingProvider,
        facenet_provider: FaceNetEmbeddingProvider,
        voice_pipeline: VoicePipeline,
    ) -> None:
        self.detector = detector
        self.anti_spoof = anti_spoof
        self.insightface = insightface_provider
        self.facenet = facenet_provider
        self.voice = voice_pipeline
        self._lock = threading.Lock()
        self._sessions: Dict[str, _ActiveEnrollBuffer] = {}

    def _cleanup_expired(self) -> None:
        now = time.time()
        expired = [sid for sid, buf in self._sessions.items() if now > buf.expires_at]
        for sid in expired:
            self._sessions.pop(sid, None)
            with db.get_db_connection() as conn:
                conn.execute(
                    "UPDATE enrollment_sessions SET status = 'FAILED', updated_at = CURRENT_TIMESTAMP WHERE session_id = ? AND status NOT IN ('ACTIVE', 'BIOMETRICS_READY')",
                    (sid,),
                )
                conn.commit()

    def start_session(
        self,
        *,
        employee_id: str,
        full_name: str,
        department: str,
        email: str = "",
        phone: str = "",
        designation: str = "",
        created_by: str = "admin",
        allow_reenroll: bool = False,
    ) -> Dict[str, Any]:
        emp_id = validate_employee_id(employee_id)
        name = (full_name or "").strip()
        dept = (department or "").strip()
        if not name or not dept:
            return {"success": False, "message": "Full name and department are required."}

        existing = db.get_user_by_emp_id(emp_id)
        if existing and not allow_reenroll:
            return {
                "success": False,
                "code": "DUPLICATE_EMPLOYEE_ID",
                "message": f"Employee ID '{emp_id}' already exists. Use re-enrollment to update biometric templates.",
            }

        emp_uid = existing["employee_uid"] if (existing and existing.get("employee_uid")) else str(uuid.uuid4())
        session_id = generate_token_id("enr")
        now = time.time()
        expires_at = now + settings.enroll_session_ttl_sec
        expires_iso = (datetime.now() + timedelta(seconds=settings.enroll_session_ttl_sec)).strftime("%Y-%m-%d %H:%M:%S")

        buf = _ActiveEnrollBuffer(
            session_id=session_id,
            employee_uid=emp_uid,
            employee_id=emp_id,
            full_name=name,
            department=dept,
            email=(email or "").strip(),
            phone=(phone or "").strip(),
            designation=(designation or "").strip(),
            allow_reenroll=allow_reenroll,
            created_by=created_by,
            created_at=now,
            expires_at=expires_at,
        )

        with self._lock:
            self._cleanup_expired()
            self._sessions[session_id] = buf

        with db.get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO enrollment_sessions (
                    session_id, employee_uid, employee_id, full_name, department,
                    email, phone, designation, status, created_by, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?)
                """,
                (session_id, emp_uid, emp_id, name, dept, buf.email, buf.phone, buf.designation, created_by, expires_iso),
            )
            conn.commit()

        return {
            "success": True,
            "session_id": session_id,
            "employee_uid": emp_uid,
            "employee_id": emp_id,
            "status": "PENDING",
            "targets": {
                "face_samples": settings.enroll_face_target_samples,
                "voice_samples": settings.enroll_voice_target_samples,
            },
            "facenet_available": self.facenet.is_available,
            "voice_status": self.voice.get_status(),
            "expires_at": expires_iso,
        }

    def _get_buffer(self, session_id: str) -> _ActiveEnrollBuffer:
        sid = validate_session_id(session_id)
        with self._lock:
            self._cleanup_expired()
            buf = self._sessions.get(sid)
        if not buf:
            raise KeyError("Enrollment session not found or expired.")
        return buf

    def process_face_frames(self, session_id: str, frames_bgr: List[np.ndarray]) -> Dict[str, Any]:
        """Validate face quality, liveness, consistency, duplicate check, and dual embeddings."""
        try:
            buf = self._get_buffer(session_id)
        except (KeyError, ValueError) as e:
            return {"success": False, "message": str(e)}

        if not frames_bgr:
            return {"success": False, "message": "No face frames submitted."}

        if_embs: List[np.ndarray] = []
        if_meta: List[Dict[str, Any]] = []
        fn_embs: List[np.ndarray] = []
        fn_meta: List[Dict[str, Any]] = []
        live_scores: List[float] = []
        avatar_crop: Optional[np.ndarray] = None
        skipped_dup = 0
        skipped_quality = 0
        facenet_attempted = False
        facenet_error: Optional[str] = None

        # Pre-check if FaceNet provider can load (optional if package missing)
        facenet_ready = self.facenet.is_available or self.facenet.load()
        if not facenet_ready:
            facenet_error = self.facenet.load_error

        for idx, frame in enumerate(frames_bgr):
            if frame is None or frame.size == 0:
                continue
            obs = self.detector.analyze(frame)
            q = FaceQualityChecker.evaluate(obs, frame.shape)
            if not q.usable or not q.frontal or obs.face is None:
                skipped_quality += 1
                continue

            if_res = self.insightface.extract_from_observation(obs)
            # Filter near-identical consecutive frames when enough samples exist
            if not FaceQualityChecker.is_diverse_sample(
                if_res.embedding, if_embs, settings.enroll_face_diversity_max_sim
            ):
                skipped_dup += 1
                continue

            live_score = self.anti_spoof.score(frame, obs.face.bbox)
            live_scores.append(live_score)
            if_embs.append(if_res.embedding)
            if_meta.append({
                "frame_index": idx,
                "liveness_score": round(live_score, 4),
                "turn_ratio": round(q.turn_ratio, 4),
                "det_score": round(float(obs.face.det_score), 4),
            })

            if avatar_crop is None:
                x1, y1, x2, y2 = [int(v) for v in obs.face.bbox]
                H, W = frame.shape[:2]
                m = int(0.2 * (y2 - y1))
                crop = frame[max(0, y1 - m):min(H, y2 + m), max(0, x1 - m):min(W, x2 + m)]
                if crop.size > 0:
                    avatar_crop = crop.copy()

            if facenet_ready:
                facenet_attempted = True
                try:
                    fn_res = self.facenet.extract(frame)
                    if fn_res is not None:
                        fn_embs.append(fn_res.embedding)
                        fn_meta.append({"frame_index": idx, "aligned": "mtcnn_160_m20"})
                except Exception as e:
                    facenet_error = str(e)

            if len(if_embs) >= settings.enroll_face_target_samples:
                break

        if len(if_embs) < settings.enroll_face_min_samples:
            return {
                "success": False,
                "message": (
                    f"Only {len(if_embs)} distinct clear frontal frames accepted "
                    f"(minimum {settings.enroll_face_min_samples}). Adjust lighting/angle and retry."
                ),
                "accepted_face_samples": len(if_embs),
                "skipped_duplicates": skipped_dup,
                "skipped_quality": skipped_quality,
            }

        # Exact passive liveness gate from original face_system.py / ai_service.py
        median_live = float(np.median(live_scores))
        if median_live < float(self.anti_spoof.cfg.live_score_thresh):
            return {
                "success": False,
                "code": "FACE_SPOOF_DETECTED",
                "message": f"Face liveness check failed (median PAD={median_live*100:.1f}%).",
                "face_liveness_score": round(median_live, 4),
            }

        # Cross-frame identity consistency check
        mean_emb = l2_normalize(np.mean(if_embs, axis=0))
        min_cons = float(min(np.dot(e, mean_emb) for e in if_embs))
        if min_cons < float(self.detector.cfg.consistency_min):
            return {
                "success": False,
                "code": "FACE_INCONSISTENT",
                "message": "Multiple or inconsistent faces detected across enrollment frames.",
            }

        # Cross-person duplicate face check (keyed by employee_uid)
        gallery = TemplateRegistry.get_face_gallery_entries(ENCODER_INSIGHTFACE_ARCFACE)
        dup = FaceCandidateIdentifier.is_duplicate_face(
            mean_emb,
            gallery,
            exclude_employee_uid=buf.employee_uid if buf.allow_reenroll else None,
            match_thresh=float(self.detector.cfg.match_thresh),
            margin=float(self.detector.cfg.margin),
        )
        if dup is not None:
            return {
                "success": False,
                "code": "DUPLICATE_FACE",
                "message": f"Face matches existing employee '{dup.name}' ({dup.employee_id}, score={dup.score:.2f}).",
            }

        with self._lock:
            buf.insightface_embs = if_embs
            buf.insightface_quality = if_meta
            buf.facenet_embs = fn_embs
            buf.facenet_quality = fn_meta
            buf.face_liveness_scores = live_scores
            buf.avatar_crop_bgr = avatar_crop
            buf.face_captured = True
            buf.status = "BIOMETRICS_READY" if buf.voice_captured else "FACE_CAPTURED"

        self._sync_session_row(buf)
        return {
            "success": True,
            "session_id": buf.session_id,
            "status": buf.status,
            "insightface_samples": len(if_embs),
            "facenet_samples": len(fn_embs),
            "facenet_available": facenet_ready,
            "facenet_note": None if fn_embs else (facenet_error or "FaceNet samples not extracted."),
            "face_liveness_passed": True,
            "face_liveness_score": round(median_live, 4),
            "min_consistency": round(min_cons, 4),
            "skipped_duplicates": skipped_dup,
            "skipped_quality": skipped_quality,
        }

    def add_voice_sample(
        self,
        session_id: str,
        raw_audio_bytes: bytes,
        filename: str,
        *,
        sample_slot: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Process one independent voice recording; preserves successful face capture on retry."""
        try:
            buf = self._get_buffer(session_id)
        except (KeyError, ValueError) as e:
            return {"success": False, "message": str(e)}

        if len(buf.voice_embs) >= settings.enroll_voice_target_samples and sample_slot is None:
            return {
                "success": True,
                "message": "Target number of voice samples already captured.",
                "voice_samples": len(buf.voice_embs),
                "target_voice_samples": settings.enroll_voice_target_samples,
            }

        aasist_enforced = db.get_settings().get("aasist_enforced", "true").lower() in ("1", "true", "yes")
        res = self.voice.run(
            raw_audio_bytes,
            filename,
            reference_embedding=None,
            require_aasist=settings.require_aasist_for_auth if aasist_enforced else False,
            enforce_aasist=aasist_enforced,
        )
        if not res.ok or res.embedding is None:
            return {
                "success": False,
                "code": res.status,
                "message": res.message,
                "voice_pipeline": res.to_public_dict(),
                "voice_samples": len(buf.voice_embs),
                "target_voice_samples": settings.enroll_voice_target_samples,
            }

        # Check consistency against earlier recordings in the SAME enrollment session
        if buf.voice_embs:
            sims = [float(np.dot(prev, res.embedding)) for prev in buf.voice_embs]
            # Very conservative sanity guard against swapping speakers mid-enrollment
            if max(sims) < 0.25:
                return {
                    "success": False,
                    "code": "VOICE_SPEAKER_MISMATCH",
                    "message": (
                        f"Voice recording does not match earlier sample(s) in this session "
                        f"(max cosine={max(sims):.2f}). Please ensure the same person speaks."
                    ),
                    "voice_samples": len(buf.voice_embs),
                    "target_voice_samples": settings.enroll_voice_target_samples,
                }

        q_meta = {
            "duration_sec": res.standardization.duration_seconds if res.standardization else None,
            "vad_speech_sec": round(res.vad_speech_duration_sec, 3) if res.vad_speech_duration_sec is not None else None,
            "bona_fide_prob": round(res.bona_fide_prob, 4) if res.bona_fide_prob is not None else None,
            "df_enhanced": res.df_enhanced,
            "preprocessing_profile": res.preprocessing_profile,
        }

        with self._lock:
            buf.voice_embs.append(res.embedding)
            buf.voice_quality.append(q_meta)
            buf.voice_preproc_profile = res.preprocessing_profile
            buf.voice_liveness_passed = bool(res.voice_liveness_passed)
            if len(buf.voice_embs) >= settings.enroll_voice_target_samples:
                buf.voice_captured = True
            buf.status = (
                "BIOMETRICS_READY"
                if (buf.face_captured and buf.voice_captured)
                else ("VOICE_CAPTURED" if buf.voice_captured else buf.status)
            )

        self._sync_session_row(buf)
        return {
            "success": True,
            "session_id": buf.session_id,
            "status": buf.status,
            "voice_samples": len(buf.voice_embs),
            "target_voice_samples": settings.enroll_voice_target_samples,
            "voice_captured": buf.voice_captured,
            "voice_pipeline": res.to_public_dict(),
        }

    def complete_session(self, session_id: str, *, allow_face_only: bool = False) -> Dict[str, Any]:
        """Atomically persist employee profile + all validated embeddings into SQLite."""
        try:
            buf = self._get_buffer(session_id)
        except (KeyError, ValueError) as e:
            return {"success": False, "message": str(e)}

        if not buf.face_captured or len(buf.insightface_embs) < settings.enroll_face_min_samples:
            return {"success": False, "message": "Face enrollment is incomplete."}
        if not allow_face_only and not buf.voice_captured:
            return {
                "success": False,
                "code": "VOICE_INCOMPLETE",
                "message": (
                    f"Voice enrollment incomplete ({len(buf.voice_embs)}/{settings.enroll_voice_target_samples} samples). "
                    "Capture remaining voice recordings or explicitly complete face-only legacy enrollment."
                ),
            }

        # Save avatar strictly under private_media/avatars keyed by immutable employee_uid (no names!)
        avatar_url = ""
        if buf.avatar_crop_bgr is not None:
            avatar_filename = f"{buf.employee_uid}.jpg"
            avatar_path = settings.avatars_dir / avatar_filename
            cv2.imwrite(str(avatar_path), buf.avatar_crop_bgr)
            avatar_url = f"/api/media/avatars/{avatar_filename}"

        has_voice = len(buf.voice_embs) > 0
        has_facenet = len(buf.facenet_embs) > 0
        face_status = "READY"
        voice_status = "READY" if buf.voice_captured else ("PARTIAL" if has_voice else "PENDING")
        enroll_status = "ACTIVE" if (buf.face_captured and buf.voice_captured) else "FACE_CAPTURED"
        fed_ready = bool(has_facenet and buf.voice_captured)

        # Atomic SQLite transaction for employee + all template sets
        with db.get_db_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                EmployeeRegistry.upsert_employee(
                    employee_uid=buf.employee_uid,
                    employee_id=buf.employee_id,
                    name=buf.full_name,
                    department=buf.department,
                    email=buf.email,
                    phone=buf.phone,
                    designation=buf.designation,
                    avatar_path=avatar_url,
                    sample_count=len(buf.insightface_embs),
                    enrollment_status=enroll_status,
                    face_status=face_status,
                    voice_status=voice_status,
                    federated_ready=fed_ready,
                    conn=conn,
                )

                TemplateRegistry.save_templates_batch(
                    employee_uid=buf.employee_uid,
                    employee_id=buf.employee_id,
                    modality="face",
                    encoder_name=ENCODER_INSIGHTFACE_ARCFACE,
                    encoder_version="buffalo_l",
                    preprocessing_profile=PREPROC_FACE_INSIGHTFACE_SCRFD_V1,
                    embedding_dim=512,
                    embeddings=buf.insightface_embs,
                    quality_metadata=buf.insightface_quality,
                    enrollment_session_id=buf.session_id,
                    conn=conn,
                )

                if has_facenet:
                    TemplateRegistry.save_templates_batch(
                        employee_uid=buf.employee_uid,
                        employee_id=buf.employee_id,
                        modality="face",
                        encoder_name=ENCODER_FACENET_VGGFACE2,
                        encoder_version="facenet_pytorch_vggface2",
                        preprocessing_profile=PREPROC_FACE_FACENET_MTCNN_V1,
                        embedding_dim=512,
                        embeddings=buf.facenet_embs,
                        quality_metadata=buf.facenet_quality,
                        enrollment_session_id=buf.session_id,
                        conn=conn,
                    )

                if has_voice:
                    TemplateRegistry.save_templates_batch(
                        employee_uid=buf.employee_uid,
                        employee_id=buf.employee_id,
                        modality="voice",
                        encoder_name=ENCODER_ECAPA_VOXCELEB,
                        encoder_version="speechbrain_spkrec_ecapa_voxceleb",
                        preprocessing_profile=buf.voice_preproc_profile or settings.voice_preprocessing_profile,
                        embedding_dim=192,
                        embeddings=buf.voice_embs,
                        quality_metadata=buf.voice_quality,
                        enrollment_session_id=buf.session_id,
                        conn=conn,
                    )

                conn.execute(
                    """
                    UPDATE enrollment_sessions
                    SET status = ?, face_sample_count = ?, facenet_sample_count = ?,
                        voice_sample_count = ?, face_liveness_passed = 1,
                        voice_liveness_passed = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE session_id = ?
                    """,
                    (
                        enroll_status,
                        len(buf.insightface_embs),
                        len(buf.facenet_embs),
                        len(buf.voice_embs),
                        1 if buf.voice_liveness_passed else 0,
                        buf.session_id,
                    ),
                )
                conn.commit()
            except Exception as e:
                conn.rollback()
                return {"success": False, "message": f"Atomic enrollment commit failed: {e}"}

        # Clear in-memory session buffer
        with self._lock:
            self._sessions.pop(buf.session_id, None)

        return {
            "success": True,
            "employee_uid": buf.employee_uid,
            "employee_id": buf.employee_id,
            "name": buf.full_name,
            "enrollment_status": enroll_status,
            "face_status": face_status,
            "voice_status": voice_status,
            "federated_input_ready": fed_ready,
            "insightface_samples": len(buf.insightface_embs),
            "facenet_samples": len(buf.facenet_embs),
            "voice_samples": len(buf.voice_embs),
            "avatar_url": avatar_url,
            "message": f"Employee '{buf.full_name}' ({buf.employee_id}) registered with status {enroll_status}.",
        }

    def cancel_session(self, session_id: str) -> Dict[str, Any]:
        sid = validate_session_id(session_id)
        with self._lock:
            existed = self._sessions.pop(sid, None) is not None
        with db.get_db_connection() as conn:
            conn.execute(
                "UPDATE enrollment_sessions SET status = 'FAILED', updated_at = CURRENT_TIMESTAMP WHERE session_id = ?",
                (sid,),
            )
            conn.commit()
        return {"success": True, "cancelled": existed}

    def _sync_session_row(self, buf: _ActiveEnrollBuffer) -> None:
        with db.get_db_connection() as conn:
            conn.execute(
                """
                UPDATE enrollment_sessions
                SET status = ?, face_sample_count = ?, facenet_sample_count = ?,
                    voice_sample_count = ?,
                    face_liveness_passed = ?,
                    voice_liveness_passed = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE session_id = ?
                """,
                (
                    buf.status,
                    len(buf.insightface_embs),
                    len(buf.facenet_embs),
                    len(buf.voice_embs),
                    1 if buf.face_liveness_scores else 0,
                    1 if buf.voice_liveness_passed else 0,
                    buf.session_id,
                ),
            )
            conn.commit()
