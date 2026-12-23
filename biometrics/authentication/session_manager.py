"""Server-controlled authentication session state machine with expiry and continuity guards."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, Optional

import numpy as np

import database as db
from biometrics.config import settings
from biometrics.security import generate_token_id, validate_session_id


class AuthState(str, Enum):
    IDLE = "IDLE"
    FACE_DETECTED = "FACE_DETECTED"
    FACE_QUALITY_CHECK = "FACE_QUALITY_CHECK"
    FACE_LIVENESS_CHECK = "FACE_LIVENESS_CHECK"
    CANDIDATE_IDENTIFIED = "CANDIDATE_IDENTIFIED"
    VOICE_CAPTURE = "VOICE_CAPTURE"
    VOICE_QUALITY_CHECK = "VOICE_QUALITY_CHECK"
    VOICE_LIVENESS_CHECK = "VOICE_LIVENESS_CHECK"
    EMBEDDINGS_READY = "EMBEDDINGS_READY"
    FUSION_PENDING = "FUSION_PENDING"
    AUTHENTICATED = "AUTHENTICATED"
    REJECTED = "REJECTED"
    COOLDOWN = "COOLDOWN"
    SESSION_EXPIRED = "SESSION_EXPIRED"
    FACE_LOST = "FACE_LOST"
    MULTIPLE_FACES = "MULTIPLE_FACES"
    IDENTITY_CHANGED = "IDENTITY_CHANGED"
    RETRY_REQUIRED = "RETRY_REQUIRED"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    MODEL_INCOMPATIBLE = "MODEL_INCOMPATIBLE"
    INCOMPLETE_ENROLLMENT = "INCOMPLETE_ENROLLMENT"
    SERVICE_ERROR = "SERVICE_ERROR"


TERMINAL_STATES = {
    AuthState.AUTHENTICATED,
    AuthState.REJECTED,
    AuthState.COOLDOWN,
    AuthState.SESSION_EXPIRED,
    AuthState.FACE_LOST,
    AuthState.MULTIPLE_FACES,
    AuthState.IDENTITY_CHANGED,
    AuthState.MODEL_UNAVAILABLE,
    AuthState.MODEL_INCOMPATIBLE,
    AuthState.INCOMPLETE_ENROLLMENT,
    AuthState.SERVICE_ERROR,
}


@dataclass
class AuthSession:
    session_id: str
    device_name: str
    auth_mode: str
    decision_policy: str
    evaluation_only: bool
    state: AuthState = AuthState.IDLE
    created_at: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=lambda: time.time() + settings.auth_session_ttl_sec)
    candidate_employee_uid: Optional[str] = None
    candidate_employee_id: Optional[str] = None
    candidate_name: Optional[str] = None
    candidate_department: Optional[str] = None
    candidate_avatar: Optional[str] = None
    face_quality_passed: Optional[bool] = None
    face_liveness_passed: Optional[bool] = None
    face_liveness_score: Optional[float] = None
    native_face_similarity: Optional[float] = None
    probe_insightface_emb: Optional[np.ndarray] = None
    probe_facenet_emb: Optional[np.ndarray] = None
    probe_frame_bgr: Optional[np.ndarray] = None
    voice_quality_passed: Optional[bool] = None
    voice_liveness_passed: Optional[bool] = None
    voice_liveness_score: Optional[float] = None
    native_voice_similarity: Optional[float] = None
    probe_voice_emb: Optional[np.ndarray] = None
    voice_preproc_profile: Optional[str] = None
    projected_face_similarity: Optional[float] = None
    projected_voice_similarity: Optional[float] = None
    calibrated_face_score: Optional[float] = None
    calibrated_voice_score: Optional[float] = None
    fused_score: Optional[float] = None
    applied_threshold: Optional[float] = None
    model_version: Optional[str] = None
    final_decision: Optional[str] = None
    failure_reason: Optional[str] = None
    voice_attempts: int = 0
    attendance_result: Optional[Dict[str, Any]] = None

    def is_expired(self) -> bool:
        return time.time() > self.expires_at

    def to_public_dict(self, *, include_admin_diagnostics: bool = False) -> Dict[str, Any]:
        """Serialize session state WITHOUT ever exposing raw biometric embeddings."""
        data: Dict[str, Any] = {
            "session_id": self.session_id,
            "device_name": self.device_name,
            "auth_mode": self.auth_mode,
            "state": self.state.value,
            "evaluation_only": self.evaluation_only,
            "candidate_employee_id": self.candidate_employee_id,
            "candidate_name": self.candidate_name,
            "candidate_department": self.candidate_department,
            "candidate_avatar": self.candidate_avatar,
            "voice_attempts": self.voice_attempts,
            "final_decision": self.final_decision,
            "failure_reason": self.failure_reason,
            "attendance": self.attendance_result,
        }
        if include_admin_diagnostics:
            data["diagnostics"] = {
                "face_quality_passed": self.face_quality_passed,
                "face_liveness_passed": self.face_liveness_passed,
                "face_liveness_score": self.face_liveness_score,
                "native_face_similarity": self.native_face_similarity,
                "voice_quality_passed": self.voice_quality_passed,
                "voice_liveness_passed": self.voice_liveness_passed,
                "voice_liveness_score": self.voice_liveness_score,
                "native_voice_similarity": self.native_voice_similarity,
                "voice_preproc_profile": self.voice_preproc_profile,
                "projected_face_similarity": self.projected_face_similarity,
                "projected_voice_similarity": self.projected_voice_similarity,
                "calibrated_face_score": self.calibrated_face_score,
                "calibrated_voice_score": self.calibrated_voice_score,
                "fused_score": self.fused_score,
                "applied_threshold": self.applied_threshold,
                "model_version": self.model_version,
                "decision_policy": self.decision_policy,
            }
        return data


class SessionManager:
    def __init__(self, ttl_sec: int = settings.auth_session_ttl_sec) -> None:
        self.ttl_sec = ttl_sec
        self._lock = threading.Lock()
        self._sessions: Dict[str, AuthSession] = {}

    def create(
        self,
        *,
        device_name: str,
        auth_mode: str,
        decision_policy: str,
        evaluation_only: bool,
    ) -> AuthSession:
        sid = generate_token_id("auth")
        now = time.time()
        sess = AuthSession(
            session_id=sid,
            device_name=device_name,
            auth_mode=auth_mode,
            decision_policy=decision_policy,
            evaluation_only=evaluation_only,
            created_at=now,
            expires_at=now + self.ttl_sec,
        )
        expires_iso = (datetime.now() + timedelta(seconds=self.ttl_sec)).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            self._prune_expired_locked()
            self._sessions[sid] = sess
        with db.get_db_connection() as conn:
            conn.execute(
                """
                INSERT INTO auth_sessions (
                    session_id, device_name, auth_mode, state, decision_policy,
                    evaluation_only, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (sid, device_name, auth_mode, sess.state.value, decision_policy, 1 if evaluation_only else 0, expires_iso),
            )
            conn.commit()
        return sess

    def get(self, session_id: str) -> Optional[AuthSession]:
        try:
            sid = validate_session_id(session_id)
        except ValueError:
            return None
        with self._lock:
            sess = self._sessions.get(sid)
            if sess and sess.is_expired() and sess.state not in TERMINAL_STATES:
                sess.state = AuthState.SESSION_EXPIRED
                sess.final_decision = "SESSION_EXPIRED"
                sess.failure_reason = "session_expired"
                self._persist_locked(sess)
            return sess

    def persist(self, sess: AuthSession) -> None:
        with self._lock:
            self._persist_locked(sess)

    def _persist_locked(self, sess: AuthSession) -> None:
        with db.get_db_connection() as conn:
            conn.execute(
                """
                UPDATE auth_sessions SET
                    state = ?, candidate_employee_uid = ?, candidate_employee_id = ?, candidate_name = ?,
                    face_quality_passed = ?, face_liveness_passed = ?, face_liveness_score = ?, native_face_similarity = ?,
                    voice_quality_passed = ?, voice_liveness_passed = ?, voice_liveness_score = ?, native_voice_similarity = ?,
                    projected_face_similarity = ?, projected_voice_similarity = ?,
                    calibrated_face_score = ?, calibrated_voice_score = ?, fused_score = ?,
                    applied_threshold = ?, model_version = ?, decision_policy = ?,
                    final_decision = ?, failure_reason = ?, voice_attempts = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE session_id = ?
                """,
                (
                    sess.state.value,
                    sess.candidate_employee_uid,
                    sess.candidate_employee_id,
                    sess.candidate_name,
                    int(sess.face_quality_passed) if sess.face_quality_passed is not None else None,
                    int(sess.face_liveness_passed) if sess.face_liveness_passed is not None else None,
                    sess.face_liveness_score,
                    sess.native_face_similarity,
                    int(sess.voice_quality_passed) if sess.voice_quality_passed is not None else None,
                    int(sess.voice_liveness_passed) if sess.voice_liveness_passed is not None else None,
                    sess.voice_liveness_score,
                    sess.native_voice_similarity,
                    sess.projected_face_similarity,
                    sess.projected_voice_similarity,
                    sess.calibrated_face_score,
                    sess.calibrated_voice_score,
                    sess.fused_score,
                    sess.applied_threshold,
                    sess.model_version,
                    sess.decision_policy,
                    sess.final_decision,
                    sess.failure_reason,
                    sess.voice_attempts,
                    sess.session_id,
                ),
            )
            conn.commit()

    def close(self, session_id: str) -> bool:
        try:
            sid = validate_session_id(session_id)
        except ValueError:
            return False
        with self._lock:
            sess = self._sessions.pop(sid, None)
        return sess is not None

    def _prune_expired_locked(self) -> None:
        cutoff = time.time() - 300  # Keep ended sessions briefly for status inspection
        drop = [sid for sid, s in self._sessions.items() if s.expires_at < cutoff]
        for sid in drop:
            self._sessions.pop(sid, None)
