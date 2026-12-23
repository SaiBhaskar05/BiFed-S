"""
ai_service.py - Backward-compatible bridge between FastAPI and unified BiFed-S runtime.
Preserves all original face scoring math verbatim via biometrics.runtime singletons.
"""
from __future__ import annotations

import base64
import uuid
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import database as db
from face_system import Config, FaceEngine, SpoofDetector, Gallery
from biometrics.attendance import AttendanceService
from biometrics.config import settings
from biometrics.embeddings import (
    ENCODER_FACENET_VGGFACE2,
    ENCODER_INSIGHTFACE_ARCFACE,
    PREPROC_FACE_FACENET_MTCNN_V1,
    PREPROC_FACE_INSIGHTFACE_SCRFD_V1,
    l2_normalize,
)
from biometrics.face.identification import FaceCandidateIdentifier
from biometrics.registry import EmployeeRegistry, TemplateRegistry
from biometrics.runtime import get_runtime
from biometrics.security import validate_employee_id, validate_image_base64_size


def get_ai_components() -> Tuple[FaceEngine, SpoofDetector, Gallery, Config]:
    rt = get_runtime()
    rt.detector.load()
    rt.anti_spoof.load()
    gallery = rt.get_legacy_gallery()
    return rt.detector._engine, rt.anti_spoof._detector, gallery, rt.cfg


def reload_settings() -> None:
    rt = get_runtime()
    rt.sync_thresholds_from_db()
    if rt._legacy_gallery is not None:
        rt._legacy_gallery.cfg = rt.cfg


def decode_image_base64(data_uri_or_base64: str) -> Optional[np.ndarray]:
    try:
        validate_image_base64_size(data_uri_or_base64, settings.image_max_upload_bytes)
        payload = data_uri_or_base64.split(",", 1)[1] if "," in data_uri_or_base64 else data_uri_or_base64
        img_bytes = base64.b64decode(payload)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None


def process_kiosk_frame(frame: np.ndarray, expected_challenge: Optional[str] = None) -> Dict[str, Any]:
    """Ultra-fast SCRFD tracking analysis without heavy spoof/gallery overhead."""
    rt = get_runtime()
    H, W = frame.shape[:2]
    obs = rt.detector.analyze(frame)

    if obs.face is None:
        return {
            "has_face": False,
            "reason": obs.reason,
            "usable": False,
            "box": None,
            "turn_ratio": 0.0,
            "is_frontal": False,
        }

    x1, y1, x2, y2 = [int(v) for v in obs.face.bbox]
    box = {
        "x": max(0, x1),
        "y": max(0, y1),
        "w": min(W, x2) - max(0, x1),
        "h": min(H, y2) - max(0, y1),
    }

    return {
        "has_face": True,
        "reason": obs.reason,
        "usable": bool(obs.usable),
        "is_frontal": bool(obs.frontal),
        "turn_ratio": round(float(obs.turn_ratio), 3),
        "box": box,
    }


def complete_kiosk_verification(frames_b64: List[str], device_name: str = "Main Kiosk") -> Dict[str, Any]:
    """Legacy face-only verification endpoint (strictly disabled in multimodal mode)."""
    s = db.get_settings()
    app_mode = s.get("app_mode", settings.app_mode).upper()
    if app_mode == "FEDERATED_MULTIMODAL":
        return {
            "success": False,
            "code": "MULTIMODAL_REQUIRED",
            "message": "Multimodal authentication is active. Use the face+voice kiosk session flow.",
        }

    rt = get_runtime()
    if not frames_b64:
        return {"success": False, "message": "No frame captured"}

    best_obs = None
    best_frame = None
    for b64 in frames_b64[-2:]:
        frame = decode_image_base64(b64)
        if frame is None:
            continue
        obs = rt.detector.analyze(frame)
        if obs.face is not None and obs.usable and obs.frontal:
            best_obs = obs
            best_frame = frame
            break

    if best_obs is None or best_obs.face is None or best_frame is None:
        return {"success": False, "message": "Please look directly at camera and hold steady."}

    spoof_score = float(rt.anti_spoof.score(best_frame, best_obs.face.bbox))
    if not rt.anti_spoof.is_live(spoof_score):
        return {
            "success": False,
            "is_spoof": True,
            "anti_spoof_score": round(spoof_score, 3),
            "message": f"Spoof Detected! (PAD: {(spoof_score * 100):.1f}%)",
        }

    # Prefer unified employee_uid-indexed TemplateRegistry; fall back to legacy NPZ gallery only if empty
    gallery_entries = TemplateRegistry.get_face_gallery_entries(ENCODER_INSIGHTFACE_ARCFACE)
    if gallery_entries:
        m = FaceCandidateIdentifier.identify_from_templates(
            best_obs.face.normed_embedding,
            gallery_entries,
            match_thresh=float(rt.cfg.match_thresh),
            margin=float(rt.cfg.margin),
        )
        if not m.accepted or not m.employee_uid:
            return {
                "success": False,
                "message": f"Access Denied ({m.reason})",
                "score": round(m.score, 3),
                "anti_spoof_score": round(spoof_score, 3),
            }
        emp = EmployeeRegistry.get_by_uid(m.employee_uid)
        emp_uid = m.employee_uid
        emp_id = emp["employee_id"] if emp else (m.employee_id or "")
        emp_name = emp["name"] if emp else m.name
        emp_dept = emp["department"] if emp else "General"
        emp_avatar = emp.get("avatar_path") if emp else None
        match_score = m.score
    else:
        gallery = rt.get_legacy_gallery()
        mg = gallery.identify(best_obs.face.normed_embedding)
        if not mg.accepted or mg.name == "Unknown":
            return {
                "success": False,
                "message": f"Access Denied ({mg.reason})",
                "score": round(mg.score, 3),
                "anti_spoof_score": round(spoof_score, 3),
            }
        emp = db.get_user_by_name(mg.name)
        emp_uid = emp.get("employee_uid") if emp else None
        emp_id = emp["employee_id"] if emp else ""
        emp_name = mg.name
        emp_dept = emp["department"] if emp else "General"
        emp_avatar = emp.get("avatar_path") if emp else None
        match_score = mg.score

    snap_path = ""
    snap_filename = f"{uuid.uuid4().hex}.jpg"
    cv2.imwrite(str(settings.verifications_dir / snap_filename), best_frame)
    snap_path = f"/api/media/verifications/{snap_filename}"

    att = AttendanceService.register(
        employee_uid=emp_uid,
        employee_id=emp_id,
        user_name=emp_name,
        department=emp_dept,
        auth_session_id=None,
        auth_mode="LEGACY_FACE",
        similarity_score=match_score,
        face_liveness_score=spoof_score,
        device_name=device_name,
        snapshot_path=snap_path,
    )

    if att.get("already_marked"):
        return {
            "success": True,
            "already_marked": True,
            "name": emp_name,
            "employee_id": emp_id,
            "department": emp_dept,
            "avatar": emp_avatar,
            "message": f"Already checked in! Cooldown: {att.get('cooldown_remaining_min', 1)}m left",
            "score": round(match_score, 3),
            "anti_spoof_score": round(spoof_score, 3),
        }

    return {
        "success": True,
        "already_marked": False,
        "name": emp_name,
        "employee_id": emp_id,
        "department": emp_dept,
        "avatar": emp_avatar,
        "time": att["time"],
        "date": att["date"],
        "status": att["status"],
        "score": round(match_score, 3),
        "anti_spoof_score": round(spoof_score, 3),
        "message": f"Welcome {emp_name}! Marked as {att['status']}",
    }


def enroll_user_embeddings(
    employee_id: str,
    name: str,
    department: str,
    email: str,
    phone: str,
    frames_b64: List[str],
) -> Dict[str, Any]:
    """Legacy single-step face enrollment updated to store templates safely by employee_uid."""
    try:
        emp_id = validate_employee_id(employee_id)
    except ValueError as e:
        return {"success": False, "message": str(e)}

    if not frames_b64:
        return {"success": False, "message": "No enrollment frames captured."}

    rt = get_runtime()
    valid_embs: List[np.ndarray] = []
    fn_embs: List[np.ndarray] = []
    scores: List[float] = []
    best_face_crop = None
    facenet_ok = rt.facenet.is_available or rt.facenet.load()

    for b64 in frames_b64:
        frame = decode_image_base64(b64)
        if frame is None:
            continue
        obs = rt.detector.analyze(frame)
        if obs.face is not None and obs.usable:
            live = float(rt.anti_spoof.score(frame, obs.face.bbox))
            scores.append(live)
            valid_embs.append(np.asarray(obs.face.normed_embedding, dtype=np.float32))
            if facenet_ok:
                try:
                    fn = rt.facenet.extract(frame)
                    if fn is not None:
                        fn_embs.append(fn.embedding)
                except Exception:
                    pass
            if best_face_crop is None:
                x1, y1, x2, y2 = [int(v) for v in obs.face.bbox]
                H, W = frame.shape[:2]
                m = int(0.2 * (y2 - y1))
                crop = frame[max(0, y1 - m):min(H, y2 + m), max(0, x1 - m):min(W, x2 + m)]
                if crop.size > 0:
                    best_face_crop = crop

    if len(valid_embs) < 2:
        return {"success": False, "message": "Not enough clear frontal frames detected. Please hold still and re-try."}

    median_score = float(np.median(scores))
    if median_score < float(rt.cfg.live_score_thresh):
        return {
            "success": False,
            "message": f"Enrollment rejected: Liveness check failed (Score: {(median_score * 100):.1f}%).",
        }

    mean_emb = l2_normalize(np.mean(valid_embs, axis=0))
    existing = db.get_user_by_emp_id(emp_id)
    exclude_uid = existing.get("employee_uid") if existing else None

    gallery_entries = TemplateRegistry.get_face_gallery_entries(ENCODER_INSIGHTFACE_ARCFACE)
    dup = FaceCandidateIdentifier.is_duplicate_face(
        mean_emb,
        gallery_entries,
        exclude_employee_uid=exclude_uid,
        match_thresh=float(rt.cfg.match_thresh),
        margin=float(rt.cfg.margin),
    )
    if dup is not None:
        return {
            "success": False,
            "message": f"Face matches existing user '{dup.name}' ({dup.employee_id}, Score: {dup.score:.2f}). Cannot register duplicate.",
        }

    emp_uid = exclude_uid or str(uuid.uuid4())
    avatar_url = ""
    if best_face_crop is not None:
        avatar_filename = f"{emp_uid}.jpg"
        cv2.imwrite(str(settings.avatars_dir / avatar_filename), best_face_crop)
        avatar_url = f"/api/media/avatars/{avatar_filename}"

    with db.get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        emp_uid = EmployeeRegistry.upsert_employee(
            employee_uid=emp_uid,
            employee_id=emp_id,
            name=name,
            department=department,
            email=email,
            phone=phone,
            avatar_path=avatar_url,
            sample_count=len(valid_embs),
            enrollment_status="FACE_CAPTURED",
            face_status="READY",
            voice_status=existing["voice_status"] if existing else "PENDING",
            federated_ready=False,
            conn=conn,
        )
        TemplateRegistry.save_templates_batch(
            employee_uid=emp_uid,
            employee_id=emp_id,
            modality="face",
            encoder_name=ENCODER_INSIGHTFACE_ARCFACE,
            encoder_version="buffalo_l",
            preprocessing_profile=PREPROC_FACE_INSIGHTFACE_SCRFD_V1,
            embedding_dim=512,
            embeddings=valid_embs,
            conn=conn,
        )
        if fn_embs:
            TemplateRegistry.save_templates_batch(
                employee_uid=emp_uid,
                employee_id=emp_id,
                modality="face",
                encoder_name=ENCODER_FACENET_VGGFACE2,
                encoder_version="facenet_pytorch_vggface2",
                preprocessing_profile=PREPROC_FACE_FACENET_MTCNN_V1,
                embedding_dim=512,
                embeddings=fn_embs,
                conn=conn,
            )
        conn.commit()

    # Keep legacy NPZ synchronized for CLI backward compatibility
    gallery = rt.get_legacy_gallery()
    gallery.remove(name)
    for e in valid_embs:
        gallery.add(name, e)
    gallery.save()

    return {
        "success": True,
        "message": f"Successfully enrolled '{name}' with {len(valid_embs)} face samples!",
        "samples": len(valid_embs),
        "facenet_samples": len(fn_embs),
        "avatar": avatar_url,
        "employee_uid": emp_uid,
    }
