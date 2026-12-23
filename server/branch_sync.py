"""Lightweight branch synchronization helper (routes Admin/Kiosk events to a branch's own SQLite DB)."""
from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np

from biometrics.embeddings import (
    ENCODER_ECAPA_VOXCELEB,
    ENCODER_FACENET_VGGFACE2,
    ENCODER_INSIGHTFACE_ARCFACE,
)
from biometrics.registry import TemplateRegistry
from server.routes import get_coordinator
from shared.encrypted_match import encrypt_probe_for_branch


def _post_branch(url: str, payload: Dict[str, Any], token: str, timeout: float = 3.0) -> Optional[Dict[str, Any]]:
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-FL-Token": token},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def get_branch_by_id(client_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not client_id:
        return None
    for c in get_coordinator().db.list_clients():
        if c["client_id"] == client_id:
            return c
    return None


def list_branches_summary() -> List[Dict[str, Any]]:
    return [
        {
            "client_id": c["client_id"],
            "branch_name": c["branch_name"],
            "url": c["url"],
            "status": c["status"],
        }
        for c in get_coordinator().db.list_clients()
    ]


def sync_employee_to_branch(
    client_id: Optional[str],
    *,
    employee_uid: Optional[str],
    employee_id: str,
    full_name: str,
    department: str = "General",
    email: str = "",
    phone: str = "",
    designation: str = "",
    face_status: str = "PENDING",
    voice_status: str = "PENDING",
) -> Dict[str, Any]:
    """Push employee record + their compatible local FaceNet/ECAPA vectors into the chosen branch."""
    if not client_id:
        return {"synced": False, "reason": "no_branch_selected"}
    branch = get_branch_by_id(client_id)
    if not branch:
        return {"synced": False, "reason": "branch_not_found"}

    insightface_vecs: List[List[float]] = []
    face_vecs: List[List[float]] = []
    voice_vecs: List[List[float]] = []
    if employee_uid:
        try:
            if_recs = TemplateRegistry.get_employee_templates(
                employee_uid, modality="face", encoder_name=ENCODER_INSIGHTFACE_ARCFACE, active_only=True
            )
            if if_recs:
                insightface_vecs = [np.asarray(r.embedding, dtype=np.float32).tolist() for r in if_recs]
        except Exception as exc:
            print(f"[BRANCH_SYNC] InsightFace template fetch error for {employee_id}: {exc}", flush=True)
        try:
            f_recs = TemplateRegistry.get_employee_templates(
                employee_uid, modality="face", encoder_name=ENCODER_FACENET_VGGFACE2, active_only=True
            )
            if f_recs:
                face_vecs = [np.asarray(r.embedding, dtype=np.float32).tolist() for r in f_recs]
        except Exception as exc:
            print(f"[BRANCH_SYNC] FaceNet template fetch error for {employee_id}: {exc}", flush=True)
        try:
            v_recs = TemplateRegistry.get_employee_templates(
                employee_uid, modality="voice", encoder_name=ENCODER_ECAPA_VOXCELEB, active_only=True
            )
            if v_recs:
                voice_vecs = [np.asarray(r.embedding, dtype=np.float32).tolist() for r in v_recs]
        except Exception as exc:
            print(f"[BRANCH_SYNC] Voice template fetch error for {employee_id}: {exc}", flush=True)

    token = get_coordinator().token
    res = _post_branch(
        f"{branch['url'].rstrip('/')}/api/client/sync-employee",
        {
            "employee_id": employee_id,
            "full_name": full_name,
            "department": department,
            "email": email,
            "phone": phone,
            "designation": designation,
            "face_status": face_status,
            "voice_status": voice_status,
            "insightface_vectors": insightface_vecs,
            "face_vectors": face_vecs,
            "voice_vectors": voice_vecs,
        },
        token,
        timeout=6.0,
    )
    if res and res.get("success"):
        return {
            "synced": True,
            "branch_name": branch["branch_name"],
            "client_id": client_id,
            "vectors_saved": res.get("vectors_saved", []),
            "auto_update_triggered": bool(res.get("auto_update_triggered")),
        }
    return {"synced": False, "branch_name": branch["branch_name"], "reason": "branch_offline"}


def check_employee_in_branch(client_id: str, employee_id: str) -> bool:
    """Check whether employee_id is registered strictly inside client_id's own local DB."""
    branch = get_branch_by_id(client_id)
    if not branch or branch.get("status") != "online":
        return False
    token = get_coordinator().token
    try:
        req = urllib.request.Request(
            f"{branch['url'].rstrip('/')}/api/client/local/has-employee/{employee_id}",
            headers={"X-FL-Token": token},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=2.5) as r:
            d = json.loads(r.read().decode("utf-8"))
            return bool(d.get("exists"))
    except Exception:
        return False


def encrypted_peer_face_match(
    requester_client_id: str,
    probe_embedding: np.ndarray,
    *,
    include_self: bool = False,
    threshold: float = 0.45,
    margin: float = 0.08,
) -> Dict[str, Any]:
    """Seal probe with each target branch's X25519 public key and match strictly locally there."""
    token = get_coordinator().token
    clients = get_coordinator().db.list_clients()
    # Local-first ordering if include_self=True
    ordered = sorted(clients, key=lambda c: 0 if c["client_id"] == requester_client_id else 1)
    checked_peers: List[str] = []
    best_match: Optional[Dict[str, Any]] = None

    for c in ordered:
        cid = c["client_id"]
        if cid == requester_client_id and not include_self:
            continue
        if c.get("status") != "online":
            continue
        pub_b64 = c.get("meta", {}).get("match_pub_key_b64")
        if not pub_b64:
            continue
        try:
            env = encrypt_probe_for_branch(
                probe_embedding,
                pub_b64,
                modality="face",
                encoder_name=ENCODER_INSIGHTFACE_ARCFACE,
                requester_client_id=requester_client_id,
            )
        except Exception:
            continue
        checked_peers.append(cid)
        res = _post_branch(
            f"{c['url'].rstrip('/')}/api/client/match/encrypted-face",
            {"envelope": env, "threshold": threshold, "margin": margin},
            token,
            timeout=3.5,
        )
        if res and res.get("matched"):
            res["is_local"] = (cid == requester_client_id)
            res["checked_branches"] = checked_peers
            if res["is_local"]:
                return res
            if best_match is None or float(res.get("similarity", 0)) > float(best_match.get("similarity", 0)):
                best_match = res

    if best_match:
        best_match["checked_branches"] = checked_peers
        return best_match
    return {"matched": False, "checked_branches": checked_peers}


def encrypted_peer_voice_verify(
    requester_client_id: str,
    home_client_id: str,
    employee_id: str,
    voice_probe: np.ndarray,
    *,
    threshold: float = 0.65,
) -> Dict[str, Any]:
    """Seal 1:1 voice probe directly to home branch's X25519 key for local verification."""
    branch = get_branch_by_id(home_client_id)
    if not branch or branch.get("status") != "online":
        return {"matched": False, "reason": "home_branch_offline"}
    pub_b64 = branch.get("meta", {}).get("match_pub_key_b64")
    if not pub_b64:
        return {"matched": False, "reason": "home_branch_missing_key"}
    env = encrypt_probe_for_branch(
        voice_probe,
        pub_b64,
        modality="voice",
        encoder_name=ENCODER_ECAPA_VOXCELEB,
        requester_client_id=requester_client_id,
    )
    res = _post_branch(
        f"{branch['url'].rstrip('/')}/api/client/match/encrypted-voice",
        {"employee_id": employee_id, "envelope": env, "threshold": threshold},
        get_coordinator().token,
        timeout=3.5,
    )
    return res or {"matched": False, "reason": "home_branch_unreachable"}


def encrypted_peer_fusion_verify(
    requester_client_id: str,
    home_client_id: str,
    employee_id: str,
    facenet_probe: np.ndarray,
    voice_probe: np.ndarray,
    *,
    native_voice_threshold: float = 0.65,
) -> Dict[str, Any]:
    """Seal BOTH FaceNet (512-d) and ECAPA (192-d) probes to the home branch for federated fusion verification."""
    branch = get_branch_by_id(home_client_id)
    if not branch or branch.get("status") != "online":
        return {"matched": False, "error": "home_branch_offline", "reason": "Home branch is offline."}
    pub_b64 = branch.get("meta", {}).get("match_pub_key_b64")
    if not pub_b64:
        return {"matched": False, "error": "home_branch_missing_key", "reason": "Home branch encryption key missing."}
    face_env = encrypt_probe_for_branch(
        facenet_probe,
        pub_b64,
        modality="face",
        encoder_name=ENCODER_FACENET_VGGFACE2,
        requester_client_id=requester_client_id,
    )
    voice_env = encrypt_probe_for_branch(
        voice_probe,
        pub_b64,
        modality="voice",
        encoder_name=ENCODER_ECAPA_VOXCELEB,
        requester_client_id=requester_client_id,
    )
    res = _post_branch(
        f"{branch['url'].rstrip('/')}/api/client/match/encrypted-fusion",
        {
            "employee_id": employee_id,
            "face_envelope": face_env,
            "voice_envelope": voice_env,
            "native_voice_threshold": native_voice_threshold,
        },
        get_coordinator().token,
        timeout=5.0,
    )
    return res or {"matched": False, "error": "home_branch_unreachable", "reason": "Could not reach home branch."}


def create_admin_branch_sso_url(client_id: str, username: str = "admin", full_name: str = "System Administrator") -> Optional[str]:
    """Generate a 60s signed SSO link so an authenticated Central Admin opens any branch seamlessly."""
    import base64, hashlib, hmac, time
    branch = get_branch_by_id(client_id)
    if not branch:
        return None
    token = get_coordinator().token
    payload = json.dumps({"u": username, "n": full_name, "r": "admin", "exp": int(time.time()) + 60}).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload).decode("ascii")
    sig = hmac.new(token.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{branch['url'].rstrip('/')}/sso?t={b64}.{sig}"


def verify_branch_manager_login(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Allow a branch manager to sign in from the single clean login page."""
    uname = username.strip()
    if not uname or not password:
        return None
    token = get_coordinator().token
    for c in get_coordinator().db.list_clients():
        if c.get("status") != "online":
            continue
        res = _post_branch(
            f"{c['url'].rstrip('/')}/api/client/auth/verify",
            {"username": uname, "password": password},
            token,
            timeout=2.5,
        )
        if res and res.get("valid") and res.get("sso_token"):
            return {
                "client_id": res["client_id"],
                "branch_name": res["branch_name"],
                "redirect": f"{c['url'].rstrip('/')}/sso?t={res['sso_token']}",
            }
    return None


def verify_branch_kiosk_pin(pin_code: str) -> Optional[Dict[str, Any]]:
    """Find the online department/location whose manager enabled Kiosk and matches this PIN."""
    pin = pin_code.strip()
    if not pin:
        return None
    token = get_coordinator().token
    for c in get_coordinator().db.list_clients():
        if c.get("status") != "online":
            continue
        if not c.get("meta", {}).get("kiosk_enabled"):
            continue
        res = _post_branch(
            f"{c['url'].rstrip('/')}/api/client/kiosk/verify-pin",
            {"pin_code": pin},
            token,
            timeout=2.5,
        )
        if res and res.get("valid"):
            return {
                "client_id": res["client_id"],
                "branch_name": res["branch_name"],
            }
    return None


def purge_central_employee_pii(employee_id: str) -> Dict[str, int]:
    """Delete any temporary central copy of an employee's DB rows, vectors, and avatar after branch sync."""
    import sqlite3
    from biometrics.config import settings
    import database as db

    removed = {"templates": 0, "users": 0, "enroll_sessions": 0, "avatars": 0}
    conn = db.get_db_connection()
    try:
        cur = conn.cursor()
        row = cur.execute("SELECT employee_uid, avatar_path FROM users WHERE employee_id = ?", (employee_id,)).fetchone()
        uid = row["employee_uid"] if row else None
        av = row["avatar_path"] if row else None

        if uid:
            removed["templates"] = cur.execute("DELETE FROM biometric_templates WHERE employee_uid = ? OR employee_id = ?", (uid, employee_id)).rowcount
            removed["enroll_sessions"] = cur.execute("DELETE FROM enrollment_sessions WHERE employee_id = ?", (employee_id,)).rowcount
            removed["users"] = cur.execute("DELETE FROM users WHERE employee_uid = ?", (uid,)).rowcount
        else:
            removed["templates"] = cur.execute("DELETE FROM biometric_templates WHERE employee_id = ?", (employee_id,)).rowcount
            removed["enroll_sessions"] = cur.execute("DELETE FROM enrollment_sessions WHERE employee_id = ?", (employee_id,)).rowcount
            removed["users"] = cur.execute("DELETE FROM users WHERE employee_id = ?", (employee_id,)).rowcount
        conn.commit()

        # Remove temp avatar file if stored locally on central server
        if av and "/avatars/" in str(av):
            fname = str(av).rsplit("/", 1)[-1]
            for base in (settings.avatars_dir,):
                p = base / fname
                if p.is_file():
                    p.unlink(missing_ok=True)
                    removed["avatars"] += 1
    finally:
        conn.close()
    return removed


def sync_attendance_to_branch(
    client_id: Optional[str],
    *,
    employee_id: str,
    full_name: str,
    department: str = "",
    status: str = "PRESENT",
    auth_mode: str = "Face + Voice",
    model_version: str = "",
) -> Dict[str, Any]:
    if not client_id:
        return {"synced": False, "reason": "no_branch_selected"}
    branch = get_branch_by_id(client_id)
    if not branch:
        return {"synced": False, "reason": "branch_not_found"}
    res = _post_branch(
        f"{branch['url'].rstrip('/')}/api/client/sync-attendance",
        {
            "employee_id": employee_id,
            "full_name": full_name,
            "department": department,
            "status": status,
            "auth_mode": auth_mode,
            "model_version": model_version,
        },
        get_coordinator().token,
        timeout=3.0,
    )
    return {"synced": bool(res and res.get("success")), "client_id": client_id, "branch_name": branch["branch_name"]}
