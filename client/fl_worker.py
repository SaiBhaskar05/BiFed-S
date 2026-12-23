"""Independent federated edge location process (CLIENT-01 / 02 / 03 / custom).

Each location runs in its OWN OS process with:
  - Its own isolated SQLite database (runtime/client_0X/client.db)
  - Its own local People & Attendance registry (full CRUD + CSV export)
  - Its own private enrolled vectors & disjoint training shard (runtime/client_0X/local_shard/)
  - Its own persistent private ArcFace heads (head_face.pt / head_voice.pt — NEVER uploaded!)
  - Its own local model cache (runtime/client_0X/models/)
  - Its own clean monochrome Branch Portal UI at http://127.0.0.1:<port>/

Run:
  python -m client.fl_worker --config configs/client_01.yaml
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import hmac
import io
import json
import os
import sqlite3
import threading
import time
import urllib.request
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware

from shared.aggregation import b64_to_ndarrays, ndarrays_to_b64
from shared.config import BASE_DIR, get_federation_token, load_yaml_config
from shared.encrypted_match import (
    decrypt_probe,
    load_or_create_branch_keypair,
    match_encrypted_face_against_gallery,
    match_encrypted_voice_1to1,
    run_local_fusion_verification,
)
from shared.fl_trainer import train_local_fedprox


def _hash_pin(pin: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.scrypt(pin.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${dk.hex()}"


def _verify_pin(pin: str, stored: str) -> bool:
    if not stored or not stored.startswith("scrypt$"):
        return False
    try:
        _, s_hex, d_hex = stored.split("$", 2)
        dk = hashlib.scrypt(pin.encode("utf-8"), salt=bytes.fromhex(s_hex), n=2**14, r=8, p=1, dklen=32)
        return hmac.compare_digest(dk.hex(), d_hex)
    except Exception:
        return False


class ClientLocalDB:
    """Isolated per-location SQLite database (people, attendance, training history, settings)."""

    def __init__(self, db_path: Path, client_id: str, branch_name: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS branch_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
                CREATE TABLE IF NOT EXISTS branch_admins (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    full_name TEXT NOT NULL DEFAULT 'Branch Manager',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS branch_employees (
                    employee_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    department TEXT NOT NULL DEFAULT 'General',
                    email TEXT DEFAULT '',
                    phone TEXT DEFAULT '',
                    designation TEXT DEFAULT '',
                    face_status TEXT NOT NULL DEFAULT 'PENDING',
                    voice_status TEXT NOT NULL DEFAULT 'PENDING',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS branch_attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    employee_id TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    department TEXT DEFAULT '',
                    status TEXT NOT NULL,
                    auth_mode TEXT NOT NULL,
                    model_version TEXT,
                    timestamp REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS local_training_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    round_num INTEGER NOT NULL,
                    modality TEXT NOT NULL,
                    n_samples INTEGER NOT NULL,
                    n_ids INTEGER NOT NULL,
                    train_loss REAL NOT NULL,
                    local_acc REAL NOT NULL,
                    delta_norm REAL NOT NULL,
                    dp_applied INTEGER NOT NULL,
                    train_time_ms REAL NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            # Safe additive migrations for older branch DBs
            emp_cols = {r[1] for r in c.execute("PRAGMA table_info(branch_employees)").fetchall()}
            for col in ("email", "phone", "designation"):
                if col not in emp_cols:
                    c.execute(f"ALTER TABLE branch_employees ADD COLUMN {col} TEXT DEFAULT ''")
            att_cols = {r[1] for r in c.execute("PRAGMA table_info(branch_attendance)").fetchall()}
            if "department" not in att_cols:
                c.execute("ALTER TABLE branch_attendance ADD COLUMN department TEXT DEFAULT ''")

            c.execute("INSERT OR IGNORE INTO branch_meta(key, value) VALUES ('client_id', ?)", (client_id,))
            c.execute("INSERT OR IGNORE INTO branch_meta(key, value) VALUES ('branch_name', ?)", (branch_name,))
            c.execute("INSERT OR IGNORE INTO branch_meta(key, value) VALUES ('active_model_version', '')")
            c.execute("INSERT OR IGNORE INTO branch_meta(key, value) VALUES ('join_updates', 'true')")
            c.execute("INSERT OR IGNORE INTO branch_meta(key, value) VALUES ('pin_hash', '')")
            c.execute("INSERT OR IGNORE INTO branch_meta(key, value) VALUES ('kiosk_enabled', 'false')")
            c.execute("INSERT OR IGNORE INTO branch_meta(key, value) VALUES ('kiosk_pin_hash', '')")

    def seed_admin_if_missing(self, username: str, password: str, full_name: str = "Branch Manager") -> bool:
        uname = username.strip().lower()
        with self._lock, self._conn() as c:
            row = c.execute("SELECT username FROM branch_admins WHERE username=?", (uname,)).fetchone()
            if row:
                return False
            c.execute(
                "INSERT INTO branch_admins (username, password_hash, full_name, created_at) VALUES (?, ?, ?, ?)",
                (uname, _hash_pin(password), full_name, time.time()),
            )
            return True

    def verify_admin(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        uname = username.strip().lower()
        with self._lock, self._conn() as c:
            row = c.execute("SELECT username, password_hash, full_name FROM branch_admins WHERE username=?", (uname,)).fetchone()
            if not row:
                return None
            if not _verify_pin(password, row["password_hash"]):
                return None
            return {"username": row["username"], "full_name": row["full_name"]}

    def change_admin_password(self, username: str, current_password: str, new_password: str) -> tuple[bool, str]:
        uname = username.strip().lower()
        if len(new_password) < 4:
            return False, "New password must be at least 4 characters."
        with self._lock, self._conn() as c:
            row = c.execute("SELECT password_hash FROM branch_admins WHERE username=?", (uname,)).fetchone()
            if not row or not _verify_pin(current_password, row["password_hash"]):
                return False, "Current password is incorrect."
            c.execute("UPDATE branch_admins SET password_hash=? WHERE username=?", (_hash_pin(new_password), uname))
            return True, "Password updated successfully."

    def list_admin_usernames(self) -> List[str]:
        with self._lock, self._conn() as c:
            return [r[0] for r in c.execute("SELECT username FROM branch_admins ORDER BY username").fetchall()]

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO branch_meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def get_meta(self, key: str, default: str = "") -> str:
        with self._lock, self._conn() as c:
            r = c.execute("SELECT value FROM branch_meta WHERE key=?", (key,)).fetchone()
            return str(r["value"]) if r else default

    def upsert_employee(
        self,
        *,
        employee_id: str,
        full_name: str,
        department: str = "General",
        email: str = "",
        phone: str = "",
        designation: str = "",
        face_status: Optional[str] = None,
        voice_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        eid = employee_id.strip()
        now = time.time()
        with self._lock, self._conn() as c:
            existing = c.execute("SELECT face_status, voice_status, created_at FROM branch_employees WHERE employee_id=?", (eid,)).fetchone()
            f_st = face_status if face_status is not None else (existing["face_status"] if existing else "PENDING")
            v_st = voice_status if voice_status is not None else (existing["voice_status"] if existing else "PENDING")
            c_at = float(existing["created_at"]) if existing else now
            c.execute(
                """
                INSERT INTO branch_employees (
                    employee_id, full_name, department, email, phone, designation,
                    face_status, voice_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(employee_id) DO UPDATE SET
                    full_name=excluded.full_name,
                    department=excluded.department,
                    email=excluded.email,
                    phone=excluded.phone,
                    designation=excluded.designation,
                    face_status=excluded.face_status,
                    voice_status=excluded.voice_status
                """,
                (eid, full_name.strip(), (department or "General").strip(), email.strip(), phone.strip(), designation.strip(), f_st, v_st, c_at),
            )
            return dict(c.execute("SELECT * FROM branch_employees WHERE employee_id=?", (eid,)).fetchone())

    def delete_employee(self, employee_id: str) -> bool:
        with self._lock, self._conn() as c:
            cur = c.execute("DELETE FROM branch_employees WHERE employee_id=?", (employee_id.strip(),))
            return cur.rowcount > 0

    def list_employees(self, query: str = "") -> List[Dict[str, Any]]:
        q = query.strip().lower()
        with self._lock, self._conn() as c:
            if q:
                like = f"%{q}%"
                rows = c.execute(
                    """SELECT * FROM branch_employees
                       WHERE LOWER(employee_id) LIKE ? OR LOWER(full_name) LIKE ? OR LOWER(department) LIKE ?
                       ORDER BY created_at DESC""",
                    (like, like, like),
                ).fetchall()
            else:
                rows = c.execute("SELECT * FROM branch_employees ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def add_attendance(
        self,
        *,
        employee_id: str,
        full_name: str,
        department: str = "",
        status: str = "PRESENT",
        auth_mode: str = "Face + Voice",
        model_version: str = "",
    ) -> Dict[str, Any]:
        ts = time.time()
        with self._lock, self._conn() as c:
            cur = c.execute(
                """INSERT INTO branch_attendance (employee_id, full_name, department, status, auth_mode, model_version, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (employee_id.strip(), full_name.strip(), department.strip(), status.strip(), auth_mode.strip(), model_version.strip(), ts),
            )
            return dict(c.execute("SELECT * FROM branch_attendance WHERE id=?", (cur.lastrowid,)).fetchone())

    def list_attendance(self, query: str = "", limit: int = 200) -> List[Dict[str, Any]]:
        q = query.strip().lower()
        with self._lock, self._conn() as c:
            if q:
                like = f"%{q}%"
                rows = c.execute(
                    """SELECT * FROM branch_attendance
                       WHERE LOWER(employee_id) LIKE ? OR LOWER(full_name) LIKE ? OR LOWER(department) LIKE ?
                       ORDER BY timestamp DESC LIMIT ?""",
                    (like, like, like, limit),
                ).fetchall()
            else:
                rows = c.execute("SELECT * FROM branch_attendance ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def log_training(self, job_id: str, round_num: int, metrics: Dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                """
                INSERT INTO local_training_log (
                    job_id, round_num, modality, n_samples, n_ids,
                    train_loss, local_acc, delta_norm, dp_applied, train_time_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id, int(round_num), metrics["modality"], int(metrics["n_samples"]),
                    int(metrics["n_ids"]), float(metrics["train_loss"]), float(metrics["local_acc"]),
                    float(metrics["delta_norm"]), 1 if metrics.get("dp_applied") else 0,
                    float(metrics["train_time_ms"]), time.time(),
                ),
            )

    def get_summary(self) -> Dict[str, Any]:
        with self._lock, self._conn() as c:
            n_emp = int(c.execute("SELECT COUNT(*) FROM branch_employees").fetchone()[0])
            n_att = int(c.execute("SELECT COUNT(*) FROM branch_attendance").fetchone()[0])
            logs = [dict(r) for r in c.execute("SELECT * FROM local_training_log ORDER BY id DESC LIMIT 20").fetchall()]
            emps = [dict(r) for r in c.execute("SELECT * FROM branch_employees ORDER BY created_at DESC LIMIT 20").fetchall()]
        return {
            "employee_count": n_emp,
            "attendance_count": n_att,
            "training_history": logs,
            "employees": emps,
        }


def _http_post_json(url: str, payload: Dict[str, Any], token: str, timeout: float = 5.0) -> Optional[Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "X-FL-Token": token},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


# Module-level Pydantic models (required with `from __future__ import annotations`)
class TrainRoundReq(BaseModel):
    job_id: str
    round_num: int
    face_encoder_b64: str
    voice_encoder_b64: str
    local_epochs: int = 1
    batch_size: int = 64
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    fedprox_mu: float = 0.01
    ldp_clip: float = 0.0
    ldp_sigma: float = 0.0


class SyncModelReq(BaseModel):
    model_version: str
    face_encoder_b64: str
    voice_encoder_b64: str
    calibration: Dict[str, Any] = {}
    thresholds: Dict[str, Any] = {}
    fusion_weights: Dict[str, Any] = {}


class RenameBranchReq(BaseModel):
    branch_name: str


class EmployeeReq(BaseModel):
    employee_id: str
    full_name: str
    department: str = "General"
    email: str = ""
    phone: str = ""
    designation: str = ""


class SyncEmployeeReq(BaseModel):
    employee_id: str
    full_name: str
    department: str = "General"
    email: str = ""
    phone: str = ""
    designation: str = ""
    face_status: str = "PENDING"
    voice_status: str = "PENDING"
    insightface_vectors: List[List[float]] = []
    face_vectors: List[List[float]] = []
    voice_vectors: List[List[float]] = []


class EncryptedFaceMatchReq(BaseModel):
    envelope: Dict[str, Any]
    threshold: float = 0.45
    margin: float = 0.08


class EncryptedVoiceMatchReq(BaseModel):
    employee_id: str
    envelope: Dict[str, Any]
    threshold: float = 0.65


class EncryptedFusionMatchReq(BaseModel):
    employee_id: str
    face_envelope: Dict[str, Any]
    voice_envelope: Dict[str, Any]
    native_voice_threshold: float = 0.65


class SyncAttendanceReq(BaseModel):
    employee_id: str
    full_name: str
    department: str = ""
    status: str = "PRESENT"
    auth_mode: str = "Face + Voice"
    model_version: str = ""


class BranchSettingsReq(BaseModel):
    branch_name: Optional[str] = None
    join_updates: Optional[bool] = None
    kiosk_enabled: Optional[bool] = None
    kiosk_pin: Optional[str] = None
    new_pin: Optional[str] = None
    clear_pin: bool = False


class VerifyKioskPinReq(BaseModel):
    pin_code: str


class BranchLoginReq(BaseModel):
    username: str = ""
    password: str = ""
    pin_code: str = ""


class BranchPasswordReq(BaseModel):
    current_password: str
    new_password: str


class SelectModelReq(BaseModel):
    model_version: str


def create_client_app(config_path: str) -> FastAPI:
    cfg = load_yaml_config(config_path)
    client_id = str(cfg["client_id"])
    branch_name = str(cfg["branch_name"])
    host = str(cfg.get("host", "127.0.0.1"))
    port = int(cfg["port"])
    server_url = str(cfg["server_url"]).rstrip("/")
    client_url = f"http://{host}:{port}"
    hb_interval = float(cfg.get("heartbeat_interval_sec", 5))
    token = get_federation_token()

    runtime_dir = BASE_DIR / cfg["runtime_dir"]
    shard_dir = BASE_DIR / cfg["shard_dir"]
    enrolled_vec_dir = shard_dir / "enrolled_vectors"
    models_dir = BASE_DIR / cfg["models_dir"]
    db_path = BASE_DIR / cfg["db_path"]
    for d in (runtime_dir, shard_dir, enrolled_vec_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    local_db = ClientLocalDB(db_path, client_id, branch_name)
    match_priv_key, match_pub_b64 = load_or_create_branch_keypair(runtime_dir / "match_x25519.key")
    # Seed individual branch login (username + scrypt-hashed password stored locally)
    default_user = str(cfg.get("admin_username") or client_id.lower().replace("-", "")).strip().lower()
    env_pw = os.environ.get(f"BIFEDS_{client_id.upper().replace('-', '_')}_PASSWORD")
    cfg_pw = cfg.get("admin_password")
    cred_file = runtime_dir / "credentials.txt"
    if not local_db.list_admin_usernames():
        initial_pw = str(env_pw or cfg_pw or "pass123")
        local_db.seed_admin_if_missing(default_user, initial_pw, f"{branch_name} Manager")
        try:
            cred_file.write_text(
                f"Location: {branch_name} ({client_id})\nURL: {client_url}/\nUsername: {default_user}\nPassword: {initial_pw}\n",
                encoding="utf-8",
            )
        except Exception:
            pass
    state: Dict[str, Any] = {
        "training_state": "idle",
        "connected": False,
        "last_sync_at": None,
        "active_model_version": local_db.get_meta("active_model_version", ""),
        "current_job": None,
    }
    train_lock = threading.Lock()

    def _load_shard_meta() -> Dict[str, Any]:
        mf = shard_dir / "shard_manifest.json"
        if mf.is_file():
            try:
                return json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"n_identities": 0, "face_samples": 0, "voice_samples": 0, "real_employee_data": False}

    def _count_enrolled_ready_pairs() -> Dict[str, int]:
        ready = 0
        total_face_vecs = 0
        total_voice_vecs = 0
        for p in enrolled_vec_dir.glob("*.npz"):
            try:
                d = np.load(p)
                f_n = int(d["face"].shape[0]) if "face" in d.files and d["face"].ndim == 2 else 0
                v_n = int(d["voice"].shape[0]) if "voice" in d.files and d["voice"].ndim == 2 else 0
                total_face_vecs += f_n
                total_voice_vecs += v_n
                if f_n >= 1 and v_n >= 1:
                    ready += 1
            except Exception:
                continue
        return {"paired_people": ready, "face_vectors": total_face_vecs, "voice_vectors": total_voice_vecs}

    def _list_cached_models() -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        active = state["active_model_version"]
        for npz in sorted(models_dir.glob("*.npz"), key=lambda x: x.stat().st_mtime, reverse=True):
            ver = npz.stem
            meta_p = models_dir / f"{ver}.meta.json"
            synced_at = npz.stat().st_mtime
            if meta_p.is_file():
                try:
                    m = json.loads(meta_p.read_text(encoding="utf-8"))
                    synced_at = m.get("synced_at", synced_at)
                except Exception:
                    pass
            out.append({
                "model_version": ver,
                "active": ver == active,
                "size_kb": round(npz.stat().st_size / 1024, 1),
                "synced_at": synced_at,
            })
        return out

    def _heartbeat_payload() -> Dict[str, Any]:
        meta = _load_shard_meta()
        join_on = local_db.get_meta("join_updates", "true") == "true"
        return {
            "client_id": client_id,
            "branch_name": local_db.get_meta("branch_name", branch_name),
            "url": client_url,
            "active_model_version": state["active_model_version"] or None,
            "training_state": "paused" if not join_on and state["training_state"] == "idle" else state["training_state"],
            "n_local_ids": int(meta.get("n_identities", 0)),
            "face_samples": int(meta.get("face_samples", 0)),
            "voice_samples": int(meta.get("voice_samples", 0)),
            "meta": {
                "db_path": str(db_path.relative_to(BASE_DIR)).replace("\\", "/"),
                "has_private_face_head": (runtime_dir / "head_face.pt").is_file(),
                "has_private_voice_head": (runtime_dir / "head_voice.pt").is_file(),
                "source_dataset": meta.get("source_dataset", "Local Branch"),
                "real_employee_data": bool(meta.get("real_employee_data", False)),
                "join_updates": join_on,
                "kiosk_enabled": local_db.get_meta("kiosk_enabled", "false") == "true",
                "kiosk_pin_set": bool(local_db.get_meta("kiosk_pin_hash", "")),
                "match_pub_key_b64": match_pub_b64,
                "enrolled_ready_pairs": _count_enrolled_ready_pairs()["paired_people"],
            },
        }

    stop_event = threading.Event()

    def _heartbeat_loop() -> None:
        while not stop_event.is_set():
            res = _http_post_json(f"{server_url}/api/fl/clients/heartbeat", _heartbeat_payload(), token)
            state["connected"] = bool(res and res.get("success"))
            stop_event.wait(hb_interval)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        t = threading.Thread(target=_heartbeat_loop, name=f"hb-{client_id}", daemon=True)
        t.start()
        yield
        stop_event.set()

    app = FastAPI(title=f"BiFed-S Location {client_id}", version="2.3.0", lifespan=lifespan)
    session_secret = hashlib.sha256(f"{token}:{client_id}".encode("utf-8")).hexdigest()
    cookie_name = f"bifeds_{client_id.lower().replace('-', '_')}_session"
    app.add_middleware(SessionMiddleware, secret_key=session_secret, session_cookie=cookie_name, max_age=86400, same_site="lax")

    templates = Jinja2Templates(directory=str(BASE_DIR / "frontend" / "templates"))
    static_dir = BASE_DIR / "frontend" / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/ui-static", StaticFiles(directory=str(static_dir)), name="ui-static")

    def _verify_token(x_fl_token: Optional[str]) -> None:
        if not x_fl_token or x_fl_token != token:
            raise HTTPException(status_code=401, detail="Invalid federation token.")

    def _pin_enabled() -> bool:
        return True

    def _is_branch_authed(request: Request) -> bool:
        return bool(request.session.get("branch_user"))

    def _require_branch_auth(request: Request) -> Optional[JSONResponse]:
        if not _is_branch_authed(request):
            return JSONResponse({"success": False, "auth_required": True, "message": "Please sign in to this location first."}, status_code=401)
        return None

    # ------------------------------------------------------------------
    # Web Page
    # ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    async def client_home(request: Request, local: str = ""):
        from fastapi.responses import RedirectResponse
        if not _is_branch_authed(request) and local != "1":
            return RedirectResponse(url=f"{server_url}/", status_code=302)
        return templates.TemplateResponse(
            request,
            "client_branch.html",
            context={
                "client_id": client_id,
                "branch_name": local_db.get_meta("branch_name", branch_name),
                "server_url": server_url,
                "port": port,
                "is_central_admin": request.session.get("branch_role") == "admin",
            },
        )

    # ------------------------------------------------------------------
    # Status & Optional Branch PIN Auth
    # ------------------------------------------------------------------
    @app.get("/api/client/status")
    async def client_status(request: Request):
        authed = _is_branch_authed(request)
        base = {
            "success": True,
            "client_id": client_id,
            "branch_name": local_db.get_meta("branch_name", branch_name),
            "url": client_url,
            "server_url": server_url,
            "connected": state["connected"],
            "training_state": state["training_state"],
            "join_updates": local_db.get_meta("join_updates", "true") == "true",
            "kiosk_enabled": local_db.get_meta("kiosk_enabled", "false") == "true",
            "kiosk_pin_set": bool(local_db.get_meta("kiosk_pin_hash", "")),
            "auth_enabled": True,
            "is_authed": authed,
            "is_central_admin": request.session.get("branch_role") == "admin",
            "current_user": request.session.get("branch_user"),
            "current_user_name": request.session.get("branch_user_name"),
            "active_model_version": state["active_model_version"] or None,
            "last_sync_at": state["last_sync_at"],
        }
        if not authed:
            return base
        meta = _load_shard_meta()
        summary = local_db.get_summary()
        base.update({
            "cached_models": _list_cached_models(),
            "enrolled_ready": _count_enrolled_ready_pairs(),
            "shard": meta,
            "local_db": summary,
        })
        return base

    def _make_sso_token(username: str, full_name: str, role: str = "branch_manager") -> str:
        import base64
        payload = json.dumps({"u": username, "n": full_name, "r": role, "exp": int(time.time()) + 60}).encode("utf-8")
        b64 = base64.urlsafe_b64encode(payload).decode("ascii")
        sig = hmac.new(token.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{b64}.{sig}"

    def _verify_sso_token(tok: str) -> Optional[Dict[str, str]]:
        import base64
        try:
            b64, sig = tok.split(".", 1)
            expect = hmac.new(token.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expect):
                return None
            data = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
            if int(data.get("exp", 0)) < int(time.time()):
                return None
            return {"username": str(data["u"]), "full_name": str(data["n"]), "role": str(data.get("r") or "branch_manager")}
        except Exception:
            return None

    @app.get("/go/enroll")
    async def client_go_enroll(request: Request):
        from fastapi.responses import RedirectResponse
        import base64
        if not _is_branch_authed(request):
            return RedirectResponse(url="/", status_code=302)
        payload = json.dumps({
            "action": "enroll",
            "client_id": client_id,
            "branch_name": local_db.get_meta("branch_name", branch_name),
            "branch_url": client_url,
            "u": str(request.session.get("branch_user")),
            "exp": int(time.time()) + 60,
        }).encode("utf-8")
        b64 = base64.urlsafe_b64encode(payload).decode("ascii")
        sig = hmac.new(token.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
        return RedirectResponse(url=f"{server_url}/branch-sso?t={b64}.{sig}", status_code=302)

    @app.get("/go/kiosk")
    async def client_go_kiosk(request: Request):
        from fastapi.responses import RedirectResponse
        import base64
        if not _is_branch_authed(request):
            return RedirectResponse(url="/", status_code=302)
        if local_db.get_meta("kiosk_enabled", "false") != "true":
            return RedirectResponse(url="/", status_code=302)
        payload = json.dumps({
            "action": "kiosk",
            "client_id": client_id,
            "branch_name": local_db.get_meta("branch_name", branch_name),
            "branch_url": client_url,
            "u": str(request.session.get("branch_user")),
            "exp": int(time.time()) + 60,
        }).encode("utf-8")
        b64 = base64.urlsafe_b64encode(payload).decode("ascii")
        sig = hmac.new(token.encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
        return RedirectResponse(url=f"{server_url}/branch-sso?t={b64}.{sig}", status_code=302)

    @app.get("/sso")
    async def client_sso(request: Request, t: str = ""):
        from fastapi.responses import RedirectResponse
        acct = _verify_sso_token(t)
        if acct:
            request.session["branch_user"] = acct["username"]
            request.session["branch_user_name"] = acct["full_name"]
            request.session["branch_role"] = acct.get("role", "branch_manager")
            return RedirectResponse(url="/", status_code=302)
        return RedirectResponse(url=f"{server_url}/", status_code=302)

    @app.post("/api/client/auth/verify")
    async def client_auth_verify(payload: BranchLoginReq, x_fl_token: Optional[str] = Header(default=None)):
        _verify_token(x_fl_token)
        acct = local_db.verify_admin(payload.username.strip(), payload.password)
        if not acct:
            return {"valid": False}
        return {
            "valid": True,
            "client_id": client_id,
            "branch_name": local_db.get_meta("branch_name", branch_name),
            "username": acct["username"],
            "full_name": acct["full_name"],
            "sso_token": _make_sso_token(acct["username"], acct["full_name"]),
        }

    @app.post("/api/client/auth/login")
    async def client_login(request: Request, payload: BranchLoginReq):
        user_val = payload.username.strip()
        pw_val = payload.password if payload.password else payload.pin_code
        if user_val:
            acct = local_db.verify_admin(user_val, pw_val)
            if acct:
                request.session["branch_user"] = acct["username"]
                request.session["branch_user_name"] = acct["full_name"]
                request.session["branch_role"] = "branch_manager"
                return {"success": True, "username": acct["username"], "full_name": acct["full_name"]}
            return JSONResponse({"success": False, "message": "Incorrect username or password."}, status_code=401)
        return JSONResponse({"success": False, "message": "Please enter your username and password."}, status_code=400)

    @app.post("/api/client/auth/change-password")
    async def client_change_password(request: Request, payload: BranchPasswordReq):
        if err := _require_branch_auth(request):
            return err
        uname = str(request.session.get("branch_user"))
        ok, msg = local_db.change_admin_password(uname, payload.current_password, payload.new_password)
        return JSONResponse({"success": ok, "message": msg}, status_code=200 if ok else 400)

    @app.get("/sso-logout")
    async def client_sso_logout(request: Request):
        from fastapi.responses import RedirectResponse
        request.session.clear()
        return RedirectResponse(url=f"{server_url}/admin/logout", status_code=302)

    @app.post("/api/client/auth/logout")
    async def client_logout(request: Request):
        request.session.clear()
        return {"success": True, "login_url": f"{server_url}/admin/logout"}

    # ------------------------------------------------------------------
    # Local People Registry CRUD
    # ------------------------------------------------------------------
    @app.get("/api/client/employees")
    async def client_list_employees(request: Request, q: str = ""):
        if err := _require_branch_auth(request):
            return err
        return {"success": True, "employees": local_db.list_employees(q)}

    @app.post("/api/client/employees")
    async def client_save_employee(request: Request, payload: EmployeeReq):
        if err := _require_branch_auth(request):
            return err
        if not payload.employee_id.strip() or not payload.full_name.strip():
            return JSONResponse({"success": False, "message": "ID and full name are required."}, status_code=400)
        emp = local_db.upsert_employee(
            employee_id=payload.employee_id,
            full_name=payload.full_name,
            department=payload.department,
            email=payload.email,
            phone=payload.phone,
            designation=payload.designation,
        )
        return {"success": True, "employee": emp, "message": f"Saved {emp['full_name']} locally."}

    @app.delete("/api/client/employees/{employee_id}")
    async def client_delete_employee(request: Request, employee_id: str):
        if err := _require_branch_auth(request):
            return err
        removed = local_db.delete_employee(employee_id)
        vec_file = enrolled_vec_dir / f"{employee_id.strip()}.npz"
        if vec_file.is_file():
            vec_file.unlink(missing_ok=True)
        if not removed:
            return JSONResponse({"success": False, "message": "Person not found."}, status_code=404)
        return {"success": True, "message": "Removed from this location."}

    # ------------------------------------------------------------------
    # Local Attendance Log & CSV Export
    # ------------------------------------------------------------------
    @app.get("/api/client/attendance")
    async def client_list_attendance(request: Request, q: str = "", limit: int = 200):
        if err := _require_branch_auth(request):
            return err
        return {"success": True, "logs": local_db.list_attendance(q, min(limit, 500))}

    @app.get("/api/client/attendance/export")
    async def client_export_attendance(request: Request):
        if err := _require_branch_auth(request):
            return err
        logs = local_db.list_attendance("", limit=5000)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["ID", "Name", "Department", "Status", "Method", "Version", "Date & Time"])
        for row in logs:
            dt = datetime.fromtimestamp(float(row["timestamp"])).strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow([row["employee_id"], row["full_name"], row.get("department", ""), row["status"], row["auth_mode"], row.get("model_version", ""), dt])
        buf.seek(0)
        safe_id = client_id.lower().replace(" ", "_")
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{safe_id}_attendance.csv"'},
        )

    # ------------------------------------------------------------------
    # Branch Settings (Rename, Pause/Resume Updates, Optional PIN)
    # ------------------------------------------------------------------
    @app.post("/api/client/settings")
    async def client_update_settings(request: Request, payload: BranchSettingsReq):
        if err := _require_branch_auth(request):
            return err
        if payload.branch_name is not None:
            clean = " ".join(payload.branch_name.strip().split())
            if not clean:
                return JSONResponse({"success": False, "message": "Location name cannot be empty."}, status_code=400)
            local_db.set_meta("branch_name", clean)
        if payload.join_updates is not None:
            local_db.set_meta("join_updates", "true" if payload.join_updates else "false")
        if payload.kiosk_pin is not None and payload.kiosk_pin.strip():
            kp = payload.kiosk_pin.strip()
            if len(kp) < 4 or len(kp) > 8:
                return JSONResponse({"success": False, "message": "Kiosk PIN must be 4 to 8 characters."}, status_code=400)
            local_db.set_meta("kiosk_pin_hash", _hash_pin(kp))
        if payload.kiosk_enabled is not None:
            if payload.kiosk_enabled and not local_db.get_meta("kiosk_pin_hash", ""):
                return JSONResponse({"success": False, "message": "Set a Kiosk PIN first before enabling the kiosk."}, status_code=400)
            local_db.set_meta("kiosk_enabled", "true" if payload.kiosk_enabled else "false")
        if payload.clear_pin:
            local_db.set_meta("pin_hash", "")
        elif payload.new_pin is not None and payload.new_pin.strip():
            pin = payload.new_pin.strip()
            if len(pin) < 4 or len(pin) > 12:
                return JSONResponse({"success": False, "message": "PIN must be 4 to 12 characters."}, status_code=400)
            local_db.set_meta("pin_hash", _hash_pin(pin))
            request.session["branch_authed"] = True
        _http_post_json(f"{server_url}/api/fl/clients/heartbeat", _heartbeat_payload(), token)
        return {"success": True, "message": "Location settings saved."}

    @app.post("/api/client/models/select")
    async def client_select_model(request: Request, payload: SelectModelReq):
        if err := _require_branch_auth(request):
            return err
        ver = payload.model_version.strip()
        if not (models_dir / f"{ver}.npz").is_file():
            return JSONResponse({"success": False, "message": "Version not found locally."}, status_code=404)
        state["active_model_version"] = ver
        local_db.set_meta("active_model_version", ver)
        _http_post_json(f"{server_url}/api/fl/clients/heartbeat", _heartbeat_payload(), token)
        return {"success": True, "active_model_version": ver, "message": f"Switched to version {ver}."}

    # ------------------------------------------------------------------
    # Build Local Training Set from REAL Enrolled Face+Voice Vectors
    # ------------------------------------------------------------------
    @app.post("/api/client/training/build-from-enrolled")
    async def client_build_training_from_enrolled(request: Request):
        if err := _require_branch_auth(request):
            return err
        f_xs, f_ys, v_xs, v_ys = [], [], [], []
        id_idx = 0
        for p in sorted(enrolled_vec_dir.glob("*.npz")):
            try:
                d = np.load(p)
                if "face" not in d.files or "voice" not in d.files:
                    continue
                fa = np.asarray(d["face"], dtype=np.float32)
                va = np.asarray(d["voice"], dtype=np.float32)
                if fa.ndim != 2 or fa.shape[0] < 1 or fa.shape[1] != 512:
                    continue
                if va.ndim != 2 or va.shape[0] < 1 or va.shape[1] != 192:
                    continue
                f_xs.append(fa)
                f_ys.append(np.full((fa.shape[0],), id_idx, dtype=np.int64))
                v_xs.append(va)
                v_ys.append(np.full((va.shape[0],), id_idx, dtype=np.int64))
                id_idx += 1
            except Exception:
                continue

        if id_idx < 2:
            return JSONResponse(
                {
                    "success": False,
                    "message": f"Register at least 2 people with both Face and Voice at this location first (currently {id_idx}/2 ready).",
                },
                status_code=400,
            )

        X_f = np.concatenate(f_xs, axis=0)
        y_f = np.concatenate(f_ys, axis=0)
        X_v = np.concatenate(v_xs, axis=0)
        y_v = np.concatenate(v_ys, axis=0)
        np.savez(shard_dir / "face_train.npz", X=X_f, y=y_f)
        np.savez(shard_dir / "voice_train.npz", X=X_v, y=y_v)
        manifest = {
            "client_id": client_id,
            "n_identities": id_idx,
            "face_samples": int(X_f.shape[0]),
            "voice_samples": int(X_v.shape[0]),
            "source_dataset": "Local branch enrollments",
            "real_employee_data": True,
            "updated_at": time.time(),
        }
        (shard_dir / "shard_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _http_post_json(f"{server_url}/api/fl/clients/heartbeat", _heartbeat_payload(), token)
        return {
            "success": True,
            "manifest": manifest,
            "message": f"Ready to join updates using {id_idx} local profiles ({X_f.shape[0]} face, {X_v.shape[0]} voice samples).",
        }

    # ------------------------------------------------------------------
    # Internal Hub-to-Branch Sync Endpoints (X-FL-Token required)
    # ------------------------------------------------------------------
    @app.post("/api/client/kiosk/verify-pin")
    async def client_verify_kiosk_pin(payload: VerifyKioskPinReq, x_fl_token: Optional[str] = Header(default=None)):
        _verify_token(x_fl_token)
        if local_db.get_meta("kiosk_enabled", "false") != "true":
            return {"valid": False, "reason": "kiosk_disabled"}
        stored = local_db.get_meta("kiosk_pin_hash", "")
        if not stored or not _verify_pin(payload.pin_code.strip(), stored):
            return {"valid": False, "reason": "invalid_pin"}
        return {
            "valid": True,
            "client_id": client_id,
            "branch_name": local_db.get_meta("branch_name", branch_name),
        }

    @app.post("/api/client/rename")
    async def client_rename(payload: RenameBranchReq, x_fl_token: Optional[str] = Header(default=None)):
        _verify_token(x_fl_token)
        clean = " ".join(payload.branch_name.strip().split())
        if not clean:
            return JSONResponse({"success": False, "message": "Location name is required."}, status_code=400)
        local_db.set_meta("branch_name", clean)
        _http_post_json(f"{server_url}/api/fl/clients/heartbeat", _heartbeat_payload(), token)
        return {"success": True, "client_id": client_id, "branch_name": clean}

    @app.post("/api/client/sync-employee")
    async def client_sync_employee(payload: SyncEmployeeReq, x_fl_token: Optional[str] = Header(default=None)):
        _verify_token(x_fl_token)
        emp = local_db.upsert_employee(
            employee_id=payload.employee_id,
            full_name=payload.full_name,
            department=payload.department,
            email=payload.email,
            phone=payload.phone,
            designation=payload.designation,
            face_status=payload.face_status,
            voice_status=payload.voice_status,
        )
        # Keep private real embeddings ONLY inside this branch folder
        safe_id = "".join(ch for ch in payload.employee_id if ch.isalnum() or ch in ("-", "_")) or "user"
        save_dict: Dict[str, np.ndarray] = {}
        existing_p = enrolled_vec_dir / f"{safe_id}.npz"
        if existing_p.is_file():
            try:
                old = np.load(existing_p)
                for k in old.files:
                    save_dict[k] = old[k]
            except Exception:
                pass
        if payload.insightface_vectors:
            arr_if = np.asarray(payload.insightface_vectors, dtype=np.float32)
            if arr_if.ndim == 2 and arr_if.shape[1] == 512:
                save_dict["insightface"] = arr_if
        if payload.face_vectors:
            arr_f = np.asarray(payload.face_vectors, dtype=np.float32)
            if arr_f.ndim == 2 and arr_f.shape[1] == 512:
                save_dict["face"] = arr_f
        if payload.voice_vectors:
            arr_v = np.asarray(payload.voice_vectors, dtype=np.float32)
            if arr_v.ndim == 2 and arr_v.shape[1] == 192:
                save_dict["voice"] = arr_v
        if save_dict:
            np.savez(existing_p, **save_dict)

        # Auto-rebuild real local shard when >=2 paired profiles exist and notify hub to trigger FL update
        auto_triggered = False
        if payload.face_vectors or payload.voice_vectors:
            paired_info = _count_enrolled_ready_pairs()
            join_on = local_db.get_meta("join_updates", "true") == "true"
            cur_meta = _load_shard_meta()
            if join_on and paired_info["paired_people"] >= 2 and (
                bool(cur_meta.get("real_employee_data")) or cur_meta.get("n_identities", 0) == 0
            ):
                f_xs, f_ys, v_xs, v_ys = [], [], [], []
                idx_i = 0
                for vp in sorted(enrolled_vec_dir.glob("*.npz")):
                    try:
                        dv = np.load(vp)
                        if "face" in dv.files and "voice" in dv.files:
                            fa = np.asarray(dv["face"], dtype=np.float32)
                            va = np.asarray(dv["voice"], dtype=np.float32)
                            if fa.ndim == 2 and fa.shape[1] == 512 and va.ndim == 2 and va.shape[1] == 192 and len(fa) >= 1 and len(va) >= 1:
                                f_xs.append(fa)
                                f_ys.append(np.full((fa.shape[0],), idx_i, dtype=np.int64))
                                v_xs.append(va)
                                v_ys.append(np.full((va.shape[0],), idx_i, dtype=np.int64))
                                idx_i += 1
                    except Exception:
                        continue
                if idx_i >= 2:
                    X_f, y_f = np.concatenate(f_xs, axis=0), np.concatenate(f_ys, axis=0)
                    X_v, y_v = np.concatenate(v_xs, axis=0), np.concatenate(v_ys, axis=0)
                    np.savez(shard_dir / "face_train.npz", X=X_f, y=y_f)
                    np.savez(shard_dir / "voice_train.npz", X=X_v, y=y_v)
                    (shard_dir / "shard_manifest.json").write_text(json.dumps({
                        "client_id": client_id,
                        "n_identities": idx_i,
                        "face_samples": int(X_f.shape[0]),
                        "voice_samples": int(X_v.shape[0]),
                        "source_dataset": "Local branch enrollments",
                        "real_employee_data": True,
                        "updated_at": time.time(),
                    }, indent=2), encoding="utf-8")

            # Notify central hub of the new registration (triggers debounced global update if eligible)
            if join_on:
                auto_triggered = True
                threading.Thread(
                    target=_http_post_json,
                    args=(
                        f"{server_url}/api/fl/triggers/registration",
                        {
                            "client_id": client_id,
                            "branch_name": local_db.get_meta("branch_name", branch_name),
                            "paired_people": paired_info["paired_people"],
                        },
                        token,
                        8.0,
                    ),
                    daemon=True,
                ).start()
        return {"success": True, "employee": emp, "vectors_saved": list(save_dict.keys()), "auto_update_triggered": auto_triggered}

    @app.get("/api/client/local/has-employee/{employee_id}")
    async def client_has_employee(employee_id: str, x_fl_token: Optional[str] = Header(default=None)):
        _verify_token(x_fl_token)
        emps = local_db.list_employees("")
        found = next((e for e in emps if str(e["employee_id"]) == str(employee_id)), None)
        return {"exists": bool(found), "employee": found}

    @app.post("/api/client/match/encrypted-face")
    async def client_match_encrypted_face(payload: EncryptedFaceMatchReq, x_fl_token: Optional[str] = Header(default=None)):
        """Decrypt X25519-sealed probe in volatile memory, match locally, return decision ONLY."""
        _verify_token(x_fl_token)
        try:
            probe_vec, aad = decrypt_probe(payload.envelope, match_priv_key)
        except Exception as exc:
            return JSONResponse({"matched": False, "error": f"decrypt_failed: {exc}"}, status_code=400)

        gallery: List[tuple[str, np.ndarray]] = []
        emp_map = {str(e["employee_id"]): e for e in local_db.list_employees("")}
        for vp in sorted(enrolled_vec_dir.glob("*.npz")):
            emp_id = vp.stem
            if emp_id not in emp_map:
                continue
            try:
                dv = np.load(vp)
                if "insightface" in dv.files:
                    arr = np.asarray(dv["insightface"], dtype=np.float32)
                    if arr.ndim == 2 and arr.shape[1] == 512:
                        gallery.append((emp_id, arr))
            except Exception:
                continue

        res = match_encrypted_face_against_gallery(probe_vec, gallery, threshold=payload.threshold, margin=payload.margin)
        # Immediately drop decrypted probe reference
        del probe_vec
        if not res.get("matched"):
            return {"matched": False, "client_id": client_id, "cipher": payload.envelope.get("cipher"), "probe_digest": payload.envelope.get("probe_digest")}

        hit = emp_map.get(str(res["employee_id"]), {})
        vec_file = enrolled_vec_dir / f"{res['employee_id']}.npz"
        has_voice = False
        if vec_file.is_file():
            try:
                has_voice = "voice" in np.load(vec_file).files
            except Exception:
                pass
        return {
            "matched": True,
            "home_client_id": client_id,
            "home_branch_name": local_db.get_meta("branch_name", branch_name),
            "employee_id": res["employee_id"],
            "full_name": hit.get("full_name", res["employee_id"]),
            "department": hit.get("department", "General"),
            "similarity": res["similarity"],
            "has_voice_refs": has_voice,
            "cipher": payload.envelope.get("cipher"),
            "probe_digest": payload.envelope.get("probe_digest"),
        }

    @app.post("/api/client/match/encrypted-voice")
    async def client_match_encrypted_voice(payload: EncryptedVoiceMatchReq, x_fl_token: Optional[str] = Header(default=None)):
        """Decrypt X25519-sealed voice probe in memory, run 1:1 check locally, return decision ONLY."""
        _verify_token(x_fl_token)
        try:
            probe_vec, _aad = decrypt_probe(payload.envelope, match_priv_key)
        except Exception as exc:
            return JSONResponse({"matched": False, "error": f"decrypt_failed: {exc}"}, status_code=400)

        safe_id = "".join(ch for ch in payload.employee_id if ch.isalnum() or ch in ("-", "_")) or "user"
        vec_file = enrolled_vec_dir / f"{safe_id}.npz"
        if not vec_file.is_file():
            del probe_vec
            return {"matched": False, "reason": "no_voice_refs", "client_id": client_id}
        try:
            dv = np.load(vec_file)
            if "voice" not in dv.files:
                del probe_vec
                return {"matched": False, "reason": "no_voice_refs", "client_id": client_id}
            refs = np.asarray(dv["voice"], dtype=np.float32)
        except Exception:
            del probe_vec
            return {"matched": False, "reason": "read_error", "client_id": client_id}

        res = match_encrypted_voice_1to1(probe_vec, refs, threshold=payload.threshold)
        del probe_vec
        return {
            **res,
            "home_client_id": client_id,
            "home_branch_name": local_db.get_meta("branch_name", branch_name),
            "cipher": payload.envelope.get("cipher"),
            "probe_digest": payload.envelope.get("probe_digest"),
        }

    @app.post("/api/client/match/encrypted-fusion")
    async def client_match_encrypted_fusion(payload: EncryptedFusionMatchReq, x_fl_token: Optional[str] = Header(default=None)):
        """Decrypt BOTH FaceNet & ECAPA probes in memory and execute the local federated fusion model.

        Enforces BOTH modalities + calibrated fusion score (never falls back to single modality).
        """
        _verify_token(x_fl_token)
        try:
            face_probe, _aad_f = decrypt_probe(payload.face_envelope, match_priv_key)
            voice_probe, _aad_v = decrypt_probe(payload.voice_envelope, match_priv_key)
        except Exception as exc:
            return JSONResponse({"matched": False, "error": f"decrypt_failed: {exc}"}, status_code=400)

        safe_id = "".join(ch for ch in payload.employee_id if ch.isalnum() or ch in ("-", "_")) or "user"
        vec_file = enrolled_vec_dir / f"{safe_id}.npz"
        if not vec_file.is_file():
            del face_probe, voice_probe
            return {"matched": False, "error": "incomplete_enrollment", "message": "Employee profile missing locally."}
        try:
            dv = np.load(vec_file)
            if "face" not in dv.files or "voice" not in dv.files:
                del face_probe, voice_probe
                return {
                    "matched": False,
                    "error": "incomplete_enrollment",
                    "message": "Both Face and Voice profiles are required for verification.",
                }
            face_refs = np.asarray(dv["face"], dtype=np.float32)
            voice_refs = np.asarray(dv["voice"], dtype=np.float32)
        except Exception:
            del face_probe, voice_probe
            return {"matched": False, "error": "read_error", "message": "Could not read local biometric profile."}

        active_ver = state["active_model_version"]
        if not active_ver:
            cached = _list_cached_models()
            if cached:
                active_ver = cached[0]["model_version"]
        model_npz = models_dir / f"{active_ver}.npz" if active_ver else None
        model_meta = models_dir / f"{active_ver}.meta.json" if active_ver else None
        if not model_npz or not model_meta or not model_npz.is_file() or not model_meta.is_file():
            del face_probe, voice_probe
            return {
                "matched": False,
                "error": "fusion_model_unavailable",
                "message": "Federated fusion model is not synced to this branch yet.",
            }

        try:
            fusion_res = run_local_fusion_verification(
                face_refs,
                face_probe,
                voice_refs,
                voice_probe,
                model_npz_path=model_npz,
                model_meta_path=model_meta,
            )
            native_v = match_encrypted_voice_1to1(voice_probe, voice_refs, threshold=payload.native_voice_threshold)
        except Exception as exc:
            del face_probe, voice_probe
            return JSONResponse({"matched": False, "error": f"fusion_failed: {exc}"}, status_code=500)
        finally:
            try:
                del face_probe, voice_probe
            except Exception:
                pass

        matched = bool(fusion_res["both_passed"])
        if not fusion_res["model_genuine"]:
            reason = "Combined face & voice verification did not meet the required match score."
        elif not fusion_res["face_projected_passed"]:
            reason = "Face verification score was too low."
        elif not fusion_res["voice_projected_passed"]:
            reason = "Voice verification score was too low. Please speak clearly."
        else:
            reason = "Both face and voice fusion checks passed."

        return {
            "matched": matched,
            "reason": reason,
            "home_client_id": client_id,
            "home_branch_name": local_db.get_meta("branch_name", branch_name),
            "fusion": fusion_res,
            "native_voice_similarity": native_v.get("similarity"),
            "face_cipher": payload.face_envelope.get("cipher"),
            "voice_cipher": payload.voice_envelope.get("cipher"),
            "face_probe_digest": payload.face_envelope.get("probe_digest"),
            "voice_probe_digest": payload.voice_envelope.get("probe_digest"),
        }

    @app.post("/api/client/sync-attendance")
    async def client_sync_attendance(payload: SyncAttendanceReq, x_fl_token: Optional[str] = Header(default=None)):
        _verify_token(x_fl_token)
        rec = local_db.add_attendance(
            employee_id=payload.employee_id,
            full_name=payload.full_name,
            department=payload.department,
            status=payload.status,
            auth_mode=payload.auth_mode,
            model_version=payload.model_version,
        )
        return {"success": True, "record": rec}

    @app.post("/api/client/train-round")
    async def client_train_round(payload: TrainRoundReq, x_fl_token: Optional[str] = Header(default=None)):
        _verify_token(x_fl_token)
        if local_db.get_meta("join_updates", "true") != "true":
            return JSONResponse({"success": False, "message": "This location has paused joining updates."}, status_code=400)
        f_npz = shard_dir / "face_train.npz"
        v_npz = shard_dir / "voice_train.npz"
        if not f_npz.is_file() or not v_npz.is_file():
            return JSONResponse({"success": False, "message": "Local training set not prepared yet."}, status_code=400)

        def _do_train():
            with train_lock:
                state["training_state"] = "training"
                state["current_job"] = payload.job_id
                try:
                    _http_post_json(f"{server_url}/api/fl/clients/heartbeat", _heartbeat_payload(), token)
                    f_data = np.load(f_npz)
                    v_data = np.load(v_npz)
                    f_in = b64_to_ndarrays(payload.face_encoder_b64)
                    v_in = b64_to_ndarrays(payload.voice_encoder_b64)

                    f_out, f_metrics = train_local_fedprox(
                        "face", f_in, f_data["X"], f_data["y"],
                        head_path=runtime_dir / "head_face.pt",
                        epochs=payload.local_epochs,
                        batch_size=payload.batch_size,
                        lr=payload.learning_rate,
                        weight_decay=payload.weight_decay,
                        fedprox_mu=payload.fedprox_mu,
                        ldp_clip=payload.ldp_clip,
                        ldp_sigma=payload.ldp_sigma,
                    )
                    v_out, v_metrics = train_local_fedprox(
                        "voice", v_in, v_data["X"], v_data["y"],
                        head_path=runtime_dir / "head_voice.pt",
                        epochs=payload.local_epochs,
                        batch_size=payload.batch_size,
                        lr=payload.learning_rate,
                        weight_decay=payload.weight_decay,
                        fedprox_mu=payload.fedprox_mu,
                        ldp_clip=payload.ldp_clip,
                        ldp_sigma=payload.ldp_sigma,
                    )
                    local_db.log_training(payload.job_id, payload.round_num, f_metrics)
                    local_db.log_training(payload.job_id, payload.round_num, v_metrics)

                    f_ser = ndarrays_to_b64(f_out)
                    v_ser = ndarrays_to_b64(v_out)
                    return {
                        "success": True,
                        "client_id": client_id,
                        "job_id": payload.job_id,
                        "round_num": payload.round_num,
                        "face_encoder_b64": f_ser["payload_b64"],
                        "voice_encoder_b64": v_ser["payload_b64"],
                        "transfer_bytes": f_ser["bytes"] + v_ser["bytes"],
                        "face_metrics": f_metrics,
                        "voice_metrics": v_metrics,
                        "private_heads_retained_locally": True,
                    }
                finally:
                    state["training_state"] = "idle"
                    state["current_job"] = None
                    _http_post_json(f"{server_url}/api/fl/clients/heartbeat", _heartbeat_payload(), token)

        return await asyncio.to_thread(_do_train)

    @app.post("/api/client/sync-model")
    async def client_sync_model(payload: SyncModelReq, x_fl_token: Optional[str] = Header(default=None)):
        _verify_token(x_fl_token)
        f_arrs = b64_to_ndarrays(payload.face_encoder_b64)
        v_arrs = b64_to_ndarrays(payload.voice_encoder_b64)
        cache_path = models_dir / f"{payload.model_version}.npz"
        save_dict = {f"f_{i}": a for i, a in enumerate(f_arrs)}
        save_dict.update({f"v_{i}": a for i, a in enumerate(v_arrs)})
        np.savez(cache_path, **save_dict)
        (models_dir / f"{payload.model_version}.meta.json").write_text(
            json.dumps({
                "model_version": payload.model_version,
                "calibration": payload.calibration,
                "thresholds": payload.thresholds,
                "fusion_weights": payload.fusion_weights,
                "synced_at": time.time(),
            }, indent=2),
            encoding="utf-8",
        )
        state["active_model_version"] = payload.model_version
        state["last_sync_at"] = time.time()
        local_db.set_meta("active_model_version", payload.model_version)
        return {"success": True, "client_id": client_id, "active_model_version": payload.model_version}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="BiFed-S Edge Location Worker")
    parser.add_argument("--config", required=True, help="Path to location YAML config")
    args = parser.parse_args()
    cfg = load_yaml_config(args.config)
    app = create_client_app(args.config)
    uvicorn.run(app, host=str(cfg.get("host", "127.0.0.1")), port=int(cfg["port"]), log_level="warning")


if __name__ == "__main__":
    main()
