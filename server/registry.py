"""Central FL server SQLite registry (stores ONLY aggregate metadata — zero biometric PII)."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional


class ServerRegistryDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS fl_clients (
                    client_id TEXT PRIMARY KEY,
                    branch_name TEXT NOT NULL,
                    url TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'online',
                    training_state TEXT NOT NULL DEFAULT 'idle',
                    active_model_version TEXT,
                    n_local_ids INTEGER DEFAULT 0,
                    face_samples INTEGER DEFAULT 0,
                    voice_samples INTEGER DEFAULT 0,
                    last_heartbeat REAL NOT NULL,
                    registered_at REAL NOT NULL,
                    meta_json TEXT DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS fl_jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    rounds_total INTEGER NOT NULL,
                    rounds_completed INTEGER DEFAULT 0,
                    local_epochs INTEGER NOT NULL,
                    batch_size INTEGER NOT NULL,
                    learning_rate REAL NOT NULL,
                    fedprox_mu REAL NOT NULL,
                    byzantine_f INTEGER DEFAULT 0,
                    ldp_clip REAL DEFAULT 0.0,
                    ldp_sigma REAL DEFAULT 0.0,
                    participants_json TEXT NOT NULL,
                    candidate_model_version TEXT,
                    error TEXT,
                    started_at REAL NOT NULL,
                    finished_at REAL
                );

                CREATE TABLE IF NOT EXISTS fl_rounds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    round_num INTEGER NOT NULL,
                    strategy TEXT NOT NULL,
                    participants_json TEXT NOT NULL,
                    accepted_json TEXT NOT NULL,
                    mean_face_loss REAL,
                    mean_voice_loss REAL,
                    face_val_eer REAL,
                    voice_val_eer REAL,
                    fusion_val_eer REAL,
                    fusion_val_auc REAL,
                    face_test_eer REAL,
                    voice_test_eer REAL,
                    fusion_test_eer REAL,
                    fusion_test_auc REAL,
                    agg_time_ms REAL,
                    round_time_ms REAL,
                    transfer_bytes INTEGER DEFAULT 0,
                    stats_json TEXT DEFAULT '{}',
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS fl_model_versions (
                    model_version TEXT PRIMARY KEY,
                    parent_version TEXT,
                    source TEXT NOT NULL,
                    status TEXT NOT NULL,
                    job_id TEXT,
                    round_num INTEGER DEFAULT 0,
                    checkpoint_path TEXT NOT NULL,
                    sha256 TEXT,
                    size_bytes INTEGER DEFAULT 0,
                    participants_json TEXT DEFAULT '[]',
                    metrics_json TEXT DEFAULT '{}',
                    calibration_json TEXT DEFAULT '{}',
                    thresholds_json TEXT DEFAULT '{}',
                    fusion_weights_json TEXT DEFAULT '{}',
                    created_at REAL NOT NULL,
                    promoted_at REAL
                );

                CREATE TABLE IF NOT EXISTS fl_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    client_id TEXT,
                    job_id TEXT,
                    message TEXT NOT NULL,
                    payload_json TEXT DEFAULT '{}',
                    created_at REAL NOT NULL
                );
                """
            )

    def upsert_client(
        self,
        *,
        client_id: str,
        branch_name: str,
        url: str,
        active_model_version: Optional[str] = None,
        n_local_ids: int = 0,
        face_samples: int = 0,
        voice_samples: int = 0,
        training_state: str = "idle",
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        with self._lock, self._conn() as c:
            row = c.execute("SELECT registered_at FROM fl_clients WHERE client_id = ?", (client_id,)).fetchone()
            reg_at = float(row["registered_at"]) if row else now
            c.execute(
                """
                INSERT INTO fl_clients (
                    client_id, branch_name, url, status, training_state,
                    active_model_version, n_local_ids, face_samples, voice_samples,
                    last_heartbeat, registered_at, meta_json
                ) VALUES (?, ?, ?, 'online', ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(client_id) DO UPDATE SET
                    branch_name=excluded.branch_name,
                    url=excluded.url,
                    status='online',
                    training_state=excluded.training_state,
                    active_model_version=COALESCE(excluded.active_model_version, fl_clients.active_model_version),
                    n_local_ids=excluded.n_local_ids,
                    face_samples=excluded.face_samples,
                    voice_samples=excluded.voice_samples,
                    last_heartbeat=excluded.last_heartbeat,
                    meta_json=excluded.meta_json
                """,
                (
                    client_id, branch_name, url, training_state, active_model_version,
                    int(n_local_ids), int(face_samples), int(voice_samples),
                    now, reg_at, json.dumps(meta or {}),
                ),
            )
            return dict(c.execute("SELECT * FROM fl_clients WHERE client_id = ?", (client_id,)).fetchone())

    def set_client_state(self, client_id: str, training_state: str, active_model_version: Optional[str] = None) -> None:
        with self._lock, self._conn() as c:
            if active_model_version is not None:
                c.execute(
                    "UPDATE fl_clients SET training_state=?, active_model_version=?, last_heartbeat=? WHERE client_id=?",
                    (training_state, active_model_version, time.time(), client_id),
                )
            else:
                c.execute(
                    "UPDATE fl_clients SET training_state=?, last_heartbeat=? WHERE client_id=?",
                    (training_state, time.time(), client_id),
                )

    def update_branch_name(self, client_id: str, branch_name: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE fl_clients SET branch_name=? WHERE client_id=?", (branch_name, client_id))

    def delete_client(self, client_id: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM fl_clients WHERE client_id=?", (client_id,))

    def list_clients(self, stale_after_sec: float = 20.0) -> List[Dict[str, Any]]:
        now = time.time()
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT * FROM fl_clients ORDER BY client_id").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["status"] = "online" if (now - float(d["last_heartbeat"])) <= stale_after_sec else "offline"
            d["seconds_since_heartbeat"] = round(now - float(d["last_heartbeat"]), 1)
            try:
                d["meta"] = json.loads(d.pop("meta_json") or "{}")
            except Exception:
                d["meta"] = {}
            out.append(d)
        return out

    def create_job(self, job: Dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                """
                INSERT INTO fl_jobs (
                    job_id, status, strategy, rounds_total, local_epochs, batch_size,
                    learning_rate, fedprox_mu, byzantine_f, ldp_clip, ldp_sigma,
                    participants_json, started_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job["job_id"], job["status"], job["strategy"], int(job["rounds_total"]),
                    int(job["local_epochs"]), int(job["batch_size"]), float(job["learning_rate"]),
                    float(job["fedprox_mu"]), int(job["byzantine_f"]), float(job["ldp_clip"]),
                    float(job["ldp_sigma"]), json.dumps(job["participants"]), time.time(),
                ),
            )

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        vals = list(fields.values()) + [job_id]
        with self._lock, self._conn() as c:
            c.execute(f"UPDATE fl_jobs SET {cols} WHERE job_id=?", vals)

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT * FROM fl_jobs ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["participants"] = json.loads(d.pop("participants_json") or "[]")
            out.append(d)
        return out

    def add_round(self, data: Dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                """
                INSERT INTO fl_rounds (
                    job_id, round_num, strategy, participants_json, accepted_json,
                    mean_face_loss, mean_voice_loss, face_val_eer, voice_val_eer,
                    fusion_val_eer, fusion_val_auc, face_test_eer, voice_test_eer,
                    fusion_test_eer, fusion_test_auc, agg_time_ms, round_time_ms,
                    transfer_bytes, stats_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["job_id"], int(data["round_num"]), data["strategy"],
                    json.dumps(data["participants"]), json.dumps(data["accepted"]),
                    data.get("mean_face_loss"), data.get("mean_voice_loss"),
                    data.get("face_val_eer"), data.get("voice_val_eer"),
                    data.get("fusion_val_eer"), data.get("fusion_val_auc"),
                    data.get("face_test_eer"), data.get("voice_test_eer"),
                    data.get("fusion_test_eer"), data.get("fusion_test_auc"),
                    data.get("agg_time_ms"), data.get("round_time_ms"),
                    int(data.get("transfer_bytes", 0)),
                    json.dumps(data.get("stats", {})), time.time(),
                ),
            )

    def list_rounds(self, job_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as c:
            if job_id:
                rows = c.execute(
                    "SELECT * FROM fl_rounds WHERE job_id=? ORDER BY round_num ASC LIMIT ?",
                    (job_id, limit),
                ).fetchall()
            else:
                rows = c.execute("SELECT * FROM fl_rounds ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["participants"] = json.loads(d.pop("participants_json") or "[]")
            d["accepted"] = json.loads(d.pop("accepted_json") or "[]")
            d["stats"] = json.loads(d.pop("stats_json") or "{}")
            out.append(d)
        return out

    def register_model_version(self, mv: Dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                """
                INSERT OR REPLACE INTO fl_model_versions (
                    model_version, parent_version, source, status, job_id, round_num,
                    checkpoint_path, sha256, size_bytes, participants_json,
                    metrics_json, calibration_json, thresholds_json, fusion_weights_json,
                    created_at, promoted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mv["model_version"], mv.get("parent_version"), mv["source"], mv["status"],
                    mv.get("job_id"), int(mv.get("round_num", 0)), mv["checkpoint_path"],
                    mv.get("sha256"), int(mv.get("size_bytes", 0)),
                    json.dumps(mv.get("participants", [])),
                    json.dumps(mv.get("metrics", {})),
                    json.dumps(mv.get("calibration", {})),
                    json.dumps(mv.get("thresholds", {})),
                    json.dumps(mv.get("fusion_weights", {})),
                    float(mv.get("created_at", time.time())),
                    mv.get("promoted_at"),
                ),
            )

    def set_model_status(self, model_version: str, status: str, promoted_at: Optional[float] = None) -> None:
        with self._lock, self._conn() as c:
            if promoted_at is not None:
                c.execute(
                    "UPDATE fl_model_versions SET status=?, promoted_at=? WHERE model_version=?",
                    (status, promoted_at, model_version),
                )
            else:
                c.execute("UPDATE fl_model_versions SET status=? WHERE model_version=?", (status, model_version))

    def get_model_version(self, model_version: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as c:
            r = c.execute("SELECT * FROM fl_model_versions WHERE model_version=?", (model_version,)).fetchone()
        return self._unpack_model(r) if r else None

    def list_model_versions(self) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT * FROM fl_model_versions ORDER BY created_at DESC").fetchall()
        return [self._unpack_model(r) for r in rows]

    @staticmethod
    def _unpack_model(r: sqlite3.Row) -> Dict[str, Any]:
        d = dict(r)
        d["participants"] = json.loads(d.pop("participants_json") or "[]")
        d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
        d["calibration"] = json.loads(d.pop("calibration_json") or "{}")
        d["thresholds"] = json.loads(d.pop("thresholds_json") or "{}")
        d["fusion_weights"] = json.loads(d.pop("fusion_weights_json") or "{}")
        return d

    def add_event(self, event_type: str, message: str, *, client_id: Optional[str] = None, job_id: Optional[str] = None, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        now = time.time()
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT INTO fl_events (event_type, client_id, job_id, message, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (event_type, client_id, job_id, message, json.dumps(payload or {}), now),
            )
            eid = cur.lastrowid
        return {
            "id": eid,
            "event_type": event_type,
            "client_id": client_id,
            "job_id": job_id,
            "message": message,
            "payload": payload or {},
            "created_at": now,
        }

    def list_events(self, limit: int = 40) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT * FROM fl_events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json") or "{}")
            out.append(d)
        return out
