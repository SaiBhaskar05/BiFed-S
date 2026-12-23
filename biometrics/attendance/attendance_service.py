"""Transaction-safe, idempotent attendance registration separated from recognition logic."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from typing import Any, Dict, Optional

import database as db


class AttendanceService:
    """Writes attendance ONLY after authorized authentication with session idempotency."""

    @staticmethod
    def register(
        *,
        employee_uid: Optional[str],
        employee_id: str,
        user_name: str,
        department: str,
        auth_session_id: Optional[str],
        auth_mode: str,
        similarity_score: float,
        face_liveness_score: float,
        device_name: str = "Main Kiosk",
        snapshot_path: str = "",
        model_version: Optional[str] = None,
        voice_similarity: Optional[float] = None,
        fused_score: Optional[float] = None,
        voice_liveness_score: Optional[float] = None,
        decision_policy: Optional[str] = None,
    ) -> Dict[str, Any]:
        settings = db.get_settings()
        cooldown_sec = float(settings.get("cooldown_minutes", "5")) * 60.0
        cutoff_val = settings.get("late_cutoff_time", "09:30")

        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%I:%M:%S %p")
        ts_str = now.strftime("%Y-%m-%d %H:%M:%S")

        try:
            cutoff_time = datetime.strptime(cutoff_val, "%H:%M").time()
            status = "Late" if now.time() > cutoff_time else "Present"
        except Exception:
            status = "Present"

        with db.get_db_connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            cursor = conn.cursor()

            # 1. Idempotency check on auth_session_id
            if auth_session_id:
                cursor.execute(
                    "SELECT * FROM attendance_logs WHERE auth_session_id = ?",
                    (auth_session_id,),
                )
                existing = cursor.fetchone()
                if existing:
                    row = dict(existing)
                    return {
                        "recorded": False,
                        "already_marked": True,
                        "duplicate_session": True,
                        "id": row["id"],
                        "employee_uid": row.get("employee_uid"),
                        "employee_id": row["employee_id"],
                        "user_name": row["user_name"],
                        "department": row["department"],
                        "date": row["date_str"],
                        "time": row["time_str"],
                        "status": row["status"],
                        "cooldown_remaining_min": 0,
                    }

            # 2. Cooldown duplicate-punch prevention (keyed by employee_id/uid, not name!)
            cursor.execute(
                """
                SELECT timestamp FROM attendance_logs
                WHERE (employee_uid = ? OR (employee_uid IS NULL AND employee_id = ?))
                  AND date_str = ?
                ORDER BY timestamp DESC LIMIT 1
                """,
                (employee_uid, employee_id, date_str),
            )
            last_row = cursor.fetchone()
            if last_row:
                last_time = datetime.strptime(last_row["timestamp"], "%Y-%m-%d %H:%M:%S")
                elapsed = (now - last_time).total_seconds()
                if elapsed < cooldown_sec:
                    remaining_mins = max(1, int((cooldown_sec - elapsed) / 60))
                    return {
                        "recorded": False,
                        "already_marked": True,
                        "duplicate_session": False,
                        "employee_uid": employee_uid,
                        "employee_id": employee_id,
                        "user_name": user_name,
                        "department": department,
                        "date": date_str,
                        "time": time_str,
                        "status": status,
                        "cooldown_remaining_min": remaining_mins,
                    }

            # 3. Look up user integer PK
            cursor.execute("SELECT id, avatar_path FROM users WHERE employee_id = ?", (employee_id,))
            u_row = cursor.fetchone()
            user_id = u_row["id"] if u_row else None
            avatar = u_row["avatar_path"] if u_row else None

            try:
                cursor.execute(
                    """
                    INSERT INTO attendance_logs (
                        user_id, employee_uid, user_name, employee_id, department,
                        timestamp, date_str, time_str, status,
                        similarity_score, anti_spoof_score, device_name, snapshot_path,
                        auth_session_id, auth_mode, model_version,
                        voice_similarity, fused_score, voice_liveness_score, decision_policy
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id, employee_uid, user_name, employee_id, department,
                        ts_str, date_str, time_str, status,
                        round(float(similarity_score), 4),
                        round(float(face_liveness_score), 4),
                        device_name, snapshot_path,
                        auth_session_id, auth_mode, model_version,
                        round(float(voice_similarity), 4) if voice_similarity is not None else None,
                        round(float(fused_score), 4) if fused_score is not None else None,
                        round(float(voice_liveness_score), 4) if voice_liveness_score is not None else None,
                        decision_policy,
                    ),
                )
                conn.commit()
            except sqlite3.IntegrityError:
                conn.rollback()
                return {
                    "recorded": False,
                    "already_marked": True,
                    "duplicate_session": True,
                    "employee_uid": employee_uid,
                    "employee_id": employee_id,
                    "user_name": user_name,
                    "department": department,
                    "date": date_str,
                    "time": time_str,
                    "status": status,
                    "cooldown_remaining_min": 0,
                }

            return {
                "recorded": True,
                "already_marked": False,
                "duplicate_session": False,
                "id": cursor.lastrowid,
                "employee_uid": employee_uid,
                "employee_id": employee_id,
                "user_name": user_name,
                "department": department,
                "date": date_str,
                "time": time_str,
                "status": status,
                "avatar": avatar,
                "cooldown_remaining_min": 0,
            }
