"""
database.py - SQLite Database persistence layer for BiFed-S Biometric Attendance System.
Preserves all legacy tables/APIs and applies backward-compatible multimodal migrations.
"""
from __future__ import annotations

import os
import sqlite3
import uuid
from datetime import datetime, date
from typing import List, Dict, Optional, Any

from biometrics.config import settings
from biometrics.database_migration import run_migrations
from biometrics.security import hash_secret, verify_pin, verify_secret

DB_FILE = str(settings.db_path)


def get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_FILE, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def hash_password(password: str) -> str:
    return hash_secret(password)


def init_db() -> None:
    os.makedirs("uploads/avatars", exist_ok=True)
    os.makedirs("uploads/verifications", exist_ok=True)
    settings.ensure_dirs()

    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")

        # Admin table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS admins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                full_name TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Kiosk login devices
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS kiosks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                device_name TEXT UNIQUE NOT NULL,
                pin_code TEXT NOT NULL,
                pin_hash TEXT,
                location TEXT NOT NULL,
                is_active INTEGER DEFAULT 1,
                last_active DATETIME
            )
        """)

        # Registered Users
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                email TEXT,
                phone TEXT,
                avatar_path TEXT,
                sample_count INTEGER DEFAULT 1,
                is_active INTEGER DEFAULT 1,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Attendance Logs
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                user_name TEXT NOT NULL,
                employee_id TEXT NOT NULL,
                department TEXT NOT NULL,
                timestamp DATETIME NOT NULL,
                date_str TEXT NOT NULL,
                time_str TEXT NOT NULL,
                status TEXT NOT NULL,
                similarity_score REAL NOT NULL,
                anti_spoof_score REAL NOT NULL,
                device_name TEXT DEFAULT 'Main Kiosk',
                snapshot_path TEXT,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
            )
        """)

        # Settings
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)

        # Seed default Admin if missing (configurable via environment variables)
        cursor.execute("SELECT id FROM admins WHERE username = ?", (settings.default_admin_username,))
        if not cursor.fetchone():
            cursor.execute(
                "INSERT INTO admins (username, password_hash, full_name) VALUES (?, ?, 'System Administrator')",
                (settings.default_admin_username, hash_secret(settings.default_admin_password)),
            )

        # Seed default Kiosk if missing (PIN stored hashed)
        cursor.execute("SELECT id FROM kiosks WHERE device_name = 'Main Entrance Kiosk'")
        if not cursor.fetchone():
            cursor.execute(
                """
                INSERT INTO kiosks (device_name, pin_code, pin_hash, location)
                VALUES ('Main Entrance Kiosk', 'HASHED', ?, 'Front Entrance Gate')
                """,
                (hash_secret(settings.default_kiosk_pin),),
            )

        # Seed default Settings (preserve existing values)
        default_settings = {
            "match_thresh": "0.45",
            "margin": "0.08",
            "live_score_thresh": "0.68",
            "cooldown_minutes": "5",
            "late_cutoff_time": "09:30",
            "voice_enabled": "true",
        }
        for k, v in default_settings.items():
            cursor.execute("INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v))

        conn.commit()
        run_migrations(conn, legacy_gallery_path=str(settings.legacy_face_gallery_path))


# -----------------------------------------------------------------------------
# Admin & Kiosk Auth (with transparent hash upgrade from legacy SHA-256 / plaintext PIN)
# -----------------------------------------------------------------------------
def verify_admin(username: str, password: str) -> Optional[Dict[str, Any]]:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM admins WHERE username = ?", (username,))
        row = cursor.fetchone()
        if not row:
            return None
        ok, needs_upgrade = verify_secret(password, row["password_hash"])
        if not ok:
            return None
        if needs_upgrade:
            cursor.execute(
                "UPDATE admins SET password_hash = ? WHERE id = ?",
                (hash_secret(password), row["id"]),
            )
            conn.commit()
        return dict(row)


def verify_kiosk(pin_code: str) -> Optional[Dict[str, Any]]:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM kiosks WHERE is_active = 1")
        for row in cursor.fetchall():
            pin_hash = row["pin_hash"] if "pin_hash" in row.keys() else None
            ok, needs_upgrade = verify_pin(pin_code, pin_hash, row["pin_code"])
            if ok:
                if needs_upgrade:
                    cursor.execute(
                        "UPDATE kiosks SET pin_hash = ?, pin_code = 'HASHED', last_active = CURRENT_TIMESTAMP WHERE id = ?",
                        (hash_secret(pin_code), row["id"]),
                    )
                else:
                    cursor.execute(
                        "UPDATE kiosks SET last_active = CURRENT_TIMESTAMP WHERE id = ?",
                        (row["id"],),
                    )
                conn.commit()
                return dict(row)
    return None


# -----------------------------------------------------------------------------
# User Management
# -----------------------------------------------------------------------------
def get_all_users() -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users ORDER BY created_at DESC")
        return [dict(row) for row in cursor.fetchall()]


def get_user_by_name(name: str) -> Optional[Dict[str, Any]]:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE name = ?", (name,))
        row = cursor.fetchone()
        return dict(row) if row else None


def get_user_by_emp_id(emp_id: str) -> Optional[Dict[str, Any]]:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE employee_id = ?", (emp_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def create_or_update_user(
    employee_id: str,
    name: str,
    department: str,
    email: str = "",
    phone: str = "",
    avatar_path: str = "",
    sample_count: int = 1,
) -> int:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, employee_uid FROM users WHERE employee_id = ?", (employee_id,))
        existing = cursor.fetchone()
        if existing:
            uid = existing["employee_uid"] or str(uuid.uuid4())
            cursor.execute(
                """
                UPDATE users
                SET employee_uid = ?, name = ?, department = ?, email = ?, phone = ?,
                    avatar_path = COALESCE(NULLIF(?, ''), avatar_path),
                    sample_count = ?, face_status = 'READY',
                    enrollment_status = CASE WHEN voice_status = 'READY' THEN 'ACTIVE' ELSE 'FACE_CAPTURED' END,
                    updated_at = CURRENT_TIMESTAMP
                WHERE employee_id = ?
                """,
                (uid, name, department, email, phone, avatar_path, sample_count, employee_id),
            )
            user_id = existing["id"]
        else:
            uid = str(uuid.uuid4())
            cursor.execute(
                """
                INSERT INTO users (
                    employee_uid, employee_id, name, department, email, phone,
                    avatar_path, sample_count, face_status, enrollment_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'READY', 'FACE_CAPTURED')
                """,
                (uid, employee_id, name, department, email, phone, avatar_path, sample_count),
            )
            user_id = cursor.lastrowid
        conn.commit()
        return user_id


def delete_user(employee_id_or_name: str) -> bool:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT employee_uid FROM users WHERE employee_id = ? OR name = ?",
            (employee_id_or_name, employee_id_or_name),
        )
        rows = cursor.fetchall()
        for r in rows:
            if r["employee_uid"]:
                cursor.execute("DELETE FROM biometric_templates WHERE employee_uid = ?", (r["employee_uid"],))
        cursor.execute(
            "DELETE FROM users WHERE employee_id = ? OR name = ?",
            (employee_id_or_name, employee_id_or_name),
        )
        conn.commit()
        return cursor.rowcount > 0


# -----------------------------------------------------------------------------
# Attendance Logs
# -----------------------------------------------------------------------------
def log_attendance(
    name: str,
    similarity: float,
    anti_spoof: float,
    device_name: str = "Main Kiosk",
    snapshot_path: str = "",
) -> Dict[str, Any]:
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%I:%M:%S %p")

    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE name = ? LIMIT 1", (name,))
        u_row = cursor.fetchone()
        user = dict(u_row) if u_row else None
        user_id = user["id"] if user else None
        emp_uid = user.get("employee_uid") if user else None
        emp_id = user["employee_id"] if user else "UNKNOWN"
        dept = user["department"] if user else "General"

        cursor.execute("SELECT value FROM settings WHERE key = 'late_cutoff_time'")
        late_cutoff = cursor.fetchone()
        cutoff_val = late_cutoff["value"] if late_cutoff else "09:30"
        try:
            cutoff_time = datetime.strptime(cutoff_val, "%H:%M").time()
            status = "Late" if now.time() > cutoff_time else "Present"
        except Exception:
            status = "Present"

        cursor.execute(
            """
            INSERT INTO attendance_logs (
                user_id, employee_uid, user_name, employee_id, department, timestamp,
                date_str, time_str, status, similarity_score, anti_spoof_score,
                device_name, snapshot_path, auth_mode
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'LEGACY_FACE')
            """,
            (
                user_id, emp_uid, name, emp_id, dept, now.strftime("%Y-%m-%d %H:%M:%S"),
                date_str, time_str, status, similarity, anti_spoof, device_name, snapshot_path,
            ),
        )
        conn.commit()
        log_id = cursor.lastrowid

        return {
            "id": log_id,
            "user_name": name,
            "employee_id": emp_id,
            "department": dept,
            "date": date_str,
            "time": time_str,
            "status": status,
            "similarity": similarity,
            "anti_spoof": anti_spoof,
            "avatar": user["avatar_path"] if user else None,
        }


def get_today_attendance() -> List[Dict[str, Any]]:
    today_str = date.today().strftime("%Y-%m-%d")
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT a.*, u.avatar_path
            FROM attendance_logs a
            LEFT JOIN users u ON a.user_id = u.id
            WHERE a.date_str = ?
            ORDER BY a.timestamp DESC
            """,
            (today_str,),
        )
        return [dict(row) for row in cursor.fetchall()]


def get_all_attendance_logs(limit: int = 500) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT a.*, u.avatar_path
            FROM attendance_logs a
            LEFT JOIN users u ON a.user_id = u.id
            ORDER BY a.timestamp DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(row) for row in cursor.fetchall()]


def get_auth_history(limit: int = 100) -> List[Dict[str, Any]]:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM auth_sessions ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        return [dict(row) for row in cursor.fetchall()]


def get_last_checkin_seconds_ago(name: str) -> Optional[float]:
    today_str = date.today().strftime("%Y-%m-%d")
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT timestamp FROM attendance_logs
            WHERE user_name = ? AND date_str = ?
            ORDER BY timestamp DESC LIMIT 1
            """,
            (name, today_str),
        )
        row = cursor.fetchone()
        if row:
            last_time = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S")
            return (datetime.now() - last_time).total_seconds()
    return None


def get_dashboard_stats() -> Dict[str, Any]:
    today_str = date.today().strftime("%Y-%m-%d")
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM users WHERE is_active = 1")
        total_users = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM users WHERE is_active = 1 AND voice_status = 'READY'")
        voice_enrolled = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM users WHERE is_active = 1 AND federated_ready = 1")
        fl_ready_users = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(DISTINCT employee_id) as count FROM attendance_logs WHERE date_str = ?", (today_str,))
        today_present = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM attendance_logs WHERE date_str = ? AND status = 'Late'", (today_str,))
        today_late = cursor.fetchone()["count"]

        cursor.execute("SELECT COUNT(*) as count FROM attendance_logs")
        total_logs = cursor.fetchone()["count"]

        return {
            "total_users": total_users,
            "voice_enrolled_users": voice_enrolled,
            "federated_ready_users": fl_ready_users,
            "today_present": today_present,
            "today_absent": max(0, total_users - today_present),
            "today_late": today_late,
            "attendance_rate": f"{(today_present / total_users * 100):.1f}%" if total_users > 0 else "0%",
            "total_logs": total_logs,
        }


# -----------------------------------------------------------------------------
# Settings Access
# -----------------------------------------------------------------------------
def get_settings() -> Dict[str, str]:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT key, value FROM settings")
        return {row["key"]: row["value"] for row in cursor.fetchall()}


def update_settings(settings_dict: Dict[str, str]) -> None:
    with get_db_connection() as conn:
        cursor = conn.cursor()
        for k, v in settings_dict.items():
            cursor.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (k, str(v)))
        conn.commit()


# Initialize database on module load
init_db()
