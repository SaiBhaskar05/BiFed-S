"""Unified employee registry using immutable employee_uid (never names as PK)."""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

import database as db
from biometrics.security import validate_employee_id
from .template_registry import TemplateRegistry


class EmployeeRegistry:
    @staticmethod
    def list_employees() -> List[Dict[str, Any]]:
        users = db.get_all_users()
        result: List[Dict[str, Any]] = []
        for u in users:
            uid = u.get("employee_uid")
            bio = TemplateRegistry.get_biometric_summary(uid) if uid else {}
            item = dict(u)
            item["biometrics"] = bio
            result.append(item)
        return result

    @staticmethod
    def get_by_employee_id(employee_id: str) -> Optional[Dict[str, Any]]:
        emp_id = validate_employee_id(employee_id)
        u = db.get_user_by_emp_id(emp_id)
        if not u:
            return None
        uid = u.get("employee_uid")
        if uid:
            u["biometrics"] = TemplateRegistry.get_biometric_summary(uid)
        return u

    @staticmethod
    def get_by_uid(employee_uid: str) -> Optional[Dict[str, Any]]:
        with db.get_db_connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE employee_uid = ?", (employee_uid,)).fetchone()
            if not row:
                return None
            u = dict(row)
        u["biometrics"] = TemplateRegistry.get_biometric_summary(employee_uid)
        return u

    @staticmethod
    def upsert_employee(
        *,
        employee_uid: Optional[str],
        employee_id: str,
        name: str,
        department: str,
        email: str = "",
        phone: str = "",
        designation: str = "",
        avatar_path: str = "",
        sample_count: int = 0,
        enrollment_status: str = "PENDING",
        face_status: str = "PENDING",
        voice_status: str = "PENDING",
        federated_ready: bool = False,
        conn=None,
    ) -> str:
        emp_id = validate_employee_id(employee_id)
        uid = employee_uid or str(uuid.uuid4())
        owns_conn = conn is None
        c = conn if conn is not None else db.get_db_connection()
        try:
            cur = c.cursor()
            cur.execute("SELECT id, employee_uid FROM users WHERE employee_id = ?", (emp_id,))
            existing = cur.fetchone()
            if existing:
                uid = existing["employee_uid"] or uid
                cur.execute(
                    """
                    UPDATE users
                    SET employee_uid = ?, name = ?, department = ?, email = ?, phone = ?,
                        designation = ?, avatar_path = COALESCE(NULLIF(?, ''), avatar_path),
                        sample_count = ?, enrollment_status = ?, face_status = ?, voice_status = ?,
                        federated_ready = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE employee_id = ?
                    """,
                    (
                        uid, name, department, email, phone, designation,
                        avatar_path, int(sample_count), enrollment_status, face_status,
                        voice_status, 1 if federated_ready else 0, emp_id,
                    ),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO users (
                        employee_uid, employee_id, name, department, email, phone,
                        designation, avatar_path, sample_count,
                        enrollment_status, face_status, voice_status, federated_ready, is_active
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        uid, emp_id, name, department, email, phone,
                        designation, avatar_path, int(sample_count),
                        enrollment_status, face_status, voice_status, 1 if federated_ready else 0,
                    ),
                )
            if owns_conn:
                c.commit()
            return uid
        finally:
            if owns_conn:
                c.close()

    @staticmethod
    def update_status(
        employee_uid: str,
        *,
        enrollment_status: Optional[str] = None,
        face_status: Optional[str] = None,
        voice_status: Optional[str] = None,
        federated_ready: Optional[bool] = None,
        is_active: Optional[bool] = None,
    ) -> None:
        sets: List[str] = ["updated_at = CURRENT_TIMESTAMP"]
        params: List[Any] = []
        if enrollment_status is not None:
            sets.append("enrollment_status = ?")
            params.append(enrollment_status)
        if face_status is not None:
            sets.append("face_status = ?")
            params.append(face_status)
        if voice_status is not None:
            sets.append("voice_status = ?")
            params.append(voice_status)
        if federated_ready is not None:
            sets.append("federated_ready = ?")
            params.append(1 if federated_ready else 0)
        if is_active is not None:
            sets.append("is_active = ?")
            params.append(1 if is_active else 0)
        params.append(employee_uid)
        with db.get_db_connection() as conn:
            conn.execute(f"UPDATE users SET {', '.join(sets)} WHERE employee_uid = ?", params)
            conn.commit()
