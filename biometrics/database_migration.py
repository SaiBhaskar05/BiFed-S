"""Backward-compatible SQLite migrations for unified multimodal BiFed-S."""
from __future__ import annotations

import logging
import os
import sqlite3
import uuid
import numpy as np

from biometrics.embeddings import (
    ENCODER_INSIGHTFACE_ARCFACE,
    PREPROC_FACE_INSIGHTFACE_SCRFD_V1,
    serialize_embedding,
)
from biometrics.security import hash_secret

log = logging.getLogger("bifeds.migration")


def _existing_columns(cursor: sqlite3.Cursor, table: str) -> set[str]:
    cursor.execute(f"PRAGMA table_info({table})")
    return {row[1] for row in cursor.fetchall()}


def _add_column_if_missing(cursor: sqlite3.Cursor, table: str, column: str, definition: str) -> None:
    if column not in _existing_columns(cursor, table):
        cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        log.info("Added column %s.%s", table, column)


def run_migrations(conn: sqlite3.Connection, legacy_gallery_path: str = "face_db.npz") -> None:
    """Apply idempotent, backward-compatible schema upgrades without losing existing data."""
    cursor = conn.cursor()

    # 1. Extend existing tables cleanly
    _add_column_if_missing(cursor, "kiosks", "pin_hash", "TEXT")

    _add_column_if_missing(cursor, "users", "employee_uid", "TEXT")
    _add_column_if_missing(cursor, "users", "designation", "TEXT DEFAULT ''")
    _add_column_if_missing(cursor, "users", "enrollment_status", "TEXT DEFAULT 'PENDING'")
    _add_column_if_missing(cursor, "users", "face_status", "TEXT DEFAULT 'PENDING'")
    _add_column_if_missing(cursor, "users", "voice_status", "TEXT DEFAULT 'PENDING'")
    _add_column_if_missing(cursor, "users", "federated_ready", "INTEGER DEFAULT 0")

    _add_column_if_missing(cursor, "attendance_logs", "employee_uid", "TEXT")
    _add_column_if_missing(cursor, "attendance_logs", "auth_session_id", "TEXT")
    _add_column_if_missing(cursor, "attendance_logs", "auth_mode", "TEXT DEFAULT 'LEGACY_FACE'")
    _add_column_if_missing(cursor, "attendance_logs", "model_version", "TEXT")
    _add_column_if_missing(cursor, "attendance_logs", "voice_similarity", "REAL")
    _add_column_if_missing(cursor, "attendance_logs", "fused_score", "REAL")
    _add_column_if_missing(cursor, "attendance_logs", "voice_liveness_score", "REAL")
    _add_column_if_missing(cursor, "attendance_logs", "decision_policy", "TEXT")

    # 2. Unique index for idempotency on auth_session_id (NULLs allowed in SQLite)
    cursor.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_attendance_auth_session_id
        ON attendance_logs(auth_session_id)
        WHERE auth_session_id IS NOT NULL
    """)
    cursor.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_users_employee_uid
        ON users(employee_uid)
        WHERE employee_uid IS NOT NULL
    """)

    # 3. Unified biometric templates registry (embeddings stored as float32 BLOBs)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS biometric_templates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            template_id TEXT UNIQUE NOT NULL,
            employee_uid TEXT NOT NULL,
            employee_id TEXT NOT NULL,
            modality TEXT NOT NULL,
            encoder_name TEXT NOT NULL,
            encoder_version TEXT NOT NULL,
            preprocessing_profile TEXT NOT NULL,
            embedding_dim INTEGER NOT NULL,
            embedding_blob BLOB NOT NULL,
            sample_index INTEGER NOT NULL,
            quality_json TEXT DEFAULT '{}',
            enrollment_session_id TEXT,
            is_active INTEGER DEFAULT 1,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_templates_lookup
        ON biometric_templates(employee_uid, modality, encoder_name, is_active)
    """)

    # 4. Guided enrollment sessions
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS enrollment_sessions (
            session_id TEXT PRIMARY KEY,
            employee_uid TEXT NOT NULL,
            employee_id TEXT NOT NULL,
            full_name TEXT NOT NULL,
            department TEXT NOT NULL,
            email TEXT DEFAULT '',
            phone TEXT DEFAULT '',
            designation TEXT DEFAULT '',
            status TEXT NOT NULL,
            face_sample_count INTEGER DEFAULT 0,
            facenet_sample_count INTEGER DEFAULT 0,
            voice_sample_count INTEGER DEFAULT 0,
            face_liveness_passed INTEGER DEFAULT 0,
            voice_liveness_passed INTEGER DEFAULT 0,
            metadata_json TEXT DEFAULT '{}',
            created_by TEXT DEFAULT 'admin',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            expires_at DATETIME
        )
    """)

    # 5. Model registry (versioned federated & encoder models)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_registry (
            model_id TEXT PRIMARY KEY,
            model_version TEXT NOT NULL,
            model_type TEXT NOT NULL,
            bundle_type TEXT,
            protocol TEXT,
            face_encoder_required TEXT NOT NULL,
            voice_encoder_required TEXT NOT NULL,
            face_input_dim INTEGER NOT NULL,
            voice_input_dim INTEGER NOT NULL,
            projection_dim INTEGER NOT NULL,
            artifact_path TEXT NOT NULL,
            artifact_sha256 TEXT,
            calibration_json TEXT DEFAULT '{}',
            fusion_weights_json TEXT DEFAULT '{}',
            thresholds_json TEXT DEFAULT '{}',
            status TEXT NOT NULL,
            is_active INTEGER DEFAULT 0,
            compatibility_notes TEXT DEFAULT '',
            registered_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            activated_at DATETIME
        )
    """)

    # 6. Authentication sessions audit (strictly no raw embeddings stored here)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS auth_sessions (
            session_id TEXT PRIMARY KEY,
            device_name TEXT NOT NULL,
            auth_mode TEXT NOT NULL,
            state TEXT NOT NULL,
            candidate_employee_uid TEXT,
            candidate_employee_id TEXT,
            candidate_name TEXT,
            face_quality_passed INTEGER,
            face_liveness_passed INTEGER,
            face_liveness_score REAL,
            native_face_similarity REAL,
            voice_quality_passed INTEGER,
            voice_liveness_passed INTEGER,
            voice_liveness_score REAL,
            native_voice_similarity REAL,
            projected_face_similarity REAL,
            projected_voice_similarity REAL,
            calibrated_face_score REAL,
            calibrated_voice_score REAL,
            fused_score REAL,
            applied_threshold REAL,
            model_version TEXT,
            decision_policy TEXT,
            final_decision TEXT,
            failure_reason TEXT,
            evaluation_only INTEGER DEFAULT 0,
            voice_attempts INTEGER DEFAULT 0,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            expires_at DATETIME
        )
    """)

    # 7. Migration log table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS legacy_migration_log (
            migration_key TEXT PRIMARY KEY,
            details TEXT,
            applied_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 8. Backfill employee_uid and status flags for existing users
    cursor.execute("SELECT id, employee_id, name, employee_uid FROM users")
    users = cursor.fetchall()
    for row in users:
        uid = row[3]
        if not uid:
            uid = str(uuid.uuid4())
            cursor.execute(
                """
                UPDATE users
                SET employee_uid = ?,
                    face_status = CASE WHEN sample_count > 0 THEN 'READY' ELSE 'PENDING' END,
                    enrollment_status = CASE WHEN sample_count > 0 THEN 'FACE_CAPTURED' ELSE 'PENDING' END
                WHERE id = ?
                """,
                (uid, row[0]),
            )
            cursor.execute(
                "UPDATE attendance_logs SET employee_uid = ? WHERE employee_id = ? AND employee_uid IS NULL",
                (uid, row[1]),
            )

    # 9. Hash legacy kiosk plaintext PINs safely (keep pin_code column as redacted marker)
    cursor.execute("SELECT id, pin_code, pin_hash FROM kiosks")
    for k_id, pin_plain, pin_hash in cursor.fetchall():
        if not pin_hash and pin_plain and not pin_plain.startswith("scrypt$"):
            cursor.execute(
                "UPDATE kiosks SET pin_hash = ?, pin_code = 'HASHED' WHERE id = ?",
                (hash_secret(pin_plain), k_id),
            )

    # 10. One-time idempotent import of legacy face_db.npz into biometric_templates
    cursor.execute("SELECT 1 FROM legacy_migration_log WHERE migration_key = 'import_legacy_face_npz_v1'")
    if not cursor.fetchone() and os.path.isfile(legacy_gallery_path):
        imported = 0
        try:
            data = np.load(legacy_gallery_path, allow_pickle=False)
            names = [str(n) for n in data["names"]]
            embs = data["embs"].astype(np.float32)

            cursor.execute("SELECT employee_uid, employee_id, name FROM users")
            by_name: dict[str, list[tuple[str, str]]] = {}
            for uid, emp_id, name in cursor.fetchall():
                if uid:
                    by_name.setdefault(name, []).append((uid, emp_id))

            per_user_idx: dict[str, int] = {}
            for n, vec in zip(names, embs):
                matches = by_name.get(n, [])
                if len(matches) != 1:
                    # Do not guess ambiguous/orphaned legacy names
                    continue
                uid, emp_id = matches[0]
                idx = per_user_idx.get(uid, 0)
                per_user_idx[uid] = idx + 1
                try:
                    blob = serialize_embedding(vec, expected_dim=512)
                except Exception:
                    continue
                tid = f"legacy_if_{uid}_{idx}"
                cursor.execute(
                    """
                    INSERT OR IGNORE INTO biometric_templates (
                        template_id, employee_uid, employee_id, modality,
                        encoder_name, encoder_version, preprocessing_profile,
                        embedding_dim, embedding_blob, sample_index,
                        quality_json, enrollment_session_id, is_active
                    ) VALUES (?, ?, ?, 'face', ?, 'buffalo_l_legacy', ?, 512, ?, ?, '{"source":"legacy_face_db.npz"}', 'legacy_import', 1)
                    """,
                    (
                        tid,
                        uid,
                        emp_id,
                        ENCODER_INSIGHTFACE_ARCFACE,
                        PREPROC_FACE_INSIGHTFACE_SCRFD_V1,
                        blob,
                        idx,
                    ),
                )
                imported += cursor.rowcount
            cursor.execute(
                "INSERT INTO legacy_migration_log (migration_key, details) VALUES ('import_legacy_face_npz_v1', ?)",
                (f"imported={imported}",),
            )
            log.info("Imported %d legacy InsightFace embeddings from %s", imported, legacy_gallery_path)
        except Exception as e:
            log.warning("Legacy face_db.npz import skipped: %s", e)

    # 11. Seed multimodal/federated default settings (INSERT OR IGNORE preserves existing values)
    extra_settings = {
        "app_mode": "EVALUATION",
        "decision_policy": "REFERENCE_FUSION",
        "native_voice_thresh": "0.65",
        "voice_preprocessing_profile": "voice_krishna_v1_enhanced_vad",
        "production_admission_enabled": "false",
        "aasist_enforced": "true",
    }
    for k, v in extra_settings.items():
        cursor.execute("INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)", (k, v))

    conn.commit()
