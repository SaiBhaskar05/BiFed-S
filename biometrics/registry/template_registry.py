"""Unified SQLite BLOB biometric template store (never exposes raw vectors to UI)."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

import database as db
from biometrics.embeddings import (
    ENCODER_ECAPA_VOXCELEB,
    ENCODER_FACENET_VGGFACE2,
    ENCODER_INSIGHTFACE_ARCFACE,
    deserialize_embedding,
    select_representative_template,
    serialize_embedding,
)


@dataclass
class TemplateRecord:
    template_id: str
    employee_uid: str
    employee_id: str
    modality: str
    encoder_name: str
    encoder_version: str
    preprocessing_profile: str
    embedding_dim: int
    embedding: np.ndarray
    sample_index: int
    quality: Dict[str, Any]
    enrollment_session_id: Optional[str]


class TemplateRegistry:
    """Transactionally consistent registry for InsightFace, FaceNet, and ECAPA templates."""

    @staticmethod
    def save_templates_batch(
        *,
        employee_uid: str,
        employee_id: str,
        modality: str,
        encoder_name: str,
        encoder_version: str,
        preprocessing_profile: str,
        embedding_dim: int,
        embeddings: List[np.ndarray],
        quality_metadata: Optional[List[Dict[str, Any]]] = None,
        enrollment_session_id: Optional[str] = None,
        replace_existing: bool = True,
        conn=None,
    ) -> List[str]:
        """Atomically store validated L2-normalized float32 embeddings as SQLite BLOBs."""
        owns_conn = conn is None
        c = conn if conn is not None else db.get_db_connection()
        try:
            cur = c.cursor()
            if replace_existing:
                cur.execute(
                    """
                    UPDATE biometric_templates
                    SET is_active = 0
                    WHERE employee_uid = ? AND modality = ? AND encoder_name = ? AND is_active = 1
                    """,
                    (employee_uid, modality, encoder_name),
                )
            ids: List[str] = []
            for idx, vec in enumerate(embeddings):
                blob = serialize_embedding(vec, expected_dim=embedding_dim)
                tid = f"tpl_{uuid.uuid4().hex}"
                q_json = json.dumps(quality_metadata[idx] if quality_metadata and idx < len(quality_metadata) else {})
                cur.execute(
                    """
                    INSERT INTO biometric_templates (
                        template_id, employee_uid, employee_id, modality,
                        encoder_name, encoder_version, preprocessing_profile,
                        embedding_dim, embedding_blob, sample_index,
                        quality_json, enrollment_session_id, is_active
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        tid,
                        employee_uid,
                        employee_id,
                        modality,
                        encoder_name,
                        encoder_version,
                        preprocessing_profile,
                        int(embedding_dim),
                        blob,
                        idx,
                        q_json,
                        enrollment_session_id,
                    ),
                )
                ids.append(tid)
            if owns_conn:
                c.commit()
            return ids
        finally:
            if owns_conn:
                c.close()

    @staticmethod
    def get_employee_templates(
        employee_uid: str,
        *,
        modality: Optional[str] = None,
        encoder_name: Optional[str] = None,
        active_only: bool = True,
    ) -> List[TemplateRecord]:
        clauses = ["employee_uid = ?"]
        params: List[Any] = [employee_uid]
        if modality:
            clauses.append("modality = ?")
            params.append(modality)
        if encoder_name:
            clauses.append("encoder_name = ?")
            params.append(encoder_name)
        if active_only:
            clauses.append("is_active = 1")

        sql = f"""
            SELECT template_id, employee_uid, employee_id, modality, encoder_name,
                   encoder_version, preprocessing_profile, embedding_dim,
                   embedding_blob, sample_index, quality_json, enrollment_session_id
            FROM biometric_templates
            WHERE {' AND '.join(clauses)}
            ORDER BY modality, encoder_name, sample_index ASC
        """
        out: List[TemplateRecord] = []
        with db.get_db_connection() as conn:
            for r in conn.execute(sql, params).fetchall():
                emb = deserialize_embedding(r["embedding_blob"], expected_dim=int(r["embedding_dim"]))
                out.append(
                    TemplateRecord(
                        template_id=r["template_id"],
                        employee_uid=r["employee_uid"],
                        employee_id=r["employee_id"],
                        modality=r["modality"],
                        encoder_name=r["encoder_name"],
                        encoder_version=r["encoder_version"],
                        preprocessing_profile=r["preprocessing_profile"],
                        embedding_dim=int(r["embedding_dim"]),
                        embedding=emb,
                        sample_index=int(r["sample_index"]),
                        quality=json.loads(r["quality_json"] or "{}"),
                        enrollment_session_id=r["enrollment_session_id"],
                    )
                )
        return out

    @staticmethod
    def get_representative_template(
        employee_uid: str,
        *,
        modality: str,
        encoder_name: str,
        policy: str = "medoid",
    ) -> Optional[TemplateRecord]:
        templates = TemplateRegistry.get_employee_templates(
            employee_uid, modality=modality, encoder_name=encoder_name, active_only=True
        )
        if not templates:
            return None
        _, idx = select_representative_template([t.embedding for t in templates], policy=policy)
        return templates[idx]

    @staticmethod
    def get_face_gallery_entries(encoder_name: str = ENCODER_INSIGHTFACE_ARCFACE) -> List[Tuple[str, str, str, np.ndarray]]:
        """Return active (employee_uid, employee_id, name, embedding) tuples for 1:N candidate ID."""
        sql = """
            SELECT t.employee_uid, u.employee_id, u.name, t.embedding_dim, t.embedding_blob
            FROM biometric_templates t
            JOIN users u ON u.employee_uid = t.employee_uid
            WHERE t.modality = 'face'
              AND t.encoder_name = ?
              AND t.is_active = 1
              AND u.is_active = 1
            ORDER BY u.employee_id, t.sample_index ASC
        """
        entries: List[Tuple[str, str, str, np.ndarray]] = []
        with db.get_db_connection() as conn:
            for r in conn.execute(sql, (encoder_name,)).fetchall():
                try:
                    emb = deserialize_embedding(r["embedding_blob"], expected_dim=int(r["embedding_dim"]))
                    entries.append((r["employee_uid"], r["employee_id"], r["name"], emb))
                except Exception:
                    continue
        return entries

    @staticmethod
    def get_biometric_summary(employee_uid: str) -> Dict[str, Any]:
        """Return public biometric enrollment metadata WITHOUT raw embedding values."""
        sql = """
            SELECT modality, encoder_name, encoder_version, preprocessing_profile,
                   embedding_dim, COUNT(*) AS sample_count, MAX(created_at) AS latest_at
            FROM biometric_templates
            WHERE employee_uid = ? AND is_active = 1
            GROUP BY modality, encoder_name, encoder_version, preprocessing_profile, embedding_dim
        """
        encoders: List[Dict[str, Any]] = []
        has_insightface = False
        has_facenet = False
        has_voice = False
        with db.get_db_connection() as conn:
            for r in conn.execute(sql, (employee_uid,)).fetchall():
                item = dict(r)
                encoders.append(item)
                if item["encoder_name"] == ENCODER_INSIGHTFACE_ARCFACE and item["sample_count"] > 0:
                    has_insightface = True
                elif item["encoder_name"] == ENCODER_FACENET_VGGFACE2 and item["sample_count"] > 0:
                    has_facenet = True
                elif item["encoder_name"] == ENCODER_ECAPA_VOXCELEB and item["sample_count"] > 0:
                    has_voice = True

        return {
            "employee_uid": employee_uid,
            "has_insightface_face": has_insightface,
            "has_facenet_face": has_facenet,
            "has_ecapa_voice": has_voice,
            "multimodal_base_ready": has_insightface and has_voice,
            "federated_input_ready": has_facenet and has_voice,
            "encoders": encoders,
        }

    @staticmethod
    def delete_employee_templates(employee_uid: str, conn=None) -> int:
        owns_conn = conn is None
        c = conn if conn is not None else db.get_db_connection()
        try:
            cur = c.cursor()
            cur.execute("DELETE FROM biometric_templates WHERE employee_uid = ?", (employee_uid,))
            count = cur.rowcount
            if owns_conn:
                c.commit()
            return count
        finally:
            if owns_conn:
                c.close()
