# Database Migration Guide

## 1. Backward-Compatible Schema Strategy

Migrations live in `biometrics/database_migration.py` and execute idempotently during `database.init_db()`. Pre-integration backup is saved under `backups/pre_integration_20261219/`.

### Existing Tables Extended (Non-Destructive `ALTER TABLE`)
- **`kiosks`:** added `pin_hash` (salted `scrypt`). Legacy plaintext PINs are hashed and redacted to `'HASHED'`.
- **`users`:** added `employee_uid` (immutable UUID, unique index), `designation`, `enrollment_status`, `face_status`, `voice_status`, `federated_ready`.
- **`attendance_logs`:** added `employee_uid`, `auth_session_id` (unique partial index for idempotency), `auth_mode`, `model_version`, `voice_similarity`, `fused_score`, `voice_liveness_score`, `decision_policy`.

### New Tables Added
- **`biometric_templates`:** float32 BLOB storage tagged with `employee_uid`, `modality`, `encoder_name`, `encoder_version`, `preprocessing_profile`, `embedding_dim`, `sample_index`, `quality_json`, `enrollment_session_id`.
- **`enrollment_sessions`:** tracks 5-step guided wizard state with independent face/voice counters and expiration.
- **`model_registry`:** versioned FL and encoder metadata table.
- **`auth_sessions`:** full audit trail of authentication attempts (strictly no raw embeddings).
- **`legacy_migration_log`:** records one-time idempotent imports.

## 2. Verified Migration Test (Run on Copy of `d:\fed\attendance_system.db`)
- **Before:** `admins=1`, `kiosks=1`, `users=1`, `attendance_logs=18`, `settings=6`
- **After:** `admins=1`, `kiosks=1`, `users=1`, `attendance_logs=18`, `settings=11`, `biometric_templates=5`
- **Orphaned legacy entries:** 7 unmatched entries in `face_db.npz` were **not** guessed onto any user; `face_db.npz` remains intact on disk.
- **Kiosk PIN:** redacted to `'HASHED'` and verified `scrypt$` hash created.
- **Admin password:** legacy unsalted SHA-256 transparently upgrades to salted `scrypt$` on first successful login.
