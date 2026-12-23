"""Centralized, environment-backed configuration for BiFed-S."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv_if_available() -> None:
    env_path = BASE_DIR / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=False)
    except ImportError:
        # Lightweight fallback parser for simple KEY=VALUE lines
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


_load_dotenv_if_available()


def _resolve_session_secret() -> str:
    env_secret = os.getenv("BIFEDS_SESSION_SECRET", "").strip()
    if env_secret and len(env_secret) >= 24:
        return env_secret
    # Persistent local runtime secret stored outside static/public folders
    secret_file = BASE_DIR / "private_media" / ".session_secret"
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    if secret_file.is_file():
        stored = secret_file.read_text(encoding="utf-8").strip()
        if len(stored) >= 32:
            return stored
    generated = secrets.token_hex(32)
    secret_file.write_text(generated, encoding="utf-8")
    return generated


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class AppSettings:
    # Application mode: LEGACY_FACE | ENROLLMENT | EVALUATION | FEDERATED_MULTIMODAL
    app_mode: str = field(default_factory=lambda: os.getenv("BIFEDS_APP_MODE", "EVALUATION").upper())
    # Admission policy: REFERENCE_FUSION | STRICT_MULTIMODAL
    decision_policy: str = field(default_factory=lambda: os.getenv("BIFEDS_DECISION_POLICY", "REFERENCE_FUSION").upper())
    # Safe evaluation flag: when True, multimodal tests log auth session without marking real attendance
    production_admission_enabled: bool = field(
        default_factory=lambda: _env_bool("BIFEDS_PRODUCTION_ADMISSION_ENABLED", False)
    )
    # Federated remote training/sync disabled by default (privacy-first)
    fl_remote_enabled: bool = field(default_factory=lambda: _env_bool("BIFEDS_FL_REMOTE_ENABLED", False))
    fl_server_url: str = field(default_factory=lambda: os.getenv("BIFEDS_FL_SERVER_URL", ""))
    fl_client_id: str = field(default_factory=lambda: os.getenv("BIFEDS_FL_CLIENT_ID", "edge-kiosk-01"))

    # Security
    session_secret: str = field(default_factory=_resolve_session_secret)
    session_max_age_sec: int = int(os.getenv("BIFEDS_SESSION_MAX_AGE_SEC", str(86400 * 7)))
    cookie_https_only: bool = field(default_factory=lambda: _env_bool("BIFEDS_COOKIE_HTTPS_ONLY", False))
    default_admin_username: str = field(default_factory=lambda: os.getenv("BIFEDS_DEFAULT_ADMIN_USER", "admin"))
    default_admin_password: str = field(default_factory=lambda: os.getenv("BIFEDS_DEFAULT_ADMIN_PASS", "admin123"))
    default_kiosk_pin: str = field(default_factory=lambda: os.getenv("BIFEDS_DEFAULT_KIOSK_PIN", "1234"))

    # Paths
    db_path: Path = field(default_factory=lambda: BASE_DIR / os.getenv("BIFEDS_DB_PATH", "attendance_system.db"))
    legacy_face_gallery_path: Path = field(default_factory=lambda: BASE_DIR / "face_db.npz")
    private_media_dir: Path = field(default_factory=lambda: BASE_DIR / "private_media")
    avatars_dir: Path = field(default_factory=lambda: BASE_DIR / "private_media" / "avatars")
    verifications_dir: Path = field(default_factory=lambda: BASE_DIR / "private_media" / "verifications")
    temp_audio_dir: Path = field(default_factory=lambda: BASE_DIR / "private_media" / "temp_audio")
    legacy_uploads_dir: Path = field(default_factory=lambda: BASE_DIR / "uploads")

    # Model directories
    voice_models_dir: Path = field(default_factory=lambda: BASE_DIR / "models" / "voice")
    federated_models_dir: Path = field(default_factory=lambda: BASE_DIR / "models" / "federated")
    federated_incoming_dir: Path = field(default_factory=lambda: BASE_DIR / "models" / "federated" / "incoming")
    federated_active_dir: Path = field(default_factory=lambda: BASE_DIR / "models" / "federated" / "active")
    federated_previous_dir: Path = field(default_factory=lambda: BASE_DIR / "models" / "federated" / "previous")

    # Face runtime
    face_det_size: Tuple[int, int] = (320, 320)
    enable_facenet_provider: bool = field(default_factory=lambda: _env_bool("BIFEDS_ENABLE_FACENET", True))
    required_face_encoder_for_fl: str = field(
        default_factory=lambda: os.getenv("BIFEDS_FL_FACE_ENCODER", "facenet_vggface2_inceptionresnetv1")
    )
    enroll_face_target_samples: int = int(os.getenv("BIFEDS_ENROLL_FACE_SAMPLES", "5"))
    enroll_face_min_samples: int = int(os.getenv("BIFEDS_ENROLL_FACE_MIN_SAMPLES", "2"))
    # Avoid 5 near-identical consecutive frames during enrollment (max cosine similarity between accepted frames)
    enroll_face_diversity_max_sim: float = float(os.getenv("BIFEDS_ENROLL_FACE_MAX_DUP_SIM", "0.992"))

    # Voice runtime
    voice_antispoof_provider: str = field(
        default_factory=lambda: os.getenv("BIFEDS_VOICE_ANTISPOOF", "deepfake_guard_base").lower()
    )
    voice_preprocessing_profile: str = field(
        default_factory=lambda: os.getenv("BIFEDS_VOICE_PREPROC_PROFILE", "voice_krishna_v1_enhanced_vad")
    )
    enroll_voice_target_samples: int = int(os.getenv("BIFEDS_ENROLL_VOICE_SAMPLES", "3"))
    native_voice_threshold: float = float(os.getenv("BIFEDS_NATIVE_VOICE_THRESHOLD", "0.65"))
    require_aasist_for_auth: bool = field(default_factory=lambda: _env_bool("BIFEDS_REQUIRE_AASIST", True))
    require_deepfilternet_for_profile: bool = field(
        default_factory=lambda: _env_bool("BIFEDS_REQUIRE_DEEPFILTERNET", False)
    )
    voice_target_sr: int = 16000
    voice_min_duration_sec: float = 1.0
    voice_max_duration_sec: float = 30.0
    voice_min_speech_sec: float = 0.5
    voice_min_peak: float = 0.008
    voice_min_rms: float = 0.0018
    voice_min_snr_db: float = 3.0
    voice_peak_norm: float = 0.95
    voice_max_upload_bytes: int = 25 * 1024 * 1024  # 25 MB
    image_max_upload_bytes: int = 8 * 1024 * 1024   # 8 MB

    # Session limits
    auth_session_ttl_sec: int = int(os.getenv("BIFEDS_AUTH_SESSION_TTL_SEC", "90"))
    enroll_session_ttl_sec: int = int(os.getenv("BIFEDS_ENROLL_SESSION_TTL_SEC", "900"))
    voice_max_retries: int = int(os.getenv("BIFEDS_VOICE_MAX_RETRIES", "2"))
    # Template selection policy for single-ref FL verify(): medoid
    template_selection_policy: str = field(
        default_factory=lambda: os.getenv("BIFEDS_TEMPLATE_POLICY", "medoid")
    )

    # STRICT_MULTIMODAL optional policy gates (None means NOT configured / unapproved)
    strict_face_min_cosine: float | None = field(
        default_factory=lambda: float(os.environ["BIFEDS_STRICT_FACE_MIN_COSINE"])
        if os.getenv("BIFEDS_STRICT_FACE_MIN_COSINE") else None
    )
    strict_voice_min_cosine: float | None = field(
        default_factory=lambda: float(os.environ["BIFEDS_STRICT_VOICE_MIN_COSINE"])
        if os.getenv("BIFEDS_STRICT_VOICE_MIN_COSINE") else None
    )

    # CPU thread tuning (conservative default for 4-core i5-1135G7 / 8GB RAM)
    preload_models_on_startup: bool = field(default_factory=lambda: _env_bool("BIFEDS_PRELOAD_MODELS", True))
    onnx_intra_op_threads: int = int(os.getenv("BIFEDS_ONNX_THREADS", "2"))
    torch_num_threads: int = int(os.getenv("BIFEDS_TORCH_THREADS", "2"))
    temp_retention_seconds: int = int(os.getenv("BIFEDS_TEMP_RETENTION_SEC", "300"))

    def ensure_dirs(self) -> None:
        for d in (
            self.private_media_dir,
            self.avatars_dir,
            self.verifications_dir,
            self.temp_audio_dir,
            self.voice_models_dir / "aasist",
            self.voice_models_dir / "deepfilternet3",
            self.voice_models_dir / "ecapa_tdnn",
            self.federated_incoming_dir,
            self.federated_active_dir,
            self.federated_previous_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


settings = AppSettings()
settings.ensure_dirs()
