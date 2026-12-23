"""Singleton runtime container wiring all face, voice, FL, fusion, and auth services."""
from __future__ import annotations

import threading
from typing import Optional

import database as db
from face_system import Config, Gallery
from biometrics.config import settings
from biometrics.face import (
    FaceAntiSpoofAdapter,
    FaceDetectorAdapter,
    FaceNetEmbeddingProvider,
    InsightFaceEmbeddingProvider,
)
from biometrics.federated import (
    FederatedModelLoader,
    FederatedModelManager,
    LocalFederatedClient,
    LocalModelUpdateBoundary,
    ProjectionService,
)
from biometrics.fusion import FusionService
from biometrics.registry import EnrollmentService
from biometrics.authentication import AuthenticationService, SessionManager
from biometrics.voice import VoicePipeline


class BiFedSRuntime:
    """Lazy, thread-safe service graph ensuring each ML model loads at most once per worker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.cfg = Config(det_size=settings.face_det_size, db_path=str(settings.legacy_face_gallery_path))
        self.sync_thresholds_from_db()

        self.detector = FaceDetectorAdapter(self.cfg, lock=self._lock)
        self.anti_spoof = FaceAntiSpoofAdapter(self.cfg, lock=self._lock)
        self.insightface = InsightFaceEmbeddingProvider(self.detector)
        self.facenet = FaceNetEmbeddingProvider(device="cpu")
        self.voice = VoicePipeline()

        self.loader = FederatedModelLoader(device="cpu")
        self.projection = ProjectionService()
        self.model_manager = FederatedModelManager(loader=self.loader, projection=self.projection)
        self.model_manager.load_active_if_present()

        self.fl_client = LocalFederatedClient(self.model_manager)
        self.fl_update = LocalModelUpdateBoundary()
        self.fusion = FusionService(self.projection)
        self.auth_sessions = SessionManager(ttl_sec=settings.auth_session_ttl_sec)

        self.enrollment = EnrollmentService(
            detector=self.detector,
            anti_spoof=self.anti_spoof,
            insightface_provider=self.insightface,
            facenet_provider=self.facenet,
            voice_pipeline=self.voice,
        )
        self.authentication = AuthenticationService(
            detector=self.detector,
            anti_spoof=self.anti_spoof,
            insightface_provider=self.insightface,
            facenet_provider=self.facenet,
            voice_pipeline=self.voice,
            model_manager=self.model_manager,
            fusion_service=self.fusion,
            sessions=self.auth_sessions,
        )
        self._legacy_gallery: Optional[Gallery] = None
        self._preload_lock = threading.Lock()
        self.preload_status: dict = {"state": "idle", "current": None, "error": None}

    def load_all_models(self) -> dict:
        """Thread-safe eager preload of all local face and voice models."""
        with self._preload_lock:
            self.preload_status = {"state": "loading", "current": "Starting", "error": None}
            steps = [
                ("InsightFace SCRFD + ArcFace", self.detector.load),
                ("MiniFASNet V2 + V1SE", self.anti_spoof.load),
                ("FaceNet VGGFace2", self.facenet.load),
                ("DeepfakeGuard Base (XLS-R INT8)", self.voice.antispoof.load),
                ("DeepFilterNet3", self.voice.deepfilter.load),
                ("Silero VAD", self.voice.vad.load),
                ("ECAPA-TDNN", self.voice.ecapa.load),
                ("Whisper STT (Challenge Verify)", self._load_whisper_stt),
            ]
            try:
                for label, fn in steps:
                    self.preload_status = {"state": "loading", "current": label, "error": None}
                    fn()
                self.preload_status = {"state": "ready", "current": None, "error": None}
            except Exception as e:
                self.preload_status = {"state": "error", "current": None, "error": str(e)}
            return dict(self.preload_status)

    @staticmethod
    def _load_whisper_stt() -> bool:
        from biometrics.voice.challenge import get_stt
        return get_stt().load()

    def get_legacy_gallery(self) -> Gallery:
        with self._lock:
            if self._legacy_gallery is None:
                self._legacy_gallery = Gallery(self.cfg.db_path, self.cfg)
            return self._legacy_gallery

    def sync_thresholds_from_db(self) -> None:
        s = db.get_settings()
        if "match_thresh" in s:
            self.cfg.match_thresh = float(s["match_thresh"])
        if "margin" in s:
            self.cfg.margin = float(s["margin"])
        if "live_score_thresh" in s:
            self.cfg.live_score_thresh = float(s["live_score_thresh"])


_runtime_lock = threading.Lock()
_runtime: Optional[BiFedSRuntime] = None


def get_runtime() -> BiFedSRuntime:
    global _runtime
    if _runtime is None:
        with _runtime_lock:
            if _runtime is None:
                _runtime = BiFedSRuntime()
    return _runtime
