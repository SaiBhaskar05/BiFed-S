"""FaceNet (InceptionResnetV1 vggface2) 512-d embedding provider for FL compatibility.

Exact preprocessing verified from Sai Teja's scripts/05_embed_faces.py:
  - Input: RGB PIL Image converted from BGR frame
  - Detector/Aligner: MTCNN(image_size=160, margin=20, min_face_size=30,
      thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True)
  - Model: InceptionResnetV1(pretrained='vggface2').eval()
  - Output: 512-d L2-normalized float32 embedding
"""
from __future__ import annotations

import threading
import time
from typing import Optional
import cv2
import numpy as np

from biometrics.embeddings import (
    ENCODER_FACENET_VGGFACE2,
    PREPROC_FACE_FACENET_MTCNN_V1,
    l2_normalize,
    validate_embedding,
)
from biometrics.monitoring import monitor
from .insightface_provider import FaceEmbeddingResult


class FaceNetEmbeddingProvider:
    encoder_name = ENCODER_FACENET_VGGFACE2
    encoder_version = "facenet_pytorch_vggface2"
    preprocessing_profile = PREPROC_FACE_FACENET_MTCNN_V1
    embedding_dim = 512

    def __init__(self, device: str = "cpu") -> None:
        self._requested_device = device
        self._device = None
        self._mtcnn = None
        self._model = None
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None
        self._load_attempted = False

    @property
    def is_available(self) -> bool:
        return self._mtcnn is not None and self._model is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def load(self) -> bool:
        with self._lock:
            if self.is_available:
                return True
            self._load_attempted = True
            t0 = time.perf_counter()
            try:
                import torch
                from facenet_pytorch import MTCNN, InceptionResnetV1  # type: ignore

                dev = torch.device(
                    "cuda"
                    if self._requested_device == "cuda" and torch.cuda.is_available()
                    else "cpu"
                )
                self._device = dev
                self._mtcnn = MTCNN(
                    image_size=160,
                    margin=20,
                    min_face_size=30,
                    thresholds=[0.6, 0.7, 0.7],
                    factor=0.709,
                    post_process=True,
                    device=dev,
                )
                self._model = InceptionResnetV1(pretrained="vggface2").eval().to(dev)
                self._load_error = None
                monitor.record_model_load("facenet_vggface2", (time.perf_counter() - t0) * 1000)
                return True
            except ImportError as e:
                self._load_error = (
                    f"facenet-pytorch not installed ({e}). "
                    "Install optional FL face encoder dependencies via requirements-fl.txt."
                )
                return False
            except Exception as e:
                self._load_error = f"Failed to initialize FaceNet provider: {e}"
                return False

    def extract(self, bgr_frame: np.ndarray) -> Optional[FaceEmbeddingResult]:
        """Extract exact 512-d L2-normalized FaceNet embedding from an original BGR frame."""
        if not self.is_available and not self.load():
            raise RuntimeError(f"FaceNetEmbeddingProvider unavailable: {self._load_error}")

        import torch
        from PIL import Image

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        t0 = time.perf_counter()
        with self._lock:
            face_tensor = self._mtcnn(pil_img)
            if face_tensor is None:
                return None
            face_tensor = face_tensor.unsqueeze(0).to(self._device)
            with torch.no_grad():
                emb = self._model(face_tensor)
            emb = emb / emb.norm(dim=1, keepdim=True).clamp(min=1e-12)
            emb_np = emb.squeeze(0).detach().cpu().numpy().astype(np.float32)

        emb_np = validate_embedding(
            l2_normalize(emb_np),
            self.embedding_dim,
            encoder_name=self.encoder_name,
            require_unit_norm=True,
        )
        monitor.record_latency("facenet_extract", (time.perf_counter() - t0) * 1000)
        return FaceEmbeddingResult(
            embedding=emb_np,
            encoder_name=self.encoder_name,
            encoder_version=self.encoder_version,
            preprocessing_profile=self.preprocessing_profile,
            dim=self.embedding_dim,
        )

    def get_status(self) -> dict:
        return {
            "encoder_name": self.encoder_name,
            "encoder_version": self.encoder_version,
            "preprocessing_profile": self.preprocessing_profile,
            "embedding_dim": self.embedding_dim,
            "available": self.is_available,
            "load_attempted": self._load_attempted,
            "error": self._load_error,
        }
