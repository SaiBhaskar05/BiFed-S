"""Face detection, quality, anti-spoofing, dual embedding providers, and identification."""
from .detector import FaceDetectorAdapter
from .quality import FaceQualityChecker
from .anti_spoof import FaceAntiSpoofAdapter
from .insightface_provider import InsightFaceEmbeddingProvider
from .facenet_provider import FaceNetEmbeddingProvider
from .identification import FaceCandidateIdentifier

__all__ = [
    "FaceDetectorAdapter",
    "FaceQualityChecker",
    "FaceAntiSpoofAdapter",
    "InsightFaceEmbeddingProvider",
    "FaceNetEmbeddingProvider",
    "FaceCandidateIdentifier",
]
