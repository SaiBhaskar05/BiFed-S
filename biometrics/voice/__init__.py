"""Integrated 6-stage voice authentication pipeline (ported from BiFed-S VoiceModule)."""
from .audio_standardization import StandardizationResult, standardize_audio
from .aasist import AASISTAdapter
from .deepfilternet import DeepFilterNet3Adapter
from .silero_vad import SileroVADAdapter
from .ecapa_provider import ECAPAEmbeddingProvider
from .pipeline import VoicePipeline, VoicePipelineResult, VoiceStageStatus

__all__ = [
    "StandardizationResult",
    "standardize_audio",
    "AASISTAdapter",
    "DeepFilterNet3Adapter",
    "SileroVADAdapter",
    "ECAPAEmbeddingProvider",
    "VoicePipeline",
    "VoicePipelineResult",
    "VoiceStageStatus",
]
