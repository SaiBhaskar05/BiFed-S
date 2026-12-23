"""Modular voice presentation attack detection (PAD) providers for BiFed-S."""
from .base import AntiSpoofResult, VoiceAntiSpoofProvider
from .deepfake_guard import DeepfakeGuardProvider
from .aasist_baseline import AASISTBaselineProvider

__all__ = [
    "AntiSpoofResult",
    "VoiceAntiSpoofProvider",
    "DeepfakeGuardProvider",
    "AASISTBaselineProvider",
]
