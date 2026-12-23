"""Exact BiometricProjectionNet architecture & model contract (from Sai Teja's fl_models.py).

Verified against commit c991883353d31ce34199de0147f76b01ad8f2a98:
  - Face projection: 512 -> Linear(256) -> LayerNorm -> GELU -> Dropout(0.2) -> Linear(128) -> L2 norm
  - Voice projection: 192 -> Linear(192) -> LayerNorm -> GELU -> Dropout(0.2) -> Linear(128) -> L2 norm
  - ArcFaceHead retained strictly for state_dict compatibility (never used for open-set ID lookup)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

EXPECTED_BUNDLE_TYPE = "bifed_s_central_paired_clean_model"
EXPECTED_PROTOCOL = "real_same_person_paired_98id_68_15_15_decoupled_fedprox"


class ModelState(str, Enum):
    NOT_INSTALLED = "NOT_INSTALLED"
    LOADING = "LOADING"
    READY = "READY"
    INCOMPATIBLE = "INCOMPATIBLE"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    ERROR = "ERROR"


@dataclass(frozen=True)
class ModelContract:
    model_version: str
    bundle_type: str
    protocol: str
    face_encoder_required: str
    voice_encoder_required: str
    face_preprocessing_profile: str
    voice_preprocessing_profile: str
    face_in_dim: int
    face_hidden_dim: int
    voice_in_dim: int
    voice_hidden_dim: int
    projection_dim: int
    face_dropout: float
    voice_dropout: float
    arcface_scale: float
    arcface_margin: float
    face_num_classes: int
    voice_num_classes: int
    fusion_weights: Dict[str, float]
    calibration: Dict[str, float]
    thresholds: Dict[str, float]
    template_selection_policy: str = "medoid"
    artifact_sha256: str = ""
    extra_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "model_version": self.model_version,
            "bundle_type": self.bundle_type,
            "protocol": self.protocol,
            "face_encoder_required": self.face_encoder_required,
            "voice_encoder_required": self.voice_encoder_required,
            "face_preprocessing_profile": self.face_preprocessing_profile,
            "voice_preprocessing_profile": self.voice_preprocessing_profile,
            "face_in_dim": self.face_in_dim,
            "face_hidden_dim": self.face_hidden_dim,
            "voice_in_dim": self.voice_in_dim,
            "voice_hidden_dim": self.voice_hidden_dim,
            "projection_dim": self.projection_dim,
            "fusion_weights": self.fusion_weights,
            "calibration": self.calibration,
            "thresholds": self.thresholds,
            "template_selection_policy": self.template_selection_policy,
            "artifact_sha256": self.artifact_sha256,
        }


class ArcFaceHead(nn.Module):
    """Exact copy of Sai Teja's ArcFaceHead for strict state_dict compatibility."""

    def __init__(
        self,
        emb_dim: int,
        num_classes: int,
        scale: float = 30.0,
        margin: float = 0.20,
    ) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin

        self.weight = nn.Parameter(torch.empty(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(
        self, embeddings: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        w_norm = F.normalize(self.weight, p=2, dim=1)
        cos_theta = F.linear(embeddings, w_norm).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        if labels is None or self.margin <= 0.0:
            return cos_theta * self.scale
        sin_theta = torch.sqrt((1.0 - cos_theta.pow(2)).clamp(min=1e-8))
        phi = cos_theta * self.cos_m - sin_theta * self.sin_m
        phi = torch.where(cos_theta > self.th, phi, cos_theta - self.mm)
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        return torch.where(one_hot.bool(), phi, cos_theta) * self.scale


class BiometricProjectionNet(nn.Module):
    """Exact copy of Sai Teja's BiometricProjectionNet."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        emb_dim: int = 128,
        dropout: float = 0.2,
        scale: float = 30.0,
        margin: float = 0.20,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.emb_dim = emb_dim

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
        )
        self.head = ArcFaceHead(
            emb_dim=emb_dim,
            num_classes=num_classes,
            scale=scale,
            margin=margin,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, p=2, dim=-1)
        z = self.encoder(x)
        return F.normalize(z, p=2, dim=-1)

    def forward(
        self, x: torch.Tensor, labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        logits = self.head(z, labels=labels)
        return logits, z
