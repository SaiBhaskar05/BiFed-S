"""Compatibility validation rules for incoming federated model bundles."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

import torch

from biometrics.embeddings import (
    ENCODER_ECAPA_VOXCELEB,
    ENCODER_FACENET_VGGFACE2,
)
from .model_contract import EXPECTED_BUNDLE_TYPE


@dataclass
class CompatibilityReport:
    compatible: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    detected_bundle_type: str = ""
    detected_protocol: str = ""
    face_in_dim: int = 0
    voice_in_dim: int = 0
    projection_dim: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "compatible": self.compatible,
            "errors": self.errors,
            "warnings": self.warnings,
            "detected_bundle_type": self.detected_bundle_type,
            "detected_protocol": self.detected_protocol,
            "face_in_dim": self.face_in_dim,
            "voice_in_dim": self.voice_in_dim,
            "projection_dim": self.projection_dim,
        }


def _is_finite_number(val: Any) -> bool:
    try:
        f = float(val)
        return math.isfinite(f)
    except Exception:
        return False


def validate_bundle_compatibility(
    bundle: Any,
    manifest: Dict[str, Any] | None = None,
    *,
    expected_face_dim: int = 512,
    expected_voice_dim: int = 192,
    expected_proj_dim: int = 128,
) -> CompatibilityReport:
    """Strictly validate a loaded FL checkpoint dict before activation."""
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(bundle, dict):
        return CompatibilityReport(
            compatible=False,
            errors=[f"Expected trusted state-dict bundle dict, got {type(bundle).__name__}."],
        )

    bundle_type = str(bundle.get("bundle_type", ""))
    protocol = str(bundle.get("protocol", ""))
    if bundle_type != EXPECTED_BUNDLE_TYPE:
        if manifest and manifest.get("allow_bundle_type") == bundle_type and bundle_type:
            warnings.append(f"Non-standard bundle_type '{bundle_type}' allowed by manifest.")
        else:
            errors.append(
                f"Incompatible bundle_type: got '{bundle_type}', expected '{EXPECTED_BUNDLE_TYPE}'."
            )

    modalities = bundle.get("modalities")
    if not isinstance(modalities, dict) or "face" not in modalities or "voice" not in modalities:
        errors.append("Bundle missing 'modalities.face' and/or 'modalities.voice'.")
        return CompatibilityReport(False, errors, warnings, bundle_type, protocol)

    face_mod = modalities["face"]
    voice_mod = modalities["voice"]
    f_cfg = face_mod.get("config", {})
    v_cfg = voice_mod.get("config", {})

    f_in = int(f_cfg.get("in_dim", 0))
    v_in = int(v_cfg.get("in_dim", 0))
    f_emb = int(f_cfg.get("emb_dim", 0))
    v_emb = int(v_cfg.get("emb_dim", 0))

    if f_in != expected_face_dim:
        errors.append(f"Face input dim mismatch: got {f_in}, expected {expected_face_dim} (rejecting 4096-d legacy models).")
    if v_in != expected_voice_dim:
        errors.append(f"Voice input dim mismatch: got {v_in}, expected {expected_voice_dim}.")
    if f_emb != expected_proj_dim or v_emb != expected_proj_dim:
        errors.append(f"Projection dim mismatch: face={f_emb}, voice={v_emb}, expected {expected_proj_dim}.")

    # Validate state_dict tensors are finite
    for mod_name, mod_dict in (("face", face_mod), ("voice", voice_mod)):
        sd = mod_dict.get("model_state_dict")
        if not isinstance(sd, dict) or not sd:
            errors.append(f"Modality '{mod_name}' missing model_state_dict.")
            continue
        required_enc = {"encoder.0.weight", "encoder.0.bias", "encoder.1.weight", "encoder.1.bias", "encoder.4.weight", "encoder.4.bias"}
        missing = required_enc - set(sd.keys())
        if missing:
            errors.append(f"Modality '{mod_name}' missing encoder keys: {sorted(missing)}")
        for k, tensor in sd.items():
            if not torch.is_tensor(tensor):
                errors.append(f"Modality '{mod_name}' key '{k}' is not a Tensor.")
            elif not torch.isfinite(tensor).all():
                errors.append(f"Modality '{mod_name}' key '{k}' contains NaN/Inf weights.")

    # Validate fusion weights, calibration, and thresholds
    fusion = bundle.get("fusion", {})
    if not isinstance(fusion, dict):
        errors.append("Bundle missing 'fusion' section.")
    else:
        weights = fusion.get("weights", {})
        wf = weights.get("face")
        wv = weights.get("voice")
        if not (_is_finite_number(wf) and _is_finite_number(wv)):
            errors.append("Fusion weights missing or non-finite.")
        elif float(wf) < 0 or float(wv) < 0 or (float(wf) + float(wv)) <= 0:
            errors.append(f"Invalid fusion weights: face={wf}, voice={wv}.")

        cal = fusion.get("calibration", {})
        for prefix in ("face", "voice"):
            lo, hi = cal.get(f"{prefix}_min"), cal.get(f"{prefix}_max")
            if not (_is_finite_number(lo) and _is_finite_number(hi)):
                errors.append(f"Missing or non-finite calibration bounds for {prefix}.")
            elif float(hi) <= float(lo):
                errors.append(f"Invalid calibration range for {prefix}: min={lo}, max={hi}.")

        thresh = fusion.get("thresholds", {})
        if not _is_finite_number(thresh.get("fused_eer")):
            errors.append("Missing or non-finite fusion threshold 'fused_eer'.")

    # Manifest encoder verification
    if manifest:
        req_f = manifest.get("face_encoder_required")
        req_v = manifest.get("voice_encoder_required")
        if req_f and req_f != ENCODER_FACENET_VGGFACE2:
            warnings.append(f"Manifest specifies non-default face encoder '{req_f}'.")
        if req_v and req_v != ENCODER_ECAPA_VOXCELEB:
            warnings.append(f"Manifest specifies non-default voice encoder '{req_v}'.")
    else:
        warnings.append(
            "No accompanying manifest.json found; assuming verified reference encoder contract "
            f"({ENCODER_FACENET_VGGFACE2} + {ENCODER_ECAPA_VOXCELEB})."
        )

    return CompatibilityReport(
        compatible=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        detected_bundle_type=bundle_type,
        detected_protocol=protocol,
        face_in_dim=f_in,
        voice_in_dim=v_in,
        projection_dim=f_emb,
    )
