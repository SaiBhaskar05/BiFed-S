"""Safe federated model loader (enforces torch weights_only=True, rejects raw pickles)."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from biometrics.embeddings import (
    ENCODER_ECAPA_VOXCELEB,
    ENCODER_FACENET_VGGFACE2,
    PREPROC_FACE_FACENET_MTCNN_V1,
    PREPROC_VOICE_FL_RAW_16K_V1,
)
from biometrics.monitoring import monitor
from .compatibility import CompatibilityReport, validate_bundle_compatibility
from .model_contract import BiometricProjectionNet, ModelContract


@dataclass
class LoadedFederatedModel:
    contract: ModelContract
    face_model: BiometricProjectionNet
    voice_model: BiometricProjectionNet
    device: torch.device
    artifact_path: Path
    compatibility: CompatibilityReport
    raw_metadata: Dict[str, Any]


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class FederatedModelLoader:
    """Loads trusted .pt state-dict bundles strictly with weights_only=True."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device(
            "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        )

    def load(
        self,
        model_path: str | Path,
        manifest_path: Optional[str | Path] = None,
    ) -> LoadedFederatedModel:
        path = Path(model_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Federated model file not found: {path}")
        if path.suffix.lower() != ".pt":
            raise ValueError(
                f"Refusing to load '{path.suffix}' file. Only trusted .pt state-dict bundles are allowed (no .pkl)."
            )

        manifest: Optional[Dict[str, Any]] = None
        if manifest_path is None:
            candidate = path.parent / "manifest.json"
            if candidate.is_file():
                manifest_path = candidate
        if manifest_path is not None and Path(manifest_path).is_file():
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

        sha256 = compute_sha256(path)
        if manifest and manifest.get("artifact_sha256"):
            expected_sha = str(manifest["artifact_sha256"]).lower().strip()
            if expected_sha and expected_sha != sha256.lower():
                raise ValueError(
                    f"Model integrity check failed: sha256 mismatch "
                    f"(expected {expected_sha[:12]}..., got {sha256[:12]}...)."
                )

        t0 = time.perf_counter()
        # Safe tensor-only deserialization — blocks arbitrary pickle execution!
        bundle = torch.load(str(path), map_location=self.device, weights_only=True)
        compat = validate_bundle_compatibility(bundle, manifest)
        if not compat.compatible:
            raise ValueError("Incompatible federated model: " + "; ".join(compat.errors))

        face_mod = bundle["modalities"]["face"]
        voice_mod = bundle["modalities"]["voice"]
        f_cfg = face_mod["config"]
        v_cfg = voice_mod["config"]

        face_model = BiometricProjectionNet(
            in_dim=int(f_cfg["in_dim"]),
            num_classes=int(f_cfg["num_classes"]),
            hidden_dim=int(f_cfg["hidden_dim"]),
            emb_dim=int(f_cfg["emb_dim"]),
            dropout=float(f_cfg["dropout"]),
            scale=float(f_cfg["arcface_scale"]),
            margin=float(f_cfg["arcface_margin"]),
        ).to(self.device)
        face_model.load_state_dict(face_mod["model_state_dict"], strict=True)
        face_model.eval()

        voice_model = BiometricProjectionNet(
            in_dim=int(v_cfg["in_dim"]),
            num_classes=int(v_cfg["num_classes"]),
            hidden_dim=int(v_cfg["hidden_dim"]),
            emb_dim=int(v_cfg["emb_dim"]),
            dropout=float(v_cfg["dropout"]),
            scale=float(v_cfg["arcface_scale"]),
            margin=float(v_cfg["arcface_margin"]),
        ).to(self.device)
        voice_model.load_state_dict(voice_mod["model_state_dict"], strict=True)
        voice_model.eval()

        fusion = bundle["fusion"]
        model_version = (
            str(manifest["model_version"])
            if manifest and manifest.get("model_version")
            else f"{bundle.get('protocol', 'unknown')}_{sha256[:8]}"
        )

        contract = ModelContract(
            model_version=model_version,
            bundle_type=str(bundle.get("bundle_type", "")),
            protocol=str(bundle.get("protocol", "")),
            face_encoder_required=str(manifest.get("face_encoder_required", ENCODER_FACENET_VGGFACE2)) if manifest else ENCODER_FACENET_VGGFACE2,
            voice_encoder_required=str(manifest.get("voice_encoder_required", ENCODER_ECAPA_VOXCELEB)) if manifest else ENCODER_ECAPA_VOXCELEB,
            face_preprocessing_profile=str(manifest.get("face_preprocessing_profile", PREPROC_FACE_FACENET_MTCNN_V1)) if manifest else PREPROC_FACE_FACENET_MTCNN_V1,
            voice_preprocessing_profile=str(manifest.get("voice_preprocessing_profile", PREPROC_VOICE_FL_RAW_16K_V1)) if manifest else PREPROC_VOICE_FL_RAW_16K_V1,
            face_in_dim=int(f_cfg["in_dim"]),
            face_hidden_dim=int(f_cfg["hidden_dim"]),
            voice_in_dim=int(v_cfg["in_dim"]),
            voice_hidden_dim=int(v_cfg["hidden_dim"]),
            projection_dim=int(f_cfg["emb_dim"]),
            face_dropout=float(f_cfg["dropout"]),
            voice_dropout=float(v_cfg["dropout"]),
            arcface_scale=float(f_cfg["arcface_scale"]),
            arcface_margin=float(f_cfg["arcface_margin"]),
            face_num_classes=int(f_cfg["num_classes"]),
            voice_num_classes=int(v_cfg["num_classes"]),
            fusion_weights={
                "face": float(fusion["weights"]["face"]),
                "voice": float(fusion["weights"]["voice"]),
            },
            calibration={k: float(v) for k, v in fusion["calibration"].items()},
            thresholds={k: float(v) for k, v in fusion["thresholds"].items()},
            template_selection_policy=str(manifest.get("template_selection_policy", "medoid")) if manifest else "medoid",
            artifact_sha256=sha256,
            extra_metadata={
                "face_val_metrics": face_mod.get("val_metrics"),
                "voice_val_metrics": voice_mod.get("val_metrics"),
                "fusion_val_metrics": fusion.get("val_metrics"),
            },
        )

        monitor.record_model_load("federated_projection_bundle", (time.perf_counter() - t0) * 1000)
        return LoadedFederatedModel(
            contract=contract,
            face_model=face_model,
            voice_model=voice_model,
            device=self.device,
            artifact_path=path,
            compatibility=compat,
            raw_metadata=manifest or {},
        )
