# Model Handoff Requirements (for Sai Teja)

When delivering the final trained BiFed-S federated model package, place both files inside:

```text
models/federated/incoming/
├── central_biometric_model_paired.pt
└── manifest.json
```

## 1. Required Model File
- Format: PyTorch `.pt` state-dict bundle loadable strictly with `torch.load(..., weights_only=True)` (do **not** supply `.pkl` files).
- Required top-level keys:
  - `bundle_type`: `"bifed_s_central_paired_clean_model"`
  - `protocol`: string describing training protocol
  - `modalities.face`: `{ config, classes, model_state_dict, val_metrics }`
  - `modalities.voice`: `{ config, classes, model_state_dict, val_metrics }`
  - `fusion`: `{ weights: {face, voice}, calibration: {face_min, face_max, voice_min, voice_max}, thresholds: {fused_eer, face_eer, voice_eer}, val_metrics }`
- Expected dimensions (current contract): Face `512 → 256 → 128`, Voice `192 → 192 → 128`. Older `4096-d` VGG-Face bundles are rejected automatically.

## 2. Recommended `manifest.json` Schema

```json
{
  "model_version": "bifeds-paired-v1.0.0",
  "bundle_type": "bifed_s_central_paired_clean_model",
  "protocol": "real_same_person_paired_98id_68_15_15_decoupled_fedprox",
  "artifact_sha256": "<sha256 hex digest of .pt file>",
  "face_encoder_required": "facenet_vggface2_inceptionresnetv1",
  "face_encoder_revision": "facenet-pytorch vggface2",
  "face_preprocessing_profile": "mtcnn_160_margin20_rgb_postproc_v1",
  "voice_encoder_required": "speechbrain_spkrec_ecapa_voxceleb",
  "voice_encoder_revision": "speechbrain/spkrec-ecapa-voxceleb",
  "voice_preprocessing_profile": "voice_fl_raw_16k_v1",
  "template_selection_policy": "medoid",
  "notes": "Confirm whether Krishna's DeepFilterNet3+VAD voice embeddings are compatible with this checkpoint."
}
```

## 3. Open Confirmations Requested from Model Provider
1. Confirm final **voice preprocessing profile** (`voice_fl_raw_16k_v1` vs `voice_krishna_v1_enhanced_vad`) and supply 3–5 approved reference audio/embedding fixtures for parity testing.
2. Confirm **multi-template reference policy** (`medoid` single template vs. another calibrated policy).
3. Confirm whether **`STRICT_MULTIMODAL` modality gates** are desired, and provide validation-derived thresholds if yes (never test-set EER thresholds).
4. Confirm whether the final model continues using **FaceNet `512-d`** or migrates to **InsightFace `buffalo_l` `512-d`**.

## 4. Validation Command

```powershell
python scripts/validate_model.py models/federated/incoming/central_biometric_model_paired.pt --manifest models/federated/incoming/manifest.json
# To atomically activate after validation passes:
python scripts/validate_model.py models/federated/incoming/central_biometric_model_paired.pt --manifest models/federated/incoming/manifest.json --activate
```
