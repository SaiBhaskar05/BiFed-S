# Score-Level Fusion Specification

## 1. Exact Mathematical Pipeline (Preserved from `SaiTejaMantha03/BiFed-S`)

Verified directly from `scripts/fl_models.py`, `scripts/central_multimodal.py`, and `scripts/train_federated_flower_clean.py` at commit `c991883353d31ce34199de0147f76b01ad8f2a98`:

```mermaid
flowchart LR
    FR["Face Ref (512-d)"] --> FP["Face BiometricProjectionNet<br/>512→256→128 (LayerNorm+GELU)"]
    FL["Face Probe (512-d)"] --> FP
    FP --> FC["face_cosine<br/>cosine(z_f_ref, z_f_probe)"]
    FC --> FN["face_normalized =<br/>(face_cosine - face_min) / (face_max - face_min)"]

    VR["Voice Ref (192-d)"] --> VP["Voice BiometricProjectionNet<br/>192→192→128 (LayerNorm+GELU)"]
    VL["Voice Probe (192-d)"] --> VP
    VP --> VC["voice_cosine<br/>cosine(z_v_ref, z_v_probe)"]
    VC --> VN["voice_normalized =<br/>(voice_cosine - voice_min) / (voice_max - voice_min)"]

    FN --> FUSE["fused_score =<br/>(w_f * face_normalized + w_v * voice_normalized) / (w_f + w_v)"]
    VN --> FUSE
    FUSE --> DEC["model_genuine = (fused_score >= fused_eer_threshold)"]
```

- **No clipping**, **no sigmoid**, **no softmax**, **no batch normalization**.
- Inference runs strictly in `model.eval()` with `torch.no_grad()`.
- Calibration bounds (`face_min/max`, `voice_min/max`), weights (`w_face`, `w_voice`), and `fused_eer_threshold` come from the **active validated model bundle** — never hardcoded as universal production constants.

## 2. Reference Checkpoint Metadata (For Compatibility Testing Only)

From `models/federated_clean_paired/central_biometric_model_paired.pt`:
- `bundle_type`: `bifed_s_central_paired_clean_model`
- `protocol`: `real_same_person_paired_98id_68_15_15_decoupled_fedprox`
- `w_face = 0.85`, `w_voice = 0.15000000000000002`
- `face_min = -0.2558458053695824`, `face_max = 0.9955267822963128`
- `voice_min = -0.40582285248750266`, `voice_max = 0.921934068142119`
- `fused_eer = 0.7222252628317009`
- `face_eer = 0.6711389479386248` (metadata only)
- `voice_eer = 0.3778448074064946` (metadata only)

## 3. Golden Numerical Regression Test

Input: `face_cosine = 0.90`, `voice_cosine = 0.00`  
Output (verified by `TestGoldenFusionAndModelEquivalence.test_golden_numerical_fusion_regression`):
- `face_normalized = 0.9236623982`
- `voice_normalized = 0.3056454432`
- `fused_score = 0.8309598550` (`>= 0.7222252628`, `model_genuine = True`)

## 4. Operational Admission Policies (`biometrics/fusion/decision_policy.py`)

Separated cleanly from the fusion formula:
- **`REFERENCE_FUSION`:** Accepts when all mandatory quality, liveness, identity-binding, compatibility, and `model_genuine` checks pass.
- **`STRICT_MULTIMODAL`:** Additionally enforces separately configured and validated `strict_face_min_cosine` and `strict_voice_min_cosine` gates (unapproved defaults are rejected rather than invented).
- **Mandatory prerequisites:** High similarity can **never** override failed face/voice PAD liveness, inactive employee, incomplete enrollment, or identity change.
- **Evaluation safety:** `production_admission_enabled` defaults to `false` so trials can run end-to-end without recording attendance.
