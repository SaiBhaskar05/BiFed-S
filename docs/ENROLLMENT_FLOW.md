# Unified Multimodal Enrollment Flow

## 1. Guided 5-Step Registration Wizard

```mermaid
flowchart LR
    S1["Step 1<br/>Employee Details<br/>(unique employee_id)"] --> S2["Step 2<br/>Face Capture (5)<br/>SCRFD + PAD + Diversity<br/>InsightFace + FaceNet"]
    S2 --> S3["Step 3<br/>Voice Capture (3)<br/>4-6s each, Retryable<br/>AASIST + DF3 + VAD + ECAPA"]
    S3 --> S4["Step 4<br/>Biometric Validation<br/>Liveness + Consistency<br/>Duplicate Check"]
    S4 --> S5["Step 5<br/>Atomic Commit<br/>SQLite Transaction<br/>employee_uid Bound"]
```

## 2. Face Enrollment Rules (`biometrics/registry/enrollment_service.py`)
- Target: `5` distinct frontal samples (`minimum 2` accepted frames).
- Duplicate consecutive frames filtered by `enroll_face_diversity_max_sim = 0.992`.
- Quality gate: face presence, multi-face rejection, `min_face_px=90`, `min_det_score=0.65`, `2%` frame margin, Laplacian blur `>= 35.0`, brightness `50..210`, frontality `|turn_ratio| <= 0.22`.
- Passive liveness: median MiniFASNet V2 + V1SE score `>= live_score_thresh (0.68)`.
- Cross-frame consistency: minimum cosine vs mean embedding `>= consistency_min (0.50)`.
- Cross-person duplicate check against active `biometric_templates` excluding `employee_uid` only during explicit re-enrollment.
- Dual extraction on the **same original frame**:
  1. `InsightFace` `512-d` → legacy candidate identification.
  2. `FaceNet` `512-d` (if `facenet-pytorch` is installed) → FL model compatibility.

## 3. Voice Enrollment Rules
- Target: `3` **independently recorded** speech clips (4–6 seconds each; never split one recording into three).
- Supports natural English and Telugu speech (speaker verification — no phrase/password challenge claimed).
- Each clip runs: Standardization → AASIST (hard-reject on spoof) → DeepFilterNet3 (profile-dependent) → Silero VAD (`>= 0.5s` speech) → ECAPA-TDNN `192-d`.
- Intra-session consistency guard rejects clips whose max cosine similarity to earlier recordings in the same session is `< 0.25`.
- **Retry resilience:** If a voice clip fails, previously locked face samples remain intact inside the active enrollment session.

## 4. Enrollment Status Lifecycle
- `PENDING` → `FACE_CAPTURED` → `VOICE_CAPTURED` / `BIOMETRICS_READY` → `ACTIVE` (both modalities complete).
- Incomplete face-only profiles remain explicitly labeled `FACE_CAPTURED` / `voice_status = PENDING` and **cannot** participate in multimodal authentication.
- `federated_input_ready` is `True` only when both `facenet_vggface2_inceptionresnetv1` and `speechbrain_spkrec_ecapa_voxceleb` templates are stored.
