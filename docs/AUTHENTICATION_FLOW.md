# Unified Kiosk Authentication Flow

## 1. Face-Guided Multimodal Sequence

```mermaid
sequenceDiagram
    participant U as Employee
    participant K as Kiosk Browser (kiosk.js)
    participant A as FastAPI (app.py)
    participant F as Face Engine + PAD
    participant V as Voice Pipeline
    participant FL as Projection + Fusion
    participant DB as SQLite + Attendance

    U->>K: Approaches camera
    K->>A: POST /api/kiosk/process-frame (~10 FPS)
    A->>F: SCRFD tracking + quality gate
    F-->>K: box, usable, frontal
    K->>A: POST /api/kiosk/session/start
    K->>A: POST /api/kiosk/session/{sid}/face
    A->>F: MiniFASNet PAD + 1:N ArcFace candidate ID (side-effect free)
    F-->>K: Candidate bound -> state: VOICE_CAPTURE
    K->>K: Cancel TTS BEFORE opening mic
    loop Every ~1.1s while speaking
        K->>A: POST /api/kiosk/session/{sid}/continuity
    end
    U->>K: Speaks ~4.2s (16kHz PCM-16 WAV)
    K->>A: POST /api/kiosk/session/{sid}/voice
    A->>V: Std -> AASIST -> DF3 -> VAD -> ECAPA (1:1 vs candidate_uid)
    V-->>K: state: EMBEDDINGS_READY
    K->>A: POST /api/kiosk/session/{sid}/verify
    A->>FL: Project (512->128, 192->128) -> Calibrate -> Fuse -> Policy
    alt Authenticated & Production Admission Enabled
        A->>DB: Idempotent attendance insert (auth_session_id)
    end
    A-->>K: Final decision (no raw scores on public kiosk)
```

## 2. Authentication State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> FACE_DETECTED
    FACE_DETECTED --> FACE_QUALITY_CHECK
    FACE_DETECTED --> MULTIPLE_FACES
    FACE_DETECTED --> FACE_LOST
    FACE_QUALITY_CHECK --> FACE_LIVENESS_CHECK
    FACE_LIVENESS_CHECK --> REJECTED : face spoof
    FACE_LIVENESS_CHECK --> CANDIDATE_IDENTIFIED
    CANDIDATE_IDENTIFIED --> INCOMPLETE_ENROLLMENT : voice template missing
    CANDIDATE_IDENTIFIED --> VOICE_CAPTURE
    VOICE_CAPTURE --> IDENTITY_CHANGED : different face during voice
    VOICE_CAPTURE --> MULTIPLE_FACES : second face enters
    VOICE_CAPTURE --> VOICE_QUALITY_CHECK
    VOICE_QUALITY_CHECK --> RETRY_REQUIRED : insufficient speech (<=2 retries)
    VOICE_QUALITY_CHECK --> VOICE_LIVENESS_CHECK
    VOICE_LIVENESS_CHECK --> REJECTED : voice spoof
    VOICE_LIVENESS_CHECK --> MODEL_UNAVAILABLE : AASIST missing
    VOICE_LIVENESS_CHECK --> EMBEDDINGS_READY
    EMBEDDINGS_READY --> MODEL_UNAVAILABLE : FL model missing
    EMBEDDINGS_READY --> MODEL_INCOMPATIBLE : encoder/dim mismatch
    EMBEDDINGS_READY --> FUSION_PENDING
    FUSION_PENDING --> AUTHENTICATED
    FUSION_PENDING --> COOLDOWN
    FUSION_PENDING --> REJECTED
    AUTHENTICATED --> IDLE
    COOLDOWN --> IDLE
    REJECTED --> IDLE
```

## 3. Identification vs Verification Discipline
- **Face:** `1:N` candidate identification via existing ArcFace top-2 cosine rule (`match_thresh`, `margin`). **Never marks attendance in multimodal mode.**
- **Voice:** `1:1` speaker verification strictly against the bound `candidate_employee_uid`'s registered voice template.
- **No silent fallback:** In `EVALUATION` / `FEDERATED_MULTIMODAL` modes, missing voice, failed voice, or missing FL model **never** falls back to face-only authentication. `LEGACY_FACE` mode is explicit and isolated.
