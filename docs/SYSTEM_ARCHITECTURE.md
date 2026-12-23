# BiFed-S Unified System Architecture

## 1. High-Level Unified Architecture

```mermaid
flowchart TD
    subgraph UI["Unified Browser Frontend (Light Claymorphism)"]
        PS["Portal Select (/)"]
        AD["Admin Console (/admin/dashboard)<br/>Overview | 5-Step Wizard | Directory | Audit | Models & FL | Calibration"]
        KK["Kiosk Terminal (/kiosk/scanner)<br/>Camera HUD + Voice Waveform Overlay + Live Feed"]
    end

    subgraph API["FastAPI Server (app.py, single process)"]
        MW["SessionMiddleware (env-backed secret)"]
        AUTHZ["Auth Guards (Admin / Kiosk / Protected Media)"]
        RT["BiFedSRuntime Singleton Container"]
    end

    subgraph FACE["Face Pipeline (biometrics/face/)"]
        FD["FaceDetectorAdapter<br/>(SCRFD 320x320)"]
        FQ["FaceQualityChecker<br/>(7 Checks + Frontality)"]
        FPAD["FaceAntiSpoofAdapter<br/>(MiniFASNet V2 + V1SE)"]
        IFP["InsightFaceEmbeddingProvider<br/>(ArcFace 512-d)"]
        FNP["FaceNetEmbeddingProvider<br/>(MTCNN 160 m20 + InceptionResnetV1 512-d)"]
        FID["FaceCandidateIdentifier<br/>(1:N Top-2 Cosine + Margin)"]
    end

    subgraph VOICE["Voice Pipeline (biometrics/voice/)"]
        VS["Stage 1: Audio Standardization<br/>(16kHz Mono PCM16, 40Hz HPF, Peak 0.95)"]
        VA["Stage 2: AASIST ONNX<br/>(64,600 samples, pre-enhancement)"]
        VDF["Stage 3: DeepFilterNet3<br/>(16k -> 48k -> 16k)"]
        VV["Stage 4: Silero VAD<br/>(thresh=0.5, >=0.5s speech)"]
        VE["Stage 5: ECAPA-TDNN<br/>(192-d L2-norm)"]
    end

    subgraph FL["Federated & Fusion Layer"]
        MM["FederatedModelManager<br/>(incoming / active / previous)"]
        ML["FederatedModelLoader<br/>(torch weights_only=True)"]
        PR["ProjectionService<br/>(512->128 Face, 192->128 Voice + Cache)"]
        FU["FusionService<br/>(Exact Min-Max + Weighted Fusion)"]
        DP["AdmissionPolicyEvaluator<br/>(REFERENCE_FUSION / STRICT_MULTIMODAL)"]
    end

    subgraph DATA["Local Persistence"]
        SQL[("SQLite WAL<br/>attendance_system.db<br/>+ BLOB biometric_templates")]
        NPZ[("Legacy Gallery<br/>face_db.npz")]
        PM["private_media/<br/>avatars | verifications | temp_audio"]
    end

    UI --> MW --> AUTHZ --> RT
    RT --> FACE
    RT --> VOICE
    RT --> FL
    RT --> DATA
    ML --> PR --> FU --> DP
```

## 2. Design Principles

- **Single unified application:** One FastAPI server, one Jinja2/Vanilla JS frontend, one SQLite database, one startup script (`start.ps1`).
- **Mathematical preservation:** Native InsightFace, MiniFASNet, AASIST, ECAPA-TDNN, `BiometricProjectionNet`, min-max calibration, and weighted fusion formulas are wrapped unchanged behind typed adapters.
- **Separation of concerns:** Candidate identification (1:N) never writes attendance; admission policy is isolated from fusion math; remote FL synchronization stays strictly outside live request paths.
- **Graceful model unavailability:** Missing optional weights (`aasist.onnx`, `ECAPA`, `FaceNet`, or final FL bundle) produce explicit `MODEL_UNAVAILABLE` states and never emit fake scores.
- **Local privacy:** Raw biometric embeddings stay strictly inside SQLite BLOBs and server memory; public `/uploads` static exposure is replaced by auth-gated `/api/media/{bucket}/{filename}`.
