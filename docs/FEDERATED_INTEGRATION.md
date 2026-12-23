# Federated Learning Integration Architecture

## 1. Current Scope vs Future Distributed FL

| Capability | Current Status |
|---|---|
| Local edge base embedding extraction (ArcFace, FaceNet, ECAPA) | Implemented (FaceNet/ECAPA require optional packages & weights) |
| Safe `weights_only=True` FL bundle loading & strict contract validation | **Implemented & verified** |
| Local 128-d projection inference + versioned cache | **Implemented & verified** |
| Versioned model lifecycle (`incoming` → `validate` → `active` → `previous` rollback) | **Implemented & verified** |
| Remote Flower/FedProx client training & gradient upload | **Interface boundary only (disabled by default)** |
| Global aggregation server & model synchronization | Not active in this local edge application |

## 2. Model Update Lifecycle

```mermaid
flowchart LR
    INC["models/federated/incoming/<br/>(*.pt + manifest.json)"] --> VAL["FederatedModelLoader<br/>weights_only=True<br/>SHA-256 + Schema + Tensor Checks"]
    VAL -->|Invalid| REJ["INCOMPATIBLE / VALIDATION_FAILED<br/>(active model untouched)"]
    VAL -->|Valid| ROT["Rotate active/ -> previous/"]
    ROT --> ACT["Install in active/<br/>Invalidate Projection Cache<br/>Hot-Swap Model State = READY"]
    ACT -->|Issue Found| RB["Atomic Rollback<br/>previous/ -> active/"]
```

## 3. Future Federated Architecture

```mermaid
flowchart TD
    GS["Global FL Server (Flower / FedProx / Byzantine-Robust)"] -->|Versioned Global .pt + manifest.json| EC["Local Edge Client<br/>(biometrics/federated/client_interface.py)"]
    EC --> EMB["Local Compatible Templates<br/>(SQLite BLOBs, never transmitted)"]
    EMB --> INF["Local Projection & Fusion Inference"]
    EMB -.->|Future opt-in only| LT["Local Training Interface<br/>(prepare_local_dataset)"]
    LT -.->|DP-clipped encoder delta| GS
```

No raw face images, audio clips, or biometric embeddings are transmitted by this application.
