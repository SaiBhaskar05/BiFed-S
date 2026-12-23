# BiFed-S

**Privacy-Preserving and Byzantine-Robust Federated Multimodal Biometric Authentication System**

BiFed-S integrates three components into one cohesive platform running on CPU-first Windows hardware:
- **Face Pipeline (local):** InsightFace `buffalo_l` (SCRFD + ArcFace 512-d top-2 matching, margin `0.08`), MiniFASNet V2 + V1SE anti-spoofing, and FaceNet `vggface2` (512-d MTCNN 160×160) for federated model compatibility.
- **Voice Pipeline (dual-path):**
  - **Path A (Anti-Spoofing):** Original decoded 16 kHz mono waveform → **`Tamarillo/voice-deepfake-guard-base`** (`onnx/model_quantized.onnx` INT8, XLS-R multilingual, Apache 2.0, `dad704ad2a29`, temp `0.9314`) running on CPU ONNX Runtime; legacy `AASIST` kept only as an optional offline comparison baseline.
  - **Path B (Speaker Recognition):** Standardized audio → DeepFilterNet3 enhancement → Silero VAD → preserved **ECAPA-TDNN (`192-d` L2-normalized)**.
  - Separated stage diagnostics: `INVALID_AUDIO`, `TOO_SHORT`, `TOO_LONG`, `LOW_VOLUME`, `EXCESSIVE_NOISE`, `INSUFFICIENT_SPEECH` vs. `SPOOF_DETECTED` vs. `MODEL_UNAVAILABLE`.
- **Federated Learning Engine (from `SaiTejaMantha03/BiFed-S` @ `10c2b01`):** `BiometricProjectionNet` (Face `512→256→128`, Voice `192→192→128`) with decoupled private ArcFace heads, FedProx training, 12 aggregation strategies (incl. Norm Clip, Centered Clipping, RFA, Trimmed Mean, Krum, Multi-Krum, FLAME, DnC, Cosine-Krum, FLTrust), Rényi DP moments accountant, and 4-round cryptographic SecAgg (X25519 + Shamir + ChaCha20Poly1305).

## Architecture & Service URLs

| Service | URL | Responsibility |
|---|---|---|
| **Portal** | `http://127.0.0.1:8000/` | Minimal entry portal with live node status |
| **Server Console** | `http://127.0.0.1:8000/server` | Interactive live SVG topology, real FL training control, model registry/rollback, DP/SecAgg/Byzantine research lab, demo mode |
| **Client Administration** | `http://127.0.0.1:8000/admin/dashboard` | Unified face + voice enrollment, Voice Lab (register/verify with Voice PAD ON/OFF), employee directory, attendance audit, CSV export, model lifecycle |
| **Authentication Kiosk** | `http://127.0.0.1:8000/kiosk/scanner` | Fullscreen dark monochrome simultaneous face + voice verification |
| **CLIENT-01 (Main Campus)** | `http://127.0.0.1:8101/` | Independent process, isolated SQLite DB, disjoint shard, private ArcFace heads |
| **CLIENT-02 (Engineering Block)** | `http://127.0.0.1:8102/` | Independent process, isolated SQLite DB, disjoint shard, private ArcFace heads |
| **CLIENT-03 (Research Centre)** | `http://127.0.0.1:8103/` | Independent process, isolated SQLite DB, disjoint shard, private ArcFace heads |

## Quick Start

```powershell
# 1. Prepare 3-client identity-disjoint clean paired shards (auto-run by start_demo.ps1 if missing)
.\venv_multimodal\Scripts\python.exe scripts\prepare_fl_demo_data.py

# 2. Start Central Server + 3 independent Edge Clients
.\scripts\start_demo.ps1

# 3. Stop only BiFed-S demo processes
.\scripts\stop_demo.ps1
```

## Tests

```powershell
.\venv_multimodal\Scripts\python.exe -m unittest tests\test_bifeds_integration.py tests\test_federation_e2e.py -v
```

Latest verified run: **26 / 26 PASSED** (19 biometric integration + 7 federation/Byzantine/DP/SecAgg E2E).

## Project Structure

- `shared/` — `aggregation.py`, `dp.py`, `secagg.py`, `fl_trainer.py`, `config.py`
- `server/` — `registry.py`, `coordinator.py`, `routes.py`
- `client/` — `fl_worker.py`
- `biometrics/` — Preserved face, voice, fusion, registry, authentication, and attendance adapters
- `configs/` — `server.yaml`, `client_01.yaml`, `client_02.yaml`, `client_03.yaml`
- `frontend/` — Strict monochrome design system (`monochrome.css`, `portal.js`, `topology.js`, `server.js`, `portal.html`, `server_console.html`, `client_branch.html`)
- `scripts/` — `prepare_fl_demo_data.py`, `start_demo.ps1`, `stop_demo.ps1`, `check_health.py`, `download_models.py`, `validate_model.py`
- `tests/` — `test_bifeds_integration.py`, `test_federation_e2e.py`
- `runtime/` — Gitignored isolated server and per-client SQLite DBs, model registry checkpoints, shards, private ArcFace heads, and logs
- `docs/` — Architecture, contracts, migration, fusion, and test documentation

## Notes & Limitations

- All 3 edge clients currently run as independent OS processes on one laptop (distinct from multi-machine WAN deployment).
- Research shards come from Sai Teja's cleaned 98-ID real same-person paired dataset (`68 train / 15 val / 15 test`, strictly identity-disjoint); they are labeled `real_employee_data=false` and never mixed into the employee directory.
- `SpeechAntiSpoofingBenchmarks/AASIST` ONNX (trained on ASVspoof 2019 LA) is retained only as an offline comparison baseline (`scripts/calibrate_voice_pad.py --compare-aasist`).
- `Tamarillo/voice-deepfake-guard-base` does **not** list Telugu in its official training language set (`en, de, fr, it, es, ja, zh`). Validate Telugu speech, real-world noisy rooms, and physical phone/laptop replay attacks with `scripts/calibrate_voice_pad.py --genuine-dir ... --spoof-dir ... --save` before claiming production performance on those conditions.
