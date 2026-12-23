# BiFed-S Integration Audit

**Audit Date:** 2026-12-19  
**Primary Workspace:** `d:\fed` (HEAD `ead20f8`, local edits in `static/js/{admin,kiosk,sounds}.js` removing tick/chime sounds)  
**Voice Reference Repo:** `https://github.com/KRISHNAVAMSIMAMIDI/Bifed-S_VoiceModule`  
- Branch: `main` | Verified Commit: `1742c411ee67600c851dcd2ff1cc23d752d475d9` (exact match with previously reviewed commit)  
**FL Reference Repo:** `https://github.com/SaiTejaMantha03/BiFed-S`  
- Branch: `main` | Verified Commit: `c991883353d31ce34199de0147f76b01ad8f2a98` (exact match with previously reviewed commit)

All findings below are classified as:
- **VERIFIED FROM SOURCE** — directly confirmed by inspecting actual source files/checkpoints.
- **PROPOSED IMPLEMENTATION** — engineering design choice for the integrated application.
- **REQUIRES MODEL PROVIDER CONFIRMATION** — needs sign-off from Sai Teja / Krishna Vamsi before production rollout.
- **BLOCKED BY MISSING ARTIFACT** — runtime package or pretrained weight not currently installed in `d:\fed\venv`.

---

## 1. Existing Functionality (Component A — Local Face App)

**VERIFIED FROM SOURCE:**
- **FastAPI + Jinja2 + SQLite** application (`app.py`, `database.py`, `ai_service.py`, `face_system.py`, `calibrate.py`).
- **Face pipeline:** InsightFace `buffalo_l` (`SCRFD` detection + `ArcFace` 512-d L2-normalized embeddings; `CUDAExecutionProvider` with `CPUExecutionProvider` fallback).
  - Note: `ai_service.py` overrides `det_size=(320, 320)` for speed (UI label in `admin_dashboard.html` incorrectly says `640x640 SCRFD`).
  - Quality gate (7 checks): face presence, multi-face (`second_face_ratio=0.40`), size (`min_face_px=90`), `min_det_score=0.65`, frame margin (`2%`), blur (`Laplacian var >= 35.0` on 112x112 gray), brightness (`50..210`), plus frontality (`|turn_ratio| <= 0.22`).
  - Passive PAD: `SpoofDetector` averages softmax class-1 probabilities from `2.7_80x80_MiniFASNetV2.pth` (scale `2.7`) and `4_0_0_80x80_MiniFASNetV1SE.pth` (scale `4.0`); threshold `live_score_thresh=0.68`.
  - Identification: `Gallery.identify()` computes top-2 mean cosine similarity per person; accepts if `best >= match_thresh (0.45)` and `best - second >= margin (0.08)`.
- **CLI mode (`face_system.py`):** Adds active head-turn challenge, tracking-jump guard (`0.65`), intra-session consistency (`0.50`), pre/post consistency, passive multi-frame voting (`>=5` frames, `65%` pass), and Windows SAPI voice.
- **Current runtime data:** `attendance_system.db` has `admins=1`, `kiosks=1`, `users=1`, `attendance_logs=18`, `settings=6`; `face_db.npz` has `12` embeddings of shape `(12, 512)`.
- **UI theme:** Light Claymorphism (`main.css`, `Plus Jakarta Sans`, `JetBrains Mono`). Audio capture tick (`playSnap()`), toast chimes, enrollment completion chime, and kiosk success chime were already disabled locally.

### Existing Security & Architecture Gaps (`VERIFIED FROM SOURCE`)
- Kiosk endpoints (`/api/kiosk/process-frame`, `/api/kiosk/verify`, `/api/kiosk/today-logs`) lack session checks.
- Session `secret_key` is hardcoded in `app.py`.
- Admin passwords use unsalted SHA-256 (`database.py`); default credentials (`admin/admin123`, PIN `1234`) are displayed in login HTML.
- `/uploads` is publicly mounted via `StaticFiles`.
- Verification snapshots use employee names in filenames (`uploads/verifications/{name}_{ts}.jpg`).
- `Gallery` indexes by `name` (not unique `employee_id`), causing collisions for identical names.
- `ai_service.complete_kiosk_verification()` couples recognition and attendance logging.
- `voice_enabled` setting is seeded in SQLite but never enforced.
- `Silent-Face-Anti-Spoofing/resources/detection_model/Widerface-RetinaFace.caffemodel` is unused by the live app.

---

## 2. Reusable Functionality (Component B — Voice Module)

**VERIFIED FROM SOURCE (`1742c411ee67600c851dcd2ff1cc23d752d475d9`):**
- **Stage 1 (`audio_standardization.py`):** Header-based format detection (WAV/FLAC/MP3/WebM/OGG/MP4), `soundfile` decode with `ffmpeg` fallback (`imageio-ffmpeg` or system `ffmpeg`), mono conversion, `scipy.signal.resample_poly` to `16,000 Hz`, duration check (`1.0s–30.0s` — note `config.py` declares `0.5s` but `audio_standardization.py` enforces `1.0s`), DC removal, `40 Hz` 2nd-order Butterworth highpass (`sosfilt`), silence check (`peak >= 0.015`, `rms >= 0.003`), clipping warning (`>= 0.99` ratio `> 20%`), peak normalization to `0.95`, PCM-16 WAV export.
- **Stage 2 (`aasist.py`):** ONNX Runtime (`CPUExecutionProvider`), HF repo `SpeechAntiSpoofingBenchmarks/AASIST` file `aasist.onnx`, fixed `64,600` samples (`4.0375s @ 16kHz`), `np.tile` repeat padding for short audio, `100ms`-hop max-energy window for long audio, softmax over `[spoof, bona_fide]`, `bona_fide_prob > spoof_prob`. Runs **before** enhancement.
- **Stage 3 (`deepfilternet.py`):** `deepfilternet==0.5.6`, `16kHz -> 48kHz -> enhance(no_grad) -> 16kHz`.
- **Stage 4 (`silero_vad.py`):** `silero-vad`, `threshold=0.5`, `min_speech_duration_ms=100`, `min_silence_duration_ms=200`, `speech_pad_ms=100`, concatenates speech segments, requires `>= 0.5s` (`8000` samples).
- **Stage 5 (`ecapa.py`):** `speechbrain/spkrec-ecapa-voxceleb`, `encode_batch` on `[1, T]` float32 waveform, L2-normalized `192-d` float32 embedding, cosine similarity via dot product.
- **Stage 6 (`config.py`, `pipeline_service.py`):** Provisional native voice threshold `0.65` (explicitly NOT the federated projected threshold).
- **Frontend (`useAudioRecorder.ts`):** Client-side Web Audio API PCM-16 WAV recorder with linear resampling + live level metering (`AnalyserNode`), with `MediaRecorder` fallback. Reusable pattern ported cleanly into vanilla JS for our unified light-claymorphism UI (React frontend not copied).

### Voice Issues Identified (`VERIFIED FROM SOURCE`)
- Original `pipeline_service.py` continues with `AWAITING_MODEL` instead of hard-failing when AASIST is unavailable — our integrated authentication policy strictly rejects/blocks multimodal auth if AASIST is unavailable.
- Original `enrollment_service.py` stored a single `{speaker_id}_embedding.npy` per speaker by `speaker_id` — we extend to multi-sample (`3` independent recordings default) stored in SQLite BLOBs keyed by immutable `employee_uid`.
- Temporary files in `storage/temp` were not always deleted for enhanced/standardized intermediates — we use per-request temp dirs with guaranteed `finally` cleanup.

---

## 3. Federated Learning Model & Scoring Audit (Component C — FL Module)

**VERIFIED FROM SOURCE (`c991883353d31ce34199de0147f76b01ad8f2a98`):**
- **Preferred reference checkpoint:** `models/federated_clean_paired/central_biometric_model_paired.pt`
  - `bundle_type`: `"bifed_s_central_paired_clean_model"`
  - `protocol`: `"real_same_person_paired_98id_68_15_15_decoupled_fedprox"`
  - Safe loading: `torch.load(..., map_location="cpu", weights_only=True)` **SUCCEEDS** on this checkpoint.
- **Model Architecture (`scripts/fl_models.py`, `BiometricProjectionNet`):**
  - Encoder: `F.normalize(x) -> Linear(in_dim, hidden_dim) -> LayerNorm -> GELU -> Dropout(0.2) -> Linear(hidden_dim, 128) -> F.normalize(z)`.
  - Head: `ArcFaceHead(emb_dim=128, num_classes=68, scale=30.0, margin=0.20)` (NOT used for open-set enrolled employees).
  - Face config: `in_dim=512, hidden_dim=256, emb_dim=128, num_classes=68`.
  - Voice config: `in_dim=192, hidden_dim=192, emb_dim=128, num_classes=68`.
- **Exact Calibration & Fusion (`scripts/central_multimodal.py`, `scripts/train_federated_flower_clean.py`):**
  - `face_cosine = cos(proj_face_ref, proj_face_probe)`
  - `voice_cosine = cos(proj_voice_ref, proj_voice_probe)`
  - `face_normalized = (face_cosine - face_min) / (face_max - face_min)` (no clipping, no sigmoid)
  - `voice_normalized = (voice_cosine - voice_min) / (voice_max - voice_min)` (no clipping, no sigmoid)
  - `fused_score = (w_face * face_normalized + w_voice * voice_normalized) / (w_face + w_voice)`
  - `model_genuine = fused_score >= fused_eer_threshold`
- **Reference Checkpoint Metadata (compatibility testing only, NOT hardcoded as universal constants):**
  - `weights`: `face=0.85`, `voice=0.15000000000000002`
  - `calibration`: `face_min=-0.2558458053695824`, `face_max=0.9955267822963128`, `voice_min=-0.40582285248750266`, `voice_max=0.921934068142119`
  - `thresholds`: `fused_eer=0.7222252628317009`, `face_eer=0.6711389479386248`, `voice_eer=0.3778448074064946`
- **Golden Numerical Regression Check:**
  - `face_cosine=0.90, voice_cosine=0.00` → `face_normalized=0.9236623982`, `voice_normalized=0.3056454432`, `fused_score=0.8309598550` (`>= 0.7222252628`).
  - Demonstrates that high face score can dominate weak voice score — handled by separate admission policy (`STRICT_MULTIMODAL` vs `REFERENCE_FUSION`), NOT by modifying the fusion formula.
- **Discrepancy in `scripts/05_embed_faces.py`:** Comments mention "128-d", but actual code outputs **512-d L2-normalized** FaceNet embeddings using `MTCNN(image_size=160, margin=20, min_face_size=30, thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True)` + `InceptionResnetV1(pretrained='vggface2')`.

---

## 4. Compatibility Discrepancies & Contracts

| Area | Discrepancy | Resolution | Status |
|---|---|---|---|
| Face encoders | Local app uses InsightFace ArcFace `512-d`; FL model uses FaceNet `vggface2` `512-d`. Same dimension, **incompatible spaces**. | Dual provider (`InsightFaceEmbeddingProvider` + `FaceNetEmbeddingProvider`) stored under distinct encoder IDs. Never cross-feed. | `VERIFIED FROM SOURCE` |
| Voice preprocessing | Krishna applies `40Hz HPF + peak norm 0.95 + DeepFilterNet3 + Silero VAD`; Sai Teja `06_embed_voice.py` uses `soundfile + torchaudio Resample` only. | Versioned preprocessing profiles (`voice_krishna_v1_enhanced_vad` vs `voice_fl_raw_16k_v1`). Verify with approved samples before claiming full parity. | `REQUIRES MODEL PROVIDER CONFIRMATION` |
| Multi-template reference | Enrollment saves 5 face / 3 voice samples; FL `verify()` accepts 1 ref + 1 probe per modality. | Store all samples; deterministic `medoid` selector behind versioned interface (`TemplateSelectionPolicy`). | `REQUIRES MODEL PROVIDER CONFIRMATION` |
| Evaluation pairing | Some legacy FL eval code combined scores by array index; `clean_paired` dataset uses true same-person IDs (`98` IDs). | Integrated evaluator strictly binds `claimed_employee_id`, face ref/probe IDs, voice ref/probe IDs, and tests mismatched-modality attacks. | `VERIFIED FROM SOURCE` |
| Final production model | Research checkpoint `central_biometric_model_paired.pt` exists in FL repo; final delivered production model package + manifest pending from Sai Teja. | `models/federated/active/` starts empty (`NOT_INSTALLED`); reference checkpoint used ONLY in equivalence tests and optional manual install script. | `REQUIRES MODEL PROVIDER CONFIRMATION` |

---

## 5. Dependency Compatibility & Missing Artifacts

**Current `d:\fed\venv` (Python 3.11.9) — PRESERVED UNMODIFIED:**
- Installed: `fastapi==0.143.0`, `starlette==1.7.0`, `uvicorn==0.54.0`, `torch==2.14.1`, `torchvision==0.29.1`, `insightface==2.1`, `onnxruntime==1.31.0`, `opencv-python==4.11.0.86`, `numpy==1.26.4`, `scipy==1.17.1`, `pillow==12.3.0`, `pydantic==2.14.0`, `pywin32==312`.
- System `ffmpeg.exe` is installed (WinGet Gyan FFmpeg 9.1).
- InsightFace `buffalo_l` weights are already cached in `%USERPROFILE%\.insightface\models\buffalo_l`.
- MiniFASNet V2 & V1SE `.pth` weights are present locally in `Silent-Face-Anti-Spoofing/resources/anti_spoof_models/`.

**`BLOCKED BY MISSING ARTIFACT` (for live voice/FaceNet inference in current venv):**
- Python packages not yet installed in `d:\fed\venv`: `facenet-pytorch`, `torchaudio`, `soundfile`, `speechbrain`, `deepfilternet==0.5.6`, `silero-vad`, `huggingface_hub`, `python-dotenv`, `argon2-cffi` (or `bcrypt`), `imageio-ffmpeg`.
- **Key ABI conflict warning:** `deepfilternet==0.5.6` depends on `torchaudio.AudioMetaData` (removed in newer TorchAudio releases), and Krishna validated `torch==2.8.0` + `torchaudio==2.8.0` + `numpy==1.26.4`. Meanwhile `d:\fed\venv` uses `torch==2.14.1` and `facenet-pytorch` may pin `torch`/`pillow`/`numpy` versions.
- **Mitigation (`PROPOSED IMPLEMENTATION`):** Keep `d:\fed\venv` untouched; provide pinned `requirements.txt`, `requirements-voice.txt`, and `setup.ps1` supporting either a clean unified venv or an isolated private voice worker process, plus graceful `MODEL_UNAVAILABLE` status reporting when optional deps/weights are absent.
- Voice pretrained weights not downloaded locally yet: `aasist.onnx`, `DeepFilterNet3` weights, `speechbrain/spkrec-ecapa-voxceleb`, `silero-vad`.
- FaceNet `vggface2` weights not downloaded locally yet.
- Note on licensing: `Silent-Face-Anti-Spoofing` (Apache 2.0), `InsightFace` (non-commercial research license for pretrained `buffalo_l` models), `facenet-pytorch` (MIT), `SpeechBrain` (Apache 2.0), `DeepFilterNet` (Apache 2.0/MIT), `Silero VAD` (MIT), `AASIST` (MIT). Review before any commercial redistribution.

---

## 6. Database Migration & Backup Plan

- Full pre-integration backup saved to `backups/pre_integration_20261219/` (gitignored).
- Backward-compatible schema migration (`database.py`) keeps all existing tables (`admins`, `kiosks`, `users`, `attendance_logs`, `settings`) intact and adds:
  - New columns on `users`: `employee_uid` (immutable UUID), `designation`, `enrollment_status`, `face_status`, `voice_status`, `federated_ready`.
  - New columns on `attendance_logs`: `employee_uid`, `auth_session_id` (unique idempotency key), `auth_mode`, `model_version`, `voice_similarity`, `fused_score`, `voice_liveness_score`, `decision_policy`.
  - New tables: `biometric_templates` (BLOB float32 embeddings, encoder/version/preprocessing metadata, norm/dim checks), `enrollment_sessions`, `model_registry`, `auth_sessions`, `auth_events`, `legacy_migration_log`.
- Existing user rows receive deterministic `employee_uid` values; existing `face_db.npz` embeddings are imported into `biometric_templates` under encoder `insightface_buffalo_l_arcface` (tagged as legacy migrated) without deleting or altering `face_db.npz`.
- Kiosk PINs get hashed column `pin_hash` with backward-compatible migration; admin password hashes upgrade lazily from SHA-256 to scrypt/PBKDF2 (stdlib `hashlib.scrypt` with per-user random salt, zero extra dependency risk, or `argon2-cffi` if installed).

---

## 7. Proposed Implementation Plan

1. **Package `biometrics/`:**
   - `config.py` — env-backed settings, security config, mode flags, paths.
   - `security.py` — scrypt password hashing + legacy SHA-256 migration, PIN hashing, safe ID validation, path traversal guard, rate limiter, upload validators.
   - `embeddings.py` — `validate_embedding()`, `l2_normalize()`, `cosine_similarity()`, `select_medoid()`, encoder constants, preprocessing profiles.
   - `face/` — `detector.py`, `quality.py`, `anti_spoof.py`, `insightface_provider.py`, `facenet_provider.py`, `identification.py` (wrapping existing `face_system.py` with **zero scoring changes**).
   - `voice/` — `audio_standardization.py`, `aasist.py`, `deepfilternet.py`, `silero_vad.py`, `ecapa_provider.py`, `pipeline.py` (exact port of Krishna Vamsi's 6-stage pipeline with versioned preprocessing profiles and guaranteed temp cleanup).
   - `federated/` — `model_contract.py`, `model_loader.py` (strict `weights_only=True`), `projection_service.py`, `model_registry.py`, `compatibility.py`, `model_manager.py`, `client_interface.py`, `update_interface.py`.
   - `fusion/` — `calibration.py`, `fusion_service.py`, `decision_policy.py` (`REFERENCE_FUSION` / `STRICT_MULTIMODAL`, `eval_mode` safe).
   - `registry/` — `employee_registry.py`, `template_registry.py`, `enrollment_service.py` (atomic dual-modality session workflow).
   - `authentication/` — `session_manager.py` (full state machine), `authentication_service.py` (face-guided multimodal + explicit legacy face mode).
   - `attendance/` — `attendance_service.py` (idempotent registration via `auth_session_id`, cooldown, late cutoff).
   - `monitoring.py` — latency collector (p50/p95), memory/CPU metrics, startup telemetry.
2. **Backend (`app.py`, `database.py`, `ai_service.py`):** Wire new endpoints while keeping existing routes backward compatible, lock down kiosk & media endpoints, remove public `/uploads` mount.
3. **Frontend (unified Light Claymorphism UI):** Guided 5-step enrollment wizard with live webcam + Web Audio PCM-16 WAV recorder & waveform; staff directory biometric badges; Model/FL status & Performance tab; kiosk voice-capture stage with live waveform and speech-synthesis cutoff before recording.
4. **Tests & Scripts:** Comprehensive `unittest` suite covering regression, embedding contracts, golden fusion + live equivalence vs. Sai Teja's checkpoint, enrollment, auth state machine, security, idempotency, and performance benchmarks; plus `setup.ps1`, `start.ps1`, `scripts/check_health.py`, `scripts/validate_model.py`, `scripts/download_models.py`, `.env.example`, and all 14 `docs/*.md` deliverables.
