# BiFed-S Embedding Contract

## 1. Raw & Projected Representations

| Representation | Canonical `encoder_name` | Dim | Dtype | Norm | Preprocessing Profile | Purpose |
|---|---|---:|---|---|---|---|
| InsightFace ArcFace | `insightface_buffalo_l_arcface` | `512` | `float32` | L2 = 1.0 | `scrfd_112_aligned_buffalo_l_v1` | Legacy 1:N face candidate ID & face-only mode |
| FaceNet (VGGFace2) | `facenet_vggface2_inceptionresnetv1` | `512` | `float32` | L2 = 1.0 | `mtcnn_160_margin20_rgb_postproc_v1` | Current reference FL face projection input |
| ECAPA-TDNN | `speechbrain_spkrec_ecapa_voxceleb` | `192` | `float32` | L2 = 1.0 | `voice_krishna_v1_enhanced_vad` / `voice_krishna_v1_std_vad_no_df` / `voice_fl_raw_16k_v1` | Voice verification & FL voice projection input |
| Projected Face | `bifed_s_fl_proj_face` | `128` | `float32` | L2 = 1.0 | Produced by `BiometricProjectionNet.encode()` | Multimodal face verification |
| Projected Voice | `bifed_s_fl_proj_voice` | `128` | `float32` | L2 = 1.0 | Produced by `BiometricProjectionNet.encode()` | Multimodal voice verification |

> **Critical Compatibility Rule:** InsightFace 512-d and FaceNet 512-d occupy **incompatible feature spaces**. Matching dimension (`512`) does NOT imply compatibility. Cross-feeding, truncating, zero-padding, or untrained projection layers are strictly prohibited and rejected by `biometrics.embeddings.check_template_compatibility()`.

## 2. Exact Extraction Contracts

### FaceNet (`biometrics/face/facenet_provider.py`)
Matches `SaiTejaMantha03/BiFed-S/scripts/05_embed_faces.py`:
- Convert OpenCV `BGR` frame to `RGB` `PIL.Image`.
- `MTCNN(image_size=160, margin=20, min_face_size=30, thresholds=[0.6, 0.7, 0.7], factor=0.709, post_process=True)`.
- `InceptionResnetV1(pretrained="vggface2").eval()` → `(1, 512)` → L2-normalized `float32`.

### Voice ECAPA-TDNN (`biometrics/voice/ecapa_provider.py`)
- Source: `speechbrain/spkrec-ecapa-voxceleb`
- Input: Mono `16,000 Hz` `float32` tensor `[1, T]`
- Call: `encoder.encode_batch(waveform)` → squeeze → L2-normalize → `192-d` `float32`.
- **Known distribution gap:** Krishna Vamsi applies `40 Hz HPF + peak norm 0.95 + DeepFilterNet3 + Silero VAD`; Sai Teja's `06_embed_voice.py` uses `soundfile + torchaudio.transforms.Resample` only. Preprocessing profile IDs are persisted with every template so mismatches are explicit.

## 3. Validation Rules (`biometrics/embeddings.py`)

Every stored/loaded embedding is validated for:
- Exact 1-D shape matching `expected_dim`
- `float32` dtype
- All values finite (no `NaN`, no `Inf`)
- Nonzero Euclidean norm (`> 1e-12`)
- Unit L2 norm within tolerance (`|norm - 1.0| <= 1e-2`)
- Matching `encoder_name`, `encoder_version`, and (when required) `preprocessing_profile`

## 4. Storage & Multi-Template Selection

- All accepted enrollment samples are preserved as `float32` BLOBs in `biometric_templates` keyed by immutable `employee_uid` (never by name).
- Defaults: `5` face samples per encoder (`[5, 512]` InsightFace + `[5, 512]` FaceNet) and `3` independent voice recordings (`[3, 192]` ECAPA). These are application defaults, not FL network constraints.
- For single-reference federated `verify()`, `select_representative_template(..., policy="medoid")` selects the actual enrolled vector maximizing mean cosine similarity to peer enrollment samples (no synthetic averaging or arbitrary score maxing).
