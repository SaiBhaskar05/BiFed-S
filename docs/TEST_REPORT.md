# Test Report

**Date:** 2026-12-19  
**Runner:** `d:\fed\venv\Scripts\python.exe -m unittest tests/test_bifeds_integration.py -v`  
**Result:** **19 / 19 PASSED** (`3.300s`) + JS syntax checks (`node -c`) PASSED.

## 1. Automated Tests Executed & Passed

| Suite | Test | Result | Evidence |
|---|---|---|---|
| Golden Fusion & FL Equivalence | `test_golden_numerical_fusion_regression` | **PASS** | `0.9236623982`, `0.3056454432`, `0.8309598550` matched to 7 decimals |
| Golden Fusion & FL Equivalence | `test_invalid_calibration_raises` | **PASS** | Invalid range & NaN raise `ValueError` |
| Golden Fusion & FL Equivalence | `test_live_equivalence_with_reference_checkpoint` | **PASS** | 5 random trials vs original `CentralBiometricModel.verify()` matched within `1e-6` (actual checkpoint loaded with `weights_only=True`) |
| Golden Fusion & FL Equivalence | `test_model_lifecycle_missing_incompatible_activate_rollback` | **PASS** | Empty dir = `NOT_INSTALLED`, `.pkl` rejected, `4096-d` rejected, real `.pt` activate + rollback passed |
| Embedding Contracts | `test_validation_rejects_bad_vectors` | **PASS** | Rejects zero norm, NaN, wrong dim, unnormalized vectors |
| Embedding Contracts | `test_encoder_compatibility_rejects_insightface_for_facenet` | **PASS** | Blocks cross-space 512-d InsightFace vs FaceNet |
| Embedding Contracts | `test_medoid_selection_returns_real_enrolled_vector` | **PASS** | Ignores outlier & returns real enrolled unit vector |
| Security & Face ID | `test_scrypt_and_legacy_sha256_upgrade` | **PASS** | Verifies legacy SHA-256 with `needs_upgrade=True`, modern scrypt with `False` |
| Security & Face ID | `test_pin_hash_and_legacy_upgrade` | **PASS** | Verifies legacy plaintext PIN upgrade & scrypt verification |
| Security & Face ID | `test_path_traversal_and_input_validation` | **PASS** | Blocks `../`, SQL-like IDs, `.exe` uploads; accepts WAV & valid IDs |
| Security & Face ID | `test_identical_names_do_not_collide_in_face_identifier` | **PASS** | Distinguishes two employees named `"Alex Kumar"` by `employee_uid` |
| Security & Face ID | `test_runner_up_margin_rejection` | **PASS** | Rejects ambiguous match inside `margin=0.08` |
| Voice Pipeline | `test_standardize_valid_wav_and_reject_short_or_silent` | **PASS** | Produces 16kHz WAV; rejects `<1.0s` and near-silent audio |
| Voice Pipeline | `test_aasist_unavailable_blocks_auth_never_silently_passes` | **PASS** | Returns `MODEL_UNAVAILABLE` when AASIST absent |
| Admission Policy & Attendance | `test_spoof_never_overridden_by_high_fusion_score` | **PASS** | Face & voice spoof always rejected |
| Admission Policy & Attendance | `test_strict_multimodal_policy_blocks_weak_voice` | **PASS** | Blocks `voice_cosine=0.00` even when `fused_score=0.831` |
| Admission Policy & Attendance | `test_attendance_idempotency_by_session_id` | **PASS** | Duplicate `auth_session_id` rejected safely |
| End-to-End State Machine | `test_missing_fl_model_returns_model_unavailable_no_attendance` | **PASS** | Returns `MODEL_UNAVAILABLE`, writes 0 attendance rows, leaks no raw embeddings |
| FastAPI Security | `test_protected_endpoints_require_auth` | **PASS** | `/api/health` = 200; all 10 protected admin/kiosk/media routes = 401 |

## 2. Additional Verification Checks
- **JavaScript syntax:** `node -c static/js/{audio_recorder,admin,kiosk,sounds}.js` → **PASS**
- **Real DB copy migration test:** Verified on temp copy of `attendance_system.db` + `face_db.npz` → all existing records preserved (`1/1/1/18/6`), `5` templates imported cleanly, kiosk PIN hashed with `scrypt`.

## 3. Tests NOT Executed (Hardware / Optional Packages Pending)
- Live browser webcam & microphone recording test (requires physical hardware + interactive browser).
- Live end-to-end AASIST, DeepFilterNet3, Silero VAD, ECAPA-TDNN, and FaceNet extraction tests (requires installing `requirements-voice.txt` / `requirements-fl.txt` and downloading pretrained weights in an isolated venv).
- Identity-aligned genuine/impostor/mismatched-modality accuracy evaluation on real paired live user recordings.
- Note: `test_live_equivalence_with_reference_checkpoint` stubbed unused `sklearn.metrics` because `scikit-learn` is not installed in `d:\fed\venv` (the actual `BiometricProjectionNet` forward pass and calibration/fusion math ran identically on PyTorch).
