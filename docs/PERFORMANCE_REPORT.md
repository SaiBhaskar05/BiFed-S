# Performance Report (Measured Local Benchmarks)

All measurements below were captured directly on the development machine using `d:\fed\venv` (Python 3.11.9, CPU-only inference, `torch==2.14.1`). No unmeasured numbers are fabricated.

## 1. Measured Micro-Benchmarks (100 iterations after warmup)

| Operation | Mean | p50 | p95 | Notes |
|---|---:|---:|---:|---|
| FL bundle safe load (`central_biometric_model_paired.pt`, `weights_only=True`) | `18.34 ms` | — | — | Loaded once per worker |
| `ProjectionService.project_face` (`512 -> 128`) | `0.410 ms` | `0.274 ms` | `0.509 ms` | Cached for enrolled references |
| `ProjectionService.project_voice` (`192 -> 128`) | `0.395 ms` | `0.265 ms` | `0.679 ms` | Cached for enrolled references |
| `FusionService.verify` (4 projections + cosine + calibration + fusion) | `1.949 ms` | `1.132 ms` | `2.534 ms` | Full uncached verification |
| `scrypt` password/PIN hash (`n=16384, r=8, p=1`) | `271.54 ms` | — | — | Login & seed paths only |
| `scrypt` password/PIN verify (hash + verify) | `590.05 ms` | — | — | Combined call benchmark |

## 2. Optimizations Implemented
- Lazy singleton initialization per worker (`BiFedSRuntime`) prevents duplicate model loads.
- Tracking loop uses `det_size=(320, 320)` and an in-flight lock (`isFrameInFlight`) so frames never queue up.
- Heavy PAD, FaceNet, voice, and projection operations only trigger after lightweight SCRFD checks succeed.
- Blocking inference & audio processing run in worker threads (`asyncio.to_thread`) outside the FastAPI event loop.
- Conservative default CPU threading (`BIFEDS_ONNX_THREADS=2`, `BIFEDS_TORCH_THREADS=2`) avoids oversubscription on 4-core laptops.
- Versioned projection reference cache avoids re-projecting enrolled templates on every verification.
- Per-request isolated temp directories are removed inside `finally` blocks to prevent disk accumulation.
- Live runtime telemetry endpoint: `GET /api/admin/performance`.

## 3. Not Yet Measured (Hardware/Package Dependent)
The following latencies require optional packages/weights (`facenet-pytorch`, `aasist.onnx`, `deepfilternet`, `silero-vad`, `speechbrain`) and live webcam/microphone hardware and are therefore **not claimed here**:
- Live webcam tracking FPS under continuous load
- InsightFace + MiniFASNet end-to-end latency on target i5-1135G7 laptop
- FaceNet MTCNN alignment + extraction latency
- AASIST ONNX, DeepFilterNet3, Silero VAD, and ECAPA-TDNN inference latencies
- Peak RSS RAM with all 7 models resident simultaneously
