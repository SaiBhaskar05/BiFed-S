#!/usr/bin/env python3
"""Download official pretrained voice & FaceNet weights on demand (never touches FL model)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biometrics.config import settings
from biometrics.voice.aasist import AASISTAdapter
from biometrics.voice.anti_spoof.deepfake_guard import PINNED_REVISION, REPO_ID
from biometrics.voice.ecapa_provider import ECAPAEmbeddingProvider
from biometrics.voice.silero_vad import SileroVADAdapter
from biometrics.voice.deepfilternet import DeepFilterNet3Adapter


def download_deepfake_guard() -> bool:
    """Download pinned Tamarillo/voice-deepfake-guard-base INT8 ONNX artifacts."""
    try:
        from huggingface_hub import hf_hub_download

        target = settings.voice_models_dir / "deepfake_guard_base"
        target.mkdir(parents=True, exist_ok=True)
        for fname in (
            "config.json",
            "preprocessor_config.json",
            "calibration.json",
            "onnx_bench.json",
            "train_summary.json",
            "onnx/model_quantized.onnx",
        ):
            hf_hub_download(
                repo_id=REPO_ID,
                filename=fname,
                revision=PINNED_REVISION,
                local_dir=str(target),
            )
        return (target / "onnx" / "model_quantized.onnx").is_file()
    except Exception as exc:
        print(f"DeepfakeGuard download error: {exc}", file=sys.stderr)
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Download official pretrained biometric encoder/PAD weights.")
    ap.add_argument(
        "--deepfake-guard",
        action="store_true",
        help=f"Download {REPO_ID} INT8 ONNX @ {PINNED_REVISION[:12]}",
    )
    ap.add_argument("--aasist", action="store_true", help="Download legacy AASIST ONNX baseline from HuggingFace")
    ap.add_argument("--ecapa", action="store_true", help="Download SpeechBrain ECAPA-TDNN weights")
    ap.add_argument("--vad", action="store_true", help="Initialize Silero VAD weights")
    ap.add_argument("--df3", action="store_true", help="Initialize DeepFilterNet3 weights")
    ap.add_argument("--all-voice", action="store_true", help="Download/initialize active voice pipeline models")
    args = ap.parse_args()

    settings.ensure_dirs()
    if args.deepfake_guard or args.all_voice:
        ok = download_deepfake_guard()
        print("DeepfakeGuard Base:", "OK" if ok else "FAILED (check huggingface_hub & network)")
    if args.aasist:
        ok = AASISTAdapter().load(allow_download=True)
        print("AASIST (legacy baseline):", "OK" if ok else "FAILED (check huggingface_hub & network)")
    if args.df3 or args.all_voice:
        ok = DeepFilterNet3Adapter().load()
        print("DeepFilterNet3:", "OK" if ok else "FAILED (check deepfilternet package)")
    if args.vad or args.all_voice:
        ok = SileroVADAdapter().load()
        print("Silero VAD:", "OK" if ok else "FAILED (check silero-vad package)")
    if args.ecapa or args.all_voice:
        ok = ECAPAEmbeddingProvider().load()
        print("ECAPA-TDNN:", "OK" if ok else "FAILED (check speechbrain package)")


if __name__ == "__main__":
    main()
