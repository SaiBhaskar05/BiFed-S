"""Offline calibration & comparison CLI for voice anti-spoofing providers.

Evaluates DeepfakeGuard Base (XLS-R INT8 ONNX) vs. legacy AASIST baseline on
consented genuine recordings and labeled spoof/replay directories, computing
APCER, BPCER, EER, ROC-AUC, and latency p50/p95.

Usage:
  python scripts/calibrate_voice_pad.py --genuine-dir path/to/real --spoof-dir path/to/spoof --save
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from biometrics.voice.anti_spoof.aasist_baseline import AASISTBaselineProvider
from biometrics.voice.anti_spoof.calibration import compute_pad_metrics, select_validation_threshold
from biometrics.voice.anti_spoof.deepfake_guard import DeepfakeGuardProvider
from biometrics.voice.audio_standardization import _detect_format, _load_audio, _resample


def _load_wavs(folder: Path) -> List[np.ndarray]:
    exts = {".wav", ".flac", ".mp3", ".ogg", ".webm", ".m4a"}
    work = BASE_DIR / "private_media" / "temp_audio"
    work.mkdir(parents=True, exist_ok=True)
    clips: List[np.ndarray] = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        fmt = _detect_format(str(p))
        arr, sr = _load_audio(str(p), fmt, work)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        arr = arr.astype(np.float32)
        if sr != 16000:
            arr = _resample(arr, sr, 16000)
        if len(arr) >= 16000:
            clips.append(arr)
    return clips


def _eval_provider(name: str, provider, gen_clips, spf_clips, max_apcer: float):
    if not provider.load():
        return {"provider": name, "error": "Model unavailable"}
    gen_scores, spf_scores, lats = [], [], []
    for w in gen_clips:
        r = provider.predict(w, 16000)
        if r.genuine_score is not None:
            gen_scores.append(r.genuine_score)
            lats.append(r.latency_ms)
    for w in spf_clips:
        r = provider.predict(w, 16000)
        if r.genuine_score is not None:
            spf_scores.append(r.genuine_score)
            lats.append(r.latency_ms)
    if not gen_scores or not spf_scores:
        return {"provider": name, "error": "Insufficient valid scores"}
    thr, m = select_validation_threshold(gen_scores, spf_scores, max_apcer=max_apcer)
    default_m = compute_pad_metrics(gen_scores, spf_scores, threshold=0.50)
    return {
        "provider": name,
        "default_0_50": default_m,
        "calibrated_max_apcer": {"max_apcer_target": max_apcer, "selected_threshold": round(thr, 4), **m},
        "latency_p50_ms": round(float(np.percentile(lats, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(lats, 95)), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genuine-dir", required=True)
    ap.add_argument("--spoof-dir", required=True)
    ap.add_argument("--max-apcer", type=float, default=0.05)
    ap.add_argument("--save", action="store_true", help="Write local_calibration.json for DeepfakeGuard Base")
    ap.add_argument("--compare-aasist", action="store_true")
    args = ap.parse_args()

    gen_clips = _load_wavs(Path(args.genuine_dir))
    spf_clips = _load_wavs(Path(args.spoof_dir))
    if not gen_clips or not spf_clips:
        print("ERROR: Both --genuine-dir and --spoof-dir must contain >= 1 audio file (>= 1s).", file=sys.stderr)
        return 1

    results = {}
    dg = DeepfakeGuardProvider()
    results["deepfake_guard_base"] = _eval_provider("deepfake_guard_base", dg, gen_clips, spf_clips, args.max_apcer)
    dg.unload()

    if args.compare_aasist:
        aa = AASISTBaselineProvider()
        results["aasist_baseline"] = _eval_provider("aasist_baseline", aa, gen_clips, spf_clips, args.max_apcer)
        aa.unload()

    if args.save and "calibrated_max_apcer" in results["deepfake_guard_base"]:
        cal_out = dg.model_dir / "local_calibration.json"
        cal_out.write_text(
            json.dumps({
                "genuine_threshold": results["deepfake_guard_base"]["calibrated_max_apcer"]["selected_threshold"],
                "metrics": results["deepfake_guard_base"]["calibrated_max_apcer"],
            }, indent=2),
            encoding="utf-8",
        )
        print(f"Saved calibrated threshold to {cal_out}")

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
