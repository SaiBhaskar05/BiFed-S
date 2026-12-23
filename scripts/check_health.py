#!/usr/bin/env python3
"""BiFed-S Dependency, Weight, and Environment Health Check."""
from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PACKAGES = [
    "fastapi", "uvicorn", "jinja2", "pydantic", "starlette", "itsdangerous",
    "numpy", "scipy", "cv2", "PIL", "torch", "torchvision", "torchaudio",
    "onnxruntime", "insightface", "facenet_pytorch", "soundfile", "speechbrain",
    "df", "silero_vad", "huggingface_hub", "sklearn", "httpx",
]


def main() -> None:
    from biometrics.config import settings
    from biometrics.federated import FederatedModelManager

    pkg_status = {}
    for mod in PACKAGES:
        try:
            m = importlib.import_module(mod)
            pkg_status[mod] = getattr(m, "__version__", "installed")
        except Exception as e:
            pkg_status[mod] = f"MISSING ({type(e).__name__})"

    mgr = FederatedModelManager()
    mgr.load_active_if_present()

    report = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "ffmpeg": shutil.which("ffmpeg") or "not found in PATH",
        "packages": pkg_status,
        "assets": {
            "minifasnet_v2": (ROOT / "Silent-Face-Anti-Spoofing/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth").is_file(),
            "minifasnet_v1se": (ROOT / "Silent-Face-Anti-Spoofing/resources/anti_spoof_models/4_0_0_80x80_MiniFASNetV1SE.pth").is_file(),
            "insightface_buffalo_l": (Path.home() / ".insightface/models/buffalo_l").is_dir(),
            "aasist_onnx": (settings.voice_models_dir / "aasist/aasist.onnx").is_file(),
            "ecapa_savedir": any((settings.voice_models_dir / "ecapa_tdnn").iterdir()) if (settings.voice_models_dir / "ecapa_tdnn").is_dir() else False,
        },
        "federated_model": mgr.get_status(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
