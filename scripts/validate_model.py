#!/usr/bin/env python3
"""Validate (and optionally activate) an externally supplied federated model package."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biometrics.federated import FederatedModelManager


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate a BiFed-S federated .pt model bundle.")
    ap.add_argument("model_path", help="Path to central_biometric_model_paired.pt (or compatible bundle)")
    ap.add_argument("--manifest", help="Optional path to accompanying manifest.json", default=None)
    ap.add_argument("--activate", action="store_true", help="Atomically activate after validation passes")
    args = ap.parse_args()

    mgr = FederatedModelManager()
    res = mgr.validate_model_file(args.model_path, manifest_path=args.manifest)
    print(json.dumps(res, indent=2))
    if not res.get("valid"):
        return 1

    if args.activate:
        act = mgr.activate_model(args.model_path, manifest_path=args.manifest)
        print("\nActivated model:")
        print(json.dumps(act, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
