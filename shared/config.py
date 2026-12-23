"""YAML configuration loader for BiFed-S server and edge clients."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml

BASE_DIR = Path(__file__).resolve().parent.parent


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = BASE_DIR / p
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def get_federation_token() -> str:
    """Shared local token authenticating edge clients to the FL server."""
    env_tok = os.getenv("BIFEDS_FL_TOKEN", "").strip()
    if env_tok:
        return env_tok
    tok_file = BASE_DIR / "runtime" / ".fl_token"
    tok_file.parent.mkdir(parents=True, exist_ok=True)
    if tok_file.is_file():
        t = tok_file.read_text(encoding="utf-8").strip()
        if len(t) >= 24:
            return t
    import secrets
    t = secrets.token_hex(24)
    tok_file.write_text(t, encoding="utf-8")
    return t
