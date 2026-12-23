"""Dynamic edge location (FL client) lifecycle manager.

Allows administrators to create, start, stop, rename, and remove real
independent client worker processes directly from the UI without CLI commands.
"""
from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from shared.config import BASE_DIR, load_yaml_config


def _is_port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, int(port))) != 0


def _http_post(url: str, payload: Dict[str, Any], token: str, timeout: float = 3.0) -> Optional[Dict[str, Any]]:
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-FL-Token": token},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


class LocationManager:
    """Manages YAML configs and spawned OS processes for branch locations."""

    def __init__(self, server_url: str = "http://127.0.0.1:8000") -> None:
        self.server_url = server_url.rstrip("/")
        self.configs_dir = BASE_DIR / "configs"
        self.configs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._procs: Dict[str, subprocess.Popen] = {}

    def _list_config_paths(self) -> List[Path]:
        return sorted(self.configs_dir.glob("client_*.yaml"))

    def get_config_for_client(self, client_id: str) -> Optional[Path]:
        for p in self._list_config_paths():
            try:
                cfg = load_yaml_config(str(p))
                if str(cfg.get("client_id")) == client_id:
                    return p
            except Exception:
                continue
        return None

    def list_configured(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for p in self._list_config_paths():
            try:
                cfg = load_yaml_config(str(p))
                cid = str(cfg.get("client_id", ""))
                port = int(cfg.get("port", 0))
                if not cid:
                    continue
                items.append({
                    "client_id": cid,
                    "branch_name": str(cfg.get("branch_name", cid)),
                    "port": port,
                    "host": str(cfg.get("host", "127.0.0.1")),
                    "url": f"http://{cfg.get('host', '127.0.0.1')}:{port}",
                    "config_path": str(p.relative_to(BASE_DIR)).replace("\\", "/"),
                    "custom": bool(cfg.get("created_via_ui", False)),
                })
            except Exception:
                continue
        return items

    def _next_id_and_port(self, preferred_port: Optional[int] = None) -> tuple[str, str, int]:
        used_nums = set()
        used_ports = set()
        for p in self._list_config_paths():
            m = re.search(r"client_(\d+)\.yaml$", p.name)
            if m:
                used_nums.add(int(m.group(1)))
            try:
                cfg = load_yaml_config(str(p))
                used_ports.add(int(cfg.get("port", 0)))
            except Exception:
                pass
        n = 1
        while n in used_nums:
            n += 1
        client_id = f"CLIENT-{n:02d}"
        slug = f"client_{n:02d}"

        if preferred_port is not None and int(preferred_port) > 1024 and int(preferred_port) not in used_ports and _is_port_free(int(preferred_port)):
            port = int(preferred_port)
        else:
            port = 8100 + n
            while port in used_ports or not _is_port_free(port):
                port += 1
        return client_id, slug, port

    def create_location(
        self,
        branch_name: str,
        preferred_port: Optional[int] = None,
        auto_start: bool = True,
        admin_username: Optional[str] = None,
        admin_password: Optional[str] = None,
    ) -> Dict[str, Any]:
        clean_name = " ".join(branch_name.strip().split())
        if not clean_name:
            return {"success": False, "message": "Please enter a location name."}
        if len(clean_name) > 60:
            return {"success": False, "message": "Location name must be 60 characters or fewer."}

        with self._lock:
            client_id, slug, port = self._next_id_and_port(preferred_port)
            cfg_path = self.configs_dir / f"{slug}.yaml"
            runtime_rel = f"runtime/{slug}"
            login_user = (admin_username or slug.replace("_", "")).strip().lower()
            login_pw = (admin_password or "").strip() or "pass123"
            cfg_data = {
                "role": "client",
                "client_id": client_id,
                "branch_name": clean_name,
                "host": "127.0.0.1",
                "port": port,
                "server_url": self.server_url,
                "runtime_dir": runtime_rel,
                "shard_dir": f"{runtime_rel}/local_shard",
                "models_dir": f"{runtime_rel}/models",
                "db_path": f"{runtime_rel}/client.db",
                "heartbeat_interval_sec": 5,
                "admin_username": login_user,
                "created_via_ui": True,
            }
            cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
            rt_dir = BASE_DIR / runtime_rel
            (rt_dir / "local_shard").mkdir(parents=True, exist_ok=True)
            (rt_dir / "models").mkdir(parents=True, exist_ok=True)
            # Pre-seed the branch DB admin so the initial password never sits in YAML
            from client.fl_worker import ClientLocalDB
            b_db = ClientLocalDB(rt_dir / "client.db", client_id, clean_name)
            b_db.seed_admin_if_missing(login_user, login_pw, f"{clean_name} Manager")
            (rt_dir / "credentials.txt").write_text(
                f"Location: {clean_name} ({client_id})\nURL: http://127.0.0.1:{port}/\nUsername: {login_user}\nPassword: {login_pw}\n",
                encoding="utf-8",
            )

        started = False
        start_msg = ""
        if auto_start:
            s_res = self.start_location(client_id)
            started = bool(s_res.get("success"))
            start_msg = s_res.get("message", "")

        return {
            "success": True,
            "client_id": client_id,
            "branch_name": clean_name,
            "port": port,
            "url": f"http://127.0.0.1:{port}",
            "admin_username": login_user,
            "initial_password": login_pw,
            "config_path": str(cfg_path.relative_to(BASE_DIR)).replace("\\", "/"),
            "started": started,
            "message": f"Location '{clean_name}' created ({client_id}). Login: {login_user}" + (f" ({start_msg})" if not started and start_msg else ""),
        }

    def start_location(self, client_id: str) -> Dict[str, Any]:
        cfg_path = self.get_config_for_client(client_id)
        if not cfg_path:
            return {"success": False, "message": f"No setup found for {client_id}."}
        cfg = load_yaml_config(str(cfg_path))
        port = int(cfg["port"])
        host = str(cfg.get("host", "127.0.0.1"))
        if not _is_port_free(port, host):
            return {"success": True, "already_running": True, "message": f"{client_id} is already running."}

        runtime_dir = BASE_DIR / cfg["runtime_dir"]
        runtime_dir.mkdir(parents=True, exist_ok=True)
        log_path = runtime_dir / "worker.log"
        log_file = open(log_path, "ab")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [sys.executable, "-m", "client.fl_worker", "--config", str(cfg_path.relative_to(BASE_DIR)).replace("\\", "/")],
            cwd=str(BASE_DIR),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=creation_flags,
        )
        with self._lock:
            self._procs[client_id] = proc

        # Give it up to 4 seconds to bind port so UI sees it online quickly
        deadline = time.time() + 4.0
        while time.time() < deadline:
            if proc.poll() is not None:
                return {"success": False, "message": f"{client_id} exited early. Check {log_path.name}."}
            if not _is_port_free(port, host):
                break
            time.sleep(0.25)

        return {"success": True, "pid": proc.pid, "port": port, "message": f"{cfg.get('branch_name', client_id)} is starting."}

    def stop_location(self, client_id: str) -> Dict[str, Any]:
        with self._lock:
            proc = self._procs.pop(client_id, None)
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            return {"success": True, "message": f"{client_id} stopped."}
        return {"success": False, "message": f"{client_id} was started outside this console. Close its window or run scripts/stop_demo.ps1."}

    def rename_location(self, client_id: str, new_name: str, client_url: Optional[str], token: str) -> Dict[str, Any]:
        clean = " ".join(new_name.strip().split())
        if not clean:
            return {"success": False, "message": "Please enter a valid location name."}
        cfg_path = self.get_config_for_client(client_id)
        if cfg_path:
            try:
                cfg = load_yaml_config(str(cfg_path))
                cfg["branch_name"] = clean
                cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                if not client_url:
                    client_url = f"http://{cfg.get('host', '127.0.0.1')}:{cfg['port']}"
            except Exception:
                pass
        if client_url:
            _http_post(f"{client_url.rstrip('/')}/api/client/rename", {"branch_name": clean}, token, timeout=2.0)
        return {"success": True, "branch_name": clean}

    def remove_location(self, client_id: str) -> Dict[str, Any]:
        cfg_path = self.get_config_for_client(client_id)
        is_custom = False
        if cfg_path:
            try:
                cfg = load_yaml_config(str(cfg_path))
                is_custom = bool(cfg.get("created_via_ui", False))
            except Exception:
                pass
        with self._lock:
            proc = self._procs.pop(client_id, None)
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        if is_custom and cfg_path and cfg_path.is_file():
            cfg_path.unlink(missing_ok=True)
        return {"success": True, "removed_config": is_custom}
