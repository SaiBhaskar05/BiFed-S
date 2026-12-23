"""Real multi-process federated learning coordinator for BiFed-S."""
from __future__ import annotations

import hashlib
import json
import queue
import shutil
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from shared.aggregation import (
    SUPPORTED_STRATEGIES,
    b64_to_ndarrays,
    ndarrays_to_b64,
    run_aggregation,
    validate_strategy_for_clients,
    validate_tensors,
)
from shared.config import BASE_DIR, get_federation_token, load_yaml_config
from shared.dp import compute_fl_epsilon, format_privacy_table
from shared.fl_trainer import (
    build_projection_model,
    encoder_to_ndarrays,
    evaluate_and_calibrate_multimodal,
    export_federated_checkpoint_bundle,
    init_shared_encoder_arrays,
    ndarrays_to_encoder,
)
from shared.secagg import run_secagg_round
from .registry import ServerRegistryDB


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_post_json(url: str, payload: Dict[str, Any], token: str, timeout: float = 120.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "X-FL-Token": token},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class FederationCoordinator:
    def __init__(self, config_path: str = "configs/server.yaml") -> None:
        self.cfg = load_yaml_config(config_path)
        self.runtime_dir = BASE_DIR / self.cfg.get("runtime_dir", "runtime/server")
        self.models_dir = self.runtime_dir / "model_registry"
        self.eval_dir = BASE_DIR / self.cfg.get("eval_data_dir", "runtime/server/eval_data")
        self.ref_model_path = BASE_DIR / self.cfg.get(
            "reference_model_path",
            ".ref_repos/fl_module/models/federated_clean_paired/central_biometric_model_paired.pt",
        )
        self.benchmarks_dir = BASE_DIR / self.cfg.get("benchmarks_dir", ".ref_repos/fl_module/embedding_scores")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)

        self.db = ServerRegistryDB(self.runtime_dir / "server.db")
        self.token = get_federation_token()

        self._sub_lock = threading.Lock()
        self._subscribers: List[queue.Queue] = []

        self._job_lock = threading.Lock()
        self._active_job_id: Optional[str] = None
        self._stop_requested = threading.Event()
        self._cc_mom_face: Optional[np.ndarray] = None
        self._cc_mom_voice: Optional[np.ndarray] = None
        self._auto_trigger_lock = threading.Lock()
        self._auto_trigger_timer: Optional[threading.Timer] = None
        self._auto_trigger_pending: bool = False
        self._auto_trigger_last_branch: str = ""

        self._seed_reference_model_if_missing()

    # ------------------------------------------------------------------
    # SSE event bus (driven 100% by genuine server actions)
    # ------------------------------------------------------------------
    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=200)
        with self._sub_lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._sub_lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def emit(self, event_type: str, message: str, *, client_id: Optional[str] = None, job_id: Optional[str] = None, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ev = self.db.add_event(event_type, message, client_id=client_id, job_id=job_id, payload=payload)
        with self._sub_lock:
            dead: List[queue.Queue] = []
            for q in self._subscribers:
                try:
                    q.put_nowait(ev)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._subscribers.remove(q)
        return ev

    # ------------------------------------------------------------------
    # Model loading & reference seeding
    # ------------------------------------------------------------------
    def _load_encoder_arrays_from_pt(self, ckpt_path: Path) -> Tuple[List[np.ndarray], List[np.ndarray], Dict[str, Any]]:
        bundle = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        face_m = build_projection_model("face", num_classes=2)
        voice_m = build_projection_model("voice", num_classes=2)
        if "modalities" in bundle:
            f_sd = bundle["modalities"]["face"]["model_state_dict"]
            v_sd = bundle["modalities"]["voice"]["model_state_dict"]
            f_enc_sd = {k[len("encoder."):]: v for k, v in f_sd.items() if k.startswith("encoder.")}
            v_enc_sd = {k[len("encoder."):]: v for k, v in v_sd.items() if k.startswith("encoder.")}
        elif "face_encoder" in bundle:
            f_enc_sd = bundle["face_encoder"]
            v_enc_sd = bundle["voice_encoder"]
        else:
            f_enc_sd = {k[len("encoder."):]: v for k, v in bundle["face_state_dict"].items() if k.startswith("encoder.")}
            v_enc_sd = {k[len("encoder."):]: v for k, v in bundle["voice_state_dict"].items() if k.startswith("encoder.")}
        face_m.encoder.load_state_dict(f_enc_sd, strict=True)
        voice_m.encoder.load_state_dict(v_enc_sd, strict=True)
        return encoder_to_ndarrays(face_m), encoder_to_ndarrays(voice_m), bundle

    def _seed_reference_model_if_missing(self) -> None:
        versions = self.db.list_model_versions()
        if versions:
            return
        if self.ref_model_path.is_file():
            dst = self.models_dir / "fl_v0_ref_paired.pt"
            shutil.copy2(self.ref_model_path, dst)
            try:
                _, _, bundle = self._load_encoder_arrays_from_pt(dst)
                fusion = bundle.get("fusion", {})
                mods = bundle.get("modalities", {})
                self.db.register_model_version({
                    "model_version": "v0-ref-paired",
                    "parent_version": None,
                    "source": "imported_reference_checkpoint",
                    "status": "candidate",
                    "checkpoint_path": str(dst.relative_to(BASE_DIR)).replace("\\", "/"),
                    "sha256": _sha256_file(dst),
                    "size_bytes": dst.stat().st_size,
                    "participants": [],
                    "metrics": {
                        "face_val": mods.get("face", {}).get("val_metrics"),
                        "voice_val": mods.get("voice", {}).get("val_metrics"),
                        "fusion_val": fusion.get("val_metrics"),
                        "face_test": mods.get("face", {}).get("test_metrics"),
                        "voice_test": mods.get("voice", {}).get("test_metrics"),
                        "fusion_test": fusion.get("test_metrics"),
                    },
                    "calibration": fusion.get("calibration", {}),
                    "thresholds": fusion.get("thresholds", {}),
                    "fusion_weights": fusion.get("weights", {"face": 0.85, "voice": 0.15}),
                })
                return
            except Exception:
                pass
        # Fallback: create a fresh initialized baseline v0-init
        dst = self.models_dir / "fl_v0_init.pt"
        f_enc = init_shared_encoder_arrays("face", seed=42)
        v_enc = init_shared_encoder_arrays("voice", seed=42)
        eval_res = {
            "calibration": {"face_min": -1.0, "face_max": 1.0, "voice_min": -1.0, "voice_max": 1.0},
            "fusion_weights": {"face": 0.85, "voice": 0.15},
            "thresholds": {"face_projected_eer": 0.5, "voice_projected_eer": 0.5, "fused_eer": 0.5},
        }
        export_federated_checkpoint_bundle(dst, model_version="v0-init", face_enc=f_enc, voice_enc=v_enc, eval_result=eval_res)
        self.db.register_model_version({
            "model_version": "v0-init",
            "source": "fresh_initialization",
            "status": "candidate",
            "checkpoint_path": str(dst.relative_to(BASE_DIR)).replace("\\", "/"),
            "sha256": _sha256_file(dst),
            "size_bytes": dst.stat().st_size,
            "calibration": eval_res["calibration"],
            "thresholds": eval_res["thresholds"],
            "fusion_weights": eval_res["fusion_weights"],
        })

    def get_active_model_record(self) -> Optional[Dict[str, Any]]:
        for mv in self.db.list_model_versions():
            if mv["status"] == "active":
                return mv
        return None

    def get_latest_base_model(self) -> Optional[Dict[str, Any]]:
        return self.get_active_model_record() or (self.db.list_model_versions()[0] if self.db.list_model_versions() else None)

    def _load_eval_splits(self) -> Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        paths = {
            "face_val": self.eval_dir / "face_val.npz",
            "voice_val": self.eval_dir / "voice_val.npz",
            "face_test": self.eval_dir / "face_test.npz",
            "voice_test": self.eval_dir / "voice_test.npz",
        }
        if not all(p.is_file() for p in paths.values()):
            return None
        out = {}
        for k, p in paths.items():
            d = np.load(p)
            out[k] = (d["X"].astype(np.float32), d["y"].astype(np.int64))
        return out

    # ------------------------------------------------------------------
    # Client registration & status
    # ------------------------------------------------------------------
    def register_heartbeat(self, data: Dict[str, Any]) -> Dict[str, Any]:
        cid = str(data["client_id"])
        existing = {c["client_id"]: c for c in self.db.list_clients(stale_after_sec=999999)}
        is_new = cid not in existing
        was_offline = (not is_new) and (time.time() - float(existing[cid]["last_heartbeat"]) > 20.0)
        rec = self.db.upsert_client(
            client_id=cid,
            branch_name=str(data.get("branch_name", cid)),
            url=str(data["url"]),
            active_model_version=data.get("active_model_version"),
            n_local_ids=int(data.get("n_local_ids", 0)),
            face_samples=int(data.get("face_samples", 0)),
            voice_samples=int(data.get("voice_samples", 0)),
            training_state=str(data.get("training_state", "idle")),
            meta=data.get("meta") or {},
        )
        if is_new or was_offline:
            self.emit(
                "client_registered" if is_new else "client_online",
                f"{cid} ({rec['branch_name']}) connected.",
                client_id=cid,
                payload={"url": rec["url"], "n_local_ids": rec["n_local_ids"]},
            )
        return {"success": True, "server_time": time.time(), "active_model_version": (self.get_active_model_record() or {}).get("model_version")}

    def get_overview(self) -> Dict[str, Any]:
        clients = self.db.list_clients()
        online = [c for c in clients if c["status"] == "online"]
        active_mv = self.get_active_model_record()
        jobs = self.db.list_jobs(limit=10)
        rounds = self.db.list_rounds(limit=30)
        events = self.db.list_events(limit=30)
        last_agg = rounds[0]["created_at"] if rounds else None
        cur_round = jobs[0]["rounds_completed"] if jobs else 0
        return {
            "success": True,
            "server_name": self.cfg.get("server_name", "BiFed-S Central Federation Server"),
            "connected_clients": len(online),
            "total_clients": len(clients),
            "clients": clients,
            "active_model": active_mv,
            "model_versions": self.db.list_model_versions(),
            "active_job_id": self._active_job_id,
            "current_round": cur_round,
            "last_aggregation_at": last_agg,
            "jobs": jobs,
            "rounds": list(reversed(rounds)),
            "events": events,
            "supported_strategies": list(SUPPORTED_STRATEGIES),
            "eval_data_ready": self._load_eval_splits() is not None,
        }

    # ------------------------------------------------------------------
    # Real multi-process federated training job
    # ------------------------------------------------------------------
    def start_training_job(self, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._job_lock:
            if self._active_job_id is not None:
                return {"success": False, "message": f"Training job {self._active_job_id} is already running."}

            online_clients = [
                c for c in self.db.list_clients()
                if c["status"] == "online" and c.get("meta", {}).get("join_updates", True) is not False
            ]
            wanted = params.get("participants") or [c["client_id"] for c in online_clients]
            selected = [c for c in online_clients if c["client_id"] in wanted]
            if not selected:
                return {"success": False, "message": "No online clients available to train."}

            strategy = str(params.get("strategy", "fedprox")).lower()
            byz_f = int(params.get("byzantine_f", 0))
            ok, msg = validate_strategy_for_clients(strategy, len(selected), byz_f)
            if not ok:
                return {"success": False, "message": msg}
            if strategy == "fltrust":
                return {
                    "success": False,
                    "message": "FLTrust requires a dedicated server-side trusted root training set. Use fedprox, norm_clip, rfa, centered_clipping, or flame for live client rounds.",
                }

            rounds_total = max(1, min(15, int(params.get("rounds", 3))))
            local_epochs = max(1, min(5, int(params.get("local_epochs", 1))))
            batch_size = max(8, min(256, int(params.get("batch_size", 64))))
            lr = float(params.get("learning_rate", 0.001))
            fedprox_mu = float(params.get("fedprox_mu", 0.01))
            ldp_clip = float(params.get("ldp_clip", 0.0))
            ldp_sigma = float(params.get("ldp_sigma", 0.0))
            server_clip = float(params.get("server_clip_norm", 2.0))
            start_from = str(params.get("start_from", "fresh")).lower()

            job_id = f"job_{uuid.uuid4().hex[:10]}"
            self._active_job_id = job_id
            self._stop_requested.clear()
            self._cc_mom_face = None
            self._cc_mom_voice = None

            job_row = {
                "job_id": job_id,
                "status": "running",
                "strategy": strategy,
                "rounds_total": rounds_total,
                "local_epochs": local_epochs,
                "batch_size": batch_size,
                "learning_rate": lr,
                "fedprox_mu": fedprox_mu,
                "byzantine_f": byz_f,
                "ldp_clip": ldp_clip,
                "ldp_sigma": ldp_sigma,
                "participants": [c["client_id"] for c in selected],
            }
            self.db.create_job(job_row)
            self.emit(
                "job_started",
                f"Started FL job {job_id} ({strategy}, {rounds_total} rounds, {len(selected)} clients).",
                job_id=job_id,
                payload={"strategy": strategy, "rounds": rounds_total, "clients": job_row["participants"]},
            )

            t = threading.Thread(
                target=self._run_job_thread,
                args=(job_id, selected, job_row, server_clip, start_from),
                name=f"fl-{job_id}",
                daemon=True,
            )
            t.start()
            return {"success": True, "job_id": job_id, "message": f"Training job {job_id} started."}

    def trigger_auto_update_on_registration(self, client_id: str, branch_name: str, paired_people: int) -> Dict[str, Any]:
        """Debounced automatic global model update triggered when a new person is registered."""
        self.emit(
            "registration_trigger",
            f"New registration at {branch_name} ({paired_people} local profile(s)) — scheduling automatic global update.",
            client_id=client_id,
            payload={"paired_people": paired_people},
        )
        with self._auto_trigger_lock:
            self._auto_trigger_last_branch = branch_name
            self._auto_trigger_pending = True
            if self._auto_trigger_timer is not None:
                self._auto_trigger_timer.cancel()
            self._auto_trigger_timer = threading.Timer(5.0, self._run_auto_registration_update)
            self._auto_trigger_timer.daemon = True
            self._auto_trigger_timer.start()
        return {"success": True, "scheduled": True, "delay_sec": 5.0}

    def _run_auto_registration_update(self) -> None:
        with self._auto_trigger_lock:
            if not self._auto_trigger_pending:
                return
            self._auto_trigger_pending = False
            bname = self._auto_trigger_last_branch

        if self._active_job_id is not None:
            # Busy right now — retry shortly without interrupting active round
            with self._auto_trigger_lock:
                self._auto_trigger_pending = True
                self._auto_trigger_timer = threading.Timer(12.0, self._run_auto_registration_update)
                self._auto_trigger_timer.daemon = True
                self._auto_trigger_timer.start()
            return

        eligible = [
            c["client_id"] for c in self.db.list_clients()
            if c["status"] == "online"
            and int(c.get("n_local_ids", 0)) > 0
            and c.get("meta", {}).get("join_updates", True) is not False
        ]
        if not eligible:
            self.emit("auto_update_skipped", f"Skipped auto-update after {bname} registration (no eligible locations with >=2 paired profiles).")
            return

        prev_active = self.get_active_model_record()
        prev_eer = (prev_active or {}).get("metrics", {}).get("fusion_val", {}).get("eer")
        res = self.start_training_job({
            "strategy": "fedprox",
            "rounds": 1,
            "local_epochs": 1,
            "batch_size": 64,
            "learning_rate": 0.001,
            "fedprox_mu": 0.01,
            "byzantine_f": 0,
            "start_from": "active",
            "participants": eligible,
        })
        if not res.get("success"):
            return
        job_id = res["job_id"]
        # Wait briefly in background thread for the 1-round job to finish and safely auto-promote if valid
        deadline = time.time() + 180.0
        while time.time() < deadline and self._active_job_id == job_id:
            time.sleep(1.0)
        jobs = [j for j in self.db.list_jobs(limit=5) if j["job_id"] == job_id]
        if not jobs or jobs[0]["status"] != "completed":
            return
        cand = jobs[0].get("candidate_model_version")
        if not cand:
            return
        cand_rec = self.db.get_model_version(cand)
        cand_eer = (cand_rec or {}).get("metrics", {}).get("fusion_val", {}).get("eer")
        if prev_eer is None or cand_eer is None or float(cand_eer) <= float(prev_eer) + 0.005:
            self.promote_model(cand)
            self.emit(
                "auto_update_promoted",
                f"Auto-update after {bname} registration promoted {cand} across online locations.",
                job_id=job_id,
                payload={"model_version": cand, "val_eer": cand_eer},
            )
        else:
            self.emit(
                "auto_update_held",
                f"Auto-update candidate {cand} held for review (val EER {cand_eer:.4f} vs active {prev_eer:.4f}).",
                job_id=job_id,
            )

    def stop_active_job(self) -> Dict[str, Any]:
        if self._active_job_id is None:
            return {"success": False, "message": "No active training job."}
        self._stop_requested.set()
        self.emit("job_stop_requested", f"Stop requested for {self._active_job_id}.", job_id=self._active_job_id)
        return {"success": True, "job_id": self._active_job_id, "message": "Stop signal sent; finishing current step cleanly."}

    def _run_job_thread(self, job_id: str, participants: List[Dict[str, Any]], cfg: Dict[str, Any], server_clip: float, start_from: str) -> None:
        try:
            parent_version: Optional[str] = None
            if start_from == "active" and (base_mv := self.get_latest_base_model()):
                parent_version = base_mv["model_version"]
                g_face, g_voice, _ = self._load_encoder_arrays_from_pt(BASE_DIR / base_mv["checkpoint_path"])
            else:
                parent_version = "v0-init"
                g_face = init_shared_encoder_arrays("face", seed=42)
                g_voice = init_shared_encoder_arrays("voice", seed=42)

            eval_splits = self._load_eval_splits()
            best_eval: Optional[Dict[str, Any]] = None
            best_face = [a.copy() for a in g_face]
            best_voice = [a.copy() for a in g_voice]
            best_round = 0
            best_key = None

            # Baseline round 0 evaluation (so user sees real improvement from random/initial -> trained!)
            if eval_splits is not None:
                r0_eval = evaluate_and_calibrate_multimodal(
                    g_face, g_voice,
                    eval_splits["face_val"], eval_splits["voice_val"],
                    w_face_fixed=float(self.cfg.get("defaults", {}).get("w_face", 0.85)),
                    w_voice_fixed=float(self.cfg.get("defaults", {}).get("w_voice", 0.15)),
                )
                self.db.add_round({
                    "job_id": job_id,
                    "round_num": 0,
                    "strategy": cfg["strategy"],
                    "participants": [],
                    "accepted": [],
                    "face_val_eer": r0_eval["face_val"]["eer"],
                    "voice_val_eer": r0_eval["voice_val"]["eer"],
                    "fusion_val_eer": r0_eval["fusion_val"]["eer"],
                    "fusion_val_auc": r0_eval["fusion_val"]["roc_auc"],
                    "stats": {"note": "Pre-training round 0 baseline evaluation"},
                })

            for r in range(1, int(cfg["rounds_total"]) + 1):
                if self._stop_requested.is_set():
                    self.db.update_job(job_id, status="stopped", finished_at=time.time())
                    self.emit("job_stopped", f"Job {job_id} stopped cleanly before round {r}.", job_id=job_id)
                    return

                t_round = time.perf_counter()
                f_ser = ndarrays_to_b64(g_face)
                v_ser = ndarrays_to_b64(g_voice)
                dist_bytes = f_ser["bytes"] + v_ser["bytes"]

                self.emit(
                    "model_distributed",
                    f"Round {r}/{cfg['rounds_total']}: distributing global model ({round(dist_bytes/1024, 1)} KB) to {len(participants)} clients.",
                    job_id=job_id,
                    payload={"round": r, "clients": [c["client_id"] for c in participants], "bytes": dist_bytes},
                )

                client_faces: List[List[np.ndarray]] = []
                client_voices: List[List[np.ndarray]] = []
                f_counts: List[int] = []
                v_counts: List[int] = []
                f_losses: List[float] = []
                v_losses: List[float] = []
                accepted_ids: List[str] = []
                transfer_bytes = dist_bytes * len(participants)

                # Sequential client execution to protect 8 GB RAM / CPU responsiveness
                for c in participants:
                    if self._stop_requested.is_set():
                        break
                    cid = c["client_id"]
                    self.db.set_client_state(cid, "training")
                    self.emit("client_training", f"{cid} ({c['branch_name']}) training locally (round {r}).", client_id=cid, job_id=job_id, payload={"round": r})
                    try:
                        resp = _http_post_json(
                            f"{c['url']}/api/client/train-round",
                            {
                                "job_id": job_id,
                                "round_num": r,
                                "face_encoder_b64": f_ser["payload_b64"],
                                "voice_encoder_b64": v_ser["payload_b64"],
                                "local_epochs": cfg["local_epochs"],
                                "batch_size": cfg["batch_size"],
                                "learning_rate": cfg["learning_rate"],
                                "weight_decay": 0.0001,
                                "fedprox_mu": cfg["fedprox_mu"],
                                "ldp_clip": cfg["ldp_clip"],
                                "ldp_sigma": cfg["ldp_sigma"],
                            },
                            self.token,
                            timeout=180.0,
                        )
                        if not resp.get("success"):
                            raise RuntimeError(resp.get("message", "Client training failed"))

                        cf = b64_to_ndarrays(resp["face_encoder_b64"])
                        cv = b64_to_ndarrays(resp["voice_encoder_b64"])
                        ok_f, msg_f = validate_tensors(cf, g_face)
                        ok_v, msg_v = validate_tensors(cv, g_voice)
                        if not ok_f or not ok_v:
                            raise ValueError(f"Invalid update tensors: {msg_f if not ok_f else msg_v}")

                        client_faces.append(cf)
                        client_voices.append(cv)
                        f_counts.append(int(resp["face_metrics"]["n_samples"]))
                        v_counts.append(int(resp["voice_metrics"]["n_samples"]))
                        f_losses.append(float(resp["face_metrics"]["train_loss"]))
                        v_losses.append(float(resp["voice_metrics"]["train_loss"]))
                        accepted_ids.append(cid)
                        transfer_bytes += int(resp.get("transfer_bytes", 0))
                        self.emit(
                            "client_update_received",
                            f"{cid} submitted update (face loss={resp['face_metrics']['train_loss']:.4f}, voice loss={resp['voice_metrics']['train_loss']:.4f}).",
                            client_id=cid,
                            job_id=job_id,
                            payload={
                                "round": r,
                                "face_loss": resp["face_metrics"]["train_loss"],
                                "voice_loss": resp["voice_metrics"]["train_loss"],
                                "face_acc": resp["face_metrics"]["local_acc"],
                                "voice_acc": resp["voice_metrics"]["local_acc"],
                                "delta_norm_face": resp["face_metrics"]["delta_norm"],
                                "delta_norm_voice": resp["voice_metrics"]["delta_norm"],
                            },
                        )
                    except (urllib.error.URLError, Exception) as exc:
                        self.emit("client_error", f"{cid} skipped in round {r}: {exc}", client_id=cid, job_id=job_id)
                    finally:
                        self.db.set_client_state(cid, "idle")

                if not accepted_ids:
                    raise RuntimeError(f"No valid client updates received in round {r}.")

                self.emit("aggregating", f"Round {r}: aggregating {len(accepted_ids)} updates via {cfg['strategy']}.", job_id=job_id, payload={"round": r, "strategy": cfg["strategy"], "accepted": accepted_ids})
                t_agg = time.perf_counter()
                g_face, f_stats, self._cc_mom_face = run_aggregation(
                    cfg["strategy"], client_faces, g_face, f_counts,
                    server_clip_norm=server_clip, byzantine_f=cfg["byzantine_f"],
                    cc_momentum=self._cc_mom_face, seed=r,
                )
                g_voice, v_stats, self._cc_mom_voice = run_aggregation(
                    cfg["strategy"], client_voices, g_voice, v_counts,
                    server_clip_norm=server_clip, byzantine_f=cfg["byzantine_f"],
                    cc_momentum=self._cc_mom_voice, seed=r,
                )
                agg_ms = (time.perf_counter() - t_agg) * 1000.0

                eval_res = None
                if eval_splits is not None:
                    eval_res = evaluate_and_calibrate_multimodal(
                        g_face, g_voice,
                        eval_splits["face_val"], eval_splits["voice_val"],
                        w_face_fixed=float(self.cfg.get("defaults", {}).get("w_face", 0.85)),
                        w_voice_fixed=float(self.cfg.get("defaults", {}).get("w_voice", 0.15)),
                    )
                    key = (-eval_res["fusion_val"]["eer"], eval_res["fusion_val"]["roc_auc"])
                    if best_key is None or key > best_key:
                        best_key = key
                        best_eval = eval_res
                        best_face = [a.copy() for a in g_face]
                        best_voice = [a.copy() for a in g_voice]
                        best_round = r
                else:
                    best_face = [a.copy() for a in g_face]
                    best_voice = [a.copy() for a in g_voice]
                    best_round = r

                round_ms = (time.perf_counter() - t_round) * 1000.0
                round_row = {
                    "job_id": job_id,
                    "round_num": r,
                    "strategy": cfg["strategy"],
                    "participants": [c["client_id"] for c in participants],
                    "accepted": accepted_ids,
                    "mean_face_loss": round(float(np.mean(f_losses)), 5),
                    "mean_voice_loss": round(float(np.mean(v_losses)), 5),
                    "face_val_eer": eval_res["face_val"]["eer"] if eval_res else None,
                    "voice_val_eer": eval_res["voice_val"]["eer"] if eval_res else None,
                    "fusion_val_eer": eval_res["fusion_val"]["eer"] if eval_res else None,
                    "fusion_val_auc": eval_res["fusion_val"]["roc_auc"] if eval_res else None,
                    "agg_time_ms": round(agg_ms, 2),
                    "round_time_ms": round(round_ms, 2),
                    "transfer_bytes": transfer_bytes,
                    "stats": {"face": f_stats, "voice": v_stats},
                }
                self.db.add_round(round_row)
                self.db.update_job(job_id, rounds_completed=r)
                self.emit(
                    "round_completed",
                    f"Round {r}/{cfg['rounds_total']} complete — fusion val EER: "
                    + (f"{eval_res['fusion_val']['eer']*100:.2f}%" if eval_res else "N/A")
                    + f" ({round_ms/1000:.1f}s).",
                    job_id=job_id,
                    payload=round_row,
                )

            # Final held-out test evaluation on best validation round (strictly once!)
            if eval_splits is not None:
                final_eval = evaluate_and_calibrate_multimodal(
                    best_face, best_voice,
                    eval_splits["face_val"], eval_splits["voice_val"],
                    eval_splits["face_test"], eval_splits["voice_test"],
                    w_face_fixed=float(self.cfg.get("defaults", {}).get("w_face", 0.85)),
                    w_voice_fixed=float(self.cfg.get("defaults", {}).get("w_voice", 0.15)),
                )
            else:
                final_eval = {
                    "calibration": {"face_min": -1.0, "face_max": 1.0, "voice_min": -1.0, "voice_max": 1.0},
                    "fusion_weights": {"face": 0.85, "voice": 0.15},
                    "thresholds": {"face_projected_eer": 0.5, "voice_projected_eer": 0.5, "fused_eer": 0.5},
                }

            ver_num = len(self.db.list_model_versions())
            model_version = f"v{ver_num}-{cfg['strategy']}-r{best_round}-{job_id[-4:]}"
            ckpt_path = self.models_dir / f"{model_version}.pt"
            export_federated_checkpoint_bundle(
                ckpt_path,
                model_version=model_version,
                face_enc=best_face,
                voice_enc=best_voice,
                eval_result=final_eval,
                protocol=f"real_3client_demo_{cfg['strategy']}_fedprox",
            )
            self.db.register_model_version({
                "model_version": model_version,
                "parent_version": parent_version,
                "source": "live_federated_training",
                "status": "candidate",
                "job_id": job_id,
                "round_num": best_round,
                "checkpoint_path": str(ckpt_path.relative_to(BASE_DIR)).replace("\\", "/"),
                "sha256": _sha256_file(ckpt_path),
                "size_bytes": ckpt_path.stat().st_size,
                "participants": [c["client_id"] for c in participants],
                "metrics": {
                    "face_val": final_eval.get("face_val"),
                    "voice_val": final_eval.get("voice_val"),
                    "fusion_val": final_eval.get("fusion_val"),
                    "face_test": final_eval.get("face_test"),
                    "voice_test": final_eval.get("voice_test"),
                    "fusion_test": final_eval.get("fusion_test"),
                    "dp": compute_fl_epsilon(cfg["ldp_sigma"], cfg["rounds_total"]),
                },
                "calibration": final_eval["calibration"],
                "thresholds": final_eval["thresholds"],
                "fusion_weights": final_eval["fusion_weights"],
            })
            self.db.update_job(job_id, status="completed", candidate_model_version=model_version, finished_at=time.time())
            self.emit(
                "job_completed",
                f"Job {job_id} complete — candidate model {model_version} ready for validation & promotion.",
                job_id=job_id,
                payload={"model_version": model_version, "best_round": best_round},
            )
        except Exception as exc:
            self.db.update_job(job_id, status="failed", error=str(exc), finished_at=time.time())
            self.emit("job_failed", f"Job {job_id} failed: {exc}", job_id=job_id)
        finally:
            with self._job_lock:
                self._active_job_id = None

    # ------------------------------------------------------------------
    # Atomic model promotion, client sync, and rollback
    # ------------------------------------------------------------------
    def promote_model(self, model_version: str) -> Dict[str, Any]:
        mv = self.db.get_model_version(model_version)
        if not mv:
            return {"success": False, "message": f"Model version '{model_version}' not found."}
        src_ckpt = BASE_DIR / mv["checkpoint_path"]
        if not src_ckpt.is_file():
            return {"success": False, "message": f"Checkpoint file missing: {src_ckpt}"}

        # Validate and atomically activate inside the live biometric runtime
        from biometrics.config import settings
        from biometrics.runtime import get_runtime

        rt = get_runtime()
        val = rt.model_manager.validate_model_file(src_ckpt)
        if not val.get("valid"):
            return {"success": False, "message": val.get("error", "Model failed contract validation.")}

        incoming_copy = settings.federated_incoming_dir / src_ckpt.name
        if src_ckpt.resolve() != incoming_copy.resolve():
            shutil.copy2(src_ckpt, incoming_copy)
        act_res = rt.model_manager.activate_model(incoming_copy)
        if not act_res.get("success"):
            return {"success": False, "message": act_res.get("message", "Activation failed.")}

        # Update server registry statuses
        prev_active = self.get_active_model_record()
        if prev_active and prev_active["model_version"] != model_version:
            self.db.set_model_status(prev_active["model_version"], "previous")
        self.db.set_model_status(model_version, "active", promoted_at=time.time())

        # Distribute synchronized model to all online edge clients
        g_face, g_voice, _ = self._load_encoder_arrays_from_pt(src_ckpt)
        f_b64 = ndarrays_to_b64(g_face)["payload_b64"]
        v_b64 = ndarrays_to_b64(g_voice)["payload_b64"]
        synced: List[str] = []
        for c in self.db.list_clients():
            if c["status"] != "online":
                continue
            try:
                _http_post_json(
                    f"{c['url']}/api/client/sync-model",
                    {
                        "model_version": model_version,
                        "face_encoder_b64": f_b64,
                        "voice_encoder_b64": v_b64,
                        "calibration": mv.get("calibration", {}),
                        "thresholds": mv.get("thresholds", {}),
                        "fusion_weights": mv.get("fusion_weights", {}),
                    },
                    self.token,
                    timeout=15.0,
                )
                self.db.set_client_state(c["client_id"], c["training_state"], active_model_version=model_version)
                synced.append(c["client_id"])
            except Exception:
                pass

        self.emit(
            "model_promoted",
            f"Promoted {model_version} to active & synced to {len(synced)} client(s): {', '.join(synced) or 'none'}.",
            payload={"model_version": model_version, "synced_clients": synced},
        )
        return {"success": True, "model_version": model_version, "synced_clients": synced}

    def rollback_model(self) -> Dict[str, Any]:
        prevs = [m for m in self.db.list_model_versions() if m["status"] == "previous"]
        if not prevs:
            return {"success": False, "message": "No previous model version available for rollback."}
        target = prevs[0]
        res = self.promote_model(target["model_version"])
        if res.get("success"):
            self.emit("model_rolled_back", f"Rolled back active model to {target['model_version']}.", payload=res)
        return res

    # ------------------------------------------------------------------
    # Imported real benchmarks + live DP/SecAgg tools
    # ------------------------------------------------------------------
    def get_research_benchmarks(self) -> Dict[str, Any]:
        def _read(name: str):
            p = self.benchmarks_dir / name
            if p.is_file():
                try:
                    return json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    return None
            return None

        return {
            "success": True,
            "source": "imported_research_benchmark",
            "repo_commit": "10c2b01e2ba72451d651c6fb73705866cadca014",
            "note": "Read-only research results imported from Sai Teja's BiFed-S repository (distinct from live 3-client demo runs).",
            "privacy_byzantine": _read("clean_paired_privacy_byzantine.json"),
            "secagg": _read("secagg_verification.json"),
            "cv_baselines": _read("clean_paired_cv_baselines.json"),
            "step1_baselines": _read("step1_controlled_baselines.json"),
            "step2_ablations": _read("step2_byzantine_dp_ablations.json"),
        }

    def run_live_secagg_verification(self, n_clients: int = 3, drop_count: int = 0) -> Dict[str, Any]:
        n = max(3, min(10, int(n_clients)))
        d = max(0, min(n - 2, int(drop_count)))
        t = max(2, (2 * n) // 3)
        rng = np.random.default_rng(42)
        deltas = [rng.normal(0.0, 0.05, size=4096) for _ in range(n)]
        counts = [int(rng.integers(500, 1200)) for _ in range(n)]
        dropped = list(range(n - d, n)) if d > 0 else []
        _, stats = run_secagg_round(deltas, counts, round_id=1, threshold=t, dropped_indices=dropped)
        return {"success": True, "protocol": "Bonawitz SecAgg (X25519 + Shamir F_2^127-1 + ChaCha20Poly1305)", **stats}

    def get_dp_table(self, steps: int = 3, delta: float = 1e-5) -> Dict[str, Any]:
        sigmas = [0.0, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0]
        return {
            "success": True,
            "steps": int(steps),
            "delta": float(delta),
            "rows": format_privacy_table(sigmas, steps=int(steps), delta=float(delta)),
        }
