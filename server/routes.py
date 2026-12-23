"""FastAPI router for BiFed-S Central Federation Server & Monochrome Portal."""
from __future__ import annotations

import asyncio
import json
import queue
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from shared.aggregation import validate_strategy_for_clients
from shared.config import BASE_DIR
from .client_manager import LocationManager
from .coordinator import FederationCoordinator

router = APIRouter()
_templates = Jinja2Templates(directory=str(BASE_DIR / "frontend" / "templates"))
_coordinator: Optional[FederationCoordinator] = None
_loc_manager: Optional[LocationManager] = None


def get_coordinator() -> FederationCoordinator:
    global _coordinator
    if _coordinator is None:
        _coordinator = FederationCoordinator()
    return _coordinator


def get_location_manager() -> LocationManager:
    global _loc_manager
    if _loc_manager is None:
        _loc_manager = LocationManager()
    return _loc_manager


def _require_fl_token(x_fl_token: Optional[str]) -> None:
    if not x_fl_token or x_fl_token != get_coordinator().token:
        raise HTTPException(status_code=401, detail="Invalid federation token.")


def _require_admin(request: Request) -> Optional[JSONResponse]:
    if not request.session.get("admin"):
        return JSONResponse({"success": False, "message": "Admin authentication required."}, status_code=401)
    return None


# ------------------------------------------------------------------
# HTML Pages: Monochrome Portal & Central Federation Console
# ------------------------------------------------------------------
@router.get("/portal", response_class=HTMLResponse)
async def portal_page(request: Request):
    if not request.session.get("admin"):
        return RedirectResponse(url="/", status_code=302)
    return _templates.TemplateResponse(request, "portal.html", context={"admin": request.session.get("admin")})


@router.get("/server", response_class=HTMLResponse)
async def server_console_page(request: Request):
    if not request.session.get("admin"):
        return RedirectResponse(url="/", status_code=302)
    return _templates.TemplateResponse(request, "server_console.html", context={"admin": request.session.get("admin")})


@router.get("/open-branch/{client_id}")
async def open_branch_sso(request: Request, client_id: str):
    """Allow signed-in Central Admin to jump straight into any branch portal without re-login."""
    admin = request.session.get("admin")
    if not admin:
        return RedirectResponse(url="/", status_code=302)
    from server.branch_sync import create_admin_branch_sso_url
    url = create_admin_branch_sso_url(
        client_id,
        username=str(admin.get("username", "admin")),
        full_name=str(admin.get("name", "System Administrator")),
    )
    if not url:
        return RedirectResponse(url="/server", status_code=302)
    return RedirectResponse(url=url, status_code=302)


# ------------------------------------------------------------------
# Public Read-Only Service Availability (for Portal status pills)
# ------------------------------------------------------------------
@router.get("/api/fl/health")
async def fl_health():
    coord = get_coordinator()
    clients = coord.db.list_clients()
    online = sum(1 for c in clients if c["status"] == "online")
    active = coord.get_active_model_record()
    proc = psutil.Process()
    return {
        "success": True,
        "server": "online",
        "connected_clients": online,
        "total_clients": len(clients),
        "active_model_version": active["model_version"] if active else None,
        "active_job_id": coord._active_job_id,
        "ram_mb": round(proc.memory_info().rss / (1024 * 1024), 1),
        "cpu_pct": psutil.cpu_percent(interval=None),
    }


# ------------------------------------------------------------------
# Client-to-Server Authenticated Federation Protocol
# ------------------------------------------------------------------
@router.post("/api/fl/clients/heartbeat")
async def fl_client_heartbeat(request: Request, x_fl_token: Optional[str] = Header(default=None)):
    _require_fl_token(x_fl_token)
    body = await request.json()
    return get_coordinator().register_heartbeat(body)


class RegistrationTriggerReq(BaseModel):
    client_id: str
    branch_name: str = ""
    paired_people: int = 0


@router.post("/api/fl/triggers/registration")
async def fl_registration_trigger(payload: RegistrationTriggerReq, x_fl_token: Optional[str] = Header(default=None)):
    _require_fl_token(x_fl_token)
    return get_coordinator().trigger_auto_update_on_registration(
        payload.client_id,
        payload.branch_name or payload.client_id,
        payload.paired_people,
    )


# ------------------------------------------------------------------
# Server Console APIs (public read for demo presentation, admin optional)
# ------------------------------------------------------------------
@router.get("/api/fl/overview")
async def fl_overview(request: Request):
    data = get_coordinator().get_overview()
    data["is_admin"] = bool(request.session.get("admin"))
    configured = {c["client_id"]: c for c in get_location_manager().list_configured()}
    for cli in data.get("clients", []):
        meta = configured.get(cli["client_id"])
        cli["custom"] = bool(meta and meta.get("custom"))
        cli["port"] = meta["port"] if meta else None
    return data


@router.get("/api/fl/clients")
async def fl_clients():
    return {"success": True, "clients": get_coordinator().db.list_clients()}


class ClientCreateReq(BaseModel):
    branch_name: str
    port: Optional[int] = None
    auto_start: bool = True
    admin_username: Optional[str] = None
    admin_password: Optional[str] = None


@router.post("/api/fl/clients/create")
async def fl_client_create(request: Request, payload: ClientCreateReq):
    if not request.session.get("admin") and request.headers.get("X-FL-Token") != get_coordinator().token:
        return JSONResponse({"success": False, "auth_required": True, "message": "Please sign in as Admin to add a new location."}, status_code=401)
    res = await asyncio.to_thread(
        get_location_manager().create_location,
        payload.branch_name,
        payload.port,
        payload.auto_start,
        payload.admin_username,
        payload.admin_password,
    )
    if res.get("success"):
        coord = get_coordinator()
        coord.db.upsert_client(
            client_id=res["client_id"],
            branch_name=res["branch_name"],
            url=res["url"],
            meta={"created_via_ui": True},
        )
        coord.emit("client_created", f"Added new location: {res['branch_name']}.", client_id=res["client_id"])
    return JSONResponse(res, status_code=200 if res.get("success") else 400)


@router.post("/api/fl/clients/{client_id}/start")
async def fl_client_start(request: Request, client_id: str):
    if not request.session.get("admin") and request.headers.get("X-FL-Token") != get_coordinator().token:
        return JSONResponse({"success": False, "auth_required": True, "message": "Please sign in as Admin first."}, status_code=401)
    res = await asyncio.to_thread(get_location_manager().start_location, client_id)
    if res.get("success"):
        get_coordinator().emit("client_started", f"Started location {client_id}.", client_id=client_id)
    return JSONResponse(res, status_code=200 if res.get("success") else 400)


@router.post("/api/fl/clients/{client_id}/stop")
async def fl_client_stop(request: Request, client_id: str):
    if not request.session.get("admin") and request.headers.get("X-FL-Token") != get_coordinator().token:
        return JSONResponse({"success": False, "auth_required": True, "message": "Please sign in as Admin first."}, status_code=401)
    res = await asyncio.to_thread(get_location_manager().stop_location, client_id)
    if res.get("success"):
        get_coordinator().emit("client_stopped", f"Stopped location {client_id}.", client_id=client_id)
    return JSONResponse(res, status_code=200 if res.get("success") else 400)


@router.delete("/api/fl/clients/{client_id}")
async def fl_client_delete(request: Request, client_id: str):
    if not request.session.get("admin") and request.headers.get("X-FL-Token") != get_coordinator().token:
        return JSONResponse({"success": False, "auth_required": True, "message": "Please sign in as Admin first."}, status_code=401)
    await asyncio.to_thread(get_location_manager().remove_location, client_id)
    get_coordinator().db.delete_client(client_id)
    get_coordinator().emit("client_removed", f"Removed location {client_id}.", client_id=client_id)
    return {"success": True, "client_id": client_id, "message": f"Location {client_id} removed."}


class ClientRenameReq(BaseModel):
    branch_name: str


@router.post("/api/fl/clients/{client_id}/rename")
async def fl_client_rename(request: Request, client_id: str, payload: ClientRenameReq):
    if not request.session.get("admin") and request.headers.get("X-FL-Token") != get_coordinator().token:
        return JSONResponse({"success": False, "auth_required": True, "message": "Please sign in as Admin first."}, status_code=401)
    coord = get_coordinator()
    name = " ".join(payload.branch_name.strip().split())
    if not name:
        return JSONResponse({"success": False, "message": "Please enter a location name."}, status_code=400)
    clients = {c["client_id"]: c for c in coord.db.list_clients()}
    c_url = clients.get(client_id, {}).get("url")
    await asyncio.to_thread(get_location_manager().rename_location, client_id, name, c_url, coord.token)
    coord.db.update_branch_name(client_id, name)
    coord.emit("client_renamed", f"Renamed {client_id} to {name}.", client_id=client_id)
    return {"success": True, "client_id": client_id, "branch_name": name}


class StartJobReq(BaseModel):
    strategy: str = "fedprox"
    rounds: int = 3
    local_epochs: int = 1
    batch_size: int = 64
    learning_rate: float = 0.001
    fedprox_mu: float = 0.01
    byzantine_f: int = 0
    ldp_clip: float = 0.0
    ldp_sigma: float = 0.0
    server_clip_norm: float = 2.0
    participants: Optional[List[str]] = None
    start_from: str = "fresh"


@router.post("/api/fl/validate-config")
async def fl_validate_config(payload: StartJobReq):
    coord = get_coordinator()
    online = [c for c in coord.db.list_clients() if c["status"] == "online"]
    wanted = payload.participants or [c["client_id"] for c in online]
    n = sum(1 for c in online if c["client_id"] in wanted)
    ok, msg = validate_strategy_for_clients(payload.strategy.lower(), n, payload.byzantine_f)
    return {"success": True, "valid": ok, "n_clients": n, "message": msg}


@router.post("/api/fl/jobs/start")
async def fl_jobs_start(request: Request, payload: StartJobReq):
    # Require admin session when called from browser outside local token
    if not request.session.get("admin") and request.headers.get("X-FL-Token") != get_coordinator().token:
        return JSONResponse({"success": False, "message": "Please sign in as Admin to start federated training."}, status_code=401)
    res = get_coordinator().start_training_job(payload.model_dump())
    return JSONResponse(res, status_code=200 if res.get("success") else 400)


@router.post("/api/fl/jobs/stop")
async def fl_jobs_stop(request: Request):
    if not request.session.get("admin") and request.headers.get("X-FL-Token") != get_coordinator().token:
        return JSONResponse({"success": False, "message": "Admin authentication required."}, status_code=401)
    return get_coordinator().stop_active_job()


@router.get("/api/fl/models")
async def fl_models_list():
    coord = get_coordinator()
    return {
        "success": True,
        "active": coord.get_active_model_record(),
        "versions": coord.db.list_model_versions(),
    }


@router.post("/api/fl/models/{model_version}/promote")
async def fl_model_promote(request: Request, model_version: str):
    if not request.session.get("admin") and request.headers.get("X-FL-Token") != get_coordinator().token:
        return JSONResponse({"success": False, "message": "Admin authentication required."}, status_code=401)
    res = await asyncio.to_thread(get_coordinator().promote_model, model_version)
    return JSONResponse(res, status_code=200 if res.get("success") else 400)


@router.post("/api/fl/models/rollback")
async def fl_model_rollback(request: Request):
    if not request.session.get("admin") and request.headers.get("X-FL-Token") != get_coordinator().token:
        return JSONResponse({"success": False, "message": "Admin authentication required."}, status_code=401)
    res = await asyncio.to_thread(get_coordinator().rollback_model)
    return JSONResponse(res, status_code=200 if res.get("success") else 400)


@router.get("/api/fl/events")
async def fl_events_stream(request: Request):
    """Real Server-Sent Events stream powering the live federation topology."""
    coord = get_coordinator()
    q = coord.subscribe()

    async def _gen():
        try:
            yield f"data: {json.dumps({'event_type': 'connected', 'message': 'Live event stream connected.'})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.to_thread(q.get, True, 2.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        finally:
            coord.unsubscribe(q)

    return StreamingResponse(_gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# ------------------------------------------------------------------
# Research & Evaluation APIs (clearly distinguishes imported vs live)
# ------------------------------------------------------------------
@router.get("/api/fl/research/benchmarks")
async def fl_research_benchmarks():
    return get_coordinator().get_research_benchmarks()


@router.get("/api/fl/research/dp-account")
async def fl_research_dp_account(steps: int = 3, delta: float = 1e-5):
    return get_coordinator().get_dp_table(steps=steps, delta=delta)


@router.post("/api/fl/research/secagg-verify")
async def fl_research_secagg(n_clients: int = 3, drop_count: int = 0):
    return await asyncio.to_thread(get_coordinator().run_live_secagg_verification, n_clients, drop_count)
