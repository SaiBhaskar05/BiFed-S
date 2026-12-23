"""
app.py - Unified BiFed-S FastAPI Application.
Integrates Face Recognition, Voice Biometric Pipeline, Federated Model Readiness,
Score-Level Fusion, and Idempotent Attendance under one authenticated server.
"""
from __future__ import annotations

import asyncio
import csv
import io
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware

import ai_service as ai
import database as db
from biometrics.config import settings
from biometrics.registry import EmployeeRegistry, TemplateRegistry
from biometrics.runtime import get_runtime
from biometrics.monitoring import monitor
from biometrics.security import (
    rate_limiter,
    safe_resolve_under,
    validate_audio_bytes,
    validate_employee_id,
    validate_session_id,
)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Automatically preload all local biometric models in the background at startup."""
    if settings.preload_models_on_startup:
        def _bg_preload() -> None:
            rt = get_runtime()
            rt.load_all_models()

        threading.Thread(target=_bg_preload, name="bifeds-model-preload", daemon=True).start()
    yield


# Initialize FastAPI App
app = FastAPI(
    title="BiFed-S Multimodal Biometric Authentication System",
    version="2.1.0",
    lifespan=lifespan,
)

# Environment-backed Session Middleware (unique cookie name avoids cross-port collision on 127.0.0.1!)
app.add_middleware(
    SessionMiddleware,
    secret_key=settings.session_secret,
    session_cookie="bifeds_central_session",
    max_age=settings.session_max_age_sec,
    same_site="lax",
    https_only=settings.cookie_https_only,
)

# Mount only non-sensitive static assets (CSS/JS); biometric uploads served via auth-gated routes!
os.makedirs("static/css", exist_ok=True)
os.makedirs("static/js", exist_ok=True)
os.makedirs("static/sounds", exist_ok=True)
os.makedirs("templates", exist_ok=True)
settings.ensure_dirs()

app.mount("/static", StaticFiles(directory="static"), name="static")
os.makedirs("frontend/static", exist_ok=True)
app.mount("/ui-static", StaticFiles(directory="frontend/static"), name="ui-static")
templates = Jinja2Templates(directory="templates")

from server.routes import router as fl_router  # noqa: E402
app.include_router(fl_router)


# -----------------------------------------------------------------------------
# Auth Helpers
# -----------------------------------------------------------------------------
def get_current_admin(request: Request) -> Optional[dict]:
    return request.session.get("admin")


def get_current_branch_manager(request: Request) -> Optional[dict]:
    return request.session.get("branch_manager")


def get_current_operator(request: Request) -> Optional[dict]:
    return get_current_admin(request) or get_current_branch_manager(request)


def get_current_kiosk(request: Request) -> Optional[dict]:
    return request.session.get("kiosk")


def require_admin_api(request: Request) -> Optional[JSONResponse]:
    if not get_current_admin(request):
        return JSONResponse({"success": False, "message": "Unauthorized Admin"}, status_code=401)
    return None


def require_enroll_or_admin_api(request: Request) -> Optional[JSONResponse]:
    if not get_current_operator(request):
        return JSONResponse({"success": False, "message": "Please sign in first."}, status_code=401)
    return None


def require_branch_manager_only_api(request: Request) -> Optional[JSONResponse]:
    """Enforce zero-central-PII: only a branch manager session may store people/vectors (in their own branch)."""
    if get_current_branch_manager(request):
        return None
    if get_current_admin(request):
        return JSONResponse(
            {
                "success": False,
                "message": "Central Admin cannot store personal records or biometric vectors. Open the respective branch portal to enroll locally.",
            },
            status_code=403,
        )
    return JSONResponse({"success": False, "message": "Please sign in to a branch location first."}, status_code=401)


def require_kiosk_or_admin_api(request: Request) -> Optional[JSONResponse]:
    if not get_current_kiosk(request) and not get_current_operator(request):
        return JSONResponse({"success": False, "message": "Unauthorized Terminal"}, status_code=401)
    return None


def _client_key(request: Request, prefix: str) -> str:
    host = request.client.host if request.client else "local"
    return f"{prefix}:{host}"


# -----------------------------------------------------------------------------
# Web Page Routes
# -----------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def root_index(request: Request):
    if get_current_admin(request):
        fl_tpl = Jinja2Templates(directory="frontend/templates")
        return fl_tpl.TemplateResponse(request, "portal.html", context={"admin": get_current_admin(request)})
    bm = get_current_branch_manager(request)
    if bm and bm.get("branch_url"):
        return RedirectResponse(url=str(bm["branch_url"]), status_code=302)
    return templates.TemplateResponse(request, "admin_login.html", context={"error": None})


@app.get("/admin/login", response_class=HTMLResponse)
async def admin_login_page(request: Request):
    if get_current_admin(request):
        return RedirectResponse(url="/portal", status_code=302)
    bm = get_current_branch_manager(request)
    if bm and bm.get("branch_url"):
        return RedirectResponse(url=str(bm["branch_url"]), status_code=302)
    return templates.TemplateResponse(request, "admin_login.html", context={"error": None})


@app.get("/branch-sso")
async def branch_sso_handoff(request: Request, t: str = ""):
    """Secure 60s SSO handoff from a signed-in branch manager portal to enrollment or kiosk."""
    import base64, hashlib, hmac, json, time
    from shared.config import get_federation_token
    try:
        b64, sig = t.split(".", 1)
        expect = hmac.new(get_federation_token().encode("utf-8"), b64.encode("ascii"), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expect):
            return RedirectResponse(url="/", status_code=302)
        data = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
        if int(data.get("exp", 0)) < int(time.time()):
            return RedirectResponse(url="/", status_code=302)
    except Exception:
        return RedirectResponse(url="/", status_code=302)

    action = data.get("action")
    cid = str(data.get("client_id", ""))
    bname = str(data.get("branch_name", cid))
    burl = str(data.get("branch_url", ""))
    user = str(data.get("u", "manager"))

    if action == "kiosk":
        request.session["kiosk"] = {
            "id": cid,
            "client_id": cid,
            "name": bname,
            "location": bname,
            "branch_url": burl,
            "branch_bound": True,
        }
        return RedirectResponse(url="/kiosk/scanner", status_code=302)

    if action == "enroll":
        request.session["branch_manager"] = {
            "username": user,
            "name": f"{bname} Manager",
            "client_id": cid,
            "branch_name": bname,
            "branch_url": burl,
        }
        return RedirectResponse(url=f"/admin/dashboard?branch={cid}", status_code=302)

    return RedirectResponse(url="/", status_code=302)


@app.get("/admin", response_class=HTMLResponse)
@app.get("/admin/dashboard", response_class=HTMLResponse)
async def admin_dashboard_page(request: Request, branch: str = ""):
    admin = get_current_admin(request)
    bm = get_current_branch_manager(request)
    if not admin and not bm:
        return RedirectResponse(url="/", status_code=302)
    # When arriving from a branch's "Add Face + Voice" button, show the focused branch enroll view
    # even if a Central Admin session also exists in the browser.
    in_branch_enroll_mode = bool(bm and (not admin or (branch and branch == bm.get("client_id"))))
    operator = bm if in_branch_enroll_mode else (admin or bm)
    rt = get_runtime()
    stats = db.get_dashboard_stats()
    users = EmployeeRegistry.list_employees()
    db_settings = db.get_settings()
    return templates.TemplateResponse(
        request,
        "admin_dashboard.html",
        context={
            "admin": operator,
            "is_branch_manager": in_branch_enroll_mode,
            "bound_branch": bm if in_branch_enroll_mode else None,
            "stats": stats,
            "users": users,
            "settings": db_settings,
            "model_status": rt.model_manager.get_status(),
            "voice_status": rt.voice.get_status(),
        },
    )


@app.get("/admin/logout")
async def admin_logout(request: Request):
    request.session.pop("admin", None)
    request.session.pop("branch_manager", None)
    request.session.pop("kiosk", None)
    return RedirectResponse(url="/", status_code=302)


@app.get("/kiosk/login", response_class=HTMLResponse)
async def kiosk_login_page(request: Request):
    if get_current_kiosk(request):
        return RedirectResponse(url="/kiosk/scanner", status_code=302)
    return templates.TemplateResponse(request, "kiosk_login.html", context={"error": None})


@app.get("/kiosk", response_class=HTMLResponse)
@app.get("/kiosk/scanner", response_class=HTMLResponse)
async def kiosk_scanner_page(request: Request):
    kiosk = get_current_kiosk(request)
    admin = get_current_admin(request)
    if not kiosk and not admin:
        return RedirectResponse(url="/kiosk/login", status_code=302)
    if not kiosk and admin:
        kiosk = {"name": "Main Entrance Kiosk", "location": "Front Desk"}
    db_settings = db.get_settings()
    rt = get_runtime()
    return templates.TemplateResponse(
        request,
        "kiosk_scanner.html",
        context={
            "kiosk": kiosk,
            "app_mode": db_settings.get("app_mode", settings.app_mode),
            "kiosk_aasist_enforced": db_settings.get("kiosk_aasist_enforced", "true").lower() in ("1", "true", "yes"),
            "model_state": rt.model_manager.state.value,
        },
    )


@app.get("/kiosk/logout")
async def kiosk_logout(request: Request):
    k = request.session.pop("kiosk", None)
    if k and k.get("branch_url"):
        return RedirectResponse(url=str(k["branch_url"]), status_code=302)
    if get_current_admin(request):
        return RedirectResponse(url="/", status_code=302)
    return RedirectResponse(url="/kiosk/login", status_code=302)


# -----------------------------------------------------------------------------
# Auth-Gated Private Media Serving (replaces public /uploads static mount)
# -----------------------------------------------------------------------------
@app.get("/api/media/{bucket}/{filename}")
async def serve_private_media(request: Request, bucket: str, filename: str):
    if err := require_kiosk_or_admin_api(request):
        return err
    if bucket == "avatars":
        base_dir = settings.avatars_dir
    elif bucket == "verifications":
        if not get_current_operator(request):
            return JSONResponse({"success": False, "message": "Admin access required"}, status_code=403)
        base_dir = settings.verifications_dir
    else:
        raise HTTPException(status_code=404, detail="Not found")

    try:
        target = safe_resolve_under(base_dir, filename)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid filename")

    if not target.is_file():
        # Legacy read-only fallback for pre-migration avatar images
        legacy_dir = settings.legacy_uploads_dir / bucket
        try:
            legacy_target = safe_resolve_under(legacy_dir, filename)
            if legacy_target.is_file():
                return FileResponse(str(legacy_target))
        except ValueError:
            pass
        raise HTTPException(status_code=404, detail="Media not found")
    return FileResponse(str(target))


@app.get("/uploads/{bucket}/{filename}")
async def serve_legacy_upload_protected(request: Request, bucket: str, filename: str):
    """Protected backward-compat route for existing avatar_path URLs in SQLite."""
    return await serve_private_media(request, bucket, filename)


# -----------------------------------------------------------------------------
# Authentication APIs (with rate limiting)
# -----------------------------------------------------------------------------
class AdminLoginReq(BaseModel):
    username: str
    password: str


@app.post("/api/admin/login")
async def api_admin_login(request: Request, payload: AdminLoginReq):
    if not rate_limiter.allow(_client_key(request, "admin_login"), max_requests=15, window_sec=60):
        return JSONResponse({"success": False, "message": "Too many login attempts. Wait a moment."}, status_code=429)
    admin = db.verify_admin(payload.username, payload.password)
    if admin:
        request.session["admin"] = {"id": admin["id"], "username": admin["username"], "name": admin["full_name"]}
        return {"success": True, "redirect": "/portal"}
    # Also route department/branch managers cleanly from the same single login page
    from server.branch_sync import verify_branch_manager_login
    branch_mgr = await asyncio.to_thread(verify_branch_manager_login, payload.username, payload.password)
    if branch_mgr:
        return {"success": True, "redirect": branch_mgr["redirect"], "branch_name": branch_mgr["branch_name"]}
    return JSONResponse({"success": False, "message": "Incorrect username or password."}, status_code=401)


class KioskLoginReq(BaseModel):
    pin_code: str


@app.post("/api/kiosk/login")
async def api_kiosk_login(request: Request, payload: KioskLoginReq):
    if not rate_limiter.allow(_client_key(request, "kiosk_login"), max_requests=20, window_sec=60):
        return JSONResponse({"success": False, "message": "Too many PIN attempts. Wait a moment."}, status_code=429)
    # 1. Check department/branch-enabled Kiosk PINs first (manager-controlled!)
    from server.branch_sync import verify_branch_kiosk_pin
    branch_match = await asyncio.to_thread(verify_branch_kiosk_pin, payload.pin_code)
    if branch_match:
        request.session["kiosk"] = {
            "id": branch_match["client_id"],
            "client_id": branch_match["client_id"],
            "name": branch_match["branch_name"],
            "location": branch_match["branch_name"],
            "branch_bound": True,
        }
        return {"success": True, "redirect": "/kiosk/scanner", "branch_name": branch_match["branch_name"]}
    # 2. Fallback to central front-desk kiosk PIN
    kiosk = db.verify_kiosk(payload.pin_code)
    if not kiosk:
        return JSONResponse(
            {"success": False, "message": "Kiosk is not enabled or PIN is incorrect. Ask your department manager to enable it."},
            status_code=401,
        )
    request.session["kiosk"] = {"id": kiosk["id"], "name": kiosk["device_name"], "location": kiosk["location"]}
    return {"success": True, "redirect": "/kiosk/scanner"}


# -----------------------------------------------------------------------------
# Health & System Readiness
# -----------------------------------------------------------------------------
@app.get("/api/health")
async def api_health():
    rt = get_runtime()
    return {
        "status": "ok",
        "version": "2.1.0",
        "app_mode": db.get_settings().get("app_mode", settings.app_mode),
        "federated_model_state": rt.model_manager.state.value,
        "face_engine_loaded": rt.detector.is_available,
        "face_pad_loaded": rt.anti_spoof.is_available,
        "facenet_loaded": rt.facenet.is_available,
        "voice_ready": rt.voice.get_status()["all_core_ready"],
    }


# -----------------------------------------------------------------------------
# Admin APIs: Guided Unified Enrollment (Face + Voice)
# -----------------------------------------------------------------------------
class EnrollmentStartReq(BaseModel):
    employee_id: str
    name: str
    department: str
    email: Optional[str] = ""
    phone: Optional[str] = ""
    designation: Optional[str] = ""
    allow_reenroll: bool = False


@app.post("/api/admin/enrollment/start")
async def api_enrollment_start(request: Request, payload: EnrollmentStartReq):
    if err := require_branch_manager_only_api(request):
        return err
    admin = get_current_branch_manager(request)
    try:
        res = get_runtime().enrollment.start_session(
            employee_id=payload.employee_id,
            full_name=payload.name,
            department=payload.department,
            email=payload.email or "",
            phone=payload.phone or "",
            designation=payload.designation or "",
            created_by=admin["username"] if admin else "admin",
            allow_reenroll=payload.allow_reenroll,
        )
        return JSONResponse(res, status_code=200 if res.get("success") else 400)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)


class EnrollmentFaceReq(BaseModel):
    frames: List[str]


@app.post("/api/admin/enrollment/{session_id}/face")
async def api_enrollment_face(request: Request, session_id: str, payload: EnrollmentFaceReq):
    if err := require_branch_manager_only_api(request):
        return err
    if len(payload.frames) > 20:
        return JSONResponse({"success": False, "message": "Too many frames submitted at once."}, status_code=400)
    decoded = [f for b64 in payload.frames if (f := ai.decode_image_base64(b64)) is not None]
    res = await asyncio.to_thread(get_runtime().enrollment.process_face_frames, session_id, decoded)
    return JSONResponse(res, status_code=200 if res.get("success") else 400)


@app.post("/api/admin/enrollment/{session_id}/voice")
async def api_enrollment_voice(request: Request, session_id: str, audio: UploadFile = File(...)):
    if err := require_branch_manager_only_api(request):
        return err
    data = await audio.read()
    try:
        validate_audio_bytes(data, audio.filename or "sample.wav", settings.voice_max_upload_bytes)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)
    res = await asyncio.to_thread(
        get_runtime().enrollment.add_voice_sample,
        session_id,
        data,
        audio.filename or "sample.wav",
    )
    return JSONResponse(res, status_code=200 if res.get("success") else 400)


class EnrollmentCompleteReq(BaseModel):
    allow_face_only: bool = False
    branch_id: Optional[str] = None


@app.get("/api/branches")
async def api_list_branches():
    from server.branch_sync import list_branches_summary
    return {"success": True, "branches": list_branches_summary()}


@app.post("/api/admin/enrollment/{session_id}/complete")
async def api_enrollment_complete(request: Request, session_id: str, payload: EnrollmentCompleteReq = EnrollmentCompleteReq()):
    if err := require_branch_manager_only_api(request):
        return err
    res = await asyncio.to_thread(
        get_runtime().enrollment.complete_session,
        session_id,
        allow_face_only=payload.allow_face_only,
    )
    bm = get_current_branch_manager(request)
    target_branch = bm["client_id"]
    if res.get("success") and target_branch:
        from server.branch_sync import purge_central_employee_pii, sync_employee_to_branch
        emp_id = res.get("employee_id") or ""
        emp = EmployeeRegistry.get_by_employee_id(emp_id) if emp_id else None
        if emp:
            b_sync = await asyncio.to_thread(
                sync_employee_to_branch,
                target_branch,
                employee_uid=emp.get("employee_uid"),
                employee_id=emp["employee_id"],
                full_name=emp["name"],
                department=emp.get("department", "General"),
                email=emp.get("email", ""),
                phone=emp.get("phone", ""),
                designation=emp.get("designation", ""),
                face_status=emp.get("face_status", "READY"),
                voice_status=emp.get("voice_status", "PENDING"),
            )
            res["branch_sync"] = b_sync
            # Immediately purge temp copy from central DB so ZERO vectors/PII stay centrally!
            if b_sync.get("synced"):
                await asyncio.to_thread(purge_central_employee_pii, emp["employee_id"])
                res["central_pii_purged"] = True
                get_runtime().projection.invalidate_cache()
    return JSONResponse(res, status_code=200 if res.get("success") else 400)


@app.delete("/api/admin/enrollment/{session_id}")
async def api_enrollment_cancel(request: Request, session_id: str):
    if err := require_enroll_or_admin_api(request):
        return err
    try:
        return get_runtime().enrollment.cancel_session(session_id)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)


# Legacy single-step enrollment (preserved for backward compatibility)
class EnrollRequest(BaseModel):
    employee_id: str
    name: str
    department: str
    email: Optional[str] = ""
    phone: Optional[str] = ""
    frames: List[str]


@app.post("/api/admin/enroll")
async def api_enroll_user(request: Request, payload: EnrollRequest):
    if err := require_branch_manager_only_api(request):
        return err
    return await asyncio.to_thread(
        ai.enroll_user_embeddings,
        payload.employee_id.strip(),
        payload.name.strip(),
        payload.department.strip(),
        payload.email.strip() if payload.email else "",
        payload.phone.strip() if payload.phone else "",
        payload.frames,
    )


# -----------------------------------------------------------------------------
# Admin APIs: Employee Management & Biometric Status
# -----------------------------------------------------------------------------
@app.get("/api/admin/users")
async def api_get_users(request: Request):
    if err := require_enroll_or_admin_api(request):
        return err
    return {"success": True, "users": EmployeeRegistry.list_employees()}


@app.get("/api/admin/users/{employee_id}")
async def api_get_user(request: Request, employee_id: str):
    if err := require_enroll_or_admin_api(request):
        return err
    try:
        emp = EmployeeRegistry.get_by_employee_id(employee_id)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)
    if not emp:
        return JSONResponse({"success": False, "message": "Employee not found"}, status_code=404)
    return {"success": True, "user": emp}


@app.get("/api/admin/users/{employee_id}/biometric-status")
async def api_get_user_bio_status(request: Request, employee_id: str):
    if err := require_enroll_or_admin_api(request):
        return err
    try:
        emp = EmployeeRegistry.get_by_employee_id(employee_id)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)
    if not emp:
        return JSONResponse({"success": False, "message": "Employee not found"}, status_code=404)
    return {
        "success": True,
        "employee_id": emp["employee_id"],
        "employee_uid": emp.get("employee_uid"),
        "enrollment_status": emp.get("enrollment_status"),
        "face_status": emp.get("face_status"),
        "voice_status": emp.get("voice_status"),
        "biometrics": emp.get("biometrics"),
    }


@app.post("/api/admin/users/{employee_id}/reenroll")
async def api_reenroll_user(request: Request, employee_id: str):
    if err := require_enroll_or_admin_api(request):
        return err
    admin = get_current_operator(request)
    try:
        emp = EmployeeRegistry.get_by_employee_id(employee_id)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)
    if not emp:
        return JSONResponse({"success": False, "message": "Employee not found"}, status_code=404)

    res = get_runtime().enrollment.start_session(
        employee_id=emp["employee_id"],
        full_name=emp["name"],
        department=emp["department"],
        email=emp.get("email") or "",
        phone=emp.get("phone") or "",
        designation=emp.get("designation") or "",
        created_by=admin["username"] if admin else "admin",
        allow_reenroll=True,
    )
    return res


@app.delete("/api/admin/users/{employee_id}")
async def api_delete_user(request: Request, employee_id: str):
    if err := require_admin_api(request):
        return err
    try:
        emp_id = validate_employee_id(employee_id)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)

    user = db.get_user_by_emp_id(emp_id)
    if not user:
        return JSONResponse({"success": False, "message": "User not found"}, status_code=404)

    rt = get_runtime()
    if user.get("employee_uid"):
        TemplateRegistry.delete_employee_templates(user["employee_uid"])
    rt.projection.invalidate_cache()
    gallery = rt.get_legacy_gallery()
    gallery.remove(user["name"])
    gallery.save()
    db.delete_user(emp_id)

    return {"success": True, "message": f"User {user['name']} ({emp_id}) removed from system."}


# -----------------------------------------------------------------------------
# Admin APIs: Voice Verification Test Lab (Explicit AASIST ON / OFF Toggle)
# -----------------------------------------------------------------------------
@app.post("/api/admin/voice/verify-test")
async def api_admin_voice_verify_test(
    request: Request,
    employee_id: str = Form(...),
    aasist_enabled: str = Form("true"),
    aasist_log_only: str = Form("true"),
    audio: UploadFile = File(...),
):
    """Test 1:1 ECAPA-TDNN voice verification with explicit AASIST ON/OFF toggle.

    Strictly isolated from kiosk authentication and attendance:
      - NEVER marks attendance.
      - NEVER modifies enrolled templates or global settings.
      - NEVER alters or fabricates AASIST probabilities or similarity scores.
    """
    if err := require_enroll_or_admin_api(request):
        return err

    try:
        emp_id = validate_employee_id(employee_id)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)

    emp = EmployeeRegistry.get_by_employee_id(emp_id)
    if not emp or not emp.get("employee_uid"):
        return JSONResponse({"success": False, "message": f"Employee '{emp_id}' not found."}, status_code=404)

    data = await audio.read()
    try:
        validate_audio_bytes(data, audio.filename or "verify.wav", settings.voice_max_upload_bytes)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)

    from biometrics.embeddings import ENCODER_ECAPA_VOXCELEB

    voice_ref = TemplateRegistry.get_representative_template(
        emp["employee_uid"],
        modality="voice",
        encoder_name=ENCODER_ECAPA_VOXCELEB,
        policy=settings.template_selection_policy,
    )
    if voice_ref is None:
        return JSONResponse(
            {
                "success": False,
                "message": f"Employee '{emp['name']}' ({emp_id}) has no enrolled ECAPA-TDNN voice template yet.",
            },
            status_code=400,
        )

    enforce = str(aasist_enabled).strip().lower() in ("1", "true", "yes", "on")
    log_only = str(aasist_log_only).strip().lower() in ("1", "true", "yes", "on")
    skip_stage2 = (not enforce) and (not log_only)
    native_thresh = float(db.get_settings().get("native_voice_thresh", settings.native_voice_threshold))

    res = await asyncio.to_thread(
        get_runtime().voice.run,
        data,
        audio.filename or "verify.wav",
        reference_embedding=voice_ref.embedding,
        require_aasist=True if enforce else False,
        enforce_aasist=enforce,
        skip_aasist=skip_stage2,
        native_threshold=native_thresh,
    )

    if res.status == "SPOOF_DETECTED":
        final_status = "SPOOF_DETECTED"
    elif res.ok and res.native_matched:
        final_status = "MATCHED"
    elif res.ok and res.native_matched is False:
        final_status = "NOT_MATCHED"
    else:
        final_status = res.status

    return {
        "success": True,
        "final_status": final_status,
        "evaluation_only": not enforce,
        "aasist_enabled": enforce,
        "aasist_log_only": (not enforce) and log_only,
        "aasist_skipped": skip_stage2,
        "employee_id": emp["employee_id"],
        "employee_name": emp["name"],
        "department": emp.get("department", ""),
        "reference_policy": settings.template_selection_policy,
        "result": res.to_public_dict(),
    }


@app.post("/api/admin/voice/enroll-direct")
async def api_admin_voice_enroll_direct(
    request: Request,
    employee_id: str = Form(...),
    full_name: str = Form(""),
    department: str = Form("General"),
    aasist_enabled: str = Form("true"),
    aasist_log_only: str = Form("true"),
    replace_existing: str = Form("false"),
    branch_id: str = Form(""),
    audio: UploadFile = File(...),
):
    """Register (append or replace) one ECAPA-TDNN voice sample for an employee.

    If the employee does not yet exist and full_name is supplied, creates the
    employee record in VOICE_CAPTURED state (face_status=PENDING) so Voice Lab
    testing works immediately without requiring a separate face session first.
    """
    if err := require_branch_manager_only_api(request):
        return err

    try:
        emp_id = validate_employee_id(employee_id)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)

    emp = EmployeeRegistry.get_by_employee_id(emp_id)
    new_name = (full_name or "").strip()
    new_dept = (department or "General").strip() or "General"
    creating_new = emp is None
    if creating_new and not new_name:
        return JSONResponse(
            {
                "success": False,
                "message": f"Employee '{emp_id}' not found. Enter a Full Name in Voice Lab to create it, or register face first.",
            },
            status_code=404,
        )

    data = await audio.read()
    try:
        validate_audio_bytes(data, audio.filename or "enroll.wav", settings.voice_max_upload_bytes)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)

    import uuid as _uuid
    import numpy as np
    from biometrics.embeddings import ENCODER_ECAPA_VOXCELEB

    enforce = str(aasist_enabled).strip().lower() in ("1", "true", "yes", "on")
    log_only = str(aasist_log_only).strip().lower() in ("1", "true", "yes", "on")
    skip_stage2 = (not enforce) and (not log_only)
    do_replace = str(replace_existing).strip().lower() in ("1", "true", "yes", "on")

    emp_display_name = new_name if creating_new else emp["name"]

    res = await asyncio.to_thread(
        get_runtime().voice.run,
        data,
        audio.filename or "enroll.wav",
        reference_embedding=None,
        require_aasist=True if enforce else False,
        enforce_aasist=enforce,
        skip_aasist=skip_stage2,
    )

    if not res.ok or res.embedding is None:
        return {
            "success": True,
            "saved": False,
            "final_status": res.status,
            "message": res.message,
            "evaluation_only": not enforce,
            "aasist_enabled": enforce,
            "aasist_log_only": (not enforce) and log_only,
            "aasist_skipped": skip_stage2,
            "employee_id": emp_id,
            "employee_name": emp_display_name,
            "result": res.to_public_dict(),
        }

    uid = str(_uuid.uuid4()) if creating_new else emp["employee_uid"]
    existing_records = [] if (creating_new or do_replace) else TemplateRegistry.get_employee_templates(
        uid, modality="voice", encoder_name=ENCODER_ECAPA_VOXCELEB, active_only=True
    )

    # Same conservative speaker-consistency guard as EnrollmentService.add_voice_sample
    if existing_records:
        sims = [float(np.dot(rec.embedding, res.embedding)) for rec in existing_records]
        if max(sims) < 0.25:
            return {
                "success": True,
                "saved": False,
                "final_status": "VOICE_SPEAKER_MISMATCH",
                "message": (
                    f"Recording does not match existing voice template(s) for {emp_display_name} "
                    f"(max cosine={max(sims):.2f}). Check 'Replace existing' if re-enrolling."
                ),
                "evaluation_only": not enforce,
                "aasist_enabled": enforce,
                "aasist_log_only": (not enforce) and log_only,
                "aasist_skipped": skip_stage2,
                "employee_id": emp_id,
                "employee_name": emp_display_name,
                "voice_sample_count": len(existing_records),
                "target_voice_samples": settings.enroll_voice_target_samples,
                "result": res.to_public_dict(),
            }

    all_embs = [rec.embedding for rec in existing_records] + [res.embedding]
    all_meta = [dict(rec.quality) for rec in existing_records] + [{
        "duration_sec": res.standardization.duration_seconds if res.standardization else None,
        "vad_speech_sec": round(res.vad_speech_duration_sec, 3) if res.vad_speech_duration_sec is not None else None,
        "bona_fide_prob": round(res.bona_fide_prob, 4) if res.bona_fide_prob is not None else None,
        "spoof_prob": round(res.spoof_prob, 4) if res.spoof_prob is not None else None,
        "voice_liveness_passed": res.voice_liveness_passed,
        "aasist_enforced": enforce,
        "aasist_skipped": skip_stage2,
        "df_enhanced": res.df_enhanced,
        "preprocessing_profile": res.preprocessing_profile,
        "source": "voice_lab_direct",
    }]

    bio = {} if creating_new else (emp.get("biometrics") or {})
    has_face = bool(bio.get("has_insightface_face"))
    has_facenet = bool(bio.get("has_facenet_face"))
    total_count = len(all_embs)
    voice_ready = total_count >= settings.enroll_voice_target_samples
    voice_status = "READY" if voice_ready else "PARTIAL"
    if creating_new:
        enroll_status = "VOICE_CAPTURED" if voice_ready else "PENDING"
    else:
        enroll_status = "ACTIVE" if (has_face and voice_ready) else (emp.get("enrollment_status") or "FACE_CAPTURED")
    fed_ready = bool(has_facenet and voice_ready)

    with db.get_db_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            if creating_new:
                EmployeeRegistry.upsert_employee(
                    employee_uid=uid,
                    employee_id=emp_id,
                    name=emp_display_name,
                    department=new_dept,
                    enrollment_status=enroll_status,
                    face_status="PENDING",
                    voice_status=voice_status,
                    federated_ready=False,
                    conn=conn,
                )
            TemplateRegistry.save_templates_batch(
                employee_uid=uid,
                employee_id=emp_id,
                modality="voice",
                encoder_name=ENCODER_ECAPA_VOXCELEB,
                encoder_version="speechbrain_spkrec_ecapa_voxceleb",
                preprocessing_profile=res.preprocessing_profile,
                embedding_dim=192,
                embeddings=all_embs,
                quality_metadata=all_meta,
                enrollment_session_id=f"voicelab_{'create' if creating_new else ('replace' if do_replace else 'append')}",
                replace_existing=True,
                conn=conn,
            )
            if not creating_new:
                conn.execute(
                    """
                    UPDATE users
                    SET voice_status = ?, enrollment_status = ?, federated_ready = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE employee_uid = ?
                    """,
                    (voice_status, enroll_status, 1 if fed_ready else 0, uid),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    get_runtime().projection.invalidate_cache()
    bm = get_current_branch_manager(request)
    target_branch = bm["client_id"]
    branch_sync_info = None
    central_purged = False
    if target_branch:
        from server.branch_sync import purge_central_employee_pii, sync_employee_to_branch
        emp_row = EmployeeRegistry.get_by_employee_id(emp_id)
        branch_sync_info = await asyncio.to_thread(
            sync_employee_to_branch,
            target_branch,
            employee_uid=uid,
            employee_id=emp_id,
            full_name=emp_display_name,
            department=(emp_row or {}).get("department", department),
            email=(emp_row or {}).get("email", ""),
            phone=(emp_row or {}).get("phone", ""),
            designation=(emp_row or {}).get("designation", ""),
            face_status=(emp_row or {}).get("face_status", "PENDING"),
            voice_status=voice_status,
        )
        if branch_sync_info and branch_sync_info.get("synced"):
            await asyncio.to_thread(purge_central_employee_pii, emp_id)
            central_purged = True
    return {
        "success": True,
        "saved": True,
        "central_pii_purged": central_purged,
        "created_employee": creating_new,
        "final_status": "ENROLLED",
        "message": (
            f"{'Created employee and saved' if creating_new else 'Saved'} voice sample #{total_count} for "
            f"{emp_display_name} ({total_count}/{settings.enroll_voice_target_samples}, status={voice_status})."
        ),
        "branch_sync": branch_sync_info,
        "evaluation_only": not enforce,
        "aasist_enabled": enforce,
        "aasist_log_only": (not enforce) and log_only,
        "aasist_skipped": skip_stage2,
        "employee_id": emp_id,
        "employee_name": emp_display_name,
        "voice_sample_count": total_count,
        "target_voice_samples": settings.enroll_voice_target_samples,
        "voice_status": voice_status,
        "enrollment_status": enroll_status,
        "replaced": do_replace,
        "result": res.to_public_dict(),
    }


# -----------------------------------------------------------------------------
# Admin APIs: Stats, Attendance, Export, Settings
# -----------------------------------------------------------------------------
@app.get("/api/admin/stats")
async def api_get_stats(request: Request):
    if err := require_enroll_or_admin_api(request):
        return err
    return {"success": True, "stats": db.get_dashboard_stats()}


@app.get("/api/admin/attendance")
async def api_get_attendance(request: Request, limit: int = 200):
    if err := require_admin_api(request):
        return err
    limit = max(1, min(int(limit), 2000))
    return {"success": True, "logs": db.get_all_attendance_logs(limit=limit)}


@app.get("/api/admin/export-attendance")
async def api_export_attendance(request: Request):
    if err := require_admin_api(request):
        return err
    logs = db.get_all_attendance_logs(limit=2000)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Log ID", "Employee ID", "Full Name", "Department", "Date", "Time", "Status",
        "Auth Mode", "Face Match", "Face PAD", "Voice Sim", "Voice PAD", "Fused Score",
        "Model Version", "Policy", "Device",
    ])
    for row in logs:
        writer.writerow([
            row["id"], row["employee_id"], row["user_name"], row["department"],
            row["date_str"], row["time_str"], row["status"],
            row.get("auth_mode") or "LEGACY_FACE",
            f"{row['similarity_score']:.3f}", f"{row['anti_spoof_score']:.3f}",
            f"{row['voice_similarity']:.3f}" if row.get("voice_similarity") is not None else "",
            f"{row['voice_liveness_score']:.3f}" if row.get("voice_liveness_score") is not None else "",
            f"{row['fused_score']:.3f}" if row.get("fused_score") is not None else "",
            row.get("model_version") or "",
            row.get("decision_policy") or "",
            row["device_name"],
        ])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=attendance_report.csv"},
    )


class SettingsUpdateReq(BaseModel):
    match_thresh: str
    margin: str
    live_score_thresh: str
    cooldown_minutes: str
    late_cutoff_time: str
    app_mode: Optional[str] = None
    decision_policy: Optional[str] = None
    native_voice_thresh: Optional[str] = None
    production_admission_enabled: Optional[str] = None
    aasist_enforced: Optional[str] = None
    kiosk_aasist_enforced: Optional[str] = None


@app.post("/api/admin/settings")
async def api_save_settings(request: Request, payload: SettingsUpdateReq):
    if err := require_admin_api(request):
        return err
    updates = {
        "match_thresh": payload.match_thresh,
        "margin": payload.margin,
        "live_score_thresh": payload.live_score_thresh,
        "cooldown_minutes": payload.cooldown_minutes,
        "late_cutoff_time": payload.late_cutoff_time,
    }
    if payload.app_mode in ("LEGACY_FACE", "ENROLLMENT", "EVALUATION", "FEDERATED_MULTIMODAL"):
        updates["app_mode"] = payload.app_mode
    if payload.decision_policy in ("REFERENCE_FUSION", "STRICT_MULTIMODAL"):
        updates["decision_policy"] = payload.decision_policy
    if payload.native_voice_thresh is not None:
        updates["native_voice_thresh"] = payload.native_voice_thresh
    if payload.production_admission_enabled is not None:
        updates["production_admission_enabled"] = (
            "true" if str(payload.production_admission_enabled).lower() in ("1", "true", "yes") else "false"
        )
    if payload.aasist_enforced is not None:
        updates["aasist_enforced"] = (
            "true" if str(payload.aasist_enforced).lower() in ("1", "true", "yes") else "false"
        )
    if payload.kiosk_aasist_enforced is not None:
        updates["kiosk_aasist_enforced"] = (
            "true" if str(payload.kiosk_aasist_enforced).lower() in ("1", "true", "yes") else "false"
        )
    db.update_settings(updates)
    ai.reload_settings()
    return {"success": True, "message": "Settings updated successfully", "settings": db.get_settings()}


# -----------------------------------------------------------------------------
# Admin APIs: Model Management, Federated Readiness, Monitoring
# -----------------------------------------------------------------------------
@app.get("/api/admin/models/status")
async def api_models_status(request: Request):
    if err := require_enroll_or_admin_api(request):
        return err
    rt = get_runtime()
    return {
        "success": True,
        "preload": dict(rt.preload_status),
        "face_detector": rt.detector.get_status(),
        "face_pad": rt.anti_spoof.get_status(),
        "insightface_provider": rt.insightface.get_status(),
        "facenet_provider": rt.facenet.get_status(),
        "voice_pipeline": rt.voice.get_status(),
        "federated_model": rt.model_manager.get_status(),
    }


@app.post("/api/admin/models/load-all")
async def api_models_load_all(request: Request):
    """Explicitly warm up all local face and voice models on demand."""
    if err := require_admin_api(request):
        return err

    def _load_all():
        rt = get_runtime()
        rt.load_all_models()
        return {
            "success": True,
            "preload": dict(rt.preload_status),
            "face_detector": rt.detector.get_status(),
            "face_pad": rt.anti_spoof.get_status(),
            "insightface_provider": rt.insightface.get_status(),
            "facenet_provider": rt.facenet.get_status(),
            "voice_pipeline": rt.voice.get_status(),
            "federated_model": rt.model_manager.get_status(),
        }

    return await asyncio.to_thread(_load_all)


@app.get("/api/admin/models/compatibility")
async def api_models_compatibility(request: Request):
    if err := require_admin_api(request):
        return err
    rt = get_runtime()
    active = rt.model_manager.active_model
    return {
        "success": True,
        "state": rt.model_manager.state.value,
        "compatibility": active.compatibility.to_dict() if active else None,
        "required_face_encoder": active.contract.face_encoder_required if active else settings.required_face_encoder_for_fl,
        "required_voice_encoder": active.contract.voice_encoder_required if active else "speechbrain_spkrec_ecapa_voxceleb",
        "voice_preprocessing_profile": settings.voice_preprocessing_profile,
        "facenet_provider_available": rt.facenet.is_available,
        "voice_core_ready": rt.voice.get_status()["all_core_ready"],
    }


@app.get("/api/admin/models/active")
async def api_models_active(request: Request):
    if err := require_admin_api(request):
        return err
    active = get_runtime().model_manager.active_model
    if not active:
        return {"success": True, "active": None, "state": get_runtime().model_manager.state.value}
    return {"success": True, "state": "READY", "active": active.contract.to_public_dict()}


class ModelFileReq(BaseModel):
    filename: str
    manifest_filename: Optional[str] = None


@app.post("/api/admin/models/validate")
async def api_models_validate(request: Request, payload: ModelFileReq):
    if err := require_admin_api(request):
        return err
    try:
        model_path = safe_resolve_under(settings.federated_incoming_dir, payload.filename)
        manifest_path = (
            safe_resolve_under(settings.federated_incoming_dir, payload.manifest_filename)
            if payload.manifest_filename
            else None
        )
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)
    res = await asyncio.to_thread(get_runtime().model_manager.validate_model_file, model_path, manifest_path)
    return JSONResponse({"success": res.get("valid", False), **res}, status_code=200 if res.get("valid") else 400)


@app.post("/api/admin/models/activate")
async def api_models_activate(request: Request, payload: ModelFileReq):
    if err := require_admin_api(request):
        return err
    try:
        model_path = safe_resolve_under(settings.federated_incoming_dir, payload.filename)
        manifest_path = (
            safe_resolve_under(settings.federated_incoming_dir, payload.manifest_filename)
            if payload.manifest_filename
            else None
        )
        res = await asyncio.to_thread(get_runtime().model_manager.activate_model, model_path, manifest_path)
        return res
    except (ValueError, FileNotFoundError) as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)


@app.post("/api/admin/models/rollback")
async def api_models_rollback(request: Request):
    if err := require_admin_api(request):
        return err
    res = await asyncio.to_thread(get_runtime().model_manager.rollback_to_previous)
    return JSONResponse(res, status_code=200 if res.get("success") else 400)


@app.get("/api/admin/federated/status")
async def api_federated_status(request: Request):
    if err := require_admin_api(request):
        return err
    rt = get_runtime()
    return {
        "success": True,
        "client": rt.fl_client.get_model_metadata(),
        "updates": rt.fl_client.get_update_status(),
        "update_server": rt.fl_update.check_for_updates(),
        "dataset_boundary": rt.fl_client.prepare_local_dataset(),
    }


@app.get("/api/admin/federated/client-info")
async def api_federated_client_info(request: Request):
    if err := require_admin_api(request):
        return err
    return {"success": True, **get_runtime().fl_client.get_model_metadata()}


@app.get("/api/admin/federated/model-version")
async def api_federated_model_version(request: Request):
    if err := require_admin_api(request):
        return err
    active = get_runtime().model_manager.active_model
    return {
        "success": True,
        "state": get_runtime().model_manager.state.value,
        "model_version": active.contract.model_version if active else None,
        "artifact_sha256": active.contract.artifact_sha256 if active else None,
    }


@app.get("/api/admin/performance")
async def api_admin_performance(request: Request):
    if err := require_admin_api(request):
        return err
    return {"success": True, **monitor.snapshot()}


@app.get("/api/admin/authentication-history")
async def api_admin_auth_history(request: Request, limit: int = 100):
    if err := require_admin_api(request):
        return err
    limit = max(1, min(int(limit), 1000))
    return {"success": True, "sessions": db.get_auth_history(limit=limit)}


# -----------------------------------------------------------------------------
# Kiosk APIs (ALL auth-protected; process-frame allows admin OR kiosk)
# -----------------------------------------------------------------------------
class KioskFrameReq(BaseModel):
    frame: str
    challenge: Optional[str] = None


@app.post("/api/kiosk/process-frame")
async def api_kiosk_process_frame(request: Request, payload: KioskFrameReq):
    if err := require_kiosk_or_admin_api(request):
        return err
    frame = ai.decode_image_base64(payload.frame)
    if frame is None:
        return {"has_face": False, "reason": "invalid frame"}
    return await asyncio.to_thread(ai.process_kiosk_frame, frame, payload.challenge)


class KioskVerifyReq(BaseModel):
    frames: List[str]
    device_name: Optional[str] = "Main Kiosk"
    branch_id: Optional[str] = None


@app.post("/api/kiosk/verify")
async def api_kiosk_verify(request: Request, payload: KioskVerifyReq):
    if err := require_kiosk_or_admin_api(request):
        return err
    kiosk = get_current_kiosk(request)
    device_name = kiosk["name"] if kiosk else (payload.device_name or "Main Kiosk")
    res = await asyncio.to_thread(ai.complete_kiosk_verification, payload.frames, device_name)
    # Always trust the server-side session's bound department (no browser override!)
    session_branch = (kiosk or {}).get("client_id")
    if res.get("success") and session_branch:
        from server.branch_sync import sync_attendance_to_branch
        u = res.get("user") or res
        att = res.get("attendance") or res
        emp_id = u.get("employee_id")
        if emp_id and not att.get("already_marked"):
            res["branch_sync"] = await asyncio.to_thread(
                sync_attendance_to_branch,
                session_branch,
                employee_id=emp_id,
                full_name=u.get("name", ""),
                department=u.get("department", ""),
                status=att.get("status", "PRESENT"),
                auth_mode="Face Only",
            )
    return res


@app.get("/api/kiosk/today-logs")
async def api_kiosk_today_logs(request: Request):
    if err := require_kiosk_or_admin_api(request):
        return err
    return {"success": True, "logs": db.get_today_attendance()}


# --- Unified Face-Guided Multimodal Kiosk Sessions ---
class KioskSessionStartReq(BaseModel):
    mode_override: Optional[str] = None


@app.post("/api/kiosk/session/start")
async def api_kiosk_session_start(request: Request, payload: KioskSessionStartReq = KioskSessionStartReq()):
    if err := require_kiosk_or_admin_api(request):
        return err
    kiosk = get_current_kiosk(request)
    device_name = kiosk["name"] if kiosk else "Admin Verification Terminal"
    return get_runtime().authentication.start_session(device_name, mode_override=payload.mode_override)


class KioskSessionFaceReq(BaseModel):
    frame: str


# -----------------------------------------------------------------------------
# Zero-Storage Live System Tests for Central Admin (never writes DB or vectors)
# -----------------------------------------------------------------------------
_enc_sessions: dict = {}
_session_challenges: dict = {}
_session_voice_attempts: dict = {}
_pending_facenet: dict = {}  # session_id -> (threading.Event, dict)
_MAX_VOICE_ATTEMPTS = 3


def _kick_background_facenet(session_id: str, frame_bgr, sess_obj) -> None:
    """Extract FaceNet (512-d) asynchronously while the user reads the voice challenge prompt."""
    done_ev = threading.Event()
    holder = {"emb": None, "error": None}
    _pending_facenet[session_id] = (done_ev, holder)
    frame_copy = frame_bgr.copy()

    def _run():
        try:
            rt = get_runtime()
            if rt.facenet.is_available:
                fn_res = rt.facenet.extract(frame_copy)
                if fn_res is not None:
                    holder["emb"] = fn_res.embedding
                    if sess_obj is not None:
                        sess_obj.probe_facenet_emb = fn_res.embedding
        except Exception as exc:
            holder["error"] = str(exc)
        finally:
            done_ev.set()

    threading.Thread(target=_run, name=f"fn-{session_id[-6:]}", daemon=True).start()


def _await_facenet_embedding(session_id: str, sess_obj, timeout: float = 8.0):
    emb = getattr(sess_obj, "probe_facenet_emb", None) if sess_obj else None
    if emb is not None:
        _pending_facenet.pop(session_id, None)
        return emb
    item = _pending_facenet.pop(session_id, None)
    if item is not None:
        ev, holder = item
        ev.wait(timeout=timeout)
        return holder.get("emb") or (getattr(sess_obj, "probe_facenet_emb", None) if sess_obj else None)
    return None


def _issue_retry_challenge(session_id: str, reason: str, state: str, transcript_info=None) -> dict:
    """Issue a fresh challenge code on voice failure so the user can immediately retry without re-scanning face."""
    attempts = _session_voice_attempts.get(session_id, 0) + 1
    _session_voice_attempts[session_id] = attempts
    if attempts >= _MAX_VOICE_ATTEMPTS:
        _session_challenges.pop(session_id, None)
        _session_voice_attempts.pop(session_id, None)
        return {
            "success": False,
            "state": state,
            "retry_allowed": False,
            "attempt": attempts,
            "max_attempts": _MAX_VOICE_ATTEMPTS,
            "challenge_check": transcript_info,
            "message": f"{reason} Maximum attempts reached. Please look at the camera to start again.",
        }
    from biometrics.voice.challenge import generate_voice_challenge
    new_chg = generate_voice_challenge(ttl_sec=90)
    _session_challenges[session_id] = new_chg
    return {
        "success": False,
        "state": state,
        "retry_allowed": True,
        "attempt": attempts,
        "max_attempts": _MAX_VOICE_ATTEMPTS,
        "challenge": new_chg.to_public_dict(),
        "challenge_check": transcript_info,
        "message": reason,
    }


class AdminFaceTestReq(BaseModel):
    frame: str
    query_branches: bool = True


@app.post("/api/admin/test/face")
async def api_admin_test_face(request: Request, payload: AdminFaceTestReq):
    """Test camera face detection, liveness, and optional X25519 branch match WITHOUT storing data."""
    if err := require_enroll_or_admin_api(request):
        return err
    import time as _time
    t0 = _time.perf_counter()
    frame = ai.decode_image_base64(payload.frame)
    if frame is None:
        return JSONResponse({"success": False, "message": "Invalid image frame."}, status_code=400)

    def _run_test():
        rt = get_runtime()
        obs = rt.detector.analyze(frame)
        if obs.face is None:
            return {
                "success": True,
                "face_detected": False,
                "quality_ok": False,
                "liveness_passed": False,
                "message": obs.reason or "No face detected.",
                "stored": False,
                "latency_ms": round((_time.perf_counter() - t0) * 1000, 1),
            }
        q = rt.detector.evaluate_quality(obs, frame.shape)
        live_score = rt.anti_spoof.score(frame, obs.face.bbox)
        live_ok = rt.anti_spoof.is_live(live_score)
        matched_branch = None
        checked_branches = []
        if payload.query_branches and q.usable and live_ok:
            from server.branch_sync import encrypted_peer_face_match
            db_cfg = db.get_settings()
            if_res = rt.insightface.extract_from_observation(obs)
            peer = encrypted_peer_face_match(
                "CENTRAL-TEST",
                if_res.embedding,
                include_self=True,
                threshold=float(db_cfg.get("match_thresh", 0.45)),
                margin=float(db_cfg.get("margin", 0.08)),
            )
            checked_branches = peer.get("checked_branches", [])
            if peer.get("matched"):
                matched_branch = peer.get("home_branch_name")
        return {
            "success": True,
            "face_detected": True,
            "quality_ok": bool(q.usable),
            "liveness_passed": bool(live_ok),
            "liveness_score": round(float(live_score), 3),
            "matched_branch": matched_branch,
            "checked_branches": checked_branches,
            "message": (
                f"Face check OK (matched at {matched_branch} via encrypted query)."
                if matched_branch
                else ("Face check OK (no data stored)." if (q.usable and live_ok) else (q.reason or "Hold still and look straight at the camera."))
            ),
            "stored": False,
            "latency_ms": round((_time.perf_counter() - t0) * 1000, 1),
        }

    return await asyncio.to_thread(_run_test)


@app.post("/api/admin/test/voice")
async def api_admin_test_voice(
    request: Request,
    audio: UploadFile = File(...),
    protection_enabled: str = Form("true"),
):
    """Test microphone quality, fake-voice protection, and voice engine WITHOUT storing audio or vectors."""
    if err := require_enroll_or_admin_api(request):
        return err
    raw = await audio.read()
    try:
        validate_audio_bytes(raw, audio.filename or "test.wav", settings.voice_max_upload_bytes)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)
    enforce = protection_enabled.strip().lower() not in ("0", "false", "no", "off")
    res = await asyncio.to_thread(
        get_runtime().voice.run,
        raw,
        audio.filename or "test.wav",
        enforce_aasist=enforce,
        require_aasist=enforce,
    )
    # Explicitly drop raw embedding before responding
    pub = res.to_public_dict()
    return {
        "success": True,
        "ok": res.ok,
        "status": res.status,
        "quality_status": res.quality_status,
        "user_message": res.user_message or res.message,
        "voice_liveness_passed": res.voice_liveness_passed,
        "embedding_ready": res.embedding is not None,
        "latency_ms": round(res.total_time_ms, 1),
        "stored": False,
        "details": pub,
    }


@app.post("/api/kiosk/session/{session_id}/face")
async def api_kiosk_session_face(request: Request, session_id: str, payload: KioskSessionFaceReq):
    if err := require_kiosk_or_admin_api(request):
        return err
    frame = ai.decode_image_base64(payload.frame)
    if frame is None:
        return JSONResponse({"success": False, "message": "Invalid image frame."}, status_code=400)
    rt = get_runtime()
    sess_obj = rt.auth_sessions.get(session_id)
    kiosk = get_current_kiosk(request)
    session_branch = (kiosk or {}).get("client_id") or "CENTRAL"
    db_cfg = db.get_settings()

    # FAST PATH: when central DB has no local templates (zero-central-PII mode),
    # run detection + quality + anti-spoof + InsightFace ONCE and query branches via X25519!
    from biometrics.embeddings import ENCODER_INSIGHTFACE_ARCFACE
    from biometrics.face.quality import FaceQualityChecker
    local_gallery = TemplateRegistry.get_face_gallery_entries(ENCODER_INSIGHTFACE_ARCFACE)

    if not local_gallery and sess_obj is not None:
        def _single_pass_enc_face():
            obs = rt.detector.analyze(frame)
            if obs.face is None:
                msg = "Multiple faces detected. Only one person at a time." if obs.reason == "multiple faces" else "No face detected. Please look at the camera."
                st = "MULTIPLE_FACES" if obs.reason == "multiple faces" else "FACE_LOST"
                return {"success": False, "state": st, "message": msg}, None, None
            q = FaceQualityChecker.evaluate(obs, frame.shape)
            if not q.usable or not q.frontal:
                return {"success": False, "state": "FACE_QUALITY_CHECK", "message": q.reason if not q.usable else "Look straight at the camera."}, None, None
            sess_obj.face_quality_passed = True
            live_score = rt.anti_spoof.score(frame, obs.face.bbox)
            sess_obj.face_liveness_score = round(live_score, 4)
            if not rt.anti_spoof.is_live(live_score):
                sess_obj.face_liveness_passed = False
                return {"success": False, "state": "REJECTED", "message": "Face liveness check failed."}, None, None
            sess_obj.face_liveness_passed = True
            if_res = rt.insightface.extract_from_observation(obs)
            from server.branch_sync import encrypted_peer_face_match
            peer_res = encrypted_peer_face_match(
                session_branch,
                if_res.embedding,
                include_self=True,
                threshold=float(db_cfg.get("match_thresh", 0.45)),
                margin=float(db_cfg.get("margin", 0.08)),
            )
            return None, peer_res, if_res.embedding

        early_err, peer, probe_emb = await asyncio.to_thread(_single_pass_enc_face)
        if early_err is not None:
            return early_err
        res = {"success": False, "state": "REJECTED", "message": "Face not recognized."}
    else:
        res = await asyncio.to_thread(rt.authentication.process_face, session_id, frame)
        peer, probe_emb = None, None
        if not res.get("success") and str(res.get("state", "")).upper() in ("REJECTED", "FACE_UNRECOGNIZED"):
            if sess_obj and getattr(sess_obj, "face_liveness_passed", False):
                def _enc_lookup():
                    obs = rt.detector.analyze(frame)
                    if obs.face is None:
                        return None, None
                    if_res = rt.insightface.extract_from_observation(obs)
                    from server.branch_sync import encrypted_peer_face_match
                    peer_res = encrypted_peer_face_match(
                        session_branch,
                        if_res.embedding,
                        include_self=True,
                        threshold=float(db_cfg.get("match_thresh", 0.45)),
                        margin=float(db_cfg.get("margin", 0.08)),
                    )
                    return peer_res, if_res.embedding

                peer, probe_emb = await asyncio.to_thread(_enc_lookup)

    if peer is not None:
        # Emit real-time audit event on Locations -> Recent Activity
        try:
            from server.routes import get_coordinator
            if peer.get("matched"):
                src_label = "local match" if peer.get("is_local") else f"encrypted peer match via {peer.get('home_branch_name')}"
                get_coordinator().emit(
                    "encrypted_match_hit",
                    f"Kiosk {session_branch}: verified candidate ({src_label}).",
                    client_id=session_branch,
                )
            else:
                get_coordinator().emit(
                    "encrypted_match_miss",
                    f"Kiosk {session_branch}: encrypted check across {len(peer.get('checked_branches', []))} branch(es) found no match.",
                    client_id=session_branch,
                )
        except Exception:
            pass

        if peer.get("matched"):
            if not rt.facenet.is_available:
                return {
                    "success": False,
                    "state": "MODEL_UNAVAILABLE",
                    "message": "Face fusion model is not ready yet. Please wait a moment and try again.",
                }
            _enc_sessions[session_id] = peer
            from biometrics.authentication import AuthState
            sess_obj.candidate_employee_id = str(peer["employee_id"])
            sess_obj.candidate_name = str(peer["full_name"])
            sess_obj.candidate_department = str(peer["department"])
            sess_obj.native_face_similarity = float(peer["similarity"])
            sess_obj.probe_insightface_emb = probe_emb  # enables face-continuity guard during voice capture!
            sess_obj.state = AuthState.VOICE_CAPTURE
            sess_obj.final_decision = None
            sess_obj.failure_reason = None
            # Run FaceNet (512-d) in the background while the user reads the prompt aloud (~426ms saved!)
            _kick_background_facenet(session_id, frame, sess_obj)
            res = {"success": True, "state": "VOICE_CAPTURE", "next_step": "VOICE_CAPTURE"}

    # STRICT PRIVACY BEFORE VERIFICATION: never expose name, ID, dept, or avatar until ALL checks pass!
    if res.get("success") and res.get("next_step") == "VOICE_CAPTURE":
        from biometrics.voice.challenge import generate_voice_challenge
        chg = generate_voice_challenge(ttl_sec=90)
        _session_challenges[session_id] = chg
        _session_voice_attempts[session_id] = 0
        return {
            "success": True,
            "state": "VOICE_CAPTURE",
            "next_step": "VOICE_CAPTURE",
            "attempt": 1,
            "max_attempts": _MAX_VOICE_ATTEMPTS,
            "challenge": chg.to_public_dict(),
            "message": "Please answer the prompt shown on screen.",
        }
    return res


@app.post("/api/kiosk/session/{session_id}/continuity")
async def api_kiosk_session_continuity(request: Request, session_id: str, payload: KioskSessionFaceReq):
    if err := require_kiosk_or_admin_api(request):
        return err
    frame = ai.decode_image_base64(payload.frame)
    if frame is None:
        return {"ok": False, "message": "Invalid frame"}
    return await asyncio.to_thread(get_runtime().authentication.check_continuity_frame, session_id, frame)


@app.post("/api/kiosk/session/{session_id}/voice")
async def api_kiosk_session_voice(request: Request, session_id: str, audio: UploadFile = File(...)):
    if err := require_kiosk_or_admin_api(request):
        return err
    data = await audio.read()
    try:
        validate_audio_bytes(data, audio.filename or "probe.wav", settings.voice_max_upload_bytes)
    except ValueError as e:
        return JSONResponse({"success": False, "message": str(e)}, status_code=400)

    # RUN OFFLINE WHISPER STT + VOICE PIPELINE IN PARALLEL on the same audio bytes (~600ms saved!)
    chg = _session_challenges.get(session_id)
    enc_peer = _enc_sessions.get(session_id)
    transcript_info = None
    if chg is not None and chg.is_expired():
        _session_challenges.pop(session_id, None)
        _pending_facenet.pop(session_id, None)
        return {"success": False, "state": "SESSION_EXPIRED", "message": "Prompt expired. Please look at the camera again."}

    if enc_peer and chg is not None:
        from biometrics.voice.challenge import get_stt, verify_transcript_near_match
        db_settings = db.get_settings()
        enforce = db_settings.get("kiosk_aasist_enforced", "true").lower() in ("1", "true", "yes")
        (stt_ok, transcript, stt_ms, _stt_err), vres = await asyncio.gather(
            asyncio.to_thread(get_stt().transcribe, data, audio.filename or "probe.wav"),
            asyncio.to_thread(
                get_runtime().voice.run,
                data,
                audio.filename or "probe.wav",
                enforce_aasist=enforce,
                require_aasist=enforce,
            ),
        )
        if not stt_ok:
            return {"success": False, "state": "MODEL_UNAVAILABLE", "message": "Speech check unavailable right now. Please try again."}
        check = verify_transcript_near_match(chg, transcript)
        transcript_info = {
            "transcript": check["transcript"],
            "match_score": check["match_score"],
            "passed": check["passed"],
            "latency_ms": round(stt_ms, 1),
        }
        if not check["passed"]:
            return _issue_retry_challenge(
                session_id,
                check["reason"],
                "CHALLENGE_MISMATCH",
                transcript_info=transcript_info,
            )
        chg.used = True
        _session_challenges.pop(session_id, None)
    else:
        if chg is not None:
            from biometrics.voice.challenge import get_stt, verify_transcript_near_match
            stt_ok, transcript, stt_ms, _stt_err = await asyncio.to_thread(
                get_stt().transcribe, data, audio.filename or "probe.wav"
            )
            if not stt_ok:
                return {"success": False, "state": "MODEL_UNAVAILABLE", "message": "Speech check unavailable right now. Please try again."}
            check = verify_transcript_near_match(chg, transcript)
            transcript_info = {
                "transcript": check["transcript"],
                "match_score": check["match_score"],
                "passed": check["passed"],
                "latency_ms": round(stt_ms, 1),
            }
            if not check["passed"]:
                return _issue_retry_challenge(
                    session_id,
                    check["reason"],
                    "CHALLENGE_MISMATCH",
                    transcript_info=transcript_info,
                )
            chg.used = True
            _session_challenges.pop(session_id, None)
        vres = None

    if enc_peer:
        if vres is None:
            db_settings = db.get_settings()
            enforce = db_settings.get("kiosk_aasist_enforced", "true").lower() in ("1", "true", "yes")
            vres = await asyncio.to_thread(
                get_runtime().voice.run,
                data,
                audio.filename or "probe.wav",
                enforce_aasist=enforce,
                require_aasist=enforce,
            )
        if not vres.ok or vres.embedding is None:
            return _issue_retry_challenge(
                session_id,
                vres.user_message or vres.message,
                vres.status,
                transcript_info=transcript_info,
            )
        from server.branch_sync import encrypted_peer_fusion_verify
        kiosk = get_current_kiosk(request)
        req_branch = (kiosk or {}).get("client_id") or "CENTRAL"
        sess_obj = get_runtime().auth_sessions.get(session_id)
        probe_fn = await asyncio.to_thread(_await_facenet_embedding, session_id, sess_obj)
        if probe_fn is None:
            return {
                "success": False,
                "state": "MODEL_UNAVAILABLE",
                "retry_allowed": False,
                "challenge_check": transcript_info,
                "message": "Face fusion embedding missing. Please look at the camera to start again.",
            }
        pv = await asyncio.to_thread(
            encrypted_peer_fusion_verify,
            req_branch,
            enc_peer["home_client_id"],
            str(enc_peer["employee_id"]),
            probe_fn,
            vres.embedding,
            native_voice_threshold=float(db_settings.get("native_voice_thresh", settings.native_voice_threshold)),
        )
        err_code = pv.get("error")
        if err_code in ("incomplete_enrollment", "fusion_model_unavailable"):
            _session_challenges.pop(session_id, None)
            _session_voice_attempts.pop(session_id, None)
            return {
                "success": False,
                "state": "INCOMPLETE_ENROLLMENT" if err_code == "incomplete_enrollment" else "MODEL_UNAVAILABLE",
                "retry_allowed": False,
                "challenge_check": transcript_info,
                "message": pv.get("message") or "Both face & voice fusion models are required.",
            }
        enc_peer["fusion_verified"] = bool(pv.get("matched"))
        enc_peer["fusion"] = pv.get("fusion")
        enc_peer["voice_similarity"] = pv.get("native_voice_similarity")
        enc_peer["face_cipher"] = pv.get("face_cipher")
        enc_peer["voice_cipher"] = pv.get("voice_cipher")
        enc_peer["challenge_check"] = transcript_info
        if not pv.get("matched"):
            return _issue_retry_challenge(
                session_id,
                pv.get("reason") or "Combined face & voice fusion check did not pass. Please try this new prompt.",
                "REJECTED",
                transcript_info=transcript_info,
            )
        _session_voice_attempts.pop(session_id, None)
        return {
            "success": True,
            "state": "FUSION_PENDING",
            "challenge_check": transcript_info,
            "fusion": pv.get("fusion"),
            "message": "Both face and voice fusion checks passed.",
        }

    vres_out = await asyncio.to_thread(
        get_runtime().authentication.process_voice,
        session_id,
        data,
        audio.filename or "probe.wav",
    )
    if isinstance(vres_out, dict):
        if not vres_out.get("success"):
            return _issue_retry_challenge(
                session_id,
                vres_out.get("message") or "Please try speaking this new prompt.",
                vres_out.get("state") or "RETRY_REQUIRED",
                transcript_info=transcript_info,
            )
        _session_voice_attempts.pop(session_id, None)
        vres_out["challenge_check"] = transcript_info
    return vres_out


class KioskSessionVerifyReq(BaseModel):
    branch_id: Optional[str] = None


@app.post("/api/kiosk/session/{session_id}/verify")
async def api_kiosk_session_verify(request: Request, session_id: str, payload: KioskSessionVerifyReq = KioskSessionVerifyReq()):
    if err := require_kiosk_or_admin_api(request):
        return err
    enc_peer = _enc_sessions.pop(session_id, None)
    _session_challenges.pop(session_id, None)
    _session_voice_attempts.pop(session_id, None)
    if enc_peer:
        if not enc_peer.get("fusion_verified"):
            return JSONResponse(
                {"success": False, "state": "REJECTED", "message": "Both face and voice federated fusion checks must pass."},
                status_code=403,
            )
        kiosk = get_current_kiosk(request)
        session_branch = (kiosk or {}).get("client_id")
        is_local = bool(enc_peer.get("is_local"))
        status_str = "PRESENT" if is_local else "VISITOR"
        fusion_info = enc_peer.get("fusion") or {}
        model_ver = str(fusion_info.get("model_version") or "")
        auth_mode_str = "Federated Fusion (Face + Voice)" if is_local else f"Encrypted Fusion (via {enc_peer['home_branch_name']})"
        sync_res = None
        if session_branch:
            from server.branch_sync import sync_attendance_to_branch
            sync_res = await asyncio.to_thread(
                sync_attendance_to_branch,
                session_branch,
                employee_id=str(enc_peer["employee_id"]),
                full_name=str(enc_peer["full_name"]),
                department=str(enc_peer["department"]),
                status=status_str,
                auth_mode=auth_mode_str,
                model_version=model_ver,
            )
        return {
            "success": True,
            "state": "AUTHENTICATED",
            "evaluation_only": False,
            "candidate_employee_id": str(enc_peer["employee_id"]),
            "candidate_name": str(enc_peer["full_name"]),
            "candidate_department": str(enc_peer["department"]),
            "match_source": "local_branch" if is_local else "encrypted_peer",
            "fusion": fusion_info,
            "encrypted_match": {
                "home_client_id": enc_peer["home_client_id"],
                "home_branch_name": enc_peer["home_branch_name"],
                "cipher": enc_peer.get("face_cipher") or enc_peer.get("cipher"),
                "probe_digest": enc_peer.get("face_probe_digest") or enc_peer.get("probe_digest"),
            },
            "attendance": {"recorded": bool(sync_res and sync_res.get("synced")), "status": status_str, "already_marked": False},
            "branch_sync": sync_res,
            "message": f"Welcome {enc_peer['full_name']}." if is_local else f"Welcome {enc_peer['full_name']} (via {enc_peer['home_branch_name']}).",
        }
    res = await asyncio.to_thread(get_runtime().authentication.finalize, session_id)
    kiosk = get_current_kiosk(request)
    session_branch = (kiosk or {}).get("client_id")
    if res.get("success") and session_branch:
        from server.branch_sync import (
            check_employee_in_branch,
            encrypted_peer_face_match,
            encrypted_peer_fusion_verify,
            sync_attendance_to_branch,
        )
        att = res.get("attendance") or {}
        emp_id = res.get("candidate_employee_id") or (res.get("user") or {}).get("employee_id")
        emp_name = res.get("candidate_name") or (res.get("user") or {}).get("name", "")
        emp_dept = res.get("candidate_department") or (res.get("user") or {}).get("department", "")
        already = bool(att.get("already_marked") or att.get("duplicate_session"))
        if emp_id and not already:
            is_local = await asyncio.to_thread(check_employee_in_branch, session_branch, str(emp_id))
            if is_local:
                status_str = str(att.get("status") or ("TEST" if res.get("evaluation_only") else "PRESENT")).upper()
                res["match_source"] = "local_branch"
                res["branch_sync"] = await asyncio.to_thread(
                    sync_attendance_to_branch,
                    session_branch,
                    employee_id=str(emp_id),
                    full_name=str(emp_name),
                    department=str(emp_dept),
                    status=status_str,
                    auth_mode="Face + Voice",
                    model_version=str((res.get("diagnostics") or {}).get("model_version") or res.get("model_version") or ""),
                )
            else:
                # NOT found in current local DB -> encrypted X25519 query to peer branches!
                sess_obj = get_runtime().auth_sessions.get(session_id)
                probe_if = getattr(sess_obj, "probe_insightface_emb", None) if sess_obj else None
                probe_v = getattr(sess_obj, "probe_voice_emb", None) if sess_obj else None
                if probe_if is None:
                    return JSONResponse({"success": False, "message": "Not registered at this location."}, status_code=403)
                db_cfg = db.get_settings()
                peer_f = await asyncio.to_thread(
                    encrypted_peer_face_match,
                    session_branch,
                    probe_if,
                    include_self=False,
                    threshold=float(db_cfg.get("match_thresh", 0.45)),
                    margin=float(db_cfg.get("margin", 0.08)),
                )
                if not peer_f.get("matched"):
                    return JSONResponse({"success": False, "message": "Not registered at this location or any connected branch."}, status_code=403)
                # Require BOTH face and voice probes + federated fusion check on home branch
                probe_fn = getattr(sess_obj, "probe_facenet_emb", None) if sess_obj else None
                if probe_fn is None or probe_v is None:
                    return JSONResponse(
                        {"success": False, "message": "Both face and voice fusion embeddings are required."},
                        status_code=403,
                    )
                peer_fus = await asyncio.to_thread(
                    encrypted_peer_fusion_verify,
                    session_branch,
                    peer_f["home_client_id"],
                    str(peer_f["employee_id"]),
                    probe_fn,
                    probe_v,
                    native_voice_threshold=settings.native_voice_threshold,
                )
                voice_ok = bool(peer_fus.get("matched"))
                res["fusion"] = peer_fus.get("fusion")
                res["encrypted_fusion_check"] = {
                    "matched": voice_ok,
                    "reason": peer_fus.get("reason"),
                    "native_voice_similarity": peer_fus.get("native_voice_similarity"),
                    "face_cipher": peer_fus.get("face_cipher"),
                    "voice_cipher": peer_fus.get("voice_cipher"),
                }
                if not voice_ok:
                    return JSONResponse(
                        {"success": False, "message": peer_fus.get("reason") or "Federated face & voice fusion check did not pass."},
                        status_code=403,
                    )
                res["match_source"] = "encrypted_peer"
                res["encrypted_match"] = {
                    "home_client_id": peer_f["home_client_id"],
                    "home_branch_name": peer_f["home_branch_name"],
                    "cipher": peer_fus.get("face_cipher") or peer_f.get("cipher"),
                    "probe_digest": peer_fus.get("face_probe_digest") or peer_f.get("probe_digest"),
                }
                res["branch_sync"] = await asyncio.to_thread(
                    sync_attendance_to_branch,
                    session_branch,
                    employee_id=str(peer_f["employee_id"]),
                    full_name=str(peer_f.get("full_name", emp_name)),
                    department=str(peer_f.get("department", emp_dept)),
                    status="VISITOR",
                    auth_mode=f"Encrypted Fusion (via {peer_f['home_branch_name']})",
                    model_version=str((peer_fus.get("fusion") or {}).get("model_version") or ""),
                )
    return res


@app.get("/api/kiosk/session/{session_id}/status")
async def api_kiosk_session_status(request: Request, session_id: str):
    if err := require_kiosk_or_admin_api(request):
        return err
    sess = get_runtime().auth_sessions.get(session_id)
    if not sess:
        return JSONResponse({"success": False, "message": "Session not found"}, status_code=404)
    return {"success": True, **sess.to_public_dict(include_admin_diagnostics=bool(get_current_admin(request)))}


@app.delete("/api/kiosk/session/{session_id}")
async def api_kiosk_session_cancel(request: Request, session_id: str):
    if err := require_kiosk_or_admin_api(request):
        return err
    _session_challenges.pop(session_id, None)
    _session_voice_attempts.pop(session_id, None)
    _pending_facenet.pop(session_id, None)
    _enc_sessions.pop(session_id, None)
    return {"success": True, "closed": get_runtime().auth_sessions.close(session_id)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
