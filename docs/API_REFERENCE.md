# BiFed-S Unified API Reference

All raw biometric embeddings are strictly server-internal and **never** returned in any API response.

## Authentication & System
| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/api/health` | Public | Lightweight readiness status (no sensitive data) |
| `POST` | `/api/admin/login` | Public (rate-limited) | Admin login (`username`, `password`) |
| `POST` | `/api/kiosk/login` | Public (rate-limited) | Kiosk PIN login (`pin_code`) |
| `GET` | `/api/media/{bucket}/{filename}` | Kiosk/Admin (`verifications`: Admin only) | Auth-gated private media serving with traversal protection |
| `GET` | `/uploads/{bucket}/{filename}` | Kiosk/Admin | Protected backward-compat route for legacy avatar URLs |

## Guided Multimodal Enrollment (Admin Session)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/admin/enrollment/start` | Start guided session (`employee_id`, `name`, `department`, `allow_reenroll`) |
| `POST` | `/api/admin/enrollment/{session_id}/face` | Submit batch of webcam frames (`<=20`): SCRFD + PAD + diversity + InsightFace (+ FaceNet if installed) |
| `POST` | `/api/admin/enrollment/{session_id}/voice` | Upload 1 independent audio sample (multipart `audio`): 6-stage pipeline; retryable without losing face |
| `POST` | `/api/admin/enrollment/{session_id}/complete` | Atomic DB commit (`allow_face_only=false` default) |
| `DELETE` | `/api/admin/enrollment/{session_id}` | Cancel and discard buffered session |
| `POST` | `/api/admin/enroll` | Legacy single-step face enrollment (preserved) |

## Employee Management (Admin Session)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/admin/users` | List employees with biometric readiness flags |
| `GET` | `/api/admin/users/{employee_id}` | Employee detail + encoder metadata |
| `GET` | `/api/admin/users/{employee_id}/biometric-status` | Modality readiness & sample counts |
| `POST` | `/api/admin/users/{employee_id}/reenroll` | Start re-enrollment session bound to existing `employee_uid` |
| `DELETE` | `/api/admin/users/{employee_id}` | Delete user, DB templates, cache, and legacy gallery entry |

## Kiosk Authentication Sessions (Kiosk or Admin Session)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/kiosk/session/start` | Start short-lived server-controlled auth session |
| `POST` | `/api/kiosk/session/{session_id}/face` | Face quality + MiniFASNet PAD + side-effect-free 1:N candidate ID |
| `POST` | `/api/kiosk/session/{session_id}/continuity` | Lightweight face continuity check while speaking |
| `POST` | `/api/kiosk/session/{session_id}/voice` | Upload voice probe (multipart `audio`): 1:1 vs bound candidate |
| `POST` | `/api/kiosk/session/{session_id}/verify` | Projection + exact fusion + admission policy + idempotent attendance |
| `GET` | `/api/kiosk/session/{session_id}/status` | Current state (diagnostics included for Admin only) |
| `DELETE` | `/api/kiosk/session/{session_id}` | Cancel session |
| `POST` | `/api/kiosk/process-frame` | Fast SCRFD tracking for HUD & enrollment preview |
| `POST` | `/api/kiosk/verify` | Legacy face-only verify (blocked when `app_mode == FEDERATED_MULTIMODAL`) |
| `GET` | `/api/kiosk/today-logs` | Today's attendance feed |

## Model Management, FL Readiness & Monitoring (Admin Session)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/admin/models/status` | Live availability of all face, voice, and FL models |
| `GET` | `/api/admin/models/compatibility` | Active encoder contract & preprocessing profile |
| `GET` | `/api/admin/models/active` | Active FL model contract metadata |
| `POST` | `/api/admin/models/validate` | Validate `.pt` bundle in `models/federated/incoming/` |
| `POST` | `/api/admin/models/activate` | Atomic rotate `active -> previous` & activate validated bundle |
| `POST` | `/api/admin/models/rollback` | Roll back `previous -> active` |
| `GET` | `/api/admin/federated/status` | FL client boundary, update status & dataset status |
| `GET` | `/api/admin/federated/client-info` | Edge client metadata |
| `GET` | `/api/admin/federated/model-version` | Active model version & SHA-256 |
| `GET` | `/api/admin/performance` | Live p50/p95 latencies, RAM usage, uptime |
| `GET` | `/api/admin/authentication-history` | Recent `auth_sessions` audit log |
| `GET` | `/api/admin/stats` | Dashboard KPIs including voice/FL readiness counts |
| `GET` | `/api/admin/attendance` | Attendance history (`limit<=2000`) |
| `GET` | `/api/admin/export-attendance` | CSV export with multimodal & policy columns |
| `POST` | `/api/admin/settings` | Save thresholds, `app_mode`, `decision_policy`, and hot-reload |
