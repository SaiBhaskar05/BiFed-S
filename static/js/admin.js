/**
 * admin.js - Unified BiFed-S Admin Console Controller
 * Preserves silenced capture/registration chimes while supporting:
 *   - 5-step guided multimodal enrollment (face 5/5 + voice 3/3 + retryable voice)
 *   - Staff directory with biometric status & re-enrollment
 *   - Models & FL lifecycle management + performance telemetry + auth history
 *   - Operational mode & admission policy settings
 */
let enrollStream = null;
let enrollTimer = null;
let capturedEnrollFrames = [];
const TARGET_ENROLL_FRAMES = 5;
const TARGET_VOICE_SAMPLES = 3;

let currentEnrollSessionId = null;
let currentEnrollVoiceCount = 0;
let currentEnrollFaceLocked = false;
let enrollAllowReenroll = false;
let enrollVoiceRecorder = null;
let isRecordingEnrollVoice = false;
let micTestRecorder = null;
let isTestingMic = false;
let micTestObjectUrl = null;

function showToast(msg, type = "success") {
  const container = document.getElementById("toast-container") || createToastContainer();
  const toast = document.createElement("div");
  toast.className = `toast ${type}`;
  const iconName = type === "success" ? "check-circle" : (type === "error" ? "alert-octagon" : "info");
  toast.innerHTML = `<i data-lucide="${iconName}" style="width:18px;"></i> <span>${msg}</span>`;
  container.appendChild(toast);
  lucide.createIcons();
  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transform = "translateX(50px)";
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}

function createToastContainer() {
  const c = document.createElement("div");
  c.id = "toast-container";
  document.body.appendChild(c);
  return c;
}

function switchTab(tabId) {
  document.querySelectorAll(".nav-tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-tab") === tabId);
  });
  document.querySelectorAll(".tab-pane").forEach((pane) => {
    pane.classList.toggle("active", pane.id === tabId);
  });

  if (tabId === "tab-enroll") {
    startEnrollCamera();
    refreshMicDeviceList();
  } else {
    stopEnrollCamera();
    if (enrollVoiceRecorder) enrollVoiceRecorder.cleanup();
    if (micTestRecorder) { micTestRecorder.cleanup(); micTestRecorder = null; isTestingMic = false; }
  }
  if (tabId === "tab-voice-verify") {
    initVoiceVerifyTab();
  } else if (vvRecorder) {
    vvRecorder.cleanup();
    vvRecorder = null;
    vvIsRecording = false;
  }
  if (tabId === "tab-attendance") loadAttendanceLogs();
  if (tabId === "tab-users") loadUsersList();
  if (tabId === "tab-models") loadModelsAndPerf();
  if (tabId === "tab-overview") {
    refreshStats();
    loadRecentOverviewLogs();
  }
}

function setWizardStep(step) {
  for (let i = 1; i <= 5; i++) {
    const el = document.getElementById(`wizBadge${i}`);
    if (!el) continue;
    el.className = i < step ? "badge badge-present" : (i === step ? "badge badge-active" : "badge");
  }
}

// -----------------------------------------------------------------------------
// Guided Multimodal Enrollment Wizard
// -----------------------------------------------------------------------------
async function startEnrollCamera() {
  const video = document.getElementById("enrollVideo");
  if (!video) return;
  try {
    if (enrollStream) enrollStream.getTracks().forEach((t) => t.stop());
    enrollStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = enrollStream;
    startEnrollFrameLoop();
  } catch (err) {
    showToast("Webcam access denied or unavailable", "error");
    const st = document.getElementById("enrollStatusText");
    if (st) st.textContent = "Camera Error";
  }
}

function stopEnrollCamera() {
  if (enrollStream) {
    enrollStream.getTracks().forEach((t) => t.stop());
    enrollStream = null;
  }
  if (enrollTimer) {
    clearInterval(enrollTimer);
    enrollTimer = null;
  }
}

async function resetEnrollmentWizard() {
  if (currentEnrollSessionId) {
    try { await fetch(`/api/admin/enrollment/${currentEnrollSessionId}`, { method: "DELETE" }); } catch (_) {}
  }
  currentEnrollSessionId = null;
  currentEnrollVoiceCount = 0;
  currentEnrollFaceLocked = false;
  enrollAllowReenroll = false;
  capturedEnrollFrames = [];
  if (enrollVoiceRecorder) {
    enrollVoiceRecorder.cleanup();
    enrollVoiceRecorder = null;
  }
  isRecordingEnrollVoice = false;

  updateEnrollProgress();
  document.getElementById("enrollUserForm")?.reset();
  document.getElementById("sumFaceSamples").textContent = `0 / ${TARGET_ENROLL_FRAMES}`;
  document.getElementById("sumFaceNetSamples").textContent = `0 / ${TARGET_ENROLL_FRAMES}`;
  document.getElementById("sumVoiceSamples").textContent = `0 / ${TARGET_VOICE_SAMPLES}`;
  document.getElementById("sumFaceLive").textContent = "Pending";
  document.getElementById("sumVoiceLive").textContent = "Pending";
  document.getElementById("voiceSampleCountBadge").textContent = `0 / ${TARGET_VOICE_SAMPLES}`;
  document.getElementById("recordVoiceBtn").disabled = true;
  document.getElementById("enrollSubmitBtn").disabled = true;
  document.getElementById("enrollFaceOnlyBtn").disabled = true;
  document.getElementById("enrollValidateFaceBtn").disabled = false;
  document.getElementById("enrollVoiceFeedback").textContent =
    "Start enrollment session and validate face first, then record 3 independent voice samples.";
  document.getElementById("enrollStatusText").textContent = "Position face in center";
  document.getElementById("enrollQualityBadge").textContent = "Waiting for face";
  document.getElementById("enrollQualityBadge").className = "hud-status-badge";
  setWizardStep(1);
}

function updateEnrollProgress() {
  const count = capturedEnrollFrames.length;
  const pct = (count / TARGET_ENROLL_FRAMES) * 100;
  const bar = document.getElementById("enrollProgressFill");
  const text = document.getElementById("enrollSampleCountText");
  if (bar) bar.style.width = `${pct}%`;
  if (text) text.textContent = `${count} / ${TARGET_ENROLL_FRAMES} samples`;
}

let isEnrollInFlight = false;

function startEnrollFrameLoop() {
  if (enrollTimer) clearInterval(enrollTimer);
  const video = document.getElementById("enrollVideo");
  const canvas = document.getElementById("enrollCanvas");
  if (!video || !canvas) return;
  const ctx = canvas.getContext("2d");
  const offscreen = document.createElement("canvas");
  const offCtx = offscreen.getContext("2d");

  enrollTimer = setInterval(async () => {
    if (isEnrollInFlight || currentEnrollFaceLocked || !video.videoWidth || capturedEnrollFrames.length >= TARGET_ENROLL_FRAMES) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const targetW = 400;
    const targetH = Math.round(video.videoHeight * (targetW / video.videoWidth));
    offscreen.width = targetW;
    offscreen.height = targetH;
    offCtx.drawImage(video, 0, 0, targetW, targetH);
    const b64 = offscreen.toDataURL("image/jpeg", 0.78);
    isEnrollInFlight = true;

    try {
      const res = await fetch("/api/kiosk/process-frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frame: b64 }),
      });
      const data = await res.json();
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const statusBadge = document.getElementById("enrollQualityBadge");
      const statusText = document.getElementById("enrollStatusText");

      if (!data.has_face) {
        statusBadge.textContent = "No Face Detected";
        statusBadge.className = "hud-status-badge";
        statusText.textContent = "Position face in camera view";
        return;
      }

      const scaleFactor = video.videoWidth / targetW;
      const box = data.box;
      if (box) {
        ctx.save();
        const scaledX = box.x * scaleFactor;
        const scaledY = box.y * scaleFactor;
        const scaledW = box.w * scaleFactor;
        const scaledH = box.h * scaleFactor;
        const mirrorX = canvas.width - (scaledX + scaledW);
        ctx.strokeStyle = data.usable ? "#10b981" : "#f59e0b";
        ctx.lineWidth = 3;
        ctx.strokeRect(mirrorX, scaledY, scaledW, scaledH);
        ctx.fillStyle = data.usable ? "#10b981" : "#f59e0b";
        const len = 14;
        ctx.fillRect(mirrorX - 2, scaledY - 2, len, 4);
        ctx.fillRect(mirrorX - 2, scaledY - 2, 4, len);
        ctx.fillRect(mirrorX + scaledW - len + 2, scaledY - 2, len, 4);
        ctx.fillRect(mirrorX + scaledW - 2, scaledY - 2, 4, len);
        ctx.restore();
      }

      if (data.usable && data.is_frontal) {
        statusBadge.textContent = "Face Position OK";
        statusBadge.className = "hud-status-badge badge-present";
        statusText.textContent = "Capturing biometric samples...";
        if (capturedEnrollFrames.length < TARGET_ENROLL_FRAMES) {
          capturedEnrollFrames.push(b64);
          updateEnrollProgress();
          if (capturedEnrollFrames.length === TARGET_ENROLL_FRAMES) {
            statusText.textContent = "Face frames captured! Click 'Validate & Lock Face Capture'.";
            setWizardStep(2);
          }
        }
      } else {
        statusBadge.textContent = data.reason || "Adjust Face";
        statusBadge.className = "hud-status-badge badge-late";
        statusText.textContent = data.reason || "Center and look directly at the camera";
      }
    } catch (e) {
      console.warn("Enroll frame processing:", e);
    } finally {
      isEnrollInFlight = false;
    }
  }, 180); // Slight spacing promotes diverse frames instead of identical bursts
}

async function startSessionAndSubmitFace() {
  const empId = document.getElementById("enrollEmpId").value.trim();
  const name = document.getElementById("enrollName").value.trim();
  const dept = document.getElementById("enrollDept").value.trim();
  const email = document.getElementById("enrollEmail").value.trim();
  const phone = document.getElementById("enrollPhone").value.trim();
  const designation = document.getElementById("enrollDesignation").value.trim();

  if (!empId || !name || !dept) {
    showToast("Fill Employee ID, Full Name, and Department first.", "warning");
    return;
  }
  if (capturedEnrollFrames.length < 2) {
    showToast("Capture at least 2 clear frontal face frames first.", "warning");
    return;
  }

  const btn = document.getElementById("enrollValidateFaceBtn");
  btn.disabled = true;
  btn.textContent = "Validating face & liveness...";

  try {
    if (!currentEnrollSessionId) {
      const sRes = await fetch("/api/admin/enrollment/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          employee_id: empId,
          name,
          department: dept,
          email,
          phone,
          designation,
          allow_reenroll: enrollAllowReenroll,
        }),
      });
      const sData = await sRes.json();
      if (!sData.success) {
        showToast(sData.message || "Could not start enrollment session", "error");
        btn.disabled = false;
        btn.innerHTML = `<i data-lucide="scan-face" style="width:17px;"></i><span>Step 1–2: Validate &amp; Lock Face Capture</span>`;
        lucide.createIcons();
        return;
      }
      currentEnrollSessionId = sData.session_id;
    }

    const fRes = await fetch(`/api/admin/enrollment/${currentEnrollSessionId}/face`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frames: capturedEnrollFrames }),
    });
    const fData = await fRes.json();
    if (!fData.success) {
      showToast(fData.message || "Face validation failed", "error");
      capturedEnrollFrames = [];
      updateEnrollProgress();
      btn.disabled = false;
      btn.innerHTML = `<i data-lucide="scan-face" style="width:17px;"></i><span>Step 1–2: Validate &amp; Lock Face Capture</span>`;
      lucide.createIcons();
      return;
    }

    currentEnrollFaceLocked = true;
    document.getElementById("sumFaceSamples").textContent = `${fData.insightface_samples} / ${TARGET_ENROLL_FRAMES}`;
    document.getElementById("sumFaceNetSamples").textContent = fData.facenet_available
      ? `${fData.facenet_samples} / ${TARGET_ENROLL_FRAMES}`
      : "Provider N/A";
    document.getElementById("sumFaceLive").textContent = `Passed (${(fData.face_liveness_score * 100).toFixed(0)}%)`;
    document.getElementById("recordVoiceBtn").disabled = false;
    document.getElementById("enrollFaceOnlyBtn").disabled = false;
    document.getElementById("enrollVoiceFeedback").textContent = fData.facenet_note
      ? `Face locked. Note: ${fData.facenet_note}. Record 3 independent voice samples.`
      : "Face validated & locked! Now record 3 independent voice samples (4–6s each).";
    setWizardStep(3);
    showToast("Face validated! Proceed to voice capture.", "success");
    btn.textContent = "Face Locked ✓";
  } catch (err) {
    showToast("Server error during face validation", "error");
    btn.disabled = false;
  }
}

async function refreshMicDeviceList() {
  const sel = document.getElementById("enrollMicSelect");
  if (!sel || !window.BiFedAudioRecorder) return;
  const current = sel.value;
  const devices = await window.BiFedAudioRecorder.listInputDevices();
  if (!devices.length) return;
  sel.innerHTML = `<option value="">Default System Microphone</option>` +
    devices.map((d, i) => `<option value="${d.deviceId}">${d.label || `Microphone ${i + 1}`}</option>`).join("");
  if (current) sel.value = current;
}

function getSelectedMicDeviceId() {
  return document.getElementById("enrollMicSelect")?.value || null;
}

async function toggleEnrollVoiceRecording() {
  if (!currentEnrollSessionId || !currentEnrollFaceLocked) {
    showToast("Validate & lock face capture before recording voice.", "warning");
    return;
  }
  const btn = document.getElementById("recordVoiceBtn");
  const timerEl = document.getElementById("enrollVoiceTimer");
  const feedbackEl = document.getElementById("enrollVoiceFeedback");
  const levelFill = document.getElementById("enrollMicLevelFill");

  if (!isRecordingEnrollVoice) {
    enrollVoiceRecorder = new window.BiFedAudioRecorder({
      targetSampleRate: 16000,
      deviceId: getSelectedMicDeviceId(),
      waveformCanvas: document.getElementById("enrollWaveformCanvas"),
      onLevel: (lvl) => { levelFill.style.width = `${Math.round(lvl * 100)}%`; },
      onDuration: (sec) => { timerEl.textContent = `${sec.toFixed(1)}s`; },
    });
    try {
      await enrollVoiceRecorder.start();
      refreshMicDeviceList();
      isRecordingEnrollVoice = true;
      btn.innerHTML = `<i data-lucide="square" style="width:16px;"></i><span>Stop &amp; Submit Sample</span>`;
      lucide.createIcons();
      feedbackEl.textContent = "Recording... Speak naturally for 4–6 seconds, then click Stop.";
    } catch (err) {
      showToast(`Microphone error: ${err?.name || ""} ${err?.message || "access denied or unavailable"}`, "error");
      feedbackEl.textContent = `Microphone error: ${err?.name || ""} ${err?.message || "Check browser microphone permission."}`;
      isRecordingEnrollVoice = false;
    }
    return;
  }

  isRecordingEnrollVoice = false;
  btn.disabled = true;
  btn.textContent = "Processing voice...";
  const rec = await enrollVoiceRecorder.stop();
  enrollVoiceRecorder = null;
  levelFill.style.width = "0%";
  if (!rec || !rec.blob) {
    btn.disabled = false;
    btn.innerHTML = `<i data-lucide="mic" style="width:16px;"></i><span>Record Voice Sample</span>`;
    lucide.createIcons();
    return;
  }
  await sendVoiceSampleBlob(rec.blob, `enroll_sample_${currentEnrollVoiceCount + 1}.wav`);
  btn.disabled = currentEnrollVoiceCount >= TARGET_VOICE_SAMPLES;
  btn.innerHTML = `<i data-lucide="mic" style="width:16px;"></i><span>Record Voice Sample</span>`;
  lucide.createIcons();
}

// Local-only browser microphone check (never submitted or stored)
async function toggleMicTest() {
  const btn = document.getElementById("testMicBtn");
  const timerEl = document.getElementById("enrollVoiceTimer");
  const levelFill = document.getElementById("enrollMicLevelFill");
  const feedbackEl = document.getElementById("enrollVoiceFeedback");
  const player = document.getElementById("micTestPlayback");

  if (isRecordingEnrollVoice) {
    showToast("Stop enrollment recording before running mic test.", "warning");
    return;
  }

  if (!isTestingMic) {
    if (micTestObjectUrl) { URL.revokeObjectURL(micTestObjectUrl); micTestObjectUrl = null; }
    if (player) { player.style.display = "none"; player.removeAttribute("src"); }

    micTestRecorder = new window.BiFedAudioRecorder({
      targetSampleRate: 16000,
      deviceId: getSelectedMicDeviceId(),
      waveformCanvas: document.getElementById("enrollWaveformCanvas"),
      onLevel: (lvl) => { if (levelFill) levelFill.style.width = `${Math.round(lvl * 100)}%`; },
      onDuration: (sec) => { if (timerEl) timerEl.textContent = `${sec.toFixed(1)}s`; },
    });
    try {
      await micTestRecorder.start();
      refreshMicDeviceList();
      isTestingMic = true;
      btn.innerHTML = `<i data-lucide="square" style="width:15px;"></i><span>Stop Test</span>`;
      lucide.createIcons();
      feedbackEl.textContent = "Mic test running — speak now to check the live waveform.";
    } catch (err) {
      showToast(`Mic test failed: ${err?.name || ""} ${err?.message || "Permission denied"}`, "error");
      feedbackEl.textContent = `Mic test failed: ${err?.name || ""} ${err?.message || "Allow microphone permission in Chrome/Edge."}`;
      isTestingMic = false;
    }
    return;
  }

  isTestingMic = false;
  btn.innerHTML = `<i data-lucide="volume-2" style="width:15px;"></i><span>Test Mic</span>`;
  lucide.createIcons();
  const rec = await micTestRecorder.stop();
  micTestRecorder = null;
  if (levelFill) levelFill.style.width = "0%";
  if (rec && rec.blob && player) {
    micTestObjectUrl = URL.createObjectURL(rec.blob);
    player.src = micTestObjectUrl;
    player.style.display = "block";
    const peakStr = typeof rec.peak === "number" ? ` • peak=${rec.peak.toFixed(3)}, rms=${rec.rms.toFixed(4)}` : "";
    const micNote = rec.trackLabel ? ` • ${rec.trackLabel}` : "";
    const silenceWarn = (typeof rec.peak === "number" && rec.peak < 0.015)
      ? " (VERY LOW/SILENT — try switching the Microphone dropdown to Realtek!)"
      : "";
    feedbackEl.textContent = `Captured ${rec.durationSec.toFixed(1)}s @ ${rec.sampleRate} Hz [${rec.sourcePath}]${peakStr}${micNote}${silenceWarn}`;
  } else {
    feedbackEl.textContent = "No audio captured. Check microphone permissions or switch device.";
  }
}

async function uploadEnrollVoiceFile(event) {
  const file = event.target.files?.[0];
  event.target.value = "";
  if (!file) return;
  if (!currentEnrollSessionId || !currentEnrollFaceLocked) {
    showToast("Validate & lock face capture first.", "warning");
    return;
  }
  await sendVoiceSampleBlob(file, file.name);
}

async function sendVoiceSampleBlob(blob, filename) {
  const feedbackEl = document.getElementById("enrollVoiceFeedback");
  const fd = new FormData();
  fd.append("audio", blob, filename);
  try {
    const res = await fetch(`/api/admin/enrollment/${currentEnrollSessionId}/voice`, {
      method: "POST",
      body: fd,
    });
    const data = await res.json();
    if (!data.success) {
      const vp = data.voice_pipeline;
      const probNote = (vp && typeof vp.bona_fide_prob === "number")
        ? ` [bona_fide=${vp.bona_fide_prob.toFixed(3)}, spoof=${vp.spoof_prob.toFixed(3)}]`
        : "";
      const tip = data.code === "SPOOF_DETECTED"
        ? " — Tip: switch Microphone to 'Microphone (Realtek(R) Audio)' instead of Bluetooth Hands-Free, speak close to the mic in a quiet room."
        : "";
      feedbackEl.textContent = `Sample rejected: ${data.message || data.code}${probNote}${tip}`;
      showToast(`${data.message || "Voice sample rejected"}${probNote}`, "error");
      return;
    }
    currentEnrollVoiceCount = data.voice_samples;
    document.getElementById("voiceSampleCountBadge").textContent = `${currentEnrollVoiceCount} / ${TARGET_VOICE_SAMPLES}`;
    document.getElementById("sumVoiceSamples").textContent = `${currentEnrollVoiceCount} / ${TARGET_VOICE_SAMPLES}`;
    const vp = data.voice_pipeline;
    const liveLabel = vp?.voice_liveness_passed
      ? `Passed (${(vp.bona_fide_prob * 100).toFixed(1)}%)`
      : (vp?.aasist_prediction === "spoof"
        ? `Spoof logged (eval mode, bona=${vp.bona_fide_prob.toFixed(3)})`
        : "Pending");
    document.getElementById("sumVoiceLive").textContent = liveLabel;
    feedbackEl.textContent = `Accepted voice sample ${currentEnrollVoiceCount}/${TARGET_VOICE_SAMPLES} • AASIST: ${liveLabel}`;

    if (currentEnrollVoiceCount >= TARGET_VOICE_SAMPLES) {
      document.getElementById("enrollSubmitBtn").disabled = false;
      setWizardStep(4);
      showToast("All 3 voice samples validated! Ready to complete registration.", "success");
    }
  } catch (err) {
    feedbackEl.textContent = "Server error uploading voice sample.";
    showToast("Error submitting voice sample", "error");
  }
}

async function completeEnrollment(allowFaceOnly = false) {
  if (!currentEnrollSessionId) return;
  const submitBtn = document.getElementById("enrollSubmitBtn");
  submitBtn.disabled = true;
  const branchId = document.getElementById("enrollBranchId")?.value || null;
  try {
    const res = await fetch(`/api/admin/enrollment/${currentEnrollSessionId}/complete`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ allow_face_only: allowFaceOnly, branch_id: branchId }),
    });
    const data = await res.json();
    if (data.success) {
      setWizardStep(5);
      const bNote = data.branch_sync?.synced ? ` · Synced to ${data.branch_sync.branch_name}` : "";
      showToast((data.message || "Saved!") + bNote, "success");
      currentEnrollSessionId = null;
      refreshStats();
      loadUsersList();
      setTimeout(() => resetEnrollmentWizard(), 1500);
    } else {
      showToast(data.message || "Could not complete registration", "error");
      submitBtn.disabled = false;
    }
  } catch (err) {
    showToast("Error completing registration", "error");
    submitBtn.disabled = false;
  }
}

function handleEnrollSubmit(e) {
  e.preventDefault();
  completeEnrollment(false);
}

async function applyBoundBranchFromQuery() {
  const wanted = new URLSearchParams(window.location.search).get("branch") || "";
  if (!wanted) return;
  try {
    const res = await fetch("/api/branches");
    const d = await res.json();
    const match = (d.branches || []).find((b) => b.client_id === wanted);
    const label = match ? `Location: ${match.branch_name}` : `Location: ${wanted}`;
    ["enrollBranchId", "vvBranchId"].forEach((id) => {
      const el = document.getElementById(id);
      if (el) el.value = wanted;
    });
    ["enrollBranchTag", "vvBranchTag"].forEach((id) => {
      const tag = document.getElementById(id);
      if (tag) { tag.textContent = label; tag.style.display = "inline-flex"; }
    });
    switchTab("tab-enroll");
  } catch (_) {}
}
document.addEventListener("DOMContentLoaded", () => {
  applyBoundBranchFromQuery();
});

// -----------------------------------------------------------------------------
// Staff Directory (with Biometric Readiness & Re-enroll)
// -----------------------------------------------------------------------------
let cachedUsers = [];

async function loadUsersList() {
  const tbody = document.getElementById("usersTableBody");
  if (!tbody) return;
  try {
    const res = await fetch("/api/admin/users");
    const data = await res.json();
    if (!data.success) return;
    cachedUsers = data.users || [];
    renderUsersTable(cachedUsers);
  } catch (err) {
    console.error("Error loading users:", err);
  }
}

function statusBadge(status) {
  const s = (status || "PENDING").toUpperCase();
  if (s === "READY" || s === "ACTIVE") return `<span class="badge badge-present">${s}</span>`;
  if (s === "PARTIAL" || s === "FACE_CAPTURED") return `<span class="badge badge-late">${s}</span>`;
  return `<span class="badge" style="background:#e2e8f0;color:#475569;">${s}</span>`;
}

function renderUsersTable(users) {
  const tbody = document.getElementById("usersTableBody");
  if (!tbody) return;
  if (users.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; padding: 32px; color: var(--text-muted);">No users found.</td></tr>`;
    return;
  }
  tbody.innerHTML = users.map((u) => {
    const flReady = u.biometrics?.federated_input_ready;
    return `
      <tr>
        <td>
          <div class="user-avatar-cell">
            <img src="${u.avatar_path || 'https://images.unsplash.com/photo-1535713875002-d1d0cf377fde?w=100'}" class="avatar-img" alt="Avatar" onerror="this.onerror=null; this.src='https://images.unsplash.com/photo-1535713875002-d1d0cf377fde?w=100';">
            <div>
              <div style="font-weight: 700; color: var(--text-main);">${u.name}</div>
              <div style="font-size: 0.78rem; color: var(--text-muted);">${u.email || u.enrollment_status || ''}</div>
            </div>
          </div>
        </td>
        <td><span style="font-family: var(--font-mono); color: var(--primary); font-weight:600;">${u.employee_id}</span></td>
        <td>${u.department}</td>
        <td>${statusBadge(u.face_status || (u.sample_count > 0 ? "READY" : "PENDING"))}</td>
        <td>${statusBadge(u.voice_status || "PENDING")}</td>
        <td>${flReady ? '<span class="badge badge-present">FL READY</span>' : '<span class="badge badge-late">BASE ONLY</span>'}</td>
        <td style="display:flex; gap:6px;">
          <button class="btn btn-secondary" style="padding: 6px 10px;" onclick="startReenroll('${u.employee_id}')" title="Re-enroll Biometrics">
            <i data-lucide="refresh-cw" style="width: 14px;"></i>
          </button>
          <button class="btn btn-secondary" style="padding: 6px 10px; color: var(--danger);" onclick="deleteUserPrompt('${u.employee_id}', '${u.name.replace(/'/g, "\\'")}')" title="Delete Profile">
            <i data-lucide="trash-2" style="width: 14px;"></i>
          </button>
        </td>
      </tr>
    `;
  }).join("");
  lucide.createIcons();
}

function filterUsersList() {
  const query = (document.getElementById("userSearchInput")?.value || "").toLowerCase().trim();
  if (!query) { renderUsersTable(cachedUsers); return; }
  renderUsersTable(cachedUsers.filter((u) =>
    (u.name || "").toLowerCase().includes(query) ||
    (u.employee_id || "").toLowerCase().includes(query) ||
    (u.department || "").toLowerCase().includes(query)
  ));
}

function startReenroll(empId) {
  const u = cachedUsers.find((x) => x.employee_id === empId);
  if (!u) return;
  switchTab("tab-enroll");
  enrollAllowReenroll = true;
  document.getElementById("enrollEmpId").value = u.employee_id;
  document.getElementById("enrollName").value = u.name;
  document.getElementById("enrollDept").value = u.department;
  document.getElementById("enrollEmail").value = u.email || "";
  document.getElementById("enrollPhone").value = u.phone || "";
  document.getElementById("enrollDesignation").value = u.designation || "";
  showToast(`Re-enrollment mode enabled for ${u.name} (${u.employee_id})`, "info");
}

async function deleteUserPrompt(empId, name) {
  if (!confirm(`Remove '${name}' (${empId}) and all stored biometric templates?`)) return;
  try {
    const res = await fetch(`/api/admin/users/${encodeURIComponent(empId)}`, { method: "DELETE" });
    const data = await res.json();
    if (data.success) {
      showToast(data.message, "success");
      loadUsersList();
      refreshStats();
    } else {
      showToast(data.message || "Failed to delete user", "error");
    }
  } catch (err) {
    showToast("Server error deleting user", "error");
  }
}

// -----------------------------------------------------------------------------
// Attendance Audit & Overview Feed
// -----------------------------------------------------------------------------
let cachedAttendanceLogs = [];

async function loadAttendanceLogs() {
  const tbody = document.getElementById("attendanceTableBody");
  if (!tbody) return;
  try {
    const res = await fetch("/api/admin/attendance");
    const data = await res.json();
    if (!data.success) return;
    cachedAttendanceLogs = data.logs || [];
    renderAttendanceTable(cachedAttendanceLogs);
  } catch (err) {
    console.error("Error loading logs:", err);
  }
}

function renderAttendanceTable(logs) {
  const tbody = document.getElementById("attendanceTableBody");
  if (!tbody) return;
  if (logs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center; padding: 32px; color: var(--text-muted);">No attendance records found.</td></tr>`;
    return;
  }
  tbody.innerHTML = logs.map((log) => {
    const fused = log.fused_score != null ? ` • Fused: ${(log.fused_score).toFixed(3)}` : "";
    const voice = log.voice_similarity != null ? ` • Voice: ${(log.voice_similarity).toFixed(3)}` : "";
    return `
      <tr>
        <td>
          <div style="font-weight: 700; color: var(--text-main);">${log.user_name}</div>
          <div style="font-size: 0.78rem; font-family: var(--font-mono); color: var(--text-dim);">${log.employee_id}</div>
        </td>
        <td>${log.department}</td>
        <td>
          <div style="font-family: var(--font-mono); font-size: 0.84rem;">${log.date_str}</div>
          <div style="font-weight: 600; color: var(--cyan); font-family: var(--font-mono); font-size: 0.8rem;">${log.time_str}</div>
        </td>
        <td><span class="badge ${log.status === 'Present' ? 'badge-present' : 'badge-late'}">${log.status}</span></td>
        <td><span class="badge badge-active" style="font-size:0.7rem;">${log.auth_mode || 'LEGACY_FACE'}</span></td>
        <td>
          <span style="font-size: 0.82rem; color: #059669; font-weight: 700;">Face: ${Number(log.similarity_score).toFixed(3)}${voice}${fused}</span>
          <div style="font-size: 0.72rem; color: var(--text-dim);">Face PAD: ${(log.anti_spoof_score * 100).toFixed(0)}%${log.model_version ? ' • ' + log.model_version : ''}</div>
        </td>
        <td style="font-size: 0.82rem; color: var(--text-muted);">${log.device_name}</td>
      </tr>
    `;
  }).join("");
}

function filterAttendanceLogs() {
  const query = (document.getElementById("attendanceSearchInput")?.value || "").toLowerCase().trim();
  if (!query) { renderAttendanceTable(cachedAttendanceLogs); return; }
  renderAttendanceTable(cachedAttendanceLogs.filter((log) =>
    (log.user_name || "").toLowerCase().includes(query) ||
    (log.employee_id || "").toLowerCase().includes(query) ||
    (log.department || "").toLowerCase().includes(query)
  ));
}

async function loadRecentOverviewLogs() {
  const tbody = document.getElementById("overviewRecentLogs");
  if (!tbody) return;
  try {
    const res = await fetch("/api/admin/attendance?limit=6");
    const data = await res.json();
    if (!data.success) return;
    const logs = data.logs || [];
    if (logs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" style="text-align:center; padding: 24px; color: var(--text-muted);">No attendance verifications logged today yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = logs.slice(0, 6).map((log) => `
      <tr>
        <td>
          <div style="font-weight: 700; color: var(--text-main); font-size: 0.9rem;">${log.user_name}</div>
          <div style="font-size: 0.75rem; font-family: var(--font-mono); color: var(--text-dim);">${log.employee_id} • ${log.department}</div>
        </td>
        <td><span style="font-weight: 600; color: var(--cyan); font-family: var(--font-mono); font-size: 0.85rem;">${log.time_str}</span></td>
        <td><span class="badge ${log.status === 'Present' ? 'badge-present' : 'badge-late'}" style="font-size: 0.72rem; padding: 3px 8px;">${log.status}</span></td>
        <td style="font-size: 0.8rem; color: #059669; font-weight: 700;">${log.auth_mode || 'LEGACY_FACE'} (${Number(log.similarity_score).toFixed(2)})</td>
      </tr>
    `).join("");
  } catch (err) {}
}

// -----------------------------------------------------------------------------
// Models, Federated Readiness & Performance Monitoring
// -----------------------------------------------------------------------------
async function loadModelsAndPerf() {
  try {
    const [mRes, pRes, hRes] = await Promise.all([
      fetch("/api/admin/models/status"),
      fetch("/api/admin/performance"),
      fetch("/api/admin/authentication-history?limit=25"),
    ]);
    const mData = await mRes.json();
    const pData = await pRes.json();
    const hData = await hRes.json();

    const listEl = document.getElementById("modelsReadinessList");
    if (mData.success && listEl) {
      const preload = mData.preload || {};
      const isPreloading = preload.state === "loading";
      const preloadBanner = isPreloading
        ? `<div style="padding:8px 12px;border-radius:10px;background:#e0f2fe;color:#0369a1;font-size:0.8rem;font-weight:700;">Auto-loading models at startup: ${preload.current || 'Starting'}...</div>`
        : "";
      const row = (label, obj) => {
        const loaded = Boolean(obj?.available);
        const err = (obj?.error || "").trim();
        const isNotLoadedOnly = !loaded && (!err || /not loaded/i.test(err));
        const isMissing = !loaded && obj?.weight_file_found === false;
        const badgeClass = loaded
          ? "badge-present"
          : (isMissing ? "badge-spoof" : (isPreloading && isNotLoadedOnly ? "badge-late" : (isNotLoadedOnly ? "badge-active" : "badge-spoof")));
        const badgeText = loaded
          ? "LOADED"
          : (isMissing ? "MISSING" : (isPreloading && isNotLoadedOnly ? "LOADING..." : (isNotLoadedOnly ? "STANDBY" : "ERROR")));
        const detail = !loaded && err && !isPreloading
          ? `<div style="font-size:0.72rem;color:${isNotLoadedOnly ? 'var(--text-dim)' : 'var(--danger)'};margin-top:2px;">${err}</div>`
          : "";
        return `
        <div class="telemetry-item" style="align-items:flex-start;">
          <div>
            <span class="telemetry-label">${label}</span>
            ${detail}
          </div>
          <span class="badge ${badgeClass}">${badgeText}</span>
        </div>`;
      };
      listEl.innerHTML = [
        preloadBanner,
        row("Face Detection & Match", mData.face_detector),
        row("Face Fake Protection", mData.face_pad),
        row("Face Sync Copy", mData.facenet_provider),
        row("Voice Fake Protection", mData.voice_pipeline?.antispoof || mData.voice_pipeline?.aasist),
        row("Background Noise Cleanup", mData.voice_pipeline?.deepfilternet),
        row("Speech Detection", mData.voice_pipeline?.silero_vad),
        row("Voice Match", mData.voice_pipeline?.ecapa),
      ].join("");

      if (window._modelsPollTimer) {
        clearTimeout(window._modelsPollTimer);
        window._modelsPollTimer = null;
      }
      if (isPreloading) {
        window._modelsPollTimer = setTimeout(() => {
          const pane = document.getElementById("tab-settings");
          if (pane && pane.classList.contains("active")) loadModelsAndPerf();
        }, 3000);
      }
    }

    const flBox = document.getElementById("flModelStatusBox");
    const sel = document.getElementById("incomingModelSelect");
    if (mData.success && flBox) {
      const fm = mData.federated_model;
      const active = fm.active_model;
      flBox.innerHTML = `
        <div><strong>State:</strong> ${fm.state}</div>
        <div><strong>Active Version:</strong> ${active ? active.model_version : 'None installed'}</div>
        <div><strong>Bundle Type:</strong> ${active ? active.bundle_type : '—'}</div>
        <div><strong>Fusion Weights:</strong> ${active ? `Face ${active.fusion_weights.face} / Voice ${active.fusion_weights.voice}` : '—'}</div>
        <div><strong>Previous Rollback:</strong> ${fm.previous_models?.length ? fm.previous_models.join(', ') : 'None'}</div>
        ${fm.error ? `<div style="color: var(--danger);">${fm.error}</div>` : ''}
      `;
      if (sel) {
        const files = fm.incoming_models || [];
        sel.innerHTML = files.length
          ? files.map((f) => `<option value="${f}">${f}</option>`).join("")
          : `<option value="">No .pt files in models/federated/incoming/</option>`;
      }
    }

    const perfBox = document.getElementById("perfTelemetryBox");
    if (pData.success && perfBox) {
      const mem = pData.memory || {};
      const latRows = Object.entries(pData.latencies || {})
        .map(([k, v]) => `<tr><td>${k}</td><td>${v.count}</td><td>${v.mean_ms} ms</td><td>${v.p50_ms} ms</td><td>${v.p95_ms} ms</td></tr>`)
        .join("") || `<tr><td colspan="5" style="text-align:center;color:var(--text-dim);">No inference timings recorded yet.</td></tr>`;
      perfBox.innerHTML = `
        <div style="display:flex;gap:24px;flex-wrap:wrap;margin-bottom:12px;">
          <div><strong>Uptime:</strong> ${pData.uptime_sec}s</div>
          <div><strong>RSS RAM:</strong> ${mem.rss_mb ?? 'N/A'} MB</div>
          <div><strong>Peak RAM:</strong> ${mem.peak_rss_mb ?? 'N/A'} MB</div>
        </div>
        <div class="table-responsive"><table class="admin-table"><thead><tr><th>Stage</th><th>Count</th><th>Mean</th><th>p50</th><th>p95</th></tr></thead><tbody>${latRows}</tbody></table></div>
      `;
    }

    const hBody = document.getElementById("authHistoryTableBody");
    if (hData.success && hBody) {
      const rows = hData.sessions || [];
      hBody.innerHTML = rows.length
        ? rows.map((s) => `
          <tr>
            <td style="font-family:var(--font-mono);font-size:0.78rem;">${s.session_id.slice(0, 14)}…</td>
            <td>${s.candidate_name || '—'} <span style="color:var(--text-dim);font-size:0.75rem;">${s.candidate_employee_id || ''}</span></td>
            <td><span class="badge badge-active" style="font-size:0.7rem;">${s.auth_mode}</span></td>
            <td>${s.final_decision || s.state} ${s.failure_reason ? `<div style="font-size:0.72rem;color:var(--danger);">${s.failure_reason}</div>` : ''}</td>
            <td style="font-family:var(--font-mono);font-size:0.78rem;">F:${s.projected_face_similarity ?? s.native_face_similarity ?? '—'} / V:${s.projected_voice_similarity ?? s.native_voice_similarity ?? '—'} / U:${s.fused_score ?? '—'}</td>
            <td style="font-size:0.76rem;color:var(--text-dim);">${s.created_at}</td>
          </tr>`).join("")
        : `<tr><td colspan="6" style="text-align:center;color:var(--text-dim);padding:20px;">No authentication sessions yet.</td></tr>`;
    }
  } catch (err) {
    console.error("Failed loading models/perf:", err);
  }
}

async function loadAllModels() {
  const btn = document.getElementById("loadAllModelsBtn");
  const prevText = btn ? btn.textContent : "Load All Models";
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Loading...";
  }
  showToast("Loading all face and voice models into memory (takes ~15–45s on CPU)...", "info");
  try {
    const res = await fetch("/api/admin/models/load-all", { method: "POST" });
    const data = await res.json();
    if (!res.ok || !data.success) {
      showToast(data.message || "Failed to load models.", "error");
    } else {
      const checks = [
        data.face_detector?.available,
        data.face_pad?.available,
        data.facenet_provider?.available,
        data.voice_pipeline?.aasist?.available,
        data.voice_pipeline?.deepfilternet?.available,
        data.voice_pipeline?.silero_vad?.available,
        data.voice_pipeline?.ecapa?.available,
      ];
      const loadedCount = checks.filter(Boolean).length;
      showToast(`Loaded ${loadedCount}/${checks.length} local biometric models.`, loadedCount === checks.length ? "success" : "warning");
    }
    await loadModelsAndPerf();
  } catch (err) {
    showToast("Error loading models: " + err.message, "error");
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = prevText;
    }
  }
}

async function validateIncomingModel() {
  const filename = document.getElementById("incomingModelSelect")?.value;
  if (!filename) return showToast("Place a .pt model package inside models/federated/incoming/ first.", "warning");
  const res = await fetch("/api/admin/models/validate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename }),
  });
  const data = await res.json();
  showToast(data.valid ? `Compatible model validated: ${data.contract.model_version}` : (data.error || "Incompatible model"), data.valid ? "success" : "error");
}

async function activateIncomingModel() {
  const filename = document.getElementById("incomingModelSelect")?.value;
  if (!filename) return showToast("No incoming model selected.", "warning");
  const res = await fetch("/api/admin/models/activate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ filename }),
  });
  const data = await res.json();
  showToast(data.success ? `Activated ${data.contract.model_version}` : (data.message || "Activation failed"), data.success ? "success" : "error");
  loadModelsAndPerf();
}

async function rollbackModel() {
  const res = await fetch("/api/admin/models/rollback", { method: "POST" });
  const data = await res.json();
  showToast(data.success ? `Rolled back to ${data.model_version}` : (data.message || "Rollback failed"), data.success ? "success" : "error");
  loadModelsAndPerf();
}

// -----------------------------------------------------------------------------
// Stats & Settings
// -----------------------------------------------------------------------------
async function refreshStats() {
  try {
    const res = await fetch("/api/admin/stats");
    const data = await res.json();
    if (data.success) {
      const s = data.stats;
      document.getElementById("statTotalUsers").textContent = s.total_users;
      document.getElementById("statTodayPresent").textContent = s.today_present;
      document.getElementById("statTodayLate").textContent = s.today_late;
      document.getElementById("statAttendanceRate").textContent = s.attendance_rate;
      const sum = document.getElementById("statBioSummary");
      if (sum) sum.textContent = `Voice: ${s.voice_enrolled_users || 0} • FL Ready: ${s.federated_ready_users || 0}`;
    }
  } catch (e) {}
}

async function handleSettingsSubmit(e) {
  e.preventDefault();
  const payload = {
    match_thresh: document.getElementById("cfgMatchThresh").value,
    margin: document.getElementById("cfgMargin").value,
    live_score_thresh: document.getElementById("cfgLiveScoreThresh").value,
    cooldown_minutes: document.getElementById("cfgCooldown").value,
    late_cutoff_time: document.getElementById("cfgLateTime").value,
    app_mode: document.getElementById("cfgAppMode").value,
    decision_policy: document.getElementById("cfgDecisionPolicy").value,
    native_voice_thresh: document.getElementById("cfgNativeVoiceThresh").value,
    production_admission_enabled: document.getElementById("cfgProdAdmission").value,
    aasist_enforced: document.getElementById("cfgAasistEnforced").value,
    kiosk_aasist_enforced: document.getElementById("cfgKioskAasistEnforced").value,
  };
  try {
    const res = await fetch("/api/admin/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (data.success) showToast("Configuration & Policy saved successfully!", "success");
    else showToast(data.message || "Failed to save settings", "error");
  } catch (err) {
    showToast("Failed to save settings", "error");
  }
}

// -----------------------------------------------------------------------------
// Voice Verification Test Lab (Explicit AASIST ON / OFF Toggle)
// -----------------------------------------------------------------------------
let vvRecorder = null;
let vvIsRecording = false;
let vvAudioBlob = null;
let vvAudioName = "voice_verify.wav";
let vvAudioSource = "Live Mic";
let vvAudioPreviewUrl = null;
let vvAasistEnabled = true;
let vvHistory = [];
let vvEmployeesCache = [];

function escHtml(v) {
  return String(v ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function getVoiceSampleCount(emp) {
  const encoders = emp?.biometrics?.encoders || [];
  const row = encoders.find((e) => e.modality === "voice" && e.encoder_name === "speechbrain_spkrec_ecapa_voxceleb");
  return row ? Number(row.sample_count || 0) : 0;
}

function toggleVoiceLabNewEmployee(forceShow) {
  const box = document.getElementById("vvNewEmployeeBox");
  if (!box) return;
  const show = typeof forceShow === "boolean" ? forceShow : (box.style.display === "none");
  box.style.display = show ? "block" : "none";
}

function updateVoiceVerifyEmployeeStatus() {
  const sel = document.getElementById("vvEmployeeSelect");
  const el = document.getElementById("vvEmployeeStatus");
  if (!sel || !el) return;
  const emp = vvEmployeesCache.find((u) => u.employee_id === sel.value);
  if (!emp) {
    el.textContent = vvEmployeesCache.length
      ? "Select an employee to view voice template count."
      : "No employees found — fill Employee ID and Full Name below to create one while registering voice.";
    return;
  }
  const cnt = getVoiceSampleCount(emp);
  const vs = emp.voice_status || (cnt >= 3 ? "READY" : (cnt > 0 ? "PARTIAL" : "PENDING"));
  el.innerHTML = `Voice templates: <strong>${cnt}/3</strong> (${escHtml(vs)}) • Face: <strong>${escHtml(emp.face_status || "PENDING")}</strong> • Status: <strong>${escHtml(emp.enrollment_status || "PENDING")}</strong>`;
}

function initVoiceVerifyTab() {
  populateVoiceVerifyEmployees();
  populateVoiceVerifyMics(false);
  updateVoiceVerifyAasistUI();
}

async function populateVoiceVerifyEmployees(selectEmpId) {
  const sel = document.getElementById("vvEmployeeSelect");
  if (!sel) return;
  const prev = selectEmpId || sel.value;
  try {
    const res = await fetch("/api/admin/users");
    const data = await res.json();
    if (!data.success) return;
    const users = data.users || [];
    vvEmployeesCache = users;
    if (!users.length) {
      sel.innerHTML = `<option value="">No employees registered yet</option>`;
      toggleVoiceLabNewEmployee(true);
      updateVoiceVerifyEmployeeStatus();
      return;
    }
    sel.innerHTML = users.map((u) => {
      const cnt = getVoiceSampleCount(u);
      const tag = cnt > 0 ? `Voice ${cnt}/3` : "No Voice Template";
      return `<option value="${escHtml(u.employee_id)}">${escHtml(u.name)} (${escHtml(u.employee_id)}) — ${tag}</option>`;
    }).join("");
    if (prev && users.some((u) => u.employee_id === prev)) sel.value = prev;
    updateVoiceVerifyEmployeeStatus();
  } catch (err) {
    sel.innerHTML = `<option value="">Error loading employees</option>`;
  }
}

async function populateVoiceVerifyMics(requestPerm) {
  const sel = document.getElementById("vvMicSelect");
  if (!sel) return;
  const prev = sel.value;
  try {
    if (requestPerm && navigator.mediaDevices?.getUserMedia) {
      const s = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
      s.getTracks().forEach((t) => t.stop());
    }
    const devs = await window.BiFedAudioRecorder.listInputDevices();
    if (!devs.length) {
      sel.innerHTML = `<option value="">Default Microphone</option>`;
      return;
    }
    sel.innerHTML = `<option value="">System Default Microphone</option>` +
      devs.map((d, idx) => `<option value="${escHtml(d.deviceId)}">${escHtml(d.label || `Microphone ${idx + 1}`)}</option>`).join("");
    if (prev && devs.some((d) => d.deviceId === prev)) sel.value = prev;
  } catch (err) {
    showToast("Could not enumerate microphones: " + err.message, "warning");
  }
}

function setVoiceVerifyAasist(enabled) {
  vvAasistEnabled = Boolean(enabled);
  updateVoiceVerifyAasistUI();
}

function updateVoiceVerifyAasistUI() {
  const onBtn = document.getElementById("vvAasistOnBtn");
  const offBtn = document.getElementById("vvAasistOffBtn");
  const hint = document.getElementById("vvAasistHint");
  const logWrap = document.getElementById("vvLogOnlyWrap");
  const logOnly = Boolean(document.getElementById("vvAasistLogOnly")?.checked);

  if (onBtn && offBtn) {
    onBtn.className = vvAasistEnabled ? "btn btn-primary" : "btn btn-secondary";
    offBtn.className = vvAasistEnabled ? "btn btn-secondary" : "btn btn-primary";
    onBtn.style.background = "";
    offBtn.style.background = "";
  }
  if (logWrap) logWrap.style.display = vvAasistEnabled ? "none" : "flex";
  if (hint) {
    if (vvAasistEnabled) {
      hint.textContent = "ON — Blocks recorded or fake voices.";
      hint.style.color = "var(--text-muted)";
    } else if (logOnly) {
      hint.textContent = "OFF — Shows authenticity score without blocking.";
      hint.style.color = "var(--text-muted)";
    } else {
      hint.textContent = "OFF — Skips fake voice protection and tests match only.";
      hint.style.color = "var(--text-muted)";
    }
  }
}

async function startVoiceVerifyRec() {
  if (vvIsRecording) return;
  const micId = document.getElementById("vvMicSelect")?.value || null;
  const statusEl = document.getElementById("vvRecStatus");
  const levelBar = document.getElementById("vvLevelBar");
  const canvas = document.getElementById("vvWaveformCanvas");
  const startBtn = document.getElementById("vvStartRecBtn");
  const stopBtn = document.getElementById("vvStopRecBtn");

  vvRecorder = new window.BiFedAudioRecorder({
    targetSampleRate: 16000,
    deviceId: micId,
    waveformCanvas: canvas,
    onLevel: (lvl) => {
      if (levelBar) levelBar.style.width = `${Math.round(lvl * 100)}%`;
    },
    onDuration: (sec) => {
      if (statusEl) statusEl.textContent = `REC ${sec.toFixed(1)}s`;
    },
  });

  try {
    await vvRecorder.start();
    vvIsRecording = true;
    if (startBtn) startBtn.disabled = true;
    if (stopBtn) stopBtn.disabled = false;
    if (statusEl) statusEl.textContent = "REC 0.0s";
    populateVoiceVerifyMics(false);
  } catch (err) {
    showToast("Microphone error: " + (err.message || err), "error");
    if (vvRecorder) { vvRecorder.cleanup(); vvRecorder = null; }
  }
}

async function stopVoiceVerifyRec() {
  if (!vvIsRecording || !vvRecorder) return;
  vvIsRecording = false;
  const startBtn = document.getElementById("vvStartRecBtn");
  const stopBtn = document.getElementById("vvStopRecBtn");
  const statusEl = document.getElementById("vvRecStatus");
  if (startBtn) startBtn.disabled = false;
  if (stopBtn) stopBtn.disabled = true;

  const rec = await vvRecorder.stop();
  vvRecorder = null;
  if (!rec || !rec.blob) {
    if (statusEl) statusEl.textContent = "No audio";
    return showToast("No audio captured. Please try again.", "warning");
  }
  setVoiceVerifySample(
    rec.blob,
    "voice_verify.wav",
    rec.trackLabel || "Live Mic",
    `Recorded ${rec.durationSec.toFixed(2)}s @ ${rec.sampleRate} Hz | peak=${rec.peak.toFixed(3)} rms=${rec.rms.toFixed(4)} (${rec.trackLabel || "Default"})`
  );
  if (statusEl) statusEl.textContent = `Ready ${rec.durationSec.toFixed(1)}s`;
}

function handleVoiceVerifyFile(input) {
  const file = input?.files?.[0];
  if (!file) return;
  setVoiceVerifySample(
    file,
    file.name,
    `File: ${file.name}`,
    `Uploaded file: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`
  );
  const statusEl = document.getElementById("vvRecStatus");
  if (statusEl) statusEl.textContent = "File ready";
}

function setVoiceVerifySample(blob, filename, sourceLabel, metaText) {
  vvAudioBlob = blob;
  vvAudioName = filename;
  vvAudioSource = sourceLabel;
  if (vvAudioPreviewUrl) URL.revokeObjectURL(vvAudioPreviewUrl);
  vvAudioPreviewUrl = URL.createObjectURL(blob);
  const audioEl = document.getElementById("vvAudioPreview");
  if (audioEl) {
    audioEl.src = vvAudioPreviewUrl;
    audioEl.style.display = "block";
  }
  const metaEl = document.getElementById("vvAudioMeta");
  if (metaEl) metaEl.textContent = metaText;
  const verifyBtn = document.getElementById("vvVerifyBtn");
  const enrollBtn = document.getElementById("vvEnrollBtn");
  if (verifyBtn) verifyBtn.disabled = false;
  if (enrollBtn) enrollBtn.disabled = false;
}

function clearVoiceVerifySample() {
  if (vvRecorder) { vvRecorder.cleanup(); vvRecorder = null; }
  vvIsRecording = false;
  vvAudioBlob = null;
  if (vvAudioPreviewUrl) { URL.revokeObjectURL(vvAudioPreviewUrl); vvAudioPreviewUrl = null; }
  const audioEl = document.getElementById("vvAudioPreview");
  if (audioEl) { audioEl.src = ""; audioEl.style.display = "none"; }
  const metaEl = document.getElementById("vvAudioMeta");
  if (metaEl) metaEl.textContent = "No audio sample ready yet.";
  const fileIn = document.getElementById("vvAudioFileInput");
  if (fileIn) fileIn.value = "";
  const statusEl = document.getElementById("vvRecStatus");
  if (statusEl) statusEl.textContent = "Idle";
  const verifyBtn = document.getElementById("vvVerifyBtn");
  const enrollBtn = document.getElementById("vvEnrollBtn");
  if (verifyBtn) verifyBtn.disabled = true;
  if (enrollBtn) enrollBtn.disabled = true;
  const startBtn = document.getElementById("vvStartRecBtn");
  const stopBtn = document.getElementById("vvStopRecBtn");
  if (startBtn) startBtn.disabled = false;
  if (stopBtn) stopBtn.disabled = true;
}

async function runVoiceEnrollDirect() {
  const newBox = document.getElementById("vvNewEmployeeBox");
  const creatingMode = newBox && newBox.style.display !== "none" && Boolean(document.getElementById("vvNewEmpId")?.value.trim());
  const empId = creatingMode
    ? document.getElementById("vvNewEmpId").value.trim()
    : document.getElementById("vvEmployeeSelect")?.value;
  const fullName = creatingMode ? (document.getElementById("vvNewEmpName")?.value.trim() || "") : "";
  const dept = creatingMode ? (document.getElementById("vvNewEmpDept")?.value.trim() || "General") : "General";

  if (!empId) {
    toggleVoiceLabNewEmployee(true);
    return showToast("Select an employee or enter a new Employee ID & Name below.", "warning");
  }
  if (creatingMode && !fullName) {
    return showToast("Enter Full Name for the new employee.", "warning");
  }
  if (!vvAudioBlob) return showToast("Record or upload an audio sample first.", "warning");

  const logOnly = Boolean(document.getElementById("vvAasistLogOnly")?.checked);
  const replaceExisting = Boolean(document.getElementById("vvReplaceExisting")?.checked);
  const enrollBtn = document.getElementById("vvEnrollBtn");
  const verifyBtn = document.getElementById("vvVerifyBtn");
  const out = document.getElementById("vvResultContainer");
  if (enrollBtn) { enrollBtn.disabled = true; enrollBtn.textContent = "Saving..."; }
  if (verifyBtn) verifyBtn.disabled = true;
  if (out) out.innerHTML = `<div style="padding:18px;color:var(--text-muted);font-weight:500;">Saving voice clip…</div>`;

  try {
    const fd = new FormData();
    fd.append("employee_id", empId);
    if (fullName) fd.append("full_name", fullName);
    fd.append("department", dept);
    fd.append("aasist_enabled", vvAasistEnabled ? "true" : "false");
    fd.append("aasist_log_only", logOnly ? "true" : "false");
    fd.append("replace_existing", replaceExisting ? "true" : "false");
    const vvBranch = document.getElementById("vvBranchId")?.value || "";
    if (vvBranch) fd.append("branch_id", vvBranch);
    fd.append("audio", vvAudioBlob, vvAudioName);

    const res = await fetch("/api/admin/voice/enroll-direct", { method: "POST", body: fd });
    const text = await res.text();
    let data;
    try { data = JSON.parse(text); } catch (_) { throw new Error(`Server returned HTTP ${res.status}: ${text.slice(0, 120)}`); }
    if (!res.ok || !data.success) {
      if (out) out.innerHTML = `<div style="padding:14px;border-radius:6px;background:var(--bg-card-subtle);border:1px solid var(--border-active);color:var(--text-heading);font-weight:600;">${escHtml(data.message || "Could not save voice clip.")}</div>`;
      showToast(data.message || "Voice registration failed", "error");
      return;
    }

    renderVoiceVerifyResult({
      ...data,
      reference_policy: `enroll (${replaceExisting ? "replace" : "append"})`,
    });
    if (data.saved) {
      showToast(data.message || "Voice sample registered!", "success");
      const repBox = document.getElementById("vvReplaceExisting");
      if (repBox) repBox.checked = false;
      if (creatingMode) {
        document.getElementById("vvNewEmpId").value = "";
        document.getElementById("vvNewEmpName").value = "";
        toggleVoiceLabNewEmployee(false);
      }
      await populateVoiceVerifyEmployees(data.employee_id);
      if (typeof loadUsersList === "function") loadUsersList();
    } else {
      showToast(data.message || `Not saved: ${data.final_status}`, "warning");
    }

    vvHistory.unshift({
      time: new Date().toLocaleTimeString(),
      employee: `${data.employee_name} (${data.employee_id})`,
      source: `[ENROLL] ${vvAudioSource}`,
      mode: data.aasist_enabled ? "Protected (ON)" : (data.aasist_skipped ? "Skipped (OFF)" : "Score Only (OFF)"),
      aasist: data.result?.bona_fide_prob != null
        ? `${data.result.aasist_prediction === "bona_fide" || data.result.aasist_prediction === "real" ? "Genuine" : "Blocked"} (${Math.round(Number(data.result.bona_fide_prob) * 100)}%)`
        : "Skipped",
      sim: data.saved ? `Saved ${data.voice_sample_count}/${data.target_voice_samples}` : "Not saved",
      status: data.final_status,
      latency: `${Number(data.result?.total_time_ms || 0).toFixed(0)} ms`,
    });
    renderVoiceVerifyHistory();
  } catch (err) {
    if (out) out.innerHTML = `<div style="padding:14px;border-radius:10px;background:#fee2e2;color:#b91c1c;font-weight:700;">Error: ${escHtml(err.message)}</div>`;
  } finally {
    if (enrollBtn) { enrollBtn.disabled = !vvAudioBlob; enrollBtn.textContent = "Register Voice Sample"; }
    if (verifyBtn) verifyBtn.disabled = !vvAudioBlob;
  }
}

async function runVoiceVerifyTest() {
  const empId = document.getElementById("vvEmployeeSelect")?.value;
  if (!empId) return showToast("Select an employee first.", "warning");
  if (!vvAudioBlob) return showToast("Record or upload an audio sample first.", "warning");

  const logOnly = Boolean(document.getElementById("vvAasistLogOnly")?.checked);
  const btn = document.getElementById("vvVerifyBtn");
  const out = document.getElementById("vvResultContainer");
  if (btn) { btn.disabled = true; btn.textContent = "Verifying..."; }
  if (out) out.innerHTML = `<div style="padding:18px;color:var(--text-muted);font-weight:500;">Checking voice match…</div>`;

  try {
    const fd = new FormData();
    fd.append("employee_id", empId);
    fd.append("aasist_enabled", vvAasistEnabled ? "true" : "false");
    fd.append("aasist_log_only", logOnly ? "true" : "false");
    fd.append("audio", vvAudioBlob, vvAudioName);

    const res = await fetch("/api/admin/voice/verify-test", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok || !data.success) {
      if (out) out.innerHTML = `<div style="padding:14px;border-radius:6px;background:var(--bg-card-subtle);border:1px solid var(--border-active);color:var(--text-heading);font-weight:600;">${escHtml(data.message || "Could not test voice clip.")}</div>`;
      showToast(data.message || "Verification failed", "error");
      return;
    }
    renderVoiceVerifyResult(data);
    vvHistory.unshift({
      time: new Date().toLocaleTimeString(),
      employee: `${data.employee_name} (${data.employee_id})`,
      source: vvAudioSource,
      mode: data.aasist_enabled ? "Protected (ON)" : (data.aasist_skipped ? "Skipped (OFF)" : "Score Only (OFF)"),
      aasist: data.result?.bona_fide_prob != null
        ? `${data.result.aasist_prediction === "bona_fide" || data.result.aasist_prediction === "real" ? "Genuine" : "Blocked"} (${Math.round(Number(data.result.bona_fide_prob) * 100)}%)`
        : "Skipped",
      sim: data.result?.native_similarity != null
        ? `${Number(data.result.native_similarity).toFixed(4)} / ${Number(data.result.native_threshold).toFixed(2)}`
        : "—",
      status: data.final_status,
      latency: `${Number(data.result?.total_time_ms || 0).toFixed(0)} ms`,
    });
    renderVoiceVerifyHistory();
  } catch (err) {
    if (out) out.innerHTML = `<div style="padding:14px;border-radius:10px;background:#fee2e2;color:#b91c1c;font-weight:700;">Error: ${escHtml(err.message)}</div>`;
  } finally {
    if (btn) { btn.disabled = !vvAudioBlob; btn.textContent = "Verify Voice"; }
  }
}

function renderVoiceVerifyResult(data) {
  const out = document.getElementById("vvResultContainer");
  if (!out) return;
  const r = data.result || {};
  const st = data.final_status;
  const statusFriendly = {
    MATCHED: "Matched",
    ENROLLED: "Saved",
    NOT_MATCHED: "No Match",
    VOICE_SPEAKER_MISMATCH: "No Match",
    SPOOF_DETECTED: "Fake / Replay Blocked",
    LOW_VOLUME: "Too Quiet",
    TOO_SHORT: "Too Short",
    INSUFFICIENT_SPEECH: "No Clear Speech",
    EXCESSIVE_NOISE: "Too Noisy",
  }[st] || st;
  const badgeCls = (st === "MATCHED" || st === "ENROLLED")
    ? "badge-present"
    : (st === "SPOOF_DETECTED" || st === "NOT_MATCHED" || st === "VOICE_SPEAKER_MISMATCH" ? "badge-spoof" : "badge-late");
  const modeNote = data.evaluation_only
    ? `<div style="padding:8px 12px;border-radius:6px;background:var(--bg-card-subtle);border:1px dashed var(--border-active);color:var(--text-heading);font-size:0.8rem;font-weight:500;margin-bottom:12px;">Test Mode — Voice fake protection is OFF (${data.aasist_skipped ? "skipped" : "score shown only"}).</div>`
    : `<div style="padding:8px 12px;border-radius:6px;background:var(--bg-card-subtle);border:1px solid var(--border);color:var(--text-heading);font-size:0.8rem;font-weight:500;margin-bottom:12px;">Protected Check — Voice fake protection is ON.</div>`;

  const simPct = r.native_similarity != null ? Math.max(0, Math.min(100, Math.round(r.native_similarity * 100))) : 0;
  const threshPct = r.native_threshold != null ? Math.round(r.native_threshold * 100) : 65;

  const aasistText = r.bona_fide_prob != null
    ? `<strong>${escHtml(r.aasist_prediction === "bona_fide" || r.aasist_prediction === "real" ? "Genuine voice" : "Possible fake / replay")}</strong> (${Math.round(Number(r.bona_fide_prob) * 100)}% genuine)`
    : (data.aasist_skipped ? "Skipped" : "Unavailable");

  out.style.textAlign = "left";
  out.innerHTML = `
    ${modeNote}
    <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:14px;flex-wrap:wrap;">
      <div>
        <div style="font-size:1.05rem;font-weight:700;color:var(--text-heading);">${escHtml(data.employee_name)} <span style="font-size:0.8rem;color:var(--text-dim);font-weight:500;">(${escHtml(data.employee_id)})</span></div>
        <div style="font-size:0.8rem;color:var(--text-muted);">${escHtml(r.user_message || r.message || "")}</div>
      </div>
      <span class="badge ${badgeCls}" style="font-size:0.8rem;padding:5px 12px;">${escHtml(statusFriendly)}</span>
    </div>

    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px;">
      <div style="padding:12px;border-radius:6px;background:var(--bg-surface);border:1px solid var(--border);">
        <div style="font-size:0.75rem;color:var(--text-dim);font-weight:600;margin-bottom:4px;">Voice Match Score</div>
        <div style="font-size:1.25rem;font-weight:700;font-family:var(--font-mono);color:var(--text-heading);">${r.native_similarity != null ? `${Math.round(Number(r.native_similarity) * 100)}%` : "—"}</div>
        <div style="position:relative;height:7px;border-radius:999px;background:var(--border);margin-top:6px;">
          <div style="height:100%;width:${simPct}%;border-radius:999px;background:var(--primary);"></div>
          <div style="position:absolute;top:-3px;bottom:-3px;left:${threshPct}%;width:2px;background:var(--text-heading);" title="Required match level"></div>
        </div>
        <div style="font-size:0.74rem;color:var(--text-dim);margin-top:4px;">Needed: ${Math.round(Number(r.native_threshold || 0.65) * 100)}%</div>
      </div>

      <div style="padding:12px;border-radius:6px;background:var(--bg-surface);border:1px solid var(--border);">
        <div style="font-size:0.75rem;color:var(--text-dim);font-weight:600;margin-bottom:4px;">Authenticity Check</div>
        <div style="font-size:0.86rem;color:var(--text-heading);margin-top:4px;">${aasistText}</div>
        <div style="font-size:0.74rem;color:var(--text-dim);margin-top:8px;">Check passed: <strong>${r.voice_liveness_passed === null ? "Skipped" : (r.voice_liveness_passed ? "Yes" : "No")}</strong> · ${(Number(r.total_time_ms || 0) / 1000).toFixed(1)}s</div>
      </div>
    </div>

    <details class="bi-disclosure">
      <summary style="padding:9px 12px;font-size:0.8rem;">View Step Details</summary>
      <div class="bi-disclosure-body" style="padding:0;">
        <div class="table-responsive">
          <table class="admin-table">
            <thead><tr><th>Step</th><th>Status</th><th>Time</th><th>Note</th></tr></thead>
            <tbody>${(r.stages || []).map((s) => `<tr>
              <td>${s.stage}. ${escHtml(s.name)}</td>
              <td><span class="badge" style="font-size:0.68rem;">${escHtml(s.status)}</span></td>
              <td style="font-family:var(--font-mono);font-size:0.76rem;">${s.time_ms != null ? `${Number(s.time_ms).toFixed(0)} ms` : "—"}</td>
              <td style="font-size:0.75rem;color:var(--text-muted);">${escHtml(s.reason || s.error || "OK")}</td>
            </tr>`).join("")}</tbody>
          </table>
        </div>
      </div>
    </details>`;
}

function renderVoiceVerifyHistory() {
  const body = document.getElementById("vvHistoryBody");
  if (!body) return;
  if (!vvHistory.length) {
    body.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--text-dim);padding:18px;">No test runs yet.</td></tr>`;
    return;
  }
  body.innerHTML = vvHistory.map((h) => `
    <tr>
      <td style="font-family:var(--font-mono);font-size:0.76rem;">${escHtml(h.time)}</td>
      <td style="font-size:0.8rem;">${escHtml(h.employee)}</td>
      <td style="font-size:0.76rem;color:var(--text-muted);">${escHtml(h.source)}</td>
      <td><span class="badge ${h.mode.startsWith("ON") ? "badge-present" : "badge-late"}" style="font-size:0.68rem;">${escHtml(h.mode)}</span></td>
      <td style="font-family:var(--font-mono);font-size:0.74rem;">${escHtml(h.aasist)}</td>
      <td style="font-family:var(--font-mono);font-size:0.78rem;">${escHtml(h.sim)}</td>
      <td><span class="badge ${(h.status === "MATCHED" || h.status === "ENROLLED") ? "badge-present" : (h.status === "SPOOF_DETECTED" || h.status === "NOT_MATCHED" || h.status === "VOICE_SPEAKER_MISMATCH" ? "badge-spoof" : "badge-late")}" style="font-size:0.68rem;">${escHtml(h.status)}</span></td>
      <td style="font-family:var(--font-mono);font-size:0.75rem;">${escHtml(h.latency)}</td>
    </tr>
  `).join("");
}

function clearVoiceVerifyHistory() {
  vvHistory = [];
  renderVoiceVerifyHistory();
}

document.addEventListener("DOMContentLoaded", () => {
  lucide.createIcons();
  refreshStats();
  loadRecentOverviewLogs();
  loadUsersList();
  loadAttendanceLogs();
  const enrollForm = document.getElementById("enrollUserForm");
  if (enrollForm) enrollForm.addEventListener("submit", handleEnrollSubmit);
  const settingsForm = document.getElementById("settingsForm");
  if (settingsForm) settingsForm.addEventListener("submit", handleSettingsSubmit);
});
