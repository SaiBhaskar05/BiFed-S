/**
 * kiosk.js - Unified Continuous Biometric Attendance Kiosk Controller
 * Supports:
 *   - LEGACY_FACE mode (preserves existing face-only verification workflow)
 *   - EVALUATION / FEDERATED_MULTIMODAL modes (face-guided session -> voice capture -> fusion verify)
 *   - Live camera continuity checks during voice capture
 *   - Guaranteed speech synthesis stop before microphone recording
 */
let kioskStream = null;
let isFrameInFlight = false;
let isVerifying = false;
let lastVerifyTimestamp = 0;
let consecutiveFrontalFrames = 0;
let activeAuthSessionId = null;
let voiceRecorder = null;
let continuityTimer = null;

const VERIFY_COOLDOWN_MS = 2200;
const VOICE_CAPTURE_MS = 3600;

function setKioskStep(stage) {
  const order = ["face", "prompt", "verify", "done"];
  const ids = { face: "stepFace", prompt: "stepPrompt", verify: "stepVerify", done: "stepDone" };
  const idx = order.indexOf(stage);
  order.forEach((key, i) => {
    const el = document.getElementById(ids[key]);
    if (!el) return;
    el.classList.toggle("done", i < idx);
    el.classList.toggle("active", i === idx);
  });
}

function setVerifyChecklist(stage, heardText = "") {
  const a = document.getElementById("vfStepAnswer");
  const v = document.getElementById("vfStepVoice");
  const id = document.getElementById("vfStepId");
  const tb = document.getElementById("vfTranscriptBox");
  const at = document.getElementById("vfAnswerText");
  if (a) a.className = `kvf-row ${stage === "answer" ? "active" : (stage === "voice" || stage === "id" || stage === "done" ? "done" : "")}`;
  if (v) v.className = `kvf-row ${stage === "voice" ? "active" : (stage === "id" || stage === "done" ? "done" : "")}`;
  if (id) id.className = `kvf-row ${stage === "id" ? "active" : (stage === "done" ? "done" : "")}`;
  if (at && stage !== "answer") at.textContent = "Spoken answer verified";
  else if (at) at.textContent = "Checking your spoken answer…";
  if (tb) {
    if (heardText) {
      tb.style.display = "block";
      tb.textContent = `Heard: "${heardText}"`;
    } else {
      tb.style.display = "none";
    }
  }
}

function getAppMode() {
  return (document.body.getAttribute("data-app-mode") || "EVALUATION").toUpperCase();
}

function updateClock() {
  const clockEl = document.getElementById("kioskClock");
  const dateEl = document.getElementById("kioskDate");
  if (!clockEl || !dateEl) return;
  const now = new Date();
  clockEl.textContent = now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  dateEl.textContent = now.toLocaleDateString([], { weekday: "short", month: "short", day: "numeric", year: "numeric" });
}
setInterval(updateClock, 1000);

async function startKioskCamera() {
  const video = document.getElementById("kioskVideo");
  if (!video) return;
  try {
    kioskStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = kioskStream;
    startFastKioskLoop();
    loadTodayAttendanceFeed();
  } catch (err) {
    document.getElementById("instructionText").textContent = "Camera Error: Please allow camera access";
    console.error("Camera access error:", err);
  }
}

function captureScaledFrame(video, targetW = 400) {
  const offscreen = document.createElement("canvas");
  const targetH = Math.round(video.videoHeight * (targetW / video.videoWidth));
  offscreen.width = targetW;
  offscreen.height = targetH;
  offscreen.getContext("2d").drawImage(video, 0, 0, targetW, targetH);
  return offscreen.toDataURL("image/jpeg", 0.78);
}

function startFastKioskLoop() {
  const video = document.getElementById("kioskVideo");
  const canvas = document.getElementById("kioskCanvas");
  if (!video || !canvas) return;
  const ctx = canvas.getContext("2d");

  setInterval(async () => {
    if (isVerifying || isFrameInFlight || !video.videoWidth) return;
    if (Date.now() - lastVerifyTimestamp < VERIFY_COOLDOWN_MS) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const targetW = 400;
    const b64 = captureScaledFrame(video, targetW);
    isFrameInFlight = true;

    try {
      const res = await fetch("/api/kiosk/process-frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frame: b64 }),
      });
      if (res.status === 401) {
        window.location.href = "/kiosk/login";
        return;
      }
      const data = await res.json();
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const banner = document.getElementById("instructionText");
      const target = document.getElementById("centerTarget");

      if (!data.has_face) {
        consecutiveFrontalFrames = 0;
        target.classList.remove("active");
        banner.textContent = data.reason === "multiple faces" ? "One person at a time" : "Look at the camera";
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
        const len = 20;
        ctx.fillStyle = ctx.strokeStyle;
        ctx.fillRect(mirrorX - 2, scaledY - 2, len, 4);
        ctx.fillRect(mirrorX - 2, scaledY - 2, 4, len);
        ctx.fillRect(mirrorX + scaledW - len + 2, scaledY - 2, len, 4);
        ctx.fillRect(mirrorX + scaledW - 2, scaledY - 2, 4, len);
        ctx.restore();
      }

      if (data.usable && data.is_frontal) {
        consecutiveFrontalFrames++;
        target.classList.add("active");
        banner.textContent = "Hold still...";
        if (consecutiveFrontalFrames >= 2) {
          consecutiveFrontalFrames = 0;
          if (getAppMode() === "LEGACY_FACE") {
            triggerLegacyVerification(b64);
          } else {
            triggerMultimodalVerification(b64);
          }
        }
      } else {
        consecutiveFrontalFrames = 0;
        target.classList.remove("active");
        banner.textContent = data.reason || "Center your face in camera";
      }
    } catch (e) {
      console.warn("Frame loop warning:", e);
    } finally {
      isFrameInFlight = false;
    }
  }, 180);
}

// Explicit Legacy Face-Only Flow (preserved when admin sets app_mode = LEGACY_FACE)
async function triggerLegacyVerification(frameB64) {
  isVerifying = true;
  const deviceName = document.body.getAttribute("data-device-name") || "Main Kiosk";
  try {
    const res = await fetch("/api/kiosk/verify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frames: [frameB64], device_name: deviceName }),
    });
    const data = await res.json();
    lastVerifyTimestamp = Date.now();
    if (data.success) {
      window.sounds.speak(data.already_marked ? `Welcome back ${data.name}` : `Welcome ${data.name}`);
      showResultCard({
        ok: true,
        avatar: data.avatar,
        name: data.name,
        empId: data.employee_id || "Verified",
        dept: data.department || "General",
        badge: data.already_marked ? "ALREADY RECORDED" : data.status.toUpperCase(),
        badgeClass: data.already_marked ? "badge-active" : (data.status === "Present" ? "badge-present" : "badge-late"),
        subtitle: "Face verification completed",
      });
      if (!data.already_marked) addLogToLiveFeed(data);
    } else {
      window.sounds.playError();
      window.sounds.speak(data.is_spoof ? "Verification failed" : "Access Denied");
      showResultCard({
        ok: false,
        name: data.is_spoof ? "VERIFICATION FAILED" : "UNRECOGNIZED",
        empId: "Please try again",
        dept: "Attendance Terminal",
        badge: "REJECTED",
        badgeClass: "badge-spoof",
        subtitle: "Contact administrator if needed",
      });
    }
  } catch (err) {
    console.error("Legacy verification error:", err);
  } finally {
    setTimeout(() => {
      document.getElementById("matchResultCard").classList.remove("show");
      isVerifying = false;
    }, 2200);
  }
}

// Unified Simultaneous Face + Voice Capture Flow
// Starts microphone recording AND face verification + continuity tracking AT THE SAME TIME.
async function triggerMultimodalVerification(frameB64) {
  isVerifying = true;
  const banner = document.getElementById("instructionText");
  const bannerWrap = document.getElementById("instructionBanner");
  const target = document.getElementById("centerTarget");
  const overlay = document.getElementById("voiceCaptureOverlay");
  const verifyOverlay = document.getElementById("verifyingOverlay");
  const title = document.getElementById("voicePromptTitle");
  const promptEl = document.getElementById("challengeTextDisplay");
  const hint = document.getElementById("voiceCandidateHint");
  const fill = document.getElementById("voiceProgressFill");
  const durText = document.getElementById("voiceDurationText");
  const levelText = document.getElementById("voiceLevelText");
  const waveCanvas = document.getElementById("kioskWaveformCanvas");
  const video = document.getElementById("kioskVideo");

  if (window.speechSynthesis) {
    try { window.speechSynthesis.cancel(); } catch (_) {}
  }

  let aborted = false;
  let wakeTimer = null;
  let wakeTimeoutId = null;
  const cancelServerSession = (sid) => {
    if (!sid) return;
    fetch(`/api/kiosk/session/${sid}`, { method: "DELETE" }).catch(() => {});
  };

  try {
    // Stage 1: Verify face liveness + candidate (ZERO name/ID returned before full verification!)
    setKioskStep("face");
    banner.textContent = "Checking face…";
    const sRes = await fetch("/api/kiosk/session/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const sData = await sRes.json();
    if (!sData.success) {
      finishSessionUI(false, "Unavailable", "Please try again shortly.", "UNAVAILABLE");
      return;
    }
    activeAuthSessionId = sData.session_id;

    const fRes = await fetch(`/api/kiosk/session/${activeAuthSessionId}/face`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frame: frameB64 }),
    });
    const fData = await fRes.json();
    if (!fData.success) {
      cancelServerSession(activeAuthSessionId);
      activeAuthSessionId = null;
      finishSessionUI(false, "Try Again", fData.message || "Could not verify face.", "RETRY");
      return;
    }

    // Stage 2 <-> 3 loop: keep the verified face session alive and immediately show a FRESH code on voice retry!
    let chg = fData.challenge || { prompt_label: "Speak this short sentence aloud", expected_display: "I am present here today", type: "phrase" };
    let retryNotice = "";
    let heard = "";
    let maxAttempts = fData.max_attempts || 3;
    let attemptNum = fData.attempt || 1;
    let voicePassed = false;

    if (bannerWrap) bannerWrap.style.opacity = "0";
    if (target) target.classList.add("dim");

    while (!voicePassed) {
      setKioskStep("prompt");
      title.textContent = retryNotice
        ? `${chg.prompt_label || "Read this aloud"} · Try ${attemptNum}/${maxAttempts}`
        : (chg.prompt_label || "Read this aloud");
      promptEl.textContent = chg.expected_display || "Please speak clearly";
      promptEl.className = `kchg-prompt ${chg.type === "digits" ? "digits" : ""}`;
      if (retryNotice) {
        void promptEl.offsetWidth;
        promptEl.classList.add("swap-flash");
        hint.textContent = retryNotice;
        hint.classList.add("retry-hint");
      } else {
        hint.textContent = "Keep looking at the camera and speak clearly";
        hint.classList.remove("retry-hint");
      }
      fill.style.width = "0%";
      durText.textContent = `0.0s / ${(VOICE_CAPTURE_MS / 1000).toFixed(1)}s`;
      levelText.textContent = retryNotice ? "Get ready…" : "Starting mic…";
      overlay.classList.add("show");

      // Give the user a moment to read a brand-new retry code before the mic starts capturing
      if (retryNotice) {
        await new Promise((resolve) => setTimeout(resolve, 950));
        levelText.textContent = "Starting mic…";
      }

      voiceRecorder = new window.BiFedAudioRecorder({
        targetSampleRate: 16000,
        waveformCanvas: waveCanvas,
        onLevel: (lvl) => {
          levelText.textContent = lvl > 0.08 ? "Voice detected" : "Listening…";
        },
        onDuration: (sec) => {
          const pct = Math.min(100, (sec / (VOICE_CAPTURE_MS / 1000)) * 100);
          fill.style.width = `${pct}%`;
          durText.textContent = `${sec.toFixed(1)}s / ${(VOICE_CAPTURE_MS / 1000).toFixed(1)}s`;
        },
      });

      try {
        await voiceRecorder.start();
      } catch (err) {
        stopVoiceOverlayAndContinuity();
        finishSessionUI(false, "Microphone Needed", err?.message || "Please allow microphone access.", "MIC");
        return;
      }

      // Live face-continuity check while the user reads the prompt
      aborted = false;
      continuityTimer = setInterval(async () => {
        if (aborted || !video.videoWidth || !activeAuthSessionId) return;
        try {
          const cFrame = captureScaledFrame(video, 320);
          const cRes = await fetch(`/api/kiosk/session/${activeAuthSessionId}/continuity`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ frame: cFrame }),
          });
          const cData = await cRes.json();
          if (!cData.ok) {
            aborted = true;
            clearInterval(continuityTimer);
            continuityTimer = null;
            if (wakeTimeoutId) { clearTimeout(wakeTimeoutId); wakeTimeoutId = null; }
            if (wakeTimer) { const done = wakeTimer; wakeTimer = null; done(); }
          }
        } catch (_) {}
      }, 1600);

      await new Promise((resolve) => {
        wakeTimer = resolve;
        wakeTimeoutId = setTimeout(() => {
          wakeTimeoutId = null;
          wakeTimer = null;
          resolve();
        }, VOICE_CAPTURE_MS);
      });

      const finalFrame = video.videoWidth ? captureScaledFrame(video, 320) : null;
      const rec = voiceRecorder ? await voiceRecorder.stop() : null;
      stopVoiceOverlayAndContinuity();

      if (aborted) {
        const sid = activeAuthSessionId; activeAuthSessionId = null; cancelServerSession(sid);
        finishSessionUI(false, "Cancelled", "Please stay in front of the camera and try again.", "RETRY");
        return;
      }

      if (finalFrame && activeAuthSessionId) {
        const cRes = await fetch(`/api/kiosk/session/${activeAuthSessionId}/continuity`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ frame: finalFrame }),
        });
        const cData = await cRes.json();
        if (!cData.ok) {
          const sid = activeAuthSessionId; activeAuthSessionId = null; cancelServerSession(sid);
          finishSessionUI(false, "Cancelled", "Please stay in front of the camera and try again.", "RETRY");
          return;
        }
      }

      if (!rec || !rec.blob) {
        const sid = activeAuthSessionId; activeAuthSessionId = null; cancelServerSession(sid);
        finishSessionUI(false, "No Audio", "Could not capture your voice. Please try again.", "RETRY");
        return;
      }

      // Stage 3: Verifying card (STILL zero personal info shown!)
      setKioskStep("verify");
      setVerifyChecklist("answer", "");
      if (verifyOverlay) verifyOverlay.classList.add("show");

      const fd = new FormData();
      fd.append("audio", rec.blob, "kiosk_probe.wav");
      const vVoiceRes = await fetch(`/api/kiosk/session/${activeAuthSessionId}/voice`, { method: "POST", body: fd });
      const vVoiceData = await vVoiceRes.json();
      heard = vVoiceData.challenge_check?.transcript || "";

      if (vVoiceData.success) {
        voicePassed = true;
        break;
      }

      if (verifyOverlay) verifyOverlay.classList.remove("show");
      if (vVoiceData.retry_allowed && vVoiceData.challenge) {
        // Immediately display the new code/sentence for the next attempt!
        chg = vVoiceData.challenge;
        attemptNum = (vVoiceData.attempt || attemptNum) + 1;
        maxAttempts = vVoiceData.max_attempts || maxAttempts;
        const baseMsg = vVoiceData.message || "Please try this new prompt.";
        retryNotice = heard ? `Heard: "${heard}" — ${baseMsg}` : baseMsg;
        continue;
      }

      const subMsg = heard ? `Heard: "${heard}" — ${vVoiceData.message || "Please try again."}` : (vVoiceData.message || "Please try again.");
      finishSessionUI(
        false,
        vVoiceData.state === "CHALLENGE_MISMATCH" ? "Answer Didn't Match" : "Try Again",
        subMsg,
        vVoiceData.state === "CHALLENGE_MISMATCH" ? "RETRY PROMPT" : "TRY AGAIN"
      );
      return;
    }

    setVerifyChecklist("id", heard);
    // Stage 4: Finalize all checks & mark attendance
    const vRes = await fetch(`/api/kiosk/session/${activeAuthSessionId}/verify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const vData = await vRes.json();
    if (verifyOverlay) verifyOverlay.classList.remove("show");

    if (vData.success) {
      // ONLY NOW display animated green tick + Welcome, <Name>!
      setKioskStep("done");
      const att = vData.attendance || {};
      const via = vData.match_source === "encrypted_peer" && vData.encrypted_match?.home_branch_name
        ? `Verified securely via ${vData.encrypted_match.home_branch_name}`
        : "";
      const statusLabel = vData.evaluation_only
        ? "VERIFIED"
        : (att.already_marked ? "ALREADY RECORDED" : (att.status || "PRESENT").toUpperCase());
      showResultCard({
        ok: true,
        name: `Welcome, ${vData.candidate_name || "Guest"}!`,
        empId: heard ? `Verified answer: "${heard}"` : (vData.message || "Attendance recorded"),
        dept: vData.candidate_department || "",
        badge: statusLabel,
        badgeClass: "badge-present",
        subtitle: via || (att.recorded ? "Attendance marked successfully" : "Identity verified"),
      });
      if (att.recorded) {
        addLogToLiveFeed({
          name: vData.candidate_name,
          department: vData.candidate_department,
          avatar: vData.candidate_avatar,
          time: att.time,
          status: att.status,
        });
      }
      window.sounds.speak(`Welcome ${vData.candidate_name || ""}`);
    } else {
      window.sounds.playError();
      finishSessionUI(false, "Not Verified", vData.message || "Please try again.", "REJECTED");
    }
  } catch (err) {
    console.error("Multimodal auth error:", err);
    if (verifyOverlay) verifyOverlay.classList.remove("show");
    finishSessionUI(false, "Error", "Something went wrong. Please try again.", "ERROR");
  } finally {
    stopVoiceOverlayAndContinuity();
    if (verifyOverlay) verifyOverlay.classList.remove("show");
    activeAuthSessionId = null;
    lastVerifyTimestamp = Date.now();
    setTimeout(() => {
      const card = document.getElementById("matchResultCard");
      if (card) card.classList.remove("show");
      if (target) target.classList.remove("dim");
      if (bannerWrap) bannerWrap.style.opacity = "1";
      document.getElementById("instructionText").textContent = "Look at the camera to begin";
      setKioskStep("face");
      isVerifying = false;
    }, 4200);
  }
}

function stopVoiceOverlayAndContinuity() {
  if (continuityTimer) {
    clearInterval(continuityTimer);
    continuityTimer = null;
  }
  if (voiceRecorder) {
    voiceRecorder.cleanup();
    voiceRecorder = null;
  }
  const overlay = document.getElementById("voiceCaptureOverlay");
  if (overlay) overlay.classList.remove("show");
}

function finishSessionUI(ok, name, empId, badge) {
  showResultCard({
    ok,
    name,
    empId,
    dept: ok ? "" : "Please try again",
    badge,
    badgeClass: ok ? "badge-present" : "badge-spoof",
    subtitle: "",
  });
}

function showResultCard({ ok, name, empId, dept, badge, badgeClass, subtitle }) {
  const resultCard = document.getElementById("matchResultCard");
  const tickSvg = document.getElementById("resultTickSvg");
  const crossSvg = document.getElementById("resultCrossSvg");
  resultCard.classList.remove("show", "error-state");
  if (tickSvg) tickSvg.style.display = ok ? "block" : "none";
  if (crossSvg) crossSvg.style.display = ok ? "none" : "block";
  document.getElementById("matchName").textContent = name;
  document.getElementById("matchEmpId").textContent = empId || "";
  document.getElementById("matchDept").textContent = dept || "";
  const badgeEl = document.getElementById("matchStatusBadge");
  badgeEl.textContent = badge;
  badgeEl.className = `badge ${badgeClass}`;
  document.getElementById("matchScoreText").textContent = subtitle || "";
  if (!ok) resultCard.classList.add("error-state");
  void resultCard.offsetWidth;
  resultCard.classList.add("show");
}

async function loadTodayAttendanceFeed() {
  const container = document.getElementById("kioskFeedList");
  if (!container) return;
  try {
    const res = await fetch("/api/kiosk/today-logs");
    if (res.status === 401) {
      window.location.href = "/kiosk/login";
      return;
    }
    const data = await res.json();
    if (!data.success) return;
    document.getElementById("todayAttendeeCount").textContent = data.logs.length;
    if (data.logs.length === 0) {
      container.innerHTML = `<div style="text-align:center; padding: 24px; color: var(--text-dim); font-size: 0.85rem;">No attendances recorded yet today. Stand in front of camera to verify.</div>`;
      return;
    }
    container.innerHTML = data.logs.map((log) => `
      <div class="kiosk-feed-item">
        <img src="${log.avatar_path || 'https://images.unsplash.com/photo-1535713875002-d1d0cf377fde?w=80'}" style="width:38px; height:38px; border-radius:50%; object-fit:cover; border:1.5px solid var(--border);">
        <div style="flex:1; overflow:hidden;">
          <div style="font-weight:800; font-size:0.88rem; color: var(--text-heading); white-space:nowrap; text-overflow:ellipsis; overflow:hidden;">${log.user_name}</div>
          <div style="font-size:0.75rem; color:var(--text-muted); font-weight:500;">${log.department}</div>
        </div>
        <div style="text-align:right;">
          <div style="font-family:var(--font-mono); font-size:0.82rem; font-weight:700; color:var(--primary);">${log.time_str}</div>
          <span class="badge ${log.status === 'Present' ? 'badge-present' : 'badge-late'}" style="font-size:0.68rem; padding: 2px 7px;">${log.status}</span>
        </div>
      </div>
    `).join("");
  } catch (err) {
    console.error("Error loading kiosk feed:", err);
  }
}

function addLogToLiveFeed(log) {
  const container = document.getElementById("kioskFeedList");
  if (!container) return;
  const countEl = document.getElementById("todayAttendeeCount");
  if (countEl) countEl.textContent = parseInt(countEl.textContent || "0") + 1;
  const item = document.createElement("div");
  item.className = "kiosk-feed-item";
  item.innerHTML = `
    <img src="${log.avatar || 'https://images.unsplash.com/photo-1535713875002-d1d0cf377fde?w=80'}" style="width:38px; height:38px; border-radius:50%; object-fit:cover; border:1.5px solid var(--border);">
    <div style="flex:1; overflow:hidden;">
      <div style="font-weight:800; font-size:0.88rem; color: var(--text-heading); white-space:nowrap; text-overflow:ellipsis; overflow:hidden;">${log.name}</div>
      <div style="font-size:0.75rem; color:var(--text-muted); font-weight:500;">${log.department}</div>
    </div>
    <div style="text-align:right;">
      <div style="font-family:var(--font-mono); font-size:0.82rem; font-weight:700; color:var(--primary);">${log.time}</div>
      <span class="badge ${log.status === 'Present' ? 'badge-present' : 'badge-late'}" style="font-size:0.68rem; padding: 2px 7px;">${log.status}</span>
    </div>
  `;
  container.prepend(item);
}

function toggleFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
}

document.addEventListener("DOMContentLoaded", () => {
  lucide.createIcons();
  updateClock();
  startKioskCamera();
});
