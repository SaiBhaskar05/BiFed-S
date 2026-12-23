/**
 * branch.js — Clean, non-technical controller for each independent Branch Portal (:8101+).
 */
(function () {
  const { esc, fmtTime, fmtPct, toast } = window.BiFedUI;
  let lastStatus = null;

  function switchTab(tabId) {
    document.querySelectorAll("[data-br-tab]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-br-tab") === tabId);
    });
    document.querySelectorAll(".tab-view").forEach((v) => {
      v.classList.toggle("active", v.id === tabId);
    });
    if (tabId === "br-people") loadPeople();
    if (tabId === "br-attendance") loadAttendance();
  }

  function applyAuthGate(d) {
    const gate = document.getElementById("branchPinGate");
    const main = document.getElementById("branchMainContent");
    const nav = document.getElementById("branchTopNav");
    const lockBtn = document.getElementById("cliLockBtn");
    const userTag = document.getElementById("cliUserTag");
    const backCentral = document.getElementById("brBackCentralLink");
    const locked = Boolean(!d.is_authed);
    if (gate) gate.style.display = locked ? "block" : "none";
    if (main) main.style.display = locked ? "none" : "block";
    if (nav) nav.style.display = locked ? "none" : "inline-flex";
    if (backCentral) backCentral.style.display = d.is_authed && d.is_central_admin ? "inline-flex" : "none";
    if (lockBtn) lockBtn.style.display = d.is_authed ? "inline-flex" : "none";
    if (userTag) {
      userTag.style.display = d.is_authed && d.current_user ? "inline-flex" : "none";
      userTag.textContent = d.current_user || "";
    }
  }

  async function loadStatus() {
    try {
      const res = await fetch("/api/client/status");
      const d = await res.json();
      lastStatus = d;
      const isLocalFallback = new URLSearchParams(window.location.search).get("local") === "1";
      if (!d.is_authed && !isLocalFallback && d.server_url) {
        window.location.href = d.server_url.replace(/\/$/, "") + "/";
        return;
      }
      applyAuthGate(d);

      document.getElementById("hdrBranchName").textContent = d.branch_name || d.client_id;
      document.getElementById("pageBranchName").textContent = d.branch_name || d.client_id;

      const online = Boolean(d.connected);
      const busy = d.training_state === "training";
      const paused = !d.join_updates;
      const stateText = busy ? "Updating" : (!online ? "Offline" : (paused ? "Online (Paused)" : "Online"));
      document.getElementById("cliConnTag").innerHTML = `<span class="dot ${online ? "dot-on" : ""}"></span> ${esc(stateText)}`;
      if (!d.is_authed) return;
      document.getElementById("cliStatus").textContent = busy ? "Updating" : (online ? "Online" : "Offline");
      document.getElementById("cliActivity").textContent = paused ? "Updates paused locally" : (online ? "Connected to central hub" : "Waiting for central hub");
      document.getElementById("cliEmpCount").textContent = d.local_db?.employee_count ?? 0;
      document.getElementById("cliAttCount").textContent = d.local_db?.attendance_count ?? 0;
      document.getElementById("cliModel").textContent = d.active_model_version || "Default";
      document.getElementById("cliJoinMeta").textContent = `Joining updates: ${d.join_updates ? "On" : "Paused"}`;
      document.getElementById("cliReadyMeta").textContent = `${d.shard?.n_identities ?? 0} profiles in update set`;

      document.getElementById("cliMeta").innerHTML = `
        <div><strong>Location Name:</strong> ${esc(d.branch_name)}</div>
        <div><strong>People in Local Registry:</strong> ${d.local_db?.employee_count ?? 0}</div>
        <div><strong>Attendance Records:</strong> ${d.local_db?.attendance_count ?? 0}</div>
        <div><strong>Biometric Profiles Ready (Face + Voice):</strong> ${d.enrolled_ready?.paired_people ?? 0}</div>
        <div><strong>Active Update Set:</strong> ${d.shard?.n_identities ?? 0} profiles (${d.shard?.face_samples ?? 0} face · ${d.shard?.voice_samples ?? 0} voice)</div>
      `;

      // Readiness copy (honest!)
      const rTxt = document.getElementById("brReadinessText");
      const paired = d.enrolled_ready?.paired_people ?? 0;
      if (rTxt) {
        if ((d.shard?.n_identities ?? 0) >= 2) {
          rTxt.textContent = `Ready to join shared updates using ${d.shard.n_identities} local profiles (${d.shard.face_samples} face, ${d.shard.voice_samples} voice samples). You can rebuild anytime after enrolling more people.`;
        } else {
          rTxt.textContent = `To join shared updates, register at least 2 people with both Face and Voice for this location (currently ${paired}/2 ready).`;
        }
      }

      // Local cached models list
      const ml = document.getElementById("brModelsList");
      if (ml) {
        const models = d.cached_models || [];
        ml.innerHTML = models.length
          ? models.map((m) => `
            <div class="row-between" style="padding:8px 10px;border:1px solid var(--border);border-radius:6px;">
              <div>
                <div class="mono" style="font-size:12px;font-weight:600;color:var(--text);">${esc(m.model_version)}</div>
                <div style="font-size:11px;color:var(--text-3);">Saved ${fmtTime(m.synced_at)} · ${m.size_kb} KB</div>
              </div>
              ${m.active
                ? `<span class="tag tag-solid">In Use</span>`
                : `<button class="btn btn-sm" onclick="BranchUI.selectModel('${esc(m.model_version)}')">Use</button>`
              }
            </div>`).join("")
          : `<div style="font-size:12.5px;color:var(--text-3);">No updates downloaded to this location yet.</div>`;
      }

      // Kiosk manager status
      const kBadge = document.getElementById("brKioskBadge");
      const kBtn = document.getElementById("brToggleKioskBtn");
      const kLink = document.getElementById("brOpenKioskLink");
      const kHdr = document.getElementById("brHeaderKioskBtn");
      const kPinNote = document.getElementById("brKioskPinNote");
      const kSetOn = document.getElementById("brSetKioskOn");
      const kEnabled = Boolean(d.kiosk_enabled);
      if (kBadge) {
        kBadge.textContent = kEnabled ? "Enabled" : "Disabled";
        kBadge.className = kEnabled ? "tag tag-solid" : "tag tag-dashed";
      }
      if (kBtn) kBtn.textContent = kEnabled ? "Disable Kiosk" : "Enable Kiosk";
      if (kLink) kLink.style.display = kEnabled ? "inline-flex" : "none";
      if (kHdr) kHdr.style.display = kEnabled ? "inline-flex" : "none";
      if (kPinNote) kPinNote.textContent = d.kiosk_pin_set ? "Kiosk PIN is configured. Leave blank to keep unchanged." : "No kiosk PIN set yet — set one before enabling.";
      if (kSetOn && document.activeElement !== kSetOn) kSetOn.checked = kEnabled;

      // Settings prefill (only if user isn't currently typing in the input)
      const nameInput = document.getElementById("brSetName");
      if (nameInput && document.activeElement !== nameInput) nameInput.value = d.branch_name || "";
      const joinBox = document.getElementById("brSetJoin");
      if (joinBox) joinBox.checked = Boolean(d.join_updates);
      const pinNote = document.getElementById("brPinStateNote");
      const clearPinBtn = document.getElementById("brClearPinBtn");
      if (pinNote) pinNote.textContent = d.pin_enabled ? "Location PIN is ON." : "Currently unlocked (no PIN set).";
      if (clearPinBtn) clearPinBtn.style.display = d.pin_enabled ? "inline-flex" : "none";

      // Update history table
      const rows = d.local_db?.training_history || [];
      const body = document.getElementById("cliTrainBody");
      if (body) {
        body.innerHTML = rows.length
          ? rows.map((r) => `<tr>
              <td class="mono">${esc(r.job_id)}</td>
              <td>Step ${r.round_num}</td>
              <td>${r.modality === "face" ? "Face" : "Voice"}</td>
              <td>${r.n_samples}</td>
              <td>${fmtPct(r.local_acc, 1)}</td>
              <td>${(Number(r.train_time_ms) / 1000).toFixed(1)}s</td>
            </tr>`).join("")
          : `<tr><td colspan="6" class="empty-state">No updates have run at this location yet.</td></tr>`;
      }
    } catch (_) {}
  }

  async function loadPeople() {
    const q = encodeURIComponent(document.getElementById("brPeopleSearch")?.value || "");
    const res = await fetch(`/api/client/employees?q=${q}`);
    if (!res.ok) return;
    const d = await res.json();
    const tb = document.getElementById("brPeopleBody");
    if (!tb) return;
    const emps = d.employees || [];
    tb.innerHTML = emps.length
      ? emps.map((e) => `<tr>
          <td class="mono">${esc(e.employee_id)}</td>
          <td style="font-weight:500;">${esc(e.full_name)}</td>
          <td>${esc(e.department)}</td>
          <td><span class="tag ${e.face_status === "READY" ? "tag-solid" : "tag-dashed"}">${e.face_status === "READY" ? "Ready" : "Pending"}</span></td>
          <td><span class="tag ${e.voice_status === "READY" ? "tag-solid" : "tag-dashed"}">${e.voice_status === "READY" ? "Ready" : "Pending"}</span></td>
          <td>
            <div class="row" style="gap:6px;">
              <button class="btn btn-sm" onclick='BranchUI.openPersonModal(${JSON.stringify(e)})'>Edit</button>
              <button class="btn btn-sm" onclick="BranchUI.removePerson('${esc(e.employee_id)}','${esc(e.full_name)}')">Remove</button>
            </div>
          </td>
        </tr>`).join("")
      : `<tr><td colspan="6" class="empty-state">No people found. Click “Add Person” or use “Add Face + Voice”.</td></tr>`;
  }

  async function loadAttendance() {
    const q = encodeURIComponent(document.getElementById("brAttSearch")?.value || "");
    const res = await fetch(`/api/client/attendance?q=${q}`);
    if (!res.ok) return;
    const d = await res.json();
    const tb = document.getElementById("brAttBody");
    if (!tb) return;
    const logs = d.logs || [];
    tb.innerHTML = logs.length
      ? logs.map((l) => `<tr>
          <td class="mono">${esc(l.employee_id)}</td>
          <td style="font-weight:500;">${esc(l.full_name)}</td>
          <td>${esc(l.department || "—")}</td>
          <td><span class="tag ${l.status === "PRESENT" ? "tag-solid" : "tag-outline"}">${l.status === "LATE" ? "Late" : "Present"}</span></td>
          <td>${esc(l.auth_mode)}</td>
          <td class="mono" style="font-size:11.5px;">${new Date(l.timestamp * 1000).toLocaleString()}</td>
        </tr>`).join("")
      : `<tr><td colspan="6" class="empty-state">No check-ins recorded at this location yet.</td></tr>`;
  }

  function openPersonModal(person = null) {
    document.getElementById("brPersonModalTitle").textContent = person ? "Edit Person" : "Add Person";
    const idEl = document.getElementById("brEmpId");
    idEl.value = person?.employee_id || "";
    idEl.readOnly = Boolean(person);
    document.getElementById("brEmpName").value = person?.full_name || "";
    document.getElementById("brEmpDept").value = person?.department || "General";
    document.getElementById("brEmpEmail").value = person?.email || "";
    document.getElementById("brEmpPhone").value = person?.phone || "";
    document.getElementById("brEmpRole").value = person?.designation || "";
    document.getElementById("brPersonModal").classList.add("open");
  }

  function closePersonModal() {
    document.getElementById("brPersonModal").classList.remove("open");
  }

  async function savePerson(e) {
    e.preventDefault();
    const payload = {
      employee_id: document.getElementById("brEmpId").value.trim(),
      full_name: document.getElementById("brEmpName").value.trim(),
      department: document.getElementById("brEmpDept").value.trim() || "General",
      email: document.getElementById("brEmpEmail").value.trim(),
      phone: document.getElementById("brEmpPhone").value.trim(),
      designation: document.getElementById("brEmpRole").value.trim(),
    };
    const res = await fetch("/api/client/employees", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const d = await res.json();
    toast(d.message || (d.success ? "Saved." : "Could not save."));
    if (d.success) {
      closePersonModal();
      loadPeople();
      loadStatus();
    }
  }

  async function removePerson(empId, name) {
    if (!confirm(`Remove ${name} from this location?`)) return;
    const res = await fetch(`/api/client/employees/${encodeURIComponent(empId)}`, { method: "DELETE" });
    const d = await res.json();
    toast(d.message || "Removed.");
    loadPeople();
    loadStatus();
  }

  async function buildTrainingSet() {
    const btn = document.getElementById("brBuildShardBtn");
    if (btn) { btn.disabled = true; btn.textContent = "Preparing…"; }
    try {
      const res = await fetch("/api/client/training/build-from-enrolled", { method: "POST" });
      const d = await res.json();
      toast(d.message || (d.success ? "Ready for updates!" : "Not enough profiles yet."));
      loadStatus();
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = "Prepare This Location for Updates"; }
    }
  }

  async function selectModel(version) {
    const res = await fetch("/api/client/models/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_version: version }),
    });
    const d = await res.json();
    toast(d.message || "Switched version.");
    loadStatus();
  }

  async function saveSettings(e) {
    e.preventDefault();
    const res = await fetch("/api/client/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        branch_name: document.getElementById("brSetName").value.trim(),
        join_updates: document.getElementById("brSetJoin").checked,
        kiosk_pin: document.getElementById("brSetKioskPin")?.value.trim() || null,
        kiosk_enabled: Boolean(document.getElementById("brSetKioskOn")?.checked),
      }),
    });
    const d = await res.json();
    toast(d.message || "Saved.");
    if (d.success && document.getElementById("brSetKioskPin")) {
      document.getElementById("brSetKioskPin").value = "";
    }
    loadStatus();
  }

  async function toggleKiosk() {
    if (!lastStatus) return;
    if (!lastStatus.kiosk_enabled && !lastStatus.kiosk_pin_set) {
      toast("Set a Kiosk PIN in Settings first.");
      switchTab("br-settings");
      setTimeout(() => document.getElementById("brSetKioskPin")?.focus(), 40);
      return;
    }
    const next = !lastStatus.kiosk_enabled;
    const res = await fetch("/api/client/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kiosk_enabled: next }),
    });
    const d = await res.json();
    toast(d.success ? (next ? "Kiosk enabled for this location." : "Kiosk disabled.") : (d.message || "Could not update kiosk."));
    loadStatus();
  }

  async function changePassword(e) {
    e.preventDefault();
    const cur = document.getElementById("brCurPass").value;
    const nw = document.getElementById("brNewPass").value;
    const res = await fetch("/api/client/auth/change-password", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ current_password: cur, new_password: nw }),
    });
    const d = await res.json();
    toast(d.message || (d.success ? "Password updated." : "Could not update password."));
    if (d.success) {
      document.getElementById("brCurPass").value = "";
      document.getElementById("brNewPass").value = "";
    }
  }

  async function unlock(e) {
    e.preventDefault();
    const username = document.getElementById("branchLoginUser").value.trim();
    const password = document.getElementById("branchLoginPass").value;
    const err = document.getElementById("branchUnlockErr");
    const res = await fetch("/api/client/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    const d = await res.json();
    if (d.success) {
      document.getElementById("branchLoginPass").value = "";
      if (err) err.style.display = "none";
      toast(`Signed in as ${d.username}`);
      loadStatus();
    } else if (err) {
      err.textContent = d.message || "Incorrect username or password.";
      err.style.display = "block";
    }
  }

  async function logout() {
    let loginUrl = "/";
    try {
      const res = await fetch("/api/client/auth/logout", { method: "POST" });
      const d = await res.json();
      if (d.login_url) loginUrl = d.login_url;
    } catch (_) {}
    window.location.href = loginUrl;
  }

  window.BranchUI = {
    switchTab, loadPeople, loadAttendance,
    openPersonModal, closePersonModal, savePerson, removePerson,
    buildTrainingSet, selectModel, saveSettings, toggleKiosk, changePassword, unlock, logout,
  };

  document.addEventListener("DOMContentLoaded", () => {
    lucide.createIcons();
    loadStatus();
    setInterval(loadStatus, 5000);
  });
})();
