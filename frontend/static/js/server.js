/**
 * server.js — Clean, non-technical controller for Locations & Updates console.
 */
(function () {
  const { esc, fmtTime, fmtPct, toast } = window.BiFedUI;
  let topology = null;
  let sse = null;
  let serverAnimState = "idle";
  let lastClients = [];

  function friendlyAccuracy(eer) {
    if (eer === null || eer === undefined || Number.isNaN(Number(eer))) return "—";
    const acc = Math.max(0, Math.min(100, (1 - Number(eer)) * 100));
    return `${acc.toFixed(2)}%`;
  }

  function friendlyStatus(status) {
    if (status === "active") return "In Use";
    if (status === "previous") return "Previous";
    if (status === "completed") return "Done";
    if (status === "running") return "Running";
    if (status === "failed") return "Stopped";
    return status || "Ready";
  }

  function friendlyEvent(ev) {
    const t = ev.event_type || "";
    if (t === "client_created") return "Location added";
    if (t === "client_renamed") return "Location renamed";
    if (t === "client_started") return "Location started";
    if (t === "client_stopped") return "Location stopped";
    if (t === "client_removed") return "Location removed";
    if (t === "model_distributed") return "Sent update";
    if (t === "client_update_received") return "Received progress";
    if (t === "aggregating") return "Combining updates";
    if (t === "model_promoted") return "Version updated";
    if (t === "job_completed") return "Update complete";
    if (t === "job_failed") return "Update failed";
    if (t === "registration_trigger") return "Auto-update queued";
    if (t === "auto_update_promoted") return "Auto-update active";
    if (t === "auto_update_skipped") return "Auto-update waiting";
    if (t === "auto_update_held") return "Auto-update held";
    if (t === "encrypted_match_hit") return "Encrypted match";
    if (t === "encrypted_match_miss") return "No match found";
    return "Activity";
  }

  function switchTab(tabId) {
    document.querySelectorAll("[data-sv-tab]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-sv-tab") === tabId);
    });
    document.querySelectorAll(".tab-view").forEach((v) => {
      v.classList.toggle("active", v.id === tabId);
    });
    if (tabId === "sv-research") {
      loadBenchmarks();
      loadDpTable();
    }
    if (tabId === "sv-training") {
      validateConfig();
    }
  }

  function applyPreset() {
    const preset = document.getElementById("trPreset")?.value || "quick";
    const rounds = document.getElementById("trRounds");
    const epochs = document.getElementById("trEpochs");
    if (preset === "standard") {
      if (rounds) rounds.value = "5";
      if (epochs) epochs.value = "1";
    } else {
      if (rounds) rounds.value = "3";
      if (epochs) epochs.value = "1";
    }
    validateConfig();
  }

  function renderLocationCards(clients) {
    const grid = document.getElementById("svLocationCards");
    if (!grid) return;
    if (!clients.length) {
      grid.innerHTML = `<div class="panel empty-state" style="grid-column:1/-1;">No locations added yet. Click <strong>Add Location</strong> to create your first branch.</div>`;
      return;
    }
    grid.innerHTML = clients.map((c) => {
      const online = c.status === "online";
      const busy = c.training_state === "training";
      const paused = c.meta?.join_updates === false || c.training_state === "paused";
      const dot = online ? "dot dot-on" : "dot";
      const stateText = busy ? "Updating" : (!online ? "Offline" : (paused ? "Paused" : "Online"));
      const paired = c.meta?.enrolled_ready_pairs || 0;
      const samplesNote = (c.n_local_ids || 0) > 0
        ? `${c.n_local_ids} profiles ready for updates`
        : (paired >= 2
          ? `${paired} local profiles ready — open branch to activate`
          : `Needs ${Math.max(0, 2 - paired)} more Face+Voice profile(s) for updates`);
      return `
        <div class="loc-card">
          <div class="row-between">
            <div style="min-width:0;">
              <div style="font-size:15.5px;font-weight:600;color:var(--text);">${esc(c.branch_name)}</div>
              <div style="font-size:12px;color:var(--text-3);margin-top:2px;">${esc(c.client_id)}</div>
            </div>
            <span class="tag ${online ? "tag-outline" : "tag-dashed"}"><span class="${dot}"></span>${esc(stateText)}</span>
          </div>
          <div style="font-size:13px;color:var(--text-2);line-height:1.5;">
            <div>${esc(samplesNote)}</div>
            <div style="font-size:12px;color:var(--text-3);margin-top:2px;">Version: ${esc(c.active_model_version || "Default")}</div>
          </div>
          <div class="row" style="gap:6px;margin-top:auto;">
            <a href="/open-branch/${esc(c.client_id)}" class="btn btn-sm">Open</a>
            <button type="button" class="btn btn-sm" onclick="ServerUI.openRenameModal('${esc(c.client_id)}','${esc(c.branch_name)}')">Rename</button>
            ${online
              ? `<button type="button" class="btn btn-sm" onclick="ServerUI.stopLocation('${esc(c.client_id)}')">Stop</button>`
              : `<button type="button" class="btn btn-sm btn-primary" onclick="ServerUI.startLocation('${esc(c.client_id)}')">Start</button>`
            }
            ${c.custom
              ? `<button type="button" class="btn btn-sm" onclick="ServerUI.removeLocation('${esc(c.client_id)}','${esc(c.branch_name)}')" title="Remove location">Remove</button>`
              : ""
            }
          </div>
        </div>`;
    }).join("");
  }

  function renderParticipants(clients) {
    const partList = document.getElementById("trParticipantList");
    if (!partList) return;
    const online = clients.filter((c) => c.status === "online");
    const ready = online.filter((c) => (c.n_local_ids || 0) > 0);
    if (!online.length) {
      partList.innerHTML = `<span class="tag tag-dashed">No locations online right now</span>`;
      return;
    }
    partList.innerHTML = online.map((c) => {
      const hasData = (c.n_local_ids || 0) > 0;
      const paused = c.meta?.join_updates === false || c.training_state === "paused";
      const eligible = hasData && !paused;
      const checked = eligible ? "checked" : "";
      const disabled = eligible ? "" : "disabled";
      const note = paused ? " (paused)" : (hasData ? "" : " (no update set yet)");
      return `<label class="tag ${eligible ? "tag-outline" : "tag-dashed"}" style="cursor:${eligible ? "pointer" : "not-allowed"};">
        <input type="checkbox" name="trParticipant" value="${esc(c.client_id)}" ${checked} ${disabled}>
        ${esc(c.branch_name)}${note}
      </label>`;
    }).join("") + (!ready.length ? `<div style="width:100%;font-size:12px;color:var(--text-3);margin-top:4px;">None of the online locations have prepared training samples yet.</div>` : "");
  }

  function showClientDetail(c) {
    const panel = document.getElementById("clientDetailPanel");
    if (!panel) return;
    panel.style.display = "block";
    panel.innerHTML = `
      <div class="row-between">
        <div>
          <strong style="font-size:15px;">${esc(c.branch_name)}</strong>
          <span style="color:var(--text-3);font-size:12.5px;margin-left:8px;">${c.status === "online" ? "Online" : "Offline"}</span>
        </div>
        <div class="row" style="gap:6px;">
          <button class="btn btn-sm" onclick="ServerUI.openRenameModal('${esc(c.client_id)}','${esc(c.branch_name)}')">Rename</button>
          <a class="btn btn-sm btn-primary" href="/open-branch/${esc(c.client_id)}">Open Location Page</a>
        </div>
      </div>
      <div style="font-size:13px;color:var(--text-2);margin-top:8px;">
        Profiles ready for updates: <strong>${c.n_local_ids || 0}</strong> ·
        Version: <strong>${esc(c.active_model_version || "Default")}</strong> ·
        Photos and voice clips stay privately inside this location.
      </div>`;
  }

  function renderEvents(events) {
    const el = document.getElementById("svEventList");
    if (!el) return;
    el.innerHTML = events.length
      ? events.slice(0, 25).map((ev) => `
        <div class="event-item">
          <span class="event-time">${fmtTime(ev.created_at)}</span>
          <div>
            <div style="font-size:11px;font-weight:600;color:var(--text-2);">${esc(friendlyEvent(ev))}</div>
            <div style="color:var(--text);">${esc(ev.message)}</div>
          </div>
        </div>`).join("")
      : `<div class="empty-state">Waiting for activity...</div>`;
  }

  function renderLineChart(svgId, series, yFmt, emptyMsg) {
    const svg = document.getElementById(svgId);
    if (!svg) return;
    const allPts = series.flatMap((s) => s.points).filter((p) => p.y !== null && p.y !== undefined && Number.isFinite(Number(p.y)));
    if (!allPts.length) {
      svg.innerHTML = `<text x="210" y="88" text-anchor="middle" fill="var(--text-3)" font-size="12" font-family="var(--font-sans)">${esc(emptyMsg)}</text>`;
      return;
    }
    const padL = 44, padR = 14, padT = 14, padB = 26, W = 420, H = 170;
    const xs = allPts.map((p) => p.x);
    const ys = allPts.map((p) => Number(p.y));
    const minX = Math.min(...xs), maxX = Math.max(...xs, minX + 1);
    const minY = Math.min(...ys), maxY = Math.max(...ys, minY + 1e-4);
    const sx = (x) => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
    const sy = (y) => H - padB - ((y - minY) / (maxY - minY)) * (H - padT - padB);

    const grid = [0, 0.5, 1].map((t) => {
      const y = padT + t * (H - padT - padB);
      const val = maxY - t * (maxY - minY);
      return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--border)" stroke-width="1"/>
              <text x="${padL - 6}" y="${y + 3}" text-anchor="end" fill="var(--text-3)" font-size="9.5" font-family="var(--font-mono)">${esc(yFmt(val))}</text>`;
    }).join("");

    const paths = series.map((s) => {
      const pts = s.points.filter((p) => p.y !== null && p.y !== undefined && Number.isFinite(Number(p.y)));
      if (!pts.length) return "";
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.x).toFixed(1)} ${sy(Number(p.y)).toFixed(1)}`).join(" ");
      const dots = pts.map((p) => `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(Number(p.y)).toFixed(1)}" r="2.8" fill="var(--text)"/>`).join("");
      return `<path d="${d}" fill="none" stroke="var(--text)" stroke-width="1.75" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>${dots}`;
    }).join("");

    const uniqueX = [...new Set(xs)].sort((a, b) => a - b);
    const xTicks = uniqueX.map((x) => `<text x="${sx(x).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="var(--text-3)" font-size="9.5" font-family="var(--font-sans)">Step ${x}</text>`).join("");
    svg.innerHTML = grid + paths + xTicks;
  }

  function renderOverview(data) {
    lastClients = data.clients || [];
    const authBanner = document.getElementById("svAuthBanner");
    if (authBanner) authBanner.style.display = data.is_admin ? "none" : "flex";

    document.getElementById("mClients").textContent = `${data.connected_clients} / ${data.total_clients}`;
    document.getElementById("mActiveModel").textContent = data.active_model ? data.active_model.model_version : "Default";
    document.getElementById("mModelSource").textContent = data.active_model ? "In use across online locations" : "Run an update to create one";
    document.getElementById("mJobState").textContent = data.active_job_id ? "Updating…" : "Ready";
    document.getElementById("mRoundMeta").textContent = data.active_job_id ? `Running step ${data.current_round || 1}` : `${(data.jobs || []).length} updates completed`;
    document.getElementById("mLastAgg").textContent = data.last_aggregation_at ? fmtTime(data.last_aggregation_at) : "—";
    const latestAcc = data.active_model?.metrics?.fusion_val?.eer;
    document.getElementById("mAccuracyMeta").textContent = latestAcc !== undefined ? `Accuracy ${friendlyAccuracy(latestAcc)}` : "Privacy protected";

    const startBtn = document.getElementById("trStartBtn");
    const stopBtn = document.getElementById("trStopBtn");
    if (startBtn && stopBtn) {
      startBtn.disabled = Boolean(data.active_job_id);
      stopBtn.disabled = !data.active_job_id;
    }

    renderLocationCards(lastClients);
    renderParticipants(lastClients);
    renderEvents(data.events || []);

    if (topology) {
      topology.render(lastClients, data.active_model?.model_version || null, serverAnimState);
    }

    const jb = document.getElementById("svJobsBody");
    if (jb) {
      jb.innerHTML = (data.jobs || []).length
        ? data.jobs.map((j) => `<tr>
            <td class="mono">${esc(j.job_id)}</td>
            <td>${j.rounds_completed} / ${j.rounds_total} steps</td>
            <td><span class="tag ${j.status === "completed" ? "tag-solid" : "tag-outline"}">${esc(friendlyStatus(j.status))}</span></td>
            <td class="mono">${esc(j.candidate_model_version || "—")}</td>
          </tr>`).join("")
        : `<tr><td colspan="4" class="empty-state">No update runs yet.</td></tr>`;
    }

    const latestJobId = (data.jobs || [])[0]?.job_id;
    const jobRounds = latestJobId ? (data.rounds || []).filter((r) => r.job_id === latestJobId) : [];
    renderLineChart(
      "svEerChart",
      [{ name: "Error Rate", points: jobRounds.filter((r) => r.fusion_val_eer != null).map((r) => ({ x: r.round_num, y: r.fusion_val_eer * 100 })) }],
      (v) => `${v.toFixed(1)}%`,
      "Run an update to see progress"
    );
    renderLineChart(
      "svLossChart",
      [
        { name: "Face", points: jobRounds.filter((r) => r.mean_face_loss != null).map((r) => ({ x: r.round_num, y: r.mean_face_loss })) },
        { name: "Voice", dash: "4 3", points: jobRounds.filter((r) => r.mean_voice_loss != null).map((r) => ({ x: r.round_num, y: r.mean_voice_loss })) },
      ],
      (v) => v.toFixed(2),
      "No data yet"
    );

    const mb = document.getElementById("svModelsBody");
    if (mb) {
      const vers = data.model_versions || [];
      mb.innerHTML = vers.length
        ? vers.map((m) => {
            const stCls = m.status === "active" ? "tag-solid" : (m.status === "previous" ? "tag-outline" : "tag");
            const action = m.status === "active"
              ? `<span class="tag tag-solid">In Use</span>`
              : `<button class="btn btn-sm" onclick="ServerUI.promoteModel('${esc(m.model_version)}')">Use This Version</button>`;
            return `<tr>
              <td class="mono" style="font-weight:600;">${esc(m.model_version)}</td>
              <td style="font-size:12.5px;color:var(--text-2);">${esc(m.source === "federated_training" ? "Shared update" : m.source)}</td>
              <td><span class="tag ${stCls}">${esc(friendlyStatus(m.status))}</span></td>
              <td class="mono">${friendlyAccuracy(m.metrics?.fusion_val?.eer)}</td>
              <td class="mono">${friendlyAccuracy(m.metrics?.fusion_test?.eer)}</td>
              <td>${action}</td>
            </tr>`;
          }).join("")
        : `<tr><td colspan="6" class="empty-state">No versions available yet.</td></tr>`;
    }
  }

  async function refreshOverview() {
    try {
      const res = await fetch("/api/fl/overview");
      const data = await res.json();
      if (data.success) renderOverview(data);
    } catch (_) {}
  }

  function connectSSE() {
    if (sse) sse.close();
    sse = new EventSource("/api/fl/events");
    const tag = document.getElementById("svSseTag");
    sse.onopen = () => { if (tag) tag.innerHTML = `<span class="dot dot-on"></span> Live`; };
    sse.onerror = () => { if (tag) tag.innerHTML = `<span class="dot"></span> Reconnecting`; };
    sse.onmessage = (msg) => {
      try {
        const ev = JSON.parse(msg.data);
        if (ev.event_type === "connected") return;
        if (ev.event_type === "model_distributed" && topology) {
          serverAnimState = "training";
          (ev.payload?.clients || []).forEach((cid, i) => setTimeout(() => topology.animatePacket(cid, "down"), i * 160));
        } else if (ev.event_type === "client_update_received" && topology && ev.client_id) {
          topology.animatePacket(ev.client_id, "up");
        } else if (ev.event_type === "aggregating") {
          serverAnimState = "aggregating";
        } else if (ev.event_type === "model_promoted" && topology) {
          serverAnimState = "idle";
          (ev.payload?.synced_clients || []).forEach((cid, i) => setTimeout(() => topology.animatePacket(cid, "down"), i * 140));
        } else if (["job_completed", "job_failed", "job_stopped"].includes(ev.event_type)) {
          serverAnimState = "idle";
        }
        refreshOverview();
      } catch (_) {}
    };
  }

  function openAddModal() {
    const m = document.getElementById("addLocationModal");
    const msg = document.getElementById("addLocMsg");
    if (msg) msg.style.display = "none";
    if (m) m.classList.add("open");
    setTimeout(() => document.getElementById("newLocName")?.focus(), 40);
  }

  function closeAddModal() {
    document.getElementById("addLocationModal")?.classList.remove("open");
  }

  async function submitCreateLocation(e) {
    e.preventDefault();
    const nameEl = document.getElementById("newLocName");
    const portEl = document.getElementById("newLocPort");
    const btn = document.getElementById("addLocSubmitBtn");
    const msg = document.getElementById("addLocMsg");
    const branch_name = (nameEl?.value || "").trim();
    const admin_username = (document.getElementById("newLocUser")?.value || "").trim() || null;
    const admin_password = (document.getElementById("newLocPass")?.value || "").trim() || null;
    const port = portEl?.value ? Number(portEl.value) : null;
    if (!branch_name) return;

    btn.disabled = true;
    btn.textContent = "Creating…";
    if (msg) msg.style.display = "none";

    try {
      const res = await fetch("/api/fl/clients/create", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ branch_name, port, auto_start: true, admin_username, admin_password }),
      });
      const d = await res.json();
      if (!res.ok || !d.success) {
        if (msg) {
          msg.style.display = "block";
          msg.innerHTML = d.auth_required
            ? `${esc(d.message)} <a href="/admin/login" style="text-decoration:underline;font-weight:600;">Sign in now</a>.`
            : esc(d.message || "Could not create location.");
        }
      } else {
        toast(`Added "${d.branch_name}" · Login: ${d.admin_username}`, 5500);
        if (msg) {
          msg.style.display = "block";
          msg.innerHTML = `<strong>Created!</strong> Save these login details:<br>URL: <a href="${esc(d.url)}" target="_blank" style="text-decoration:underline;">${esc(d.url)}</a><br>Username: <code class="mono">${esc(d.admin_username)}</code><br>Password: <code class="mono">${esc(d.initial_password)}</code>`;
        }
        if (nameEl) nameEl.value = "";
        if (portEl) portEl.value = "";
        if (document.getElementById("newLocUser")) document.getElementById("newLocUser").value = "";
        if (document.getElementById("newLocPass")) document.getElementById("newLocPass").value = "";
        refreshOverview();
        setTimeout(refreshOverview, 2500);
      }
    } catch (_) {
      if (msg) { msg.style.display = "block"; msg.textContent = "Could not reach the server. Please try again."; }
    } finally {
      btn.disabled = false;
      btn.textContent = "Create & Start Location";
    }
  }

  function openRenameModal(clientId, currentName) {
    document.getElementById("renameLocId").value = clientId;
    document.getElementById("renameLocName").value = currentName;
    document.getElementById("renameLocationModal")?.classList.add("open");
    setTimeout(() => document.getElementById("renameLocName")?.focus(), 40);
  }

  function closeRenameModal() {
    document.getElementById("renameLocationModal")?.classList.remove("open");
  }

  async function submitRenameLocation(e) {
    e.preventDefault();
    const id = document.getElementById("renameLocId").value;
    const branch_name = document.getElementById("renameLocName").value.trim();
    if (!branch_name) return;
    const res = await fetch(`/api/fl/clients/${encodeURIComponent(id)}/rename`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ branch_name }),
    });
    const d = await res.json();
    if (res.ok && d.success) {
      toast(`Renamed to "${branch_name}".`);
      closeRenameModal();
      refreshOverview();
    } else {
      toast(d.message || "Please sign in as Admin first.");
    }
  }

  async function startLocation(clientId) {
    const res = await fetch(`/api/fl/clients/${encodeURIComponent(clientId)}/start`, { method: "POST" });
    const d = await res.json();
    toast(d.message || (d.success ? "Starting location..." : "Could not start location."));
    refreshOverview();
    setTimeout(refreshOverview, 2500);
  }

  async function stopLocation(clientId) {
    const res = await fetch(`/api/fl/clients/${encodeURIComponent(clientId)}/stop`, { method: "POST" });
    const d = await res.json();
    toast(d.message || (d.success ? "Location stopped." : "Could not stop location."));
    refreshOverview();
  }

  async function removeLocation(clientId, name) {
    if (!confirm(`Remove "${name}"? This stops it and removes it from your active list.`)) return;
    const res = await fetch(`/api/fl/clients/${encodeURIComponent(clientId)}`, { method: "DELETE" });
    const d = await res.json();
    toast(d.message || (d.success ? "Location removed." : "Could not remove location."));
    refreshOverview();
  }

  function getTrainingPayload() {
    const selected = Array.from(document.querySelectorAll('input[name="trParticipant"]:checked')).map((el) => el.value);
    return {
      strategy: document.getElementById("trStrategy").value,
      start_from: document.getElementById("trStartFrom").value,
      rounds: Number(document.getElementById("trRounds").value),
      local_epochs: Number(document.getElementById("trEpochs").value),
      batch_size: Number(document.getElementById("trBatch").value),
      learning_rate: Number(document.getElementById("trLr").value),
      fedprox_mu: Number(document.getElementById("trMu").value),
      byzantine_f: Number(document.getElementById("trByzF").value),
      ldp_clip: Number(document.getElementById("trLdpClip").value),
      ldp_sigma: Number(document.getElementById("trLdpSigma").value),
      participants: selected.length ? selected : null,
    };
  }

  async function validateConfig() {
    const note = document.getElementById("trValidationNote");
    if (!note) return;
    try {
      const res = await fetch("/api/fl/validate-config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(getTrainingPayload()),
      });
      const d = await res.json();
      note.textContent = `${d.valid ? "Ready" : "Needs adjustment"} (${d.n_clients} online selected): ${d.message}`;
    } catch (_) {}
  }

  async function startTraining() {
    const res = await fetch("/api/fl/jobs/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getTrainingPayload()),
    });
    const d = await res.json();
    toast(d.message || (d.success ? "Update started!" : "Please sign in as Admin to start."));
    if (d.success) switchTab("sv-overview");
    refreshOverview();
  }

  async function stopTraining() {
    const res = await fetch("/api/fl/jobs/stop", { method: "POST" });
    const d = await res.json();
    toast(d.message || "Stopping update...");
  }

  async function promoteModel(version) {
    const res = await fetch(`/api/fl/models/${encodeURIComponent(version)}/promote`, { method: "POST" });
    const d = await res.json();
    toast(d.success ? `Updated ${(d.synced_clients || []).length} location(s) to ${version}.` : (d.message || "Could not switch version."));
    refreshOverview();
  }

  async function rollbackModel() {
    const res = await fetch("/api/fl/models/rollback", { method: "POST" });
    const d = await res.json();
    toast(d.success ? `Restored ${d.model_version}.` : (d.message || "Nothing to restore."));
    refreshOverview();
  }

  async function loadDpTable() {
    const steps = Number(document.getElementById("dpSteps")?.value || 3);
    const res = await fetch(`/api/fl/research/dp-account?steps=${steps}&delta=1e-5`);
    const d = await res.json();
    const tb = document.getElementById("dpTableBody");
    if (!tb) return;
    tb.innerHTML = (d.rows || []).map((r) => `<tr>
      <td class="mono">${r.sigma}</td>
      <td><span class="tag ${r.dp_enabled ? "tag-outline" : "tag-dashed"}">${r.dp_enabled ? "On" : "Off"}</span></td>
      <td class="mono">${r.epsilon !== null ? r.epsilon : "∞ (off)"}</td>
      <td class="mono">${r.opt_alpha ?? "—"}</td>
    </tr>`).join("");
  }

  async function runSecAggDemo() {
    const n = Number(document.getElementById("saClients")?.value || 3);
    const drop = Number(document.getElementById("saDrop")?.value || 0);
    const out = document.getElementById("secAggOut");
    if (out) out.textContent = "Running encrypted sync check…";
    const res = await fetch(`/api/fl/research/secagg-verify?n_clients=${n}&drop_count=${drop}`, { method: "POST" });
    const d = await res.json();
    if (!res.ok || !d.success) {
      if (out) out.textContent = `Could not run check: ${d.detail || d.message || "error"}`;
      return;
    }
    if (out) {
      out.innerHTML = `
        Locations: ${d.n_clients} (${d.n_survivors} active, ${d.n_dropped} offline)<br>
        Recovery error: <strong>${d.max_abs_err.toExponential(2)}</strong><br>
        Individual secrecy score: <strong>${d.max_single_upload_abs_cos.toFixed(4)}</strong> (closer to 0 = stronger)<br>
        Time: ${d.crypto_time_ms} ms
      `;
    }
  }

  async function loadBenchmarks() {
    const res = await fetch("/api/fl/research/benchmarks");
    const d = await res.json();
    const byzBody = document.getElementById("bmByzBody");
    const attacks = d.privacy_byzantine?.byzantine?.attacks_20pct || {};
    if (byzBody) {
      const rows = [];
      for (const [atk, defs] of Object.entries(attacks)) {
        for (const [def, m] of Object.entries(defs)) {
          rows.push(`<tr>
            <td class="mono">${esc(atk)}</td>
            <td class="mono">${esc(def)}</td>
            <td class="mono">${fmtPct(m.face_eer?.mean)}</td>
            <td class="mono">${fmtPct(m.voice_eer?.mean)}</td>
            <td class="mono">${fmtPct(m.fusion_eer?.mean)}</td>
            <td class="mono">${m.fusion_auc?.mean != null ? Number(m.fusion_auc.mean).toFixed(4) : "—"}</td>
            <td class="mono">${m.mal_rejection != null ? fmtPct(m.mal_rejection, 1) : "—"}</td>
          </tr>`);
        }
      }
      byzBody.innerHTML = rows.join("") || `<tr><td colspan="7" class="empty-state">No reports available.</td></tr>`;
    }

    const cvBody = document.getElementById("bmCvBody");
    const agg = d.step1_baselines?.paired_98?.aggregated || {};
    if (cvBody) {
      cvBody.innerHTML = Object.entries(agg).map(([name, m]) => `<tr>
        <td style="font-weight:600;">${esc(name)}</td>
        <td class="mono">${fmtPct(m.face_eer?.mean)}</td>
        <td class="mono">${fmtPct(m.voice_eer?.mean)}</td>
        <td class="mono">${fmtPct(m.fusion_eer?.mean)}</td>
        <td class="mono">${m.fusion_auc?.mean != null ? Number(m.fusion_auc.mean).toFixed(4) : "—"}</td>
        <td class="mono">${fmtPct(m.fusion_tar001?.mean)}</td>
      </tr>`).join("") || `<tr><td colspan="6" class="empty-state">No baseline reports available.</td></tr>`;
    }
  }

  window.ServerUI = {
    switchTab, applyPreset, validateConfig, startTraining, stopTraining,
    promoteModel, rollbackModel, loadDpTable, runSecAggDemo,
    openAddModal, closeAddModal, submitCreateLocation,
    openRenameModal, closeRenameModal, submitRenameLocation,
    startLocation, stopLocation, removeLocation,
  };

  document.addEventListener("DOMContentLoaded", () => {
    lucide.createIcons();
    topology = new FederationTopology("topologyContainer", showClientDetail);
    refreshOverview();
    connectSSE();
    setInterval(refreshOverview, 6000);
    if (new URLSearchParams(window.location.search).get("add") === "1") {
      openAddModal();
    }
  });
})();
