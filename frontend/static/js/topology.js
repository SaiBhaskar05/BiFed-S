/**
 * topology.js — Clean, non-technical monochrome hub-and-locations map.
 */
class FederationTopology {
  constructor(containerId, onSelectClient) {
    this.container = document.getElementById(containerId);
    this.onSelectClient = onSelectClient || (() => {});
    this.clients = [];
    this.selectedId = null;
    this.activeModelVersion = null;
    this.serverState = "idle";
    this._nodePositions = new Map();
    this._svg = null;
    this._packetLayer = null;
  }

  render(clients, activeModelVersion, serverState = "idle") {
    if (!this.container) return;
    this.clients = clients || [];
    this.activeModelVersion = activeModelVersion || null;
    this.serverState = serverState;

    const w = 720;
    const h = 340;
    const cx = w / 2;
    const cy = 88;
    const list = this.clients.length ? this.clients : [];

    this._nodePositions.clear();
    const n = list.length;
    const spacing = Math.min(200, (w - 80) / Math.max(n, 1));
    const startX = cx - ((n - 1) * spacing) / 2;
    const clientY = 256;

    list.forEach((c, idx) => {
      this._nodePositions.set(c.client_id, { x: startX + idx * spacing, y: clientY });
    });
    this._nodePositions.set("SERVER", { x: cx, y: cy });

    const { esc } = window.BiFedUI;
    const boxW = n > 4 ? 132 : 164;
    const edgesSvg = list.map((c) => {
      const p = this._nodePositions.get(c.client_id);
      const cls = c.status === "online" ? "topo-edge active" : "topo-edge";
      const dash = c.status === "online" ? "" : 'stroke-dasharray="5 4"';
      return `<path id="edge-${esc(c.client_id)}" class="${cls}" ${dash} d="M ${cx} ${cy + 34} C ${cx} ${cy + 95}, ${p.x} ${clientY - 95}, ${p.x} ${clientY - 38}" />`;
    }).join("");

    const nodesSvg = list.map((c) => {
      const p = this._nodePositions.get(c.client_id);
      const cls = [
        "topo-node",
        c.status === "online" ? "online" : "offline",
        c.training_state === "training" ? "training" : "",
        this.selectedId === c.client_id ? "selected" : "",
      ].filter(Boolean).join(" ");
      const stLabel = c.training_state === "training" ? "Updating" : (c.status === "online" ? "Online" : "Offline");
      const name = String(c.branch_name || c.client_id);
      const shortName = name.length > (n > 4 ? 14 : 18) ? name.slice(0, n > 4 ? 13 : 17) + "…" : name;
      return `
        <g class="${cls}" transform="translate(${p.x - boxW / 2}, ${p.y - 38})" data-cid="${esc(c.client_id)}">
          <rect width="${boxW}" height="76" rx="8" />
          <text x="14" y="27" fill="var(--text)" font-size="12.5" font-weight="600" font-family="var(--font-sans)">${esc(shortName)}</text>
          <text x="14" y="47" fill="var(--text-2)" font-size="11" font-family="var(--font-sans)">${esc(stLabel)}</text>
          <text x="14" y="63" fill="var(--text-3)" font-size="10" font-family="var(--font-sans)">Private storage</text>
        </g>`;
    }).join("");

    const serverLabel = this.serverState === "aggregating" ? "Combining" : (this.serverState === "training" ? "Updating" : "Online");
    const emptyMsg = !list.length
      ? `<text x="${cx}" y="235" text-anchor="middle" fill="var(--text-3)" font-size="13" font-family="var(--font-sans)">No locations added yet. Click “Add Location” to get started.</text>`
      : "";

    this.container.innerHTML = `
      <svg class="topo-svg" viewBox="0 0 ${w} ${h}" style="height:340px;" role="img" aria-label="Connected locations map">
        <defs>
          <pattern id="topoGrid" width="24" height="24" patternUnits="userSpaceOnUse">
            <circle cx="1" cy="1" r="0.8" fill="var(--border)" />
          </pattern>
        </defs>
        <rect width="${w}" height="${h}" fill="url(#topoGrid)" />
        <g id="topoEdges">${edgesSvg}</g>
        <g id="topoPackets"></g>
        <g class="topo-node online ${this.serverState !== "idle" ? "training" : ""}" transform="translate(${cx - 110}, ${cy - 34})">
          <rect width="220" height="68" rx="8" />
          <text x="16" y="28" fill="var(--text)" font-size="13.5" font-weight="600" font-family="var(--font-sans)">Central Hub</text>
          <text x="204" y="28" text-anchor="end" fill="var(--text-2)" font-size="11" font-family="var(--font-sans)">${esc(serverLabel)}</text>
          <text x="16" y="49" fill="var(--text-3)" font-size="11" font-family="var(--font-sans)">Coordinates updates · no photos stored</text>
        </g>
        <g id="topoClients">${nodesSvg}</g>
        ${emptyMsg}
      </svg>`;

    this._svg = this.container.querySelector("svg");
    this._packetLayer = this.container.querySelector("#topoPackets");
    this.container.querySelectorAll("[data-cid]").forEach((g) => {
      g.addEventListener("click", () => {
        this.selectedId = g.getAttribute("data-cid");
        const found = this.clients.find((x) => x.client_id === this.selectedId);
        if (found) this.onSelectClient(found);
        this.render(this.clients, this.activeModelVersion, this.serverState);
      });
    });
  }

  animatePacket(clientId, direction = "down") {
    if (!this._packetLayer || !this._svg) return;
    const edge = this._svg.querySelector(`#edge-${CSS.escape(clientId)}`);
    if (!edge || typeof edge.getTotalLength !== "function") return;
    const len = edge.getTotalLength();
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("r", "4");
    dot.setAttribute("class", "topo-packet");
    this._packetLayer.appendChild(dot);

    const start = performance.now();
    const dur = 680;
    const step = (now) => {
      const t = Math.min(1, (now - start) / dur);
      const dist = direction === "down" ? t * len : (1 - t) * len;
      const pt = edge.getPointAtLength(dist);
      dot.setAttribute("cx", pt.x);
      dot.setAttribute("cy", pt.y);
      dot.setAttribute("opacity", String(1 - Math.abs(t - 0.5) * 0.5));
      if (t < 1) requestAnimationFrame(step);
      else dot.remove();
    };
    requestAnimationFrame(step);
  }
}

window.FederationTopology = FederationTopology;
