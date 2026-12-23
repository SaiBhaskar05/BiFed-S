/**
 * portal.js — Shared theme, toast, escaping, and formatting helpers for BiFed-S monochrome UI.
 */
(function () {
  const THEME_KEY = "bifeds_theme";

  function applyTheme(theme) {
    const t = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", t);
    try { localStorage.setItem(THEME_KEY, t); } catch (_) {}
    document.querySelectorAll("[data-theme-label]").forEach((el) => {
      el.textContent = t === "dark" ? "Light" : "Dark";
    });
  }

  function initTheme() {
    let saved = "light";
    try { saved = localStorage.getItem(THEME_KEY) || "light"; } catch (_) {}
    applyTheme(saved);
  }

  function toggleTheme() {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(cur === "dark" ? "light" : "dark");
  }

  function toast(message, durationMs = 3600) {
    let wrap = document.getElementById("monoToastWrap");
    if (!wrap) {
      wrap = document.createElement("div");
      wrap.id = "monoToastWrap";
      document.body.appendChild(wrap);
    }
    const el = document.createElement("div");
    el.className = "mono-toast";
    el.textContent = message;
    wrap.appendChild(el);
    setTimeout(() => { el.remove(); }, durationMs);
  }

  function esc(val) {
    return String(val ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[ch]));
  }

  function fmtTime(epochSec) {
    if (!epochSec) return "—";
    const d = new Date(epochSec * 1000);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function fmtPct(v, digits = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return `${(Number(v) * 100).toFixed(digits)}%`;
  }

  window.BiFedUI = { initTheme, toggleTheme, applyTheme, toast, esc, fmtTime, fmtPct };
  initTheme();
})();
