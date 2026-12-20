// Shared helpers: labels, formatting, API calls, theme, icons, and SVG charts with hover tooltips.

const INPUT_LABELS = {
  yearOfBirth: "Birth year",
  isMale: "Gender",
  premier: "Premier member",
  shippingCountry: "Shipping country",
  salesPerCustomer: "Customer's past purchases",
  productType: "Product type",
  brandDesc: "Brand",
  avgGbpPrice: "Average price",
  avgDiscountValue: "Average discount",
  salesPerProduct: "Product's past sales",
  data_completeness: "Customer & product records",
};

const fmt = {
  pct: (v, d = 1) => (v == null || isNaN(v) ? "–" : `${(v * 100).toFixed(d)}%`),
  pts: (v, d = 1) => (v == null ? "–" : `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(v).toFixed(d)} pts`),
  int: (v) => (v == null ? "–" : Math.round(v).toLocaleString("en-GB")),
  num: (v, d = 2) => (v == null ? "–" : Number(v).toFixed(d)),
  compact: (v) => (v == null ? "–" : Math.abs(v) >= 1e6 ? `${(v / 1e6).toFixed(1)}M`
    : Math.abs(v) >= 1e4 ? `${(v / 1e3).toFixed(0)}K` : Math.round(v).toLocaleString("en-GB")),
  ms: (v) => (v == null ? "–" : v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Number(v).toFixed(0)} ms`),
  date: (iso) => (iso ? new Date(iso).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" }) : "–"),
  time: (iso) => (iso ? new Date(iso).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }) : "–"),
  day: (iso) => new Date(iso + "T00:00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" }),
};

function inputValueText(key, value) {
  if (value == null || value === "") return "unknown";
  if (key === "isMale") return value ? "Male" : "Female";
  if (key === "premier") return value ? "Yes" : "No";
  if (key === "avgGbpPrice") return `£${Number(value).toFixed(2)}`;
  return String(value);
}

async function api(path, options = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, credentials: "same-origin", ...options });
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON body */ }
  if (!res.ok) {
    const err = new Error(Array.isArray(body?.detail) ? body.detail.join("\n") : body?.detail || res.statusText);
    err.status = res.status;
    err.details = Array.isArray(body?.detail) ? body.detail : [err.message];
    throw err;
  }
  return body;
}

function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null) node.append(c.nodeType ? c : document.createTextNode(c));
  return node;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ------------------------------------------------------------------ icons (inline SVG, stroke = currentColor)
const ICON_PATHS = {
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 4-6 8-6s8 2 8 6"/>',
  bag: '<path d="M5 8h14l-1 13H6L5 8z"/><path d="M9 8V6a3 3 0 0 1 6 0v2"/>',
  sparkles: '<path d="M12 3l1.8 4.7L18.5 9.5l-4.7 1.8L12 16l-1.8-4.7L5.5 9.5l4.7-1.8L12 3z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15z"/>',
  chart: '<path d="M3 3v18h18"/><path d="M7 14l4-4 3 3 5-6"/>',
  bars: '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>',
  gauge: '<path d="M4 16a8 8 0 1 1 16 0"/><path d="M12 16l4-5"/>',
  layers: '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/>',
  activity: '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
  home: '<path d="M3 11l9-8 9 8"/><path d="M5 10v10h14V10"/>',
  history: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l3 2"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  moon: '<path d="M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10z"/>',
  monitor: '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/>',
  dice: '<rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="8.5" cy="8.5" r="1"/><circle cx="15.5" cy="15.5" r="1"/><circle cx="15.5" cy="8.5" r="1"/><circle cx="8.5" cy="15.5" r="1"/>',
  refresh: '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><path d="M21 3v5h-5"/>',
  download: '<path d="M12 3v12M7 10l5 5 5-5M4 21h16"/>',
  upload: '<path d="M12 15V3M7 8l5-5 5 5M4 21h16"/>',
  cpu: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
  copy: '<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/>',
  logout: '<path d="M15 4h4v16h-4M10 17l5-5-5-5M15 12H3"/>',
  lock: '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
};
function icon(name, size = 16) {
  return `<svg class="icon" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON_PATHS[name] || ""}</svg>`;
}
function iconEl(name, size) { const s = document.createElement("span"); s.style.display = "inline-flex"; s.innerHTML = icon(name, size); return s; }

// ------------------------------------------------------------------ theme toggle (system -> light -> dark)
const Theme = (() => {
  const order = ["system", "light", "dark"];
  const icons = { system: "monitor", light: "sun", dark: "moon" };
  function current() { try { return localStorage.getItem("theme") || "system"; } catch { return "system"; } }
  function apply(mode) {
    if (mode === "system") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = mode;
    try { mode === "system" ? localStorage.removeItem("theme") : localStorage.setItem("theme", mode); } catch { /* storage unavailable */ }
    document.querySelectorAll("[data-theme-toggle]").forEach((b) => {
      b.innerHTML = icon(icons[mode], 17);
      b.title = `Theme: ${mode} (click to change)`;
      b.setAttribute("aria-label", b.title);
    });
  }
  function init() {
    document.querySelectorAll("[data-theme-toggle]").forEach((b) =>
      b.addEventListener("click", () => apply(order[(order.indexOf(current()) + 1) % order.length])));
    apply(current());
  }
  return { init };
})();
document.addEventListener("DOMContentLoaded", Theme.init);

// ------------------------------------------------------------------ charts
const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  let tip;

  function svgEl(tag, attrs = {}, parent) {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v != null) node.setAttribute(k, v);
    if (parent) parent.appendChild(node);
    return node;
  }
  function text(parent, x, y, content, attrs = {}) {
    const t = svgEl("text", { x, y, ...attrs }, parent);
    t.textContent = content;
    return t;
  }

  function showTip(html, evt) {
    if (!tip) { tip = h("div", { class: "viz-tooltip", role: "status" }); document.body.appendChild(tip); }
    tip.innerHTML = html;
    tip.hidden = false;
    const pad = 14, r = tip.getBoundingClientRect();
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - pad;
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${Math.max(8, y)}px`;
  }
  function hideTip() { if (tip) tip.hidden = true; }
  function hover(target, html, mark) {
    target.addEventListener("mousemove", (e) => { mark?.classList.add("hover"); showTip(typeof html === "function" ? html(e) : html, e); });
    target.addEventListener("mouseleave", () => { mark?.classList.remove("hover"); hideTip(); });
  }

  function niceStep(span, count) {
    const raw = span / count, mag = 10 ** Math.floor(Math.log10(raw || 1));
    const n = raw / mag;
    return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * mag;
  }
  function ticks(min, max, count = 4) {
    const step = niceStep(max - min || 1, count), out = [];
    for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + step * 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }

  // Re-render on container resize so charts stay crisp at any width (and draw once a hidden tab is shown).
  function responsive(container, draw) {
    container.classList.add("chart");
    if (container._ro) container._ro.disconnect();
    let lastWidth = 0;
    const run = () => {
      const w = Math.floor(container.clientWidth);
      if (!w || w === lastWidth) return;
      lastWidth = w;
      container.innerHTML = "";
      draw(w);
    };
    container._ro = new ResizeObserver(run);
    container._ro.observe(container);
    run();
  }

  // Rounded data-end, square at the baseline. dir = +1 grows right, -1 grows left.
  function hBarPath(x0, x1, y, hgt) {
    const dir = x1 >= x0 ? 1 : -1, len = Math.abs(x1 - x0);
    const r = Math.min(4, len, hgt / 2);
    return `M${x0},${y}H${x1 - dir * r}Q${x1},${y} ${x1},${y + r}V${y + hgt - r}Q${x1},${y + hgt} ${x1 - dir * r},${y + hgt}H${x0}Z`;
  }
  function colPath(x, w, yTop, yBase) {
    const r = Math.min(4, w / 2, Math.max(0, yBase - yTop));
    return `M${x},${yBase}V${yTop + r}Q${x},${yTop} ${x + r},${yTop}H${x + w - r}Q${x + w},${yTop} ${x + w},${yTop + r}V${yBase}Z`;
  }
  function truncate(label, maxChars) { return label.length > maxChars ? label.slice(0, maxChars - 1) + "…" : label; }

  /** Horizontal bars. rows: [{label, value, tip?, color?}] */
  function bars(container, rows, { format = fmt.int, color = "var(--series-1)", labelWidth = 130, max } = {}) {
    responsive(container, (W) => {
      if (!rows.length) { container.append(h("div", { class: "empty", style: "min-height:110px" }, "No data yet")); return; }
      const rowH = 28, barH = 16, valueW = 64;
      const lw = Math.min(labelWidth, W * 0.45), maxChars = Math.floor((lw - 10) / 6.2);
      const H = rows.length * rowH;
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, container);
      const m = (max ?? Math.max(...rows.map((r) => r.value), 0)) || 1;
      const scale = (v) => (v / m) * (W - lw - valueW);
      svgEl("line", { x1: lw, x2: lw, y1: 0, y2: H, class: "baseline" }, svg);
      rows.forEach((r, i) => {
        const y = i * rowH + (rowH - barH) / 2;
        const lbl = text(svg, lw - 8, y + barH / 2 + 4, truncate(r.label, maxChars), { "text-anchor": "end", class: "label-primary" });
        if (r.label.length > maxChars) svgEl("title", {}, lbl).textContent = r.label;
        const w = Math.max(scale(r.value), r.value > 0 ? 1 : 0);
        const mark = svgEl("path", { d: hBarPath(lw, lw + w, y, barH), fill: r.color || color, class: "mark" }, svg);
        text(svg, lw + w + 6, y + barH / 2 + 4, format(r.value));
        hover(svgEl("rect", { x: 0, y: i * rowH, width: W, height: rowH, class: "hit" }, svg),
          r.tip || `<b>${escapeHtml(r.label)}</b><br>${format(r.value)}`, mark);
      });
    });
  }

  /** Vertical columns. rows: [{label, value, tip?}] */
  function columns(container, rows, { format = fmt.int, axisFormat = fmt.compact, height = 220, color = "var(--series-1)", labelEvery } = {}) {
    responsive(container, (W) => {
      const left = 40, bottom = 24, top = 8;
      const H = height, plotW = W - left - 4, plotH = H - top - bottom;
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, container);
      const maxV = Math.max(...rows.map((r) => r.value), 0);
      const tk = ticks(0, maxV || 1, 4);
      const topV = tk[tk.length - 1];
      const y = (v) => top + plotH - (v / topV) * plotH;
      const g = svgEl("g", { class: "grid" }, svg);
      tk.forEach((t) => {
        svgEl("line", { x1: left, x2: W, y1: y(t), y2: y(t) }, g);
        text(svg, left - 6, y(t) + 4, axisFormat(t), { "text-anchor": "end" });
      });
      svgEl("line", { x1: left, x2: W, y1: y(0), y2: y(0), class: "baseline" }, svg);
      const band = plotW / rows.length, bw = Math.min(24, band - 2);
      const every = labelEvery || Math.ceil(rows.length / Math.max(1, Math.floor(plotW / 56)));
      rows.forEach((r, i) => {
        const x = left + i * band + (band - bw) / 2;
        const mark = r.value > 0 ? svgEl("path", { d: colPath(x, bw, y(r.value), y(0)), fill: r.color || color, class: "mark" }, svg) : null;
        if (i % every === 0) text(svg, x + bw / 2, H - 6, r.label, { "text-anchor": "middle" });
        hover(svgEl("rect", { x: left + i * band, y: top, width: band, height: plotH, class: "hit" }, svg),
          r.tip || `<b>${escapeHtml(r.label)}</b><br>${format(r.value)}`, mark);
      });
    });
  }

  /** Lines. series: [{name, color, points:[{x,y}], dots?}] */
  function lines(container, series, { xDomain, yDomain, xFormat = (v) => v, yFormat = (v) => v, xLabel, yLabel, reference, height = 260 } = {}) {
    responsive(container, (W) => {
      const left = 44, bottom = xLabel ? 38 : 24, top = 10, right = 12;
      const H = height, plotW = W - left - right, plotH = H - top - bottom;
      const all = series.flatMap((s) => s.points);
      const [x0, x1] = xDomain || [Math.min(...all.map((p) => p.x)), Math.max(...all.map((p) => p.x))];
      const [y0, y1] = yDomain || [Math.min(...all.map((p) => p.y)), Math.max(...all.map((p) => p.y))];
      const sx = (v) => left + ((v - x0) / (x1 - x0 || 1)) * plotW;
      const sy = (v) => top + plotH - ((v - y0) / (y1 - y0 || 1)) * plotH;
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, container);
      const g = svgEl("g", { class: "grid" }, svg);
      ticks(y0, y1, 4).filter((t) => t >= y0 - 1e-9 && t <= y1 + 1e-9).forEach((t) => {
        svgEl("line", { x1: left, x2: W - right, y1: sy(t), y2: sy(t) }, g);
        text(svg, left - 6, sy(t) + 4, yFormat(t), { "text-anchor": "end" });
      });
      ticks(x0, x1, Math.max(2, Math.floor(plotW / 70))).filter((t) => t >= x0 - 1e-9 && t <= x1 + 1e-9).forEach((t) => {
        text(svg, sx(t), top + plotH + 16, xFormat(t), { "text-anchor": "middle" });
      });
      svgEl("line", { x1: left, x2: W - right, y1: top + plotH, y2: top + plotH, class: "baseline" }, svg);
      if (xLabel) text(svg, left + plotW / 2, H - 4, xLabel, { "text-anchor": "middle" });
      if (yLabel) text(svg, -(top + plotH / 2), 11, yLabel, { transform: "rotate(-90)", "text-anchor": "middle" });
      if (reference) {
        svgEl("line", { x1: sx(reference.from[0]), y1: sy(reference.from[1]), x2: sx(reference.to[0]), y2: sy(reference.to[1]), stroke: "var(--axis)", "stroke-width": 1 }, svg);
        if (reference.label) text(svg, sx(reference.labelAt[0]), sy(reference.labelAt[1]), reference.label);
      }
      for (const s of series) {
        const d = s.points.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("");
        svgEl("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
        if (s.dots) s.points.forEach((p) => svgEl("circle", { cx: sx(p.x), cy: sy(p.y), r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2 }, svg));
      }
      const cross = svgEl("line", { y1: top, y2: top + plotH, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" }, svg);
      const dots = series.map((s) => svgEl("circle", { r: 4.5, fill: s.color, stroke: "var(--surface)", "stroke-width": 2, visibility: "hidden" }, svg));
      const hit = svgEl("rect", { x: left, y: top, width: plotW, height: plotH, class: "hit" }, svg);
      hit.addEventListener("mousemove", (e) => {
        const rect = svg.getBoundingClientRect();
        const xv = x0 + ((e.clientX - rect.left) * (W / rect.width) - left) / plotW * (x1 - x0);
        let html = "";
        series.forEach((s, i) => {
          const p = s.points.reduce((a, b) => (Math.abs(b.x - xv) < Math.abs(a.x - xv) ? b : a));
          dots[i].setAttribute("cx", sx(p.x)); dots[i].setAttribute("cy", sy(p.y)); dots[i].setAttribute("visibility", "visible");
          if (i === 0) { cross.setAttribute("x1", sx(p.x)); cross.setAttribute("x2", sx(p.x)); html += `<b>${xLabel ? escapeHtml(xLabel) + ": " : ""}${xFormat(p.x)}</b>`; }
          html += `<div class="row"><i style="background:${s.color}"></i>${escapeHtml(s.name)}: ${yFormat(p.y)}</div>`;
        });
        cross.setAttribute("visibility", "visible");
        showTip(html, e);
      });
      hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); hideTip(); });
    });
  }

  /** Grouped horizontal bars. rows: [{label, values:{key: v}, extra?}], keys: [{key, name, color}] */
  function groupedBars(container, rows, keys, { format = fmt.pct, labelWidth = 110 } = {}) {
    responsive(container, (W) => {
      const barH = 10, gap = 2, groupGap = 12, valueW = 52;
      const groupH = keys.length * barH + (keys.length - 1) * gap + groupGap;
      const H = rows.length * groupH;
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img" }, container);
      const m = Math.max(...rows.flatMap((r) => keys.map((k) => r.values[k.key]))) || 1;
      const scale = (v) => (v / m) * (W - labelWidth - valueW);
      svgEl("line", { x1: labelWidth, x2: labelWidth, y1: 0, y2: H, class: "baseline" }, svg);
      rows.forEach((r, i) => {
        const gy = i * groupH + groupGap / 2;
        text(svg, labelWidth - 8, gy + (groupH - groupGap) / 2 + 4, r.label, { "text-anchor": "end", class: "label-primary" });
        keys.forEach((k, j) => {
          const y = gy + j * (barH + gap), v = r.values[k.key];
          svgEl("path", { d: hBarPath(labelWidth, labelWidth + scale(v), y, barH), fill: k.color, class: "mark" }, svg);
          text(svg, labelWidth + scale(v) + 6, y + barH - 1, format(v));
        });
        hover(svgEl("rect", { x: 0, y: i * groupH, width: W, height: groupH, class: "hit" }, svg),
          `<b>${escapeHtml(r.label)}</b>` + keys.map((k) => `<div class="row"><i style="background:${k.color}"></i>${escapeHtml(k.name)}: ${format(r.values[k.key])}</div>`).join("") + (r.extra || ""));
      });
    });
  }

  /** Semicircle gauge for a probability, with a threshold tick. */
  function gauge(container, p, { threshold = 0.5, color = "var(--accent)", label = "probability of return" } = {}) {
    container.innerHTML = "";
    const W = 220, H = 132, cx = 110, cy = 112, r = 92, sw = 16;
    const pt = (q, rad = r) => [cx + rad * Math.cos(Math.PI * (1 - q)), cy - rad * Math.sin(Math.PI * (1 - q))];
    const arc = (q0, q1) => { const [x0, y0] = pt(q0), [x1, y1] = pt(q1); return `M${x0},${y0}A${r},${r} 0 0 1 ${x1},${y1}`; };
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${fmt.pct(p)} ${label}` }, container);
    svgEl("path", { d: arc(0, 1), fill: "none", stroke: "var(--surface-3)", "stroke-width": sw, "stroke-linecap": "round" }, svg);
    if (p > 0.002) svgEl("path", { d: arc(0, Math.min(p, 0.999)), fill: "none", stroke: color, "stroke-width": sw, "stroke-linecap": "round" }, svg);
    const [tx0, ty0] = pt(threshold, r - sw / 2 - 4), [tx1, ty1] = pt(threshold, r + sw / 2 + 4);
    svgEl("line", { x1: tx0, y1: ty0, x2: tx1, y2: ty1, stroke: "var(--text-primary)", "stroke-width": 2, "stroke-linecap": "round" }, svg);
    text(svg, cx, cy - 18, fmt.pct(p), { "text-anchor": "middle", class: "gauge-value" });
    text(svg, cx, cy + 2, label, { "text-anchor": "middle", class: "gauge-label" });
  }

  /** SHAP waterfall: average purchase -> each input's step -> prediction (probability axis). */
  function waterfall(container, ex, { finalProbability } = {}) {
    responsive(container, (W) => {
      const factors = ex.factors.filter((f) => Math.abs(f.impact_pp) >= 0.05);
      const final = finalProbability ?? ex.final_probability;
      const narrow = W < 520;
      const lw = narrow ? 128 : 190, right = 62, rowH = 38, barH = 16, top = 22;
      const rows = factors.length + 2, H = top + rows * rowH + 6;
      const values = [ex.base_probability, final, ...factors.flatMap((f) => [f.start, f.end])];
      let lo = Math.min(...values), hi = Math.max(...values);
      const padV = Math.max(0.02, (hi - lo) * 0.08);
      lo = Math.max(0, lo - padV); hi = Math.min(1, hi + padV);
      const plotW = W - lw - right;
      const sx = (v) => lw + ((v - lo) / (hi - lo || 1)) * plotW;
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": "How each input moved the estimate" }, container);
      const g = svgEl("g", { class: "grid" }, svg);
      ticks(lo, hi, narrow ? 3 : 5).filter((t) => t >= lo - 1e-9 && t <= hi + 1e-9).forEach((t) => {
        svgEl("line", { x1: sx(t), x2: sx(t), y1: top - 4, y2: H - 4 }, g);
        text(svg, sx(t), 12, fmt.pct(t, 0), { "text-anchor": "middle" });
      });
      const rowY = (i) => top + i * rowH;
      const labelRow = (i, title, sub, strong) => {
        const y = rowY(i) + rowH / 2;
        text(svg, lw - 12, sub ? y - 2 : y + 4, truncate(title, narrow ? 18 : 28), { "text-anchor": "end", class: strong ? "label-strong" : "label-primary" });
        if (sub) text(svg, lw - 12, y + 12, truncate(sub, narrow ? 18 : 28), { "text-anchor": "end" });
      };
      const marker = (i, v, label, tipHtml) => {
        const y = rowY(i) + rowH / 2;
        svgEl("line", { x1: sx(v), x2: sx(v), y1: y - 11, y2: y + 11, stroke: "var(--text-primary)", "stroke-width": 2, "stroke-linecap": "round" }, svg);
        svgEl("circle", { cx: sx(v), cy: y, r: 5, fill: "var(--text-primary)", stroke: "var(--surface)", "stroke-width": 2 }, svg);
        text(svg, sx(v) + 10, y + 4, label, { class: "label-strong" });
        hover(svgEl("rect", { x: 0, y: rowY(i), width: W, height: rowH, class: "hit" }, svg), tipHtml);
      };
      labelRow(0, "Average purchase", "starting point", true);
      marker(0, ex.base_probability, fmt.pct(ex.base_probability), `<b>Average purchase</b><br>The model's average prediction: ${fmt.pct(ex.base_probability)}`);
      factors.forEach((f, k) => {
        const i = k + 1, y = rowY(i) + (rowH - barH) / 2, up = f.impact_pp > 0;
        labelRow(i, f.label, f.value_text);
        const x0 = sx(f.start), x1 = sx(f.end);
        const x1v = Math.abs(x1 - x0) < 2 ? x0 + (up ? 2 : -2) : x1;
        const mark = svgEl("path", { d: hBarPath(x0, x1v, y, barH), fill: up ? "var(--raise)" : "var(--lower)", class: "mark" }, svg);
        svgEl("line", { x1: x1v, x2: x1v, y1: y + barH, y2: rowY(i + 1) + (rowH - barH) / 2, stroke: "var(--axis)", "stroke-width": 1 }, svg);
        // Value label beyond the bar's end; a lowering bar near the left edge puts it on the right instead.
        const leftRoom = Math.min(x0, x1v) - lw > 52;
        const onLeft = !up && leftRoom;
        text(svg, onLeft ? Math.min(x0, x1v) - 6 : Math.max(x0, x1v) + 6, y + barH / 2 + 4, fmt.pts(f.impact_pp),
          { "text-anchor": onLeft ? "end" : "start" });
        hover(svgEl("rect", { x: 0, y: rowY(i), width: W, height: rowH, class: "hit" }, svg),
          `<b>${escapeHtml(f.label)}: ${escapeHtml(f.value_text)}</b><br>${up ? "Raises" : "Lowers"} the estimate by ${Math.abs(f.impact_pp).toFixed(1)} pts<br>${fmt.pct(f.start)} → ${fmt.pct(f.end)} · SHAP ${f.shap.toFixed(3)} log-odds`, mark);
      });
      labelRow(rows - 1, "This prediction", "", true);
      marker(rows - 1, final, fmt.pct(final), `<b>This prediction</b><br>${fmt.pct(final)} probability of return`);
    });
  }

  /** SHAP beeswarm: one row per feature, a dot per sampled event, colour = feature value (low -> high). */
  function beeswarm(container, data, { labelWidth = 200 } = {}) {
    const ramp = ["var(--seq-1)", "var(--seq-2)", "var(--seq-3)", "var(--seq-4)", "var(--seq-5)"];
    responsive(container, (W) => {
      const lw = Math.min(labelWidth, W * 0.38), maxChars = Math.floor((lw - 10) / 6.2);
      const rowH = 34, top = 6, bottom = 34, right = 10;
      const H = top + data.length * rowH + bottom, plotW = W - lw - right;
      const m = Math.max(...data.flatMap((d) => d.points.map((p) => Math.abs(p.shap)))) * 1.05 || 1;
      const sx = (v) => lw + ((v + m) / (2 * m)) * plotW;
      const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, height: H, role: "img", "aria-label": "SHAP beeswarm" }, container);
      const g = svgEl("g", { class: "grid" }, svg);
      ticks(-m, m, 4).forEach((t) => {
        if (t < -m || t > m) return;
        svgEl("line", { x1: sx(t), x2: sx(t), y1: top, y2: top + data.length * rowH }, g);
        text(svg, sx(t), top + data.length * rowH + 14, (t > 0 ? "+" : "") + t.toFixed(1), { "text-anchor": "middle" });
      });
      svgEl("line", { x1: sx(0), x2: sx(0), y1: top, y2: top + data.length * rowH, class: "baseline" }, svg);
      text(svg, lw + plotW / 2, H - 4, "SHAP value (← lowers return risk · raises return risk →)", { "text-anchor": "middle" });
      data.forEach((d, i) => {
        const cy = top + i * rowH + rowH / 2;
        const lbl = text(svg, lw - 10, cy + 4, truncate(d.feature, maxChars), { "text-anchor": "end", class: "label-primary" });
        if (d.feature.length > maxChars) svgEl("title", {}, lbl).textContent = d.feature;
        const buckets = new Map();
        const pts = [...d.points].sort((a, b) => a.shap - b.shap);
        for (const p of pts) {
          const x = sx(p.shap), key = Math.round(x / 4);
          const n = buckets.get(key) || 0;
          buckets.set(key, n + 1);
          const offset = n === 0 ? 0 : Math.ceil(n / 2) * 3.2 * (n % 2 ? 1 : -1);
          if (Math.abs(offset) > rowH / 2 - 4) continue;
          const fill = p.norm == null ? "var(--axis)" : ramp[Math.min(4, Math.floor(p.norm * 5))];
          svgEl("circle", { cx: x, cy: cy + offset, r: 2.6, fill, "fill-opacity": 0.9 }, svg);
        }
        const hit = svgEl("rect", { x: 0, y: cy - rowH / 2, width: W, height: rowH, class: "hit" }, svg);
        hover(hit, (e) => {
          const rect = svg.getBoundingClientRect();
          const xv = ((e.clientX - rect.left) * (W / rect.width) - lw) / plotW * 2 * m - m;
          const p = d.points.reduce((a, b) => (Math.abs(b.shap - xv) < Math.abs(a.shap - xv) ? b : a));
          const mean = d.points.reduce((s, q) => s + Math.abs(q.shap), 0) / d.points.length;
          return `<b>${escapeHtml(d.feature)}</b><br>Nearest event: value ${p.value ?? "missing"}, SHAP ${p.shap >= 0 ? "+" : ""}${p.shap.toFixed(3)}<br>Mean |SHAP| ${mean.toFixed(3)}`;
        });
      });
    });
  }

  function legend(items) {
    return h("div", { class: "legend" }, items.map((it) =>
      h("span", {}, h("i", { class: it.line ? "line" : "", style: `background:${it.color}` }), it.name)));
  }

  /** Adds a "Table" toggle to a card header that shows the chart's data as a table. */
  function tableToggle(card, headers, rows) {
    const head = card.querySelector(".card-head");
    card.querySelector(".table-toggle")?.remove();
    card.querySelector(".chart-table")?.remove();
    const wrap = h("div", { class: "chart-table", hidden: true });
    wrap.append(h("table", {},
      h("thead", {}, h("tr", {}, headers.map((t, i) => h("th", { class: i ? "num" : "" }, t)))),
      h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c, i) => h("td", { class: i ? "num" : "" }, c)))))));
    const btn = h("button", { class: "btn btn-sm table-toggle", type: "button", "aria-expanded": "false" }, "Table");
    btn.addEventListener("click", () => {
      wrap.hidden = !wrap.hidden;
      btn.setAttribute("aria-expanded", String(!wrap.hidden));
      btn.textContent = wrap.hidden ? "Table" : "Hide table";
    });
    head.append(btn);
    card.append(wrap);
  }

  return { bars, columns, lines, groupedBars, gauge, waterfall, beeswarm, legend, tableToggle, showTip, hideTip };
})();
