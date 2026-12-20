const $ = (id) => document.getElementById(id);
let schema;
let current = null;            // last prediction shown
const state = { isMale: false, premier: false };
const history = [];

const NUMERIC_FIELDS = {
  yearOfBirth: { step: 1, optional: true, placeholder: "Unknown" },
  salesPerCustomer: { step: 1 },
  avgGbpPrice: { step: 0.01, prefix: "£" },
  avgDiscountValue: { step: 0.01 },
  salesPerProduct: { step: 1 },
};
const LAYOUT = {
  "customer-fields": ["yearOfBirth", "isMale", "shippingCountry", "premier", "salesPerCustomer"],
  "product-fields": ["productType", "brandDesc", "avgGbpPrice", "avgDiscountValue", "salesPerProduct"],
};
const PRESETS = {
  high: { yearOfBirth: 1982, isMale: true, premier: false, shippingCountry: "Country_B", salesPerCustomer: 5,
    productType: "productType_B", brandDesc: "Brand_C", avgGbpPrice: 89.52, avgDiscountValue: 17.27, salesPerProduct: 300 },
  low: { yearOfBirth: 1976, isMale: true, premier: false, shippingCountry: "Country_G", salesPerCustomer: 5,
    productType: "productType_J", brandDesc: "Brand_K", avgGbpPrice: 9.99, avgDiscountValue: 13, salesPerProduct: 1000 },
};
const RISK = {
  low: { color: "var(--good)", text: "Low risk", glyph: "✓" },
  medium: { color: "var(--warning)", text: "Medium risk", glyph: "!" },
  high: { color: "var(--critical)", text: "High risk", glyph: "▲" },
};

// ---------------------------------------------------------------- form building
function fmtRange(key, v) { return key === "avgGbpPrice" ? `£${v.toFixed(0)}` : Number.isInteger(v) ? String(v) : v.toFixed(1); }

function numericField(key) {
  const s = schema.inputs.numeric[key], cfg = NUMERIC_FIELDS[key];
  const input = h("input", { id: key, name: key, type: "number", step: cfg.step, min: s.min, max: s.max,
    placeholder: cfg.placeholder, inputmode: cfg.step === 1 ? "numeric" : "decimal", required: !cfg.optional });
  const wrap = h("div", { class: `input-wrap${cfg.prefix ? " has-prefix" : ""}` }, cfg.prefix ? h("span", { class: "prefix" }, cfg.prefix) : null, input);
  const hint = `Typical ${fmtRange(key, s.p01)} – ${fmtRange(key, s.p99)}${cfg.optional ? " · leave empty if unknown" : ""}`;
  return h("div", { class: "field", "data-key": key }, h("label", { for: key }, INPUT_LABELS[key]), wrap, h("div", { class: "hint" }, hint));
}
function selectField(key) {
  const select = h("select", { id: key, name: key }, schema.categories[key].map((c) => h("option", { value: c }, c)));
  return h("div", { class: "field", "data-key": key }, h("label", { for: key }, INPUT_LABELS[key]), select);
}
function toggleField(key, options) {
  const seg = h("div", { class: "seg", role: "group", "aria-label": INPUT_LABELS[key] },
    options.map(([label, value]) => h("button", { type: "button", "data-value": String(value),
      onclick: () => { state[key] = value; syncToggles(); } }, label)));
  return h("div", { class: "field", "data-key": key }, h("label", {}, INPUT_LABELS[key]), seg);
}
function syncToggles() {
  document.querySelectorAll(".seg").forEach((seg) => {
    const key = seg.closest(".field").dataset.key;
    seg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.value === String(state[key]))));
  });
}
function buildForm() {
  for (const [containerId, keys] of Object.entries(LAYOUT)) {
    const c = $(containerId);
    for (const key of keys) {
      if (key === "isMale") c.append(toggleField(key, [["Female", false], ["Male", true]]));
      else if (key === "premier") c.append(toggleField(key, [["No", false], ["Yes", true]]));
      else if (schema.categories[key]) c.append(selectField(key));
      else c.append(numericField(key));
    }
  }
}

// ---------------------------------------------------------------- filling the form
function fill(values) {
  for (const key of Object.keys(NUMERIC_FIELDS)) $(key).value = values[key] ?? "";
  for (const key of Object.keys(schema.categories)) $(key).value = values[key];
  state.isMale = !!values.isMale; state.premier = !!values.premier;
  syncToggles();
  clearErrors();
}
function typicalValues() {
  const mostCommon = (key) => Object.entries(schema.inputs.category_share[key]).sort((a, b) => b[1] - a[1])[0][0];
  const n = schema.inputs.numeric, v = { isMale: false, premier: false };
  for (const key of Object.keys(NUMERIC_FIELDS)) v[key] = ["avgGbpPrice", "avgDiscountValue"].includes(key) ? +n[key].median.toFixed(2) : Math.round(n[key].median);
  for (const key of Object.keys(schema.categories)) v[key] = mostCommon(key);
  return v;
}
function randomValues() {
  const pick = (key) => {
    const entries = Object.entries(schema.inputs.category_share[key]);
    let r = Math.random();
    for (const [k, share] of entries) if ((r -= share) <= 0) return k;
    return entries[0][0];
  };
  const between = (a, b) => a + Math.random() * (b - a), n = schema.inputs.numeric;
  return {
    yearOfBirth: Math.round(between(1965, 2004)),
    salesPerCustomer: Math.round(Math.exp(between(0, Math.log(n.salesPerCustomer.p99)))),
    avgGbpPrice: +Math.exp(between(Math.log(n.avgGbpPrice.p01), Math.log(n.avgGbpPrice.p99))).toFixed(2),
    avgDiscountValue: +between(n.avgDiscountValue.p01, n.avgDiscountValue.p99).toFixed(2),
    salesPerProduct: Math.round(Math.exp(between(Math.log(n.salesPerProduct.p01), Math.log(n.salesPerProduct.p99)))),
    shippingCountry: pick("shippingCountry"), productType: pick("productType"), brandDesc: pick("brandDesc"),
    isMale: Math.random() < schema.inputs.binary_share.isMale, premier: Math.random() < schema.inputs.binary_share.premier,
  };
}

// ---------------------------------------------------------------- validation
function clearErrors() {
  document.querySelectorAll(".field.error").forEach((f) => { f.classList.remove("error"); f.querySelector(".err")?.remove(); });
  $("form-error").hidden = true;
}
function fieldError(key, message) {
  const f = document.querySelector(`.field[data-key="${key}"]`);
  if (!f) return false;
  f.classList.add("error");
  f.querySelector(".err")?.remove();
  f.append(h("div", { class: "err" }, message));
  return true;
}
function collect() {
  clearErrors();
  const payload = { isMale: state.isMale, premier: state.premier };
  let ok = true;
  for (const key of Object.keys(NUMERIC_FIELDS)) {
    const raw = $(key).value.trim(), s = schema.inputs.numeric[key];
    if (raw === "") {
      if (NUMERIC_FIELDS[key].optional) { payload[key] = null; continue; }
      fieldError(key, "Required"); ok = false; continue;
    }
    const v = Number(raw);
    if (!Number.isFinite(v)) { fieldError(key, "Enter a number"); ok = false; continue; }
    if (NUMERIC_FIELDS[key].step === 1 && !Number.isInteger(v)) { fieldError(key, "Enter a whole number"); ok = false; continue; }
    if (v < s.min || v > s.max) { fieldError(key, `Must be between ${s.min} and ${s.max}`); ok = false; continue; }
    payload[key] = v;
  }
  for (const key of Object.keys(schema.categories)) payload[key] = $(key).value;
  if (!ok) document.querySelector(".field.error input, .field.error select")?.focus();
  return ok ? payload : null;
}

// ---------------------------------------------------------------- results
function showResult(r, payload) {
  current = { ...r, payload };
  $("result-empty").hidden = true;
  for (const id of ["result-card", "shap-card"]) $(id).hidden = false;

  const risk = RISK[r.risk];
  Charts.gauge($("gauge"), r.probability, { threshold: r.threshold, color: risk.color });
  const badge = $("risk-badge");
  badge.className = `badge ${r.risk}`;
  badge.innerHTML = "";
  badge.append(h("span", { class: "dot", style: `background:${risk.color}` }), `${risk.glyph} ${risk.text}`);
  const margin = Math.abs(r.probability - r.threshold);
  $("verdict").textContent = r.label ? "Likely to be returned" : "Likely to be kept";
  $("verdict-sub").textContent = margin < 0.05
    ? `Borderline: only ${(margin * 100).toFixed(1)} points from the ${fmt.pct(r.threshold, 0)} decision threshold.`
    : `${fmt.pct(r.probability)} is ${r.label ? "above" : "below"} the ${fmt.pct(r.threshold, 0)} decision threshold.`;
  const facts = $("facts");
  facts.innerHTML = "";
  const vsAvg = (r.probability - r.explanation.base_probability) * 100;
  facts.append(
    h("span", {}, "Average purchase ", h("b", {}, fmt.pct(r.explanation.base_probability))),
    h("span", {}, "Difference ", h("b", {}, fmt.pts(vsAvg))),
    h("span", {}, "Prediction ", h("b", {}, `#${r.id}`)),
  );

  Charts.waterfall($("waterfall"), r.explanation, { finalProbability: r.probability });
  loadAiExplanation(r.id);
  addHistory(r, payload);
}

async function loadAiExplanation(id, refresh = false) {
  const card = $("ai-card"), body = $("ai-body"), foot = $("ai-foot");
  if (!schema.ai.configured) {
    card.hidden = false; foot.hidden = true;
    body.innerHTML = "";
    body.append(h("p", { class: "note", html: `AI summaries are turned off. Add <code>GROQ_API_KEY</code> and <code>GROQ_MODEL</code> to the <code>.env</code> file to switch them on. The SHAP chart below still shows exactly why the model answered this way.` }));
    return;
  }
  card.hidden = false; foot.hidden = true;
  body.innerHTML = "";
  body.append(h("div", { class: "shimmer", "aria-label": "Writing the explanation" }, h("span"), h("span"), h("span"), h("span")));
  try {
    const res = await api(`/api/predictions/${id}/ai-explanation${refresh ? "?refresh=true" : ""}`, { method: "POST" });
    if (current?.id !== id) return;   // a newer prediction replaced this one
    body.innerHTML = "";
    body.append(h("p", { class: "ai-text" }, res.text));
    $("ai-model").textContent = `Written by ${res.model}${schema.ai.provider ? ` on ${schema.ai.provider}` : ""}${res.cached ? " (saved)" : ""} · AI can make mistakes; the chart below is exact.`;
    foot.hidden = false;
  } catch (err) {
    if (current?.id !== id) return;
    body.innerHTML = "";
    if (err.status === 503) { schema.ai.configured = false; return loadAiExplanation(id); }
    body.append(h("p", { class: "note" }, `Could not write the AI summary: ${err.message}`));
    $("ai-model").textContent = "";
    foot.hidden = false;
  }
}

function addHistory(r, payload) {
  history.unshift({ r, payload, at: new Date() });
  history.splice(6);
  $("history-card").hidden = history.length < 2;
  const list = $("history");
  list.innerHTML = "";
  history.forEach((item, i) => {
    const risk = RISK[item.r.risk];
    const btn = h("button", { type: "button", "aria-current": i === 0 ? "true" : null },
      h("span", { class: "p" }, fmt.pct(item.r.probability, 0)),
      h("span", { class: "d" }, `${item.payload.productType} · ${item.payload.brandDesc} · ${inputValueText("avgGbpPrice", item.payload.avgGbpPrice)} · ${item.payload.shippingCountry}`),
      h("span", { class: "pill " + item.r.risk }, h("span", { class: "dot", style: `width:7px;height:7px;border-radius:50%;background:${risk.color}` }), risk.text));
    btn.addEventListener("click", () => { fill(item.payload); showResult(item.r, item.payload); window.scrollTo({ top: 0, behavior: "smooth" }); });
    list.append(btn);
  });
}

async function onSubmit(e) {
  e.preventDefault();
  const payload = collect();
  if (!payload) return;
  const btn = $("submit");
  btn.disabled = true; btn.textContent = "Predicting…";
  try {
    showResult(await api("/api/predict", { method: "POST", body: JSON.stringify(payload) }), payload);
  } catch (err) {
    const unplaced = [];
    for (const msg of err.details) {
      const key = msg.split(":")[0].trim();
      if (!fieldError(key, msg.slice(key.length + 1).trim())) unplaced.push(msg);
    }
    if (unplaced.length) { $("form-error").textContent = unplaced.join(" · "); $("form-error").hidden = false; }
  } finally {
    btn.disabled = false; btn.textContent = "Predict return risk";
  }
}

// ---------------------------------------------------------------- init
(async function init() {
  document.querySelectorAll("[data-icon]").forEach((el) => { el.innerHTML = icon(el.dataset.icon, 16); });
  document.querySelectorAll("[data-icon-lg]").forEach((el) => { el.innerHTML = icon(el.dataset.iconLg, 30); });
  $("ai-copy").innerHTML = `${icon("copy", 13)} Copy`;
  $("ai-retry").innerHTML = `${icon("refresh", 13)} Rewrite`;
  try {
    schema = await api("/api/schema");
  } catch (err) {
    $("form-error").textContent = `Could not load the model: ${err.message}`;
    $("form-error").hidden = false;
    return;
  }
  $("eyebrow").innerHTML = `${icon("activity", 13)} Model ${schema.model_version} · ${schema.ai.configured ? "AI summaries on" : "AI summaries off"}`;
  buildForm();
  fill(typicalValues());
  $("form").addEventListener("submit", onSubmit);
  $("reset").addEventListener("click", () => fill(typicalValues()));
  document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("[data-preset]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    fill(b.dataset.preset === "random" ? randomValues() : PRESETS[b.dataset.preset]);
    $("form").requestSubmit();
  }));
  // Editing the form by hand means no example is selected any more.
  $("form").addEventListener("input", () => document.querySelectorAll("[data-preset]").forEach((x) => x.setAttribute("aria-pressed", "false")));
  $("ai-copy").addEventListener("click", async () => {
    const t = document.querySelector(".ai-text")?.textContent;
    if (!t) return;
    try { await navigator.clipboard.writeText(t); $("ai-copy").innerHTML = `${icon("copy", 13)} Copied`; } catch { /* clipboard blocked */ }
    setTimeout(() => { $("ai-copy").innerHTML = `${icon("copy", 13)} Copy`; }, 1500);
  });
  $("ai-retry").addEventListener("click", () => current && loadAiExplanation(current.id, true));
})();
