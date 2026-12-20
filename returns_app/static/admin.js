const $ = (id) => document.getElementById(id);
const TABS = { overview: "Overview", usage: "Usage", model: "Model performance", explain: "Explainability", ai: "AI explanations", training: "Training" };
const RISK_COLORS = { low: "var(--good)", medium: "var(--warning)", high: "var(--critical)" };
const RISK_GLYPH = { low: "✓", medium: "!", high: "▲" };
let model, usage, explain, ai;

function tile(label, value, sub, cls = "") {
  return h("div", { class: `tile ${cls}` }, h("div", { class: "tile-label" }, label), h("div", { class: "tile-value" }, value),
    sub ? h("div", { class: "tile-sub" }, sub) : null);
}
function kv(el, pairs) {
  el.innerHTML = "";
  for (const [k, v] of pairs) el.append(h("dt", {}, k), h("dd", {}, v));
}
function riskPill(risk) {
  if (!risk) return "–";
  return h("span", { class: `pill ${risk}` }, h("span", { style: `width:7px;height:7px;border-radius:50%;background:${RISK_COLORS[risk]}` }), `${RISK_GLYPH[risk]} ${risk}`);
}
function showError(err) {
  if (err.status === 401) { location.replace("/admin"); return; }
  $("error").textContent = `Could not load the dashboard: ${err.message}`;
  $("error").hidden = false;
}

// ---------------------------------------------------------------- overview
function renderOverview() {
  if (!usage || !model) return;
  const t = usage.totals, at = ai?.totals || {};
  $("overview-tiles").innerHTML = "";
  $("overview-tiles").append(
    tile("Total predictions", fmt.int(t.ok), t.last_at ? `last ${fmt.date(t.last_at)}` : "none yet", "hero-tile"),
    tile("Today (UTC)", fmt.int(t.today), `${fmt.int(t.last_7_days)} in the last 7 days`),
    tile("Avg predicted return", fmt.pct(t.avg_probability), `${fmt.pct(t.share_predicted_returned)} flagged as returns`),
    tile("Model ROC AUC", fmt.num(model.metrics_test.roc_auc, 3), `accuracy ${fmt.pct(model.metrics_test.accuracy)}`),
    tile("AI explanations", fmt.int(at.ok), ai?.status?.configured ? `${ai.status.provider} · ${ai.status.model}` : "not configured"),
  );
  const days = usage.per_day.slice(-14);
  Charts.columns($("ch-ov-day"), days.map((d) => ({ label: fmt.day(d.day), value: d.ok,
    tip: `<b>${fmt.day(d.day)}</b><br>${fmt.int(d.ok)} predictions<br>${fmt.int(d.invalid)} rejected` })), { height: 180 });
  Charts.tableToggle($("c-ov-day"), ["Day", "Predictions", "Rejected"], days.map((d) => [d.day, fmt.int(d.ok), fmt.int(d.invalid)]));

  const riskRows = ["low", "medium", "high"].map((k) => ({ label: k[0].toUpperCase() + k.slice(1), value: usage.risk_counts[k], color: RISK_COLORS[k] }));
  Charts.bars($("ch-ov-risk"), riskRows, { labelWidth: 80 });
  Charts.tableToggle($("c-ov-risk"), ["Risk level", "Predictions"], riskRows.map((r) => [r.label, fmt.int(r.value)]));

  const served = (explain?.served || []).slice(0, 8);
  Charts.bars($("ch-ov-drivers"), served.map((s) => ({ label: s.label, value: s.mean_abs_impact_pp,
    tip: `<b>${escapeHtml(s.label)}</b><br>Mean |effect| ${s.mean_abs_impact_pp.toFixed(1)} pts<br>Mean signed effect ${fmt.pts(s.mean_impact_pp)}` })),
    { format: (v) => `${v.toFixed(1)} pts`, labelWidth: 170 });
  Charts.tableToggle($("c-ov-drivers"), ["Input", "Mean |effect| (pts)", "Mean effect (pts)"],
    served.map((s) => [s.label, s.mean_abs_impact_pp.toFixed(2), s.mean_impact_pp.toFixed(2)]));

  $("ov-recent").innerHTML = "";
  $("ov-recent").append(recentTable(usage.recent.slice(0, 8), true));
}

// ---------------------------------------------------------------- usage
function recentTable(rows, compact = false) {
  const cols = compact ? ["shippingCountry", "productType", "brandDesc", "avgGbpPrice"]
    : ["yearOfBirth", "isMale", "premier", "shippingCountry", "salesPerCustomer", "productType", "brandDesc", "avgGbpPrice", "avgDiscountValue", "salesPerProduct"];
  return h("table", {},
    h("thead", {}, h("tr", {}, h("th", {}, "#"), h("th", {}, "Time"), h("th", {}, "Status"), h("th", { class: "num" }, "Probability"),
      h("th", {}, "Risk"), cols.map((c) => h("th", {}, INPUT_LABELS[c])), compact ? null : h("th", { class: "num" }, "Latency"))),
    h("tbody", {}, rows.length ? rows.map((r) => h("tr", {},
      h("td", {}, String(r.id)), h("td", {}, fmt.date(r.created_at)),
      h("td", { class: `status-${r.status}`, title: r.error || "" }, r.status === "ok" ? "✓ ok" : "✕ rejected"),
      h("td", { class: "num" }, r.probability == null ? "–" : fmt.pct(r.probability)),
      h("td", {}, riskPill(r.risk)),
      cols.map((c) => h("td", {}, r.inputs[c] === undefined ? "–" : inputValueText(c, r.inputs[c]))),
      compact ? null : h("td", { class: "num" }, fmt.ms(r.latency_ms))))
      : h("tr", {}, h("td", { colspan: cols.length + 6, class: "muted" }, "No requests yet. Make a prediction on the Predict page."))));
}

function renderUsage() {
  const u = usage, t = u.totals;
  $("usage-tiles").innerHTML = "";
  $("usage-tiles").append(
    tile("Total predictions", fmt.int(t.ok), t.first_at ? `since ${fmt.date(t.first_at)}` : "none yet"),
    tile("Today (UTC)", fmt.int(t.today)),
    tile("Last 7 days", fmt.int(t.last_7_days)),
    tile("Rejected requests", fmt.int(t.invalid), "failed input validation"),
    tile("Avg predicted return", fmt.pct(t.avg_probability), "mean probability served"),
    tile("Latency", fmt.ms(t.avg_latency_ms), `p95 ${fmt.ms(t.p95_latency_ms)} · incl. SHAP`),
  );
  Charts.columns($("ch-per-day"), u.per_day.map((d) => ({ label: fmt.day(d.day), value: d.ok,
    tip: `<b>${fmt.day(d.day)}</b><br>${fmt.int(d.ok)} predictions<br>${fmt.int(d.invalid)} rejected` })), { height: 200 });
  Charts.tableToggle($("c-per-day"), ["Day", "Predictions", "Rejected"], u.per_day.map((d) => [d.day, fmt.int(d.ok), fmt.int(d.invalid)]));

  const hist = u.probability_histogram.map((n, i) => ({ label: `${i * 10}%`, value: n, tip: `<b>${i * 10}–${i * 10 + 10}%</b><br>${fmt.int(n)} predictions` }));
  Charts.columns($("ch-hist"), hist, { height: 200, labelEvery: 1 });
  Charts.tableToggle($("c-hist"), ["Probability band", "Predictions"], hist.map((r, i) => [`${i * 10}–${i * 10 + 10}%`, fmt.int(r.value)]));

  const riskRows = ["low", "medium", "high"].map((k) => ({ label: k[0].toUpperCase() + k.slice(1), value: u.risk_counts[k], color: RISK_COLORS[k] }));
  Charts.bars($("ch-risk"), riskRows, { labelWidth: 80 });
  Charts.tableToggle($("c-risk"), ["Risk level", "Predictions"], riskRows.map((r) => [r.label, fmt.int(r.value)]));

  for (const seg of ["productType", "shippingCountry", "brandDesc"]) {
    Charts.bars($(`ch-seg-${seg}`), u.segments[seg].map((s) => ({ label: s.segment ?? "unknown", value: s.count,
      tip: `<b>${escapeHtml(s.segment)}</b><br>${fmt.int(s.count)} predictions<br>avg probability ${fmt.pct(s.avg_probability)}` })), { labelWidth: 120 });
    Charts.tableToggle($(`c-seg-${seg}`), [INPUT_LABELS[seg], "Predictions", "Avg probability"],
      u.segments[seg].map((s) => [s.segment, fmt.int(s.count), fmt.pct(s.avg_probability)]));
  }
  $("recent").innerHTML = "";
  $("recent").append(recentTable(u.recent));
}

// ---------------------------------------------------------------- model
function renderModel(m) {
  const mt = m.metrics_test;
  $("model-tiles").innerHTML = "";
  $("model-tiles").append(
    tile("ROC AUC", fmt.num(mt.roc_auc, 3), "0.5 = random guess"),
    tile("Accuracy", fmt.pct(mt.accuracy), `baseline ${fmt.pct(mt.baseline_accuracy)}`),
    tile("Precision", fmt.pct(mt.precision), "of predicted returns"),
    tile("Recall", fmt.pct(mt.recall), "of actual returns"),
    tile("F1 score", fmt.num(mt.f1, 3)),
    tile("Log loss", fmt.num(mt.log_loss, 3), `Brier ${fmt.num(mt.brier, 3)}`),
  );
  kv($("model-details"), [
    ["Name", m.model_name], ["Version", m.version], ["Trained", fmt.date(m.trained_at)], ["Algorithm", m.algorithm],
    ["Target", m.target], ["Trained on", m.source || "original dataset (pickles)"], ["Feature set", m.feature_set], ["Trees", `${fmt.int(m.n_trees)} (early stopping)`],
    ["Training time", `${m.fit_seconds} s`], ["Decision threshold", fmt.pct(m.threshold, 0)], ["Explanations", "SHAP TreeExplainer (exact)"],
  ]);
  kv($("model-data"), [
    ["Training events", fmt.int(m.data.train_events)], ["Validation events", `${fmt.int(m.data.valid_events)} (10% of training)`],
    ["Testing events", fmt.int(m.data.test_events)], ["Return rate (training)", fmt.pct(m.data.train_return_rate)],
    ["Return rate (testing)", fmt.pct(m.data.test_return_rate)],
    ...Object.entries(m.data).filter(([k]) => k.startsWith("events with")).map(([k, v]) => [k[0].toUpperCase() + k.slice(1), fmt.pct(v)]),
  ]);

  Charts.lines($("ch-roc"), [{ name: "Model", color: "var(--series-1)", points: m.roc_curve.map((p) => ({ x: p.fpr, y: p.tpr })) }],
    { xDomain: [0, 1], yDomain: [0, 1], xFormat: (v) => fmt.pct(v, 0), yFormat: (v) => fmt.pct(v, 0),
      xLabel: "False positive rate", yLabel: "True positive rate", reference: { from: [0, 0], to: [1, 1], label: "Random", labelAt: [0.62, 0.55] } });
  Charts.tableToggle($("c-roc"), ["False positive rate", "True positive rate"], m.roc_curve.filter((_, i) => i % 6 === 0).map((p) => [fmt.pct(p.fpr), fmt.pct(p.tpr)]));

  Charts.lines($("ch-cal"), [{ name: "Actual return rate", color: "var(--series-1)", dots: true, points: m.calibration.map((c) => ({ x: c.predicted, y: c.actual })) }],
    { xDomain: [0, 1], yDomain: [0, 1], xFormat: (v) => fmt.pct(v, 0), yFormat: (v) => fmt.pct(v, 0),
      xLabel: "Average predicted probability", yLabel: "Actual return rate",
      reference: { from: [0, 0], to: [1, 1], label: "Perfectly calibrated", labelAt: [0.5, 0.42] } });
  Charts.tableToggle($("c-cal"), ["Band", "Predicted", "Actual", "Events"], m.calibration.map((c) => [c.bin, fmt.pct(c.predicted), fmt.pct(c.actual), fmt.int(c.count)]));

  Charts.bars($("ch-imp"), m.feature_importance.slice(0, 15).map((f) => ({ label: f.feature, value: f.gain_share })), { format: (v) => fmt.pct(v), labelWidth: 210 });
  Charts.tableToggle($("c-imp"), ["Feature", "Share of gain"], m.feature_importance.map((f) => [f.feature, fmt.pct(f.gain_share, 2)]));

  const keys = [{ key: "actual", name: "Actual", color: "var(--series-1)" }, { key: "predicted", name: "Predicted", color: "var(--series-2)" }];
  $("lg-country").innerHTML = ""; $("lg-country").append(Charts.legend(keys));
  Charts.groupedBars($("ch-country"), m.by_country.map((c) => ({ label: c.segment, values: c,
    extra: `<div>${fmt.int(c.events)} events · AUC ${fmt.num(c.auc, 3)}</div>` })), keys, { labelWidth: 90 });
  Charts.tableToggle($("c-country"), ["Country", "Events", "Actual", "Predicted", "AUC"],
    m.by_country.map((c) => [c.segment, fmt.int(c.events), fmt.pct(c.actual), fmt.pct(c.predicted), fmt.num(c.auc, 3)]));

  const lc = m.learning_curve;
  const curveSeries = [
    { name: "Training", color: "var(--series-1)", points: lc.train_auc.map((y, x) => ({ x: x + 1, y })) },
    { name: "Validation", color: "var(--series-2)", points: lc.valid_auc.map((y, x) => ({ x: x + 1, y })) },
  ];
  $("lg-curve").innerHTML = ""; $("lg-curve").append(Charts.legend(curveSeries.map((s) => ({ ...s, line: true }))));
  Charts.lines($("ch-curve"), curveSeries, { xFormat: (v) => fmt.int(v), yFormat: (v) => fmt.num(v, 3), xLabel: "Boosting round" });
  Charts.tableToggle($("c-curve"), ["Round", "Training AUC", "Validation AUC"],
    lc.train_auc.map((v, i) => [i + 1, fmt.num(v, 4), fmt.num(lc.valid_auc[i], 4)]).filter((_, i, a) => i % 25 === 0 || i === a.length - 1));

  const th = m.test_probability_histogram.map((n, i) => ({ label: `${i * 5}%`, value: n, tip: `<b>${i * 5}–${i * 5 + 5}%</b><br>${fmt.int(n)} events` }));
  Charts.columns($("ch-testhist"), th, { height: 220, labelEvery: 4 });
  Charts.tableToggle($("c-testhist"), ["Band", "Events"], th.map((r, i) => [`${i * 5}–${i * 5 + 5}%`, fmt.int(r.value)]));

  const cm = m.confusion_matrix, total = cm.tn + cm.fp + cm.fn + cm.tp;
  const cell = (v, strong) => h("td", { style: `background:var(${strong ? "--seq-4" : "--seq-1"});color:${strong ? "#fff" : "var(--text-primary)"}` },
    fmt.int(v), h("div", { class: "small", style: "font-weight:400" }, fmt.pct(v / total)));
  $("confusion").innerHTML = "";
  $("confusion").append(h("table", { class: "confusion" },
    h("thead", {}, h("tr", {}, h("th", {}, ""), h("th", { style: "text-align:center" }, "Predicted kept"), h("th", { style: "text-align:center" }, "Predicted returned"))),
    h("tbody", {},
      h("tr", {}, h("th", {}, "Actually kept"), cell(cm.tn, true), cell(cm.fp, false)),
      h("tr", {}, h("th", {}, "Actually returned"), cell(cm.fn, false), cell(cm.tp, true)))));
  kv($("params"), Object.entries(m.params).map(([k, v]) => [k, String(v)]));
}

// ---------------------------------------------------------------- explainability
function renderExplain() {
  const g = explain.global;
  if (!g) {
    $("ch-shap-input").innerHTML = "";
    $("ch-shap-input").append(h("p", { class: "note", html: "No global SHAP summary yet. Run <code>python shap_global.py --data-dir path/to/dataset</code>." }));
  } else {
    $("shap-n").textContent = fmt.int(g.n_rows);
    Charts.bars($("ch-shap-input"), g.by_input.map((r) => ({ label: r.label, value: r.mean_abs_shap,
      tip: `<b>${escapeHtml(r.label)}</b><br>Mean |SHAP| ${r.mean_abs_shap.toFixed(3)}<br>Mean SHAP ${r.mean_shap >= 0 ? "+" : ""}${r.mean_shap.toFixed(3)}` })),
      { format: (v) => v.toFixed(3), labelWidth: 190 });
    Charts.tableToggle($("c-shap-input"), ["Input", "Mean |SHAP|", "Mean SHAP"], g.by_input.map((r) => [r.label, r.mean_abs_shap.toFixed(4), r.mean_shap.toFixed(4)]));
    Charts.beeswarm($("ch-bee"), g.beeswarm, { labelWidth: 210 });
    Charts.tableToggle($("c-bee"), ["Feature", "Mean |SHAP|"], g.by_feature.slice(0, 20).map((r) => [r.feature, r.mean_abs_shap.toFixed(4)]));
  }
  const served = explain.served;
  Charts.bars($("ch-shap-served"), served.map((s) => ({ label: s.label, value: s.mean_abs_impact_pp,
    tip: `<b>${escapeHtml(s.label)}</b><br>Mean |effect| ${s.mean_abs_impact_pp.toFixed(1)} pts over ${fmt.int(s.count)} predictions<br>Mean signed effect ${fmt.pts(s.mean_impact_pp)}` })),
    { format: (v) => `${v.toFixed(1)} pts`, labelWidth: 190 });
  Charts.tableToggle($("c-shap-served"), ["Input", "Mean |effect| (pts)", "Mean effect (pts)", "Predictions"],
    served.map((s) => [s.label, s.mean_abs_impact_pp.toFixed(2), s.mean_impact_pp.toFixed(2), fmt.int(s.count)]));
}

// ---------------------------------------------------------------- AI
function renderAi() {
  const s = ai.status, t = ai.totals;
  const box = $("ai-status");
  box.innerHTML = "";
  box.append(h("div", { class: "card-title" },
    h("span", { class: "chip-icon", html: icon("sparkles") }),
    h("div", {},
      h("h2", {}, h("span", { class: "status-dot", style: `background:${s.configured ? "var(--good)" : "var(--warning)"}` }),
        s.configured ? `Connected to ${s.provider} · ${s.model}` : `${s.provider}: not configured`),
      h("p", { class: "muted small", html: s.configured
        ? "Clients get an AI-written paragraph after each prediction. Each one is generated once and saved, so viewing it again costs nothing."
        : `Add ${s.missing.map((m) => `<code>${m}</code>`).join(" and ")} to <code>.env</code> in the project folder. The change applies on the next request, with no restart needed.` }))));
  $("ai-tiles").innerHTML = "";
  $("ai-tiles").append(
    tile("Explanations written", fmt.int(t.ok), t.last_at ? `last ${fmt.date(t.last_at)}` : "none yet"),
    tile("Failed requests", fmt.int(t.failed), `${s.provider} API errors`),
    tile("Avg generation time", fmt.ms(t.avg_latency_ms)),
    tile("Tokens used", fmt.compact((t.prompt_tokens || 0) + (t.completion_tokens || 0)), `${fmt.compact(t.prompt_tokens || 0)} in · ${fmt.compact(t.completion_tokens || 0)} out`),
  );
  $("ai-recent").innerHTML = "";
  $("ai-recent").append(h("table", {},
    h("thead", {}, h("tr", {}, h("th", {}, "Prediction"), h("th", {}, "Time"), h("th", { class: "num" }, "Probability"), h("th", {}, "Risk"),
      h("th", {}, "Model"), h("th", {}, "Explanation"), h("th", { class: "num" }, "Time taken"))),
    h("tbody", {}, ai.recent.length ? ai.recent.map((r) => h("tr", {},
      h("td", {}, `#${r.prediction_id}`), h("td", {}, fmt.date(r.created_at)), h("td", { class: "num" }, fmt.pct(r.probability)),
      h("td", {}, riskPill(r.risk)), h("td", {}, r.model || "–"),
      h("td", { class: `wrap ${r.status === "error" ? "status-error" : ""}` }, r.status === "ok" ? r.text : `✕ ${r.error}`),
      h("td", { class: "num" }, fmt.ms(r.latency_ms))))
      : h("tr", {}, h("td", { colspan: 7, class: "muted" }, "No AI explanations yet.")))));
  $("system-prompt").textContent = ai.system_prompt;
  $("user-prompt").textContent = ai.example_user_prompt;
}

function renderSideMeta() {
  const meta = $("side-meta");
  meta.innerHTML = "";
  meta.append(
    h("div", {}, "Model ", h("b", {}, model.version)),
    h("div", {}, "Test AUC ", h("b", {}, fmt.num(model.metrics_test.roc_auc, 3))),
    h("div", {}, h("span", { class: "status-dot", style: `background:${ai?.status?.configured ? "var(--good)" : "var(--warning)"}` }),
      ai?.status?.configured ? `AI: ${ai.status.provider} · ${ai.status.model}` : "AI: not configured"),
  );
}

// ---------------------------------------------------------------- training
let trainPoll = null, lastTrainStatus = null, upload = null, previewTimer = null, previewSeq = 0, previewOk = false;
const CAT_COLS = ["shippingCountry", "productType", "brandDesc"];

function renderTraining(st) {
  const running = st.status === "running";
  $("train-start-label").textContent = running ? "Training…" : "Start training";
  updateStartButton(running);
  $("train-restore").hidden = running || !st.previous_available;
  const labels = { idle: "No training run since the server started", running: `Training on ${st.filename}, started ${fmt.date(st.started_at)}`,
    succeeded: `Finished ${fmt.date(st.finished_at)} · the new model is live`, failed: `Failed ${fmt.date(st.finished_at)}` };
  $("train-status-sub").textContent = labels[st.status] || st.status;
  $("train-tiles").innerHTML = "";
  $("train-applied").innerHTML = "";
  if (st.status !== "idle") {
    const colors = { running: "var(--warning)", succeeded: "var(--good)", failed: "var(--critical)" };
    $("train-tiles").append(
      tile("Status", h("span", {}, h("span", { class: "status-dot", style: `background:${colors[st.status]}` }), st.status), st.filename),
      tile("Rows used", fmt.int(st.rows), `of ${fmt.int(st.total_rows ?? st.rows)} · ${fmt.pct(st.return_rate)} returned`),
      st.metrics ? tile("Test ROC AUC", fmt.num(st.metrics.roc_auc, 3), `accuracy ${fmt.pct(st.metrics.accuracy)}`)
        : tile("Options", `${fmt.pct(st.test_share ?? 0.2, 0)} test`, `threshold ${fmt.num(st.threshold ?? 0.5, 2)}`),
    );
    const lines = [...(st.filters_applied || [])];
    if (!lines.length) lines.push("No filters: every row in the file");
    if (st.metrics) lines.push(`Test share ${fmt.pct(st.test_share, 0)}, threshold ${fmt.num(st.threshold, 2)}: precision ${fmt.pct(st.metrics.precision)}, recall ${fmt.pct(st.metrics.recall)}`);
    $("train-applied").append(...lines.map((l) => h("li", {}, l)));
  }
  if (st.status === "failed" && st.error) showTrainError([st.error], "Training failed:");
  $("train-log").textContent = st.log?.length ? st.log.join("\n") : "–";
  $("train-log").scrollTop = $("train-log").scrollHeight;
}

function updateStartButton(running = lastTrainStatus === "running") {
  $("train-start").disabled = running || !upload || !previewOk;
}

function showTrainError(details, title = "The file was not accepted:") {
  $("train-error").innerHTML = "";
  $("train-error").append(h("b", {}, title), h("ul", { style: "margin:6px 0 0;padding-left:18px" }, details.map((d) => h("li", {}, d))));
  $("train-error").hidden = false;
}

const RESTART_HINT = "The server is running an older version of the app, without the training feature. "
  + "Stop it (Ctrl+C) and start it again: python -m uvicorn returns_app.main:app --port 8000";

async function refreshTraining() {
  let st;
  try { st = await api("/api/admin/training"); } catch (err) {
    if (err.status === 404) { showTrainError([RESTART_HINT], "Training is not available yet:"); $("train-file").disabled = true; return; }
    showError(err); return;
  }
  const finishedNow = lastTrainStatus === "running" && st.status !== "running";
  lastTrainStatus = st.status;
  renderTraining(st);
  clearInterval(trainPoll); trainPoll = null;
  if (st.status === "running") trainPoll = setInterval(refreshTraining, 2000);
  if (finishedNow && st.status === "succeeded") await reloadModel();
}

async function reloadModel() {
  model = await api("/api/admin/model");
  renderModel(model);
  await refresh();
}

// -- step 1: upload
async function uploadFile(file) {
  $("train-error").hidden = true;
  $("train-setup").hidden = true;
  upload = null; updateStartButton();
  $("train-file-name").textContent = `Uploading and checking ${file.name}…`;
  try {
    upload = await api(`/api/admin/training/upload?filename=${encodeURIComponent(file.name)}`,
      { method: "POST", headers: { "Content-Type": "text/csv" }, body: file });
  } catch (err) {
    if (err.status === 401) { location.replace("/admin"); return; }
    $("train-file-name").textContent = file.name;
    showTrainError(err.details);
    return;
  }
  $("train-file-name").textContent = file.name;
  buildFilters();
  $("train-setup").hidden = false;
  schedulePreview(0);
}

// -- step 2: filters
function buildFilters() {
  const u = upload;
  $("train-file-summary").textContent = `${u.filename} · ${fmt.int(u.rows)} rows · ${fmt.pct(u.return_rate)} returned`;
  const box = $("train-cats");
  box.innerHTML = "";
  for (const col of CAT_COLS) {
    const items = u.categories[col];
    const legendCount = h("span", { class: "muted" });
    const list = h("div", { class: "checklist" }, items.map((it) =>
      h("label", { class: "check" }, h("input", { type: "checkbox", value: it.value, checked: true, "data-cat": col }),
        h("span", {}, it.value), h("span", { class: "count" }, fmt.int(it.count)))));
    const setAll = (on) => { list.querySelectorAll("input").forEach((c) => { c.checked = on; }); onFilterChange(); };
    box.append(h("fieldset", { class: "filter-box", "data-col": col },
      h("legend", {}, `${INPUT_LABELS[col]} `, legendCount),
      h("div", { class: "tools" },
        h("button", { type: "button", class: "btn btn-sm", onclick: () => setAll(true) }, "All"),
        h("button", { type: "button", class: "btn btn-sm", onclick: () => setAll(false) }, "None")),
      list));
  }
  box.querySelectorAll("input").forEach((c) => c.addEventListener("change", onFilterChange));

  const p = u.price;
  $("f-min-price").value = ""; $("f-max-price").value = "";
  $("f-min-price").placeholder = p ? p.min : ""; $("f-max-price").placeholder = p ? p.max : "";
  $("f-price-hint").textContent = p ? `The file has £${p.min}–£${p.max}.${u.no_price_rows ? ` Setting a range also removes the ${fmt.int(u.no_price_rows)} rows without a price.` : ""}` : "No prices in the file.";
  $("f-unknown").checked = false; $("f-birth").checked = false;
  $("f-unknown-n").textContent = `(${fmt.int(u.unknown_customers)} rows)`;
  $("f-birth-n").textContent = `(${fmt.int(u.bad_birth_years)} rows)`;
  $("f-unknown").disabled = !u.unknown_customers; $("f-birth").disabled = !u.bad_birth_years;

  const dates = u.date_columns;
  $("f-date-none").hidden = dates.length > 0;
  $("f-date-fields").hidden = dates.length === 0;
  $("f-date-col").innerHTML = "";
  $("f-date-col").append(h("option", { value: "" }, "No date filter"), ...dates.map((d) => h("option", { value: d.name }, d.name)));
  $("f-date-from").value = ""; $("f-date-to").value = "";
  onDateColumn();

  $("o-test").value = 20; $("o-thr").value = 0.5;
  updateOptionLabels();
  updateCatLegends();
}

function onDateColumn() {
  const d = upload?.date_columns.find((c) => c.name === $("f-date-col").value);
  for (const id of ["f-date-from", "f-date-to"]) {
    $(id).disabled = !d;
    $(id).min = d ? d.min : ""; $(id).max = d ? d.max : "";
  }
  if (d) { $("f-date-from").value ||= d.min; $("f-date-to").value ||= d.max; }
  else { $("f-date-from").value = ""; $("f-date-to").value = ""; }
  $("f-date-hint").textContent = d ? `The file has ${d.min} to ${d.max}.${d.missing ? ` ${fmt.int(d.missing)} rows have no date and are removed when this filter is on.` : ""}` : "";
}

function updateCatLegends() {
  for (const col of CAT_COLS) {
    const fs = document.querySelector(`fieldset[data-col="${col}"]`);
    if (!fs) continue;
    const boxes = fs.querySelectorAll("input[type=checkbox]");
    const on = [...boxes].filter((b) => b.checked).length;
    fs.querySelector("legend .muted").textContent = `(${on} of ${boxes.length})`;
  }
}

function updateOptionLabels() {
  $("o-test-val").textContent = `${$("o-test").value}%`;
  $("o-thr-val").textContent = Number($("o-thr").value).toFixed(2);
}

function numberOrNull(id) { const v = $(id).value.trim(); return v === "" ? null : Number(v); }

function trainingRequest() {
  const filters = {};
  for (const col of CAT_COLS) {
    const boxes = [...document.querySelectorAll(`input[data-cat="${col}"]`)];
    const on = boxes.filter((b) => b.checked).map((b) => b.value);
    if (on.length !== boxes.length) filters[col] = on;          // all ticked = no filter (also keeps blank cells)
  }
  filters.min_price = numberOrNull("f-min-price");
  filters.max_price = numberOrNull("f-max-price");
  filters.drop_unknown_customers = $("f-unknown").checked;
  filters.drop_bad_birth_years = $("f-birth").checked;
  const col = $("f-date-col").value;
  if (col) {
    const d = upload.date_columns.find((c) => c.name === col);
    filters.date_column = col;
    // the full range of the file = no date filter, so rows without a date are kept
    filters.date_from = $("f-date-from").value && $("f-date-from").value !== d.min ? $("f-date-from").value : null;
    filters.date_to = $("f-date-to").value && $("f-date-to").value !== d.max ? $("f-date-to").value : null;
    if (!filters.date_from && !filters.date_to) delete filters.date_column;
  }
  return { upload_id: upload.upload_id, filters, test_share: Number($("o-test").value) / 100, threshold: Number($("o-thr").value) };
}

function onFilterChange() {
  updateCatLegends();
  updateOptionLabels();
  schedulePreview();
}

function schedulePreview(delay = 300) {
  previewOk = false; updateStartButton();
  clearTimeout(previewTimer);
  previewTimer = setTimeout(runPreview, delay);
}

async function runPreview() {
  if (!upload) return;
  const seq = ++previewSeq;
  const box = $("train-preview-text");
  let p;
  try {
    p = await api("/api/admin/training/preview", { method: "POST", body: JSON.stringify(trainingRequest()) });
  } catch (err) {
    if (seq !== previewSeq) return;
    if (err.status === 401) { location.replace("/admin"); return; }
    if (err.status === 404) { upload = null; $("train-setup").hidden = true; showTrainError([err.message], "Upload again:"); return; }
    box.innerHTML = ""; box.append(h("b", {}, "Check the filters:"), h("ul", {}, err.details.map((d) => h("li", {}, d))));
    return;
  }
  if (seq !== previewSeq) return;                                   // a newer preview is on its way
  box.innerHTML = "";
  box.append(h("div", {}, h("b", {}, `${fmt.int(p.rows)} of ${fmt.int(p.total_rows)} rows`),
    p.rows ? ` · ${fmt.pct(p.return_rate)} returned · ${fmt.int(p.train_rows)} to train, ${fmt.int(p.test_rows)} to test` : ""));
  if (p.problems.length) box.append(h("ul", {}, p.problems.map((d) => h("li", {}, d))));
  previewOk = p.ok;
  updateStartButton();
}

// -- step 3: train
async function startTraining() {
  if (!upload || !previewOk) return;
  $("train-error").hidden = true;
  $("train-start").disabled = true;
  try {
    const st = await api("/api/admin/training/start", { method: "POST", body: JSON.stringify(trainingRequest()) });
    lastTrainStatus = st.status;
    renderTraining(st);
    clearInterval(trainPoll);
    trainPoll = setInterval(refreshTraining, 2000);
    $("train-status-card").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    if (err.status === 401) { location.replace("/admin"); return; }
    showTrainError(err.details, "Training could not start:");
    updateStartButton();
  }
}

// Download through fetch, so an error (old server, expired session) is shown instead of saved as a file.
async function downloadTemplate(evt) {
  evt.preventDefault();
  const res = await fetch("/api/admin/training/template.csv", { credentials: "same-origin" });
  if (res.status === 401) { location.replace("/admin"); return; }
  if (!res.ok) { showTrainError([res.status === 404 ? RESTART_HINT : `HTTP ${res.status}`], "Could not download the example:"); return; }
  const url = URL.createObjectURL(await res.blob());
  const a = h("a", { href: url, download: "training_template.csv" });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function restorePrevious() {
  if (!confirm("Switch back to the previous model? The current one becomes the backup.")) return;
  try {
    await api("/api/admin/training/restore", { method: "POST" });
    await reloadModel();
    await refreshTraining();
  } catch (err) { showTrainError([err.message], "Could not restore:"); }
}

function initTraining() {
  $("train-start").insertAdjacentHTML("afterbegin", icon("cpu", 15));
  $("train-template").insertAdjacentHTML("afterbegin", icon("download", 15));
  $("train-template").addEventListener("click", downloadTemplate);
  $("train-start").addEventListener("click", startTraining);
  $("train-restore").addEventListener("click", restorePrevious);
  $("train-reset").addEventListener("click", () => { buildFilters(); schedulePreview(0); });
  const input = $("train-file"), drop = $("train-drop");
  input.addEventListener("change", () => { if (input.files[0]) uploadFile(input.files[0]); });
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault(); drop.classList.remove("over");
    if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; input.dispatchEvent(new Event("change")); }
  });
  for (const id of ["f-min-price", "f-max-price"]) $(id).addEventListener("input", onFilterChange);
  for (const id of ["f-unknown", "f-birth", "f-date-from", "f-date-to", "o-test", "o-thr"]) $(id).addEventListener("input", onFilterChange);
  $("f-date-col").addEventListener("change", () => { $("f-date-from").value = ""; $("f-date-to").value = ""; onDateColumn(); onFilterChange(); });
  refreshTraining();
}

// ---------------------------------------------------------------- tabs & refresh
function selectTab(name) {
  if (!TABS[name]) name = "overview";
  document.querySelectorAll(".side-nav button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  document.querySelectorAll("[data-panel]").forEach((p) => { p.hidden = p.dataset.panel !== name; });
  $("page-title").textContent = TABS[name];
  try { localStorage.setItem("admin-tab", name); } catch { /* storage unavailable */ }
}

async function refresh() {
  try {
    [usage, explain, ai] = await Promise.all([api("/api/admin/usage"), api("/api/admin/explainability"), api("/api/admin/ai")]);
    $("error").hidden = true;
    renderUsage(); renderExplain(); renderAi(); renderOverview(); renderSideMeta();
    $("subtitle").textContent = `Updated ${fmt.date(usage.generated_at)} · refreshes every 15 s`;
  } catch (err) { showError(err); }
}

(async function init() {
  document.querySelectorAll("[data-icon]").forEach((el) => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon, 16)));
  $("csv-btn").insertAdjacentHTML("afterbegin", icon("download", 15));
  $("refresh").insertAdjacentHTML("afterbegin", icon("refresh", 15));
  $("logout-link").insertAdjacentHTML("afterbegin", icon("logout", 15));
  document.querySelectorAll(".side-nav button").forEach((b) => b.addEventListener("click", () => selectTab(b.dataset.tab)));
  $("refresh").addEventListener("click", refresh);
  initTraining();
  let saved = "overview";
  try { saved = localStorage.getItem("admin-tab") || "overview"; } catch { /* storage unavailable */ }
  selectTab(saved);
  try { model = await api("/api/admin/model"); } catch (err) { showError(err); return; }
  renderModel(model);
  await refresh();
  setInterval(() => { if (!document.hidden) refresh(); }, 15000);
})();
