const CLASS_COLORS = {
  Transit: "#10b981",
  EB: "#f59e0b",
  Blend: "#f43f5e",
  Other: "#94a3b8",
};

const PLOTLY_LAYOUT_BASE = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(5,7,14,0.65)",
  font: { color: "#e2e8f0", family: "Inter, sans-serif", size: 11 },
  margin: { l: 52, r: 18, t: 36, b: 42 },
  xaxis: { gridcolor: "rgba(148,163,184,0.12)", zerolinecolor: "rgba(148,163,184,0.2)" },
  yaxis: { gridcolor: "rgba(148,163,184,0.12)", zerolinecolor: "rgba(148,163,184,0.2)" },
};

let STATE = {
  overview: null,
  dataset: "curated",
  selectedTic: null,
};

// Animated NASA-style live transit hero canvas
function startTransitCanvas() {
  const canvas = document.getElementById("transit-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  let phase = -0.35;

  function draw() {
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Starfield dots
    ctx.fillStyle = "rgba(148, 163, 184, 0.25)";
    for (let i = 0; i < 24; i++) {
      const sx = (i * 73 + 17) % w;
      const sy = (i * 41 + 11) % (h - 70);
      ctx.fillRect(sx, sy, 1.4, 1.4);
    }

    // Host star with limb darkening
    const starX = w * 0.5;
    const starY = 82;
    const starR = 52;
    const grad = ctx.createRadialGradient(starX, starY, 6, starX, starY, starR);
    grad.addColorStop(0, "#fff7ed");
    grad.addColorStop(0.65, "#fbbf24");
    grad.addColorStop(1, "#b45309");
    ctx.beginPath();
    ctx.arc(starX, starY, starR, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();

    // Orbit ring
    ctx.strokeStyle = "rgba(56, 189, 248, 0.3)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.ellipse(starX, starY, 150, 22, 0, 0, Math.PI * 2);
    ctx.stroke();

    // Planet crossing front
    const px = starX + Math.sin(phase) * 150;
    const py = starY + Math.cos(phase) * 22 * 0.25;
    const inFront = Math.cos(phase) > 0;
    if (inFront) {
      ctx.beginPath();
      ctx.arc(px, py, 9, 0, Math.PI * 2);
      ctx.fillStyle = "#05070e";
      ctx.fill();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    // Synchronized light curve trace at bottom
    const baseLineY = 172;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let x = 24; x <= w - 24; x += 2) {
      const u = (x - w * 0.5) / 56;
      const dip = Math.abs(u) < 1 ? 26 * Math.sqrt(Math.max(0, 1 - u * u)) : 0;
      const jitter = Math.sin(x * 0.45) * 1.4;
      const y = baseLineY + dip + jitter;
      if (x === 24) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Moving cursor dot on light curve
    if (inFront && Math.abs(px - starX) < 140) {
      const u = (px - starX) / 56;
      const dip = Math.abs(u) < 1 ? 26 * Math.sqrt(Math.max(0, 1 - u * u)) : 0;
      ctx.beginPath();
      ctx.arc(px, baseLineY + dip, 4, 0, Math.PI * 2);
      ctx.fillStyle = "#10b981";
      ctx.fill();
    }

    phase += 0.014;
    if (phase > Math.PI * 2) phase -= Math.PI * 2;
    requestAnimationFrame(draw);
  }
  draw();
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      STATE.dataset = btn.dataset.dataset;
      renderCatalogTable();
    });
  });

  document.getElementById("tic-search").addEventListener("input", renderCatalogTable);
  document.getElementById("class-filter").addEventListener("change", renderCatalogTable);
}

function renderCatalogTable() {
  if (!STATE.overview) return;
  const rows = STATE.dataset === "curated" ? STATE.overview.curated_targets : STATE.overview.science_targets;
  const q = document.getElementById("tic-search").value.trim();
  const cls = document.getElementById("class-filter").value;

  const filtered = rows
    .filter((r) => (cls === "ALL" || r.predicted_class === cls))
    .filter((r) => (!q || String(r.tic_id).includes(q)))
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, 200);

  const tbody = document.querySelector("#catalog-table tbody");
  tbody.innerHTML = "";
  for (const r of filtered) {
    const tr = document.createElement("tr");
    if (STATE.selectedTic === r.tic_id) tr.classList.add("selected");
    tr.innerHTML = `
      <td>${r.tic_id}</td>
      <td><span class="badge badge-${r.predicted_class}">${r.predicted_class}</span></td>
      <td>${(r.confidence * 100).toFixed(0)}%</td>
      <td>${r.period_days.toFixed(2)}</td>
      <td>${r.red_noise_snr.toFixed(1)}</td>
    `;
    tr.addEventListener("click", () => loadStarDetail(STATE.dataset, r.tic_id));
    tbody.appendChild(tr);
  }
}

async function loadStarDetail(dataset, ticId) {
  STATE.selectedTic = ticId;
  renderCatalogTable();
  document.getElementById("inspector-empty").classList.add("hidden");
  document.getElementById("inspector-content").classList.remove("hidden");
  document.getElementById("v-kicker").textContent = `LOADING TELEMETRY FOR TIC ${ticId}...`;

  const resp = await fetch(`/api/inspect/${dataset}/${ticId}`);
  const data = await resp.json();
  renderInspection(data);
}

function renderInspection(data) {
  const cls = data.predicted_class;
  document.getElementById("v-kicker").textContent =
    `TIC ${data.tic_id} • SECTOR ${data.sector} • ${data.fits_available ? "LIVE FITS TELEMETRY" : "CATALOG SUMMARY"}`;
  const badge = document.getElementById("v-class");
  badge.textContent = cls;
  badge.className = `badge badge-${cls}`;
  document.getElementById("v-conf").textContent =
    `Overall Confidence: ${(data.overall_confidence * 100).toFixed(1)}% (BLS SDE: ${data.bls_sde.toFixed(1)})`;

  const p = data.params;
  document.getElementById("p-period").textContent = `${p.period_days.toFixed(5)} ± ${p.period_err_days.toFixed(5)} d`;
  document.getElementById("p-dur").textContent = `${p.duration_hr.toFixed(2)} ± ${p.duration_err_hr.toFixed(2)} hr`;
  document.getElementById("p-depth").textContent = `${p.depth_ppm.toFixed(0)} ± ${p.depth_err_ppm.toFixed(0)} ppm`;
  document.getElementById("p-snr").textContent = `${data.red_noise_snr.toFixed(1)} (β=${data.red_noise_beta.toFixed(2)})`;

  // Probability bar
  const probs = data.class_probabilities;
  const clsOrder = ["Other", "Blend", "EB", "Transit"];
  Plotly.newPlot(
    "plot-probs",
    [{
      type: "bar",
      orientation: "h",
      x: clsOrder.map((c) => (probs[c] || 0) * 100),
      y: clsOrder,
      marker: { color: clsOrder.map((c) => CLASS_COLORS[c]) },
      text: clsOrder.map((c) => `${((probs[c] || 0) * 100).toFixed(1)}%`),
      textposition: "outside",
      cliponaxis: false,
    }],
    {
      ...PLOTLY_LAYOUT_BASE,
      title: "AI Class Probabilities (%)",
      xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, range: [0, 122], tickmode: "linear", tick0: 0, dtick: 25, ticksuffix: "%" },
      margin: { l: 64, r: 28, t: 36, b: 34 },
    },
    { responsive: true, displayModeBar: false }
  );

  // SHAP drivers
  const shap = (data.shap_reasons || []).slice().reverse();
  Plotly.newPlot(
    "plot-shap",
    [{
      type: "bar",
      orientation: "h",
      x: shap.map((s) => s.shap_impact),
      y: shap.map((s) => s.feature),
      marker: { color: shap.map((s) => (s.shap_impact >= 0 ? "#10b981" : "#f43f5e")) },
      text: shap.map((s) => `${s.shap_impact >= 0 ? "+" : ""}${s.shap_impact.toFixed(2)}`),
      textposition: "outside",
      cliponaxis: false,
    }],
    {
      ...PLOTLY_LAYOUT_BASE,
      title: `SHAP Drivers for '${cls}'`,
      margin: { l: 165, r: 42, t: 36, b: 34 },
    },
    { responsive: true, displayModeBar: false }
  );

  const pl = data.plots || {};
  const hasFullFits = Boolean(pl.oot_time && pl.oot_time.length);
  document.getElementById("plot-lc").parentElement.classList.toggle("hidden", !hasFullFits);
  document.getElementById("plot-bls").parentElement.classList.toggle("hidden", !hasFullFits);
  document.getElementById("plot-centroid").parentElement.classList.toggle("hidden", !hasFullFits);

  if (hasFullFits) {
    Plotly.newPlot(
      "plot-lc",
      [
        { x: pl.oot_time, y: pl.oot_flux_ppt, mode: "markers", type: "scattergl", marker: { size: 3, color: "#64748b", opacity: 0.5 }, name: "OOT" },
        { x: pl.in_time, y: pl.in_flux_ppt, mode: "markers", type: "scattergl", marker: { size: 4.5, color: "#f43f5e" }, name: "In-Transit" },
      ],
      { ...PLOTLY_LAYOUT_BASE, title: "Detrended PDCSAP Light Curve (ppt)", showlegend: false },
      { responsive: true }
    );

    Plotly.newPlot(
      "plot-bls",
      [{ x: pl.bls_period, y: pl.bls_power, mode: "lines", line: { color: "#38bdf8", width: 1.5 }, name: "BLS" }],
      {
        ...PLOTLY_LAYOUT_BASE,
        title: `BLS Periodogram (Best P = ${p.period_days.toFixed(4)} d)`,
        shapes: [{ type: "line", x0: p.period_days, x1: p.period_days, y0: 0, y1: 1, yref: "paper", line: { color: "#f43f5e", dash: "dash", width: 1.5 } }],
      },
      { responsive: true }
    );

    Plotly.newPlot(
      "plot-centroid",
      [
        { x: pl.cx_oot, y: pl.cy_oot, mode: "markers", type: "scattergl", marker: { size: 4, color: "#64748b", opacity: 0.45 }, name: "Local OOT" },
        { x: pl.cx_in, y: pl.cy_in, mode: "markers", type: "scattergl", marker: { size: 5, color: "#f43f5e" }, name: "In-Transit" },
      ],
      { ...PLOTLY_LAYOUT_BASE, title: `Pixel Centroid Shift (${data.vetting.centroid_shift_sigma.toFixed(2)}σ)` },
      { responsive: true }
    );
  }

  const phaseTraces = [];
  if (pl.phase_hr) {
    phaseTraces.push({ x: pl.phase_hr, y: pl.phase_flux_ppm, mode: "markers", type: "scattergl", marker: { size: 4, color: "#64748b", opacity: 0.4 }, name: "Cadences" });
  }
  if (pl.bin_hr && pl.bin_hr.length) {
    phaseTraces.push({
      x: pl.bin_hr,
      y: pl.bin_flux_ppm,
      error_y: { type: "data", array: pl.bin_err_ppm, visible: true, color: "#cbd5e1" },
      mode: "markers",
      marker: { size: 6, color: "#fff" },
      name: "Binned",
    });
  }
  if (pl.model_hr) {
    phaseTraces.push({ x: pl.model_hr, y: pl.model_ppm, mode: "lines", line: { color: "#10b981", width: 2.5 }, name: "Limb-Darkened Fit" });
  }
  Plotly.newPlot(
    "plot-phase",
    phaseTraces,
    { ...PLOTLY_LAYOUT_BASE, title: "Phase-Folded Transit & Physical Model (ppm)", showlegend: false },
    { responsive: true }
  );

  const v = data.vetting;
  document.getElementById("vetting-strip").innerHTML = `
    <div class="vet-item"><span>Rp/R* &amp; Impact b</span>${p.rp_rs.toFixed(4)} / b=${p.impact_b.toFixed(2)}</div>
    <div class="vet-item"><span>Odd-Even Diff</span>${v.odd_even_sigma.toFixed(2)} σ</div>
    <div class="vet-item"><span>Secondary Eclipse SNR</span>${v.secondary_snr.toFixed(2)}</div>
    <div class="vet-item"><span>Aperture CROWDSAP</span>${v.crowdsap.toFixed(3)}</div>
  `;
}

function renderBenchmarks(ov) {
  const ens = ov.ensemble;
  const classes = ["Transit", "EB", "Blend", "Other"];
  Plotly.newPlot(
    "plot-cm",
    [{
      z: ens.confusion_matrix,
      x: classes,
      y: classes,
      type: "heatmap",
      colorscale: "Tealgrn",
      text: ens.confusion_matrix,
      texttemplate: "%{text}",
    }],
    { ...PLOTLY_LAYOUT_BASE, title: "5-Fold Star-Grouped Confusion Matrix" },
    { responsive: true, displayModeBar: false }
  );

  Plotly.newPlot(
    "plot-pr",
    [{
      x: ens.pr_curve_recall,
      y: ens.pr_curve_precision,
      mode: "lines",
      line: { color: "#10b981", width: 2.5 },
      fill: "tozeroy",
      fillcolor: "rgba(16,185,129,0.12)",
    }],
    {
      ...PLOTLY_LAYOUT_BASE,
      title: `Transit Precision-Recall Curve (AP = ${ens.transit_pr_auc.toFixed(3)})`,
      xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: "Recall", range: [0, 1.02] },
      yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: "Precision", range: [0, 1.04] },
    },
    { responsive: true, displayModeBar: false }
  );

  const shapTop = (ov.top_shap || []).slice(0, 12).reverse();
  Plotly.newPlot(
    "plot-global-shap",
    [{
      type: "bar",
      orientation: "h",
      x: shapTop.map((s) => s.mean_abs_shap),
      y: shapTop.map((s) => s.feature),
      marker: { color: "#38bdf8" },
    }],
    { ...PLOTLY_LAYOUT_BASE, title: "Global Top-12 SHAP Feature Importance", margin: { l: 165, r: 20, t: 36, b: 36 } },
    { responsive: true, displayModeBar: false }
  );

  const tbody = document.querySelector("#models-table tbody");
  tbody.innerHTML = "";
  for (const [name, m] of Object.entries(ov.models_table || {})) {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${name}</strong></td>
      <td>${m.transit_pr_auc.toFixed(3)}</td>
      <td>${m.transit_roc_auc.toFixed(3)}</td>
      <td>${m.macro_f1.toFixed(3)}</td>
      <td>${(m.transit_fpr * 100).toFixed(2)}%</td>
    `;
    tbody.appendChild(tr);
  }
}

function setupUploadAndSimulator() {
  document.getElementById("mast-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const ticVal = document.getElementById("mast-tic-input").value.trim();
    if (!ticVal) return;
    await fetchAndInspectTic(ticVal);
  });

  document.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("mast-tic-input").value = btn.dataset.tic;
      fetchAndInspectTic(btn.dataset.tic);
    });
  });

  document.getElementById("upload-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("fits-file");
    if (!fileInput.files.length) return;
    const status = document.getElementById("upload-status");
    status.textContent = "RUNNING BLS & PHYSICAL FIT...";
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    const resp = await fetch("/api/analyze", { method: "POST", body: fd });
    const data = await resp.json();
    if (data.error) {
      status.textContent = `ERROR: ${data.error}`;
      return;
    }
    status.textContent = `COMPLETE -> ${data.predicted_class} (${(data.overall_confidence * 100).toFixed(1)}%)`;
    document.querySelector('[data-tab="inspector"]').click();
    document.getElementById("inspector-empty").classList.add("hidden");
    document.getElementById("inspector-content").classList.remove("hidden");
    renderInspection(data);
  });

  const bindings = [
    ["sim-p", "lbl-p", 2],
    ["sim-k", "lbl-k", 3],
    ["sim-dur", "lbl-dur", 1],
    ["sim-noise", "lbl-noise", 0],
    ["sim-cent", "lbl-cent", 2],
    ["sim-sec", "lbl-sec", 3],
  ];
  for (const [id, lbl, dec] of bindings) {
    document.getElementById(id).addEventListener("input", (e) => {
      document.getElementById(lbl).textContent = Number(e.target.value).toFixed(dec);
    });
  }

  document.getElementById("run-sim-btn").addEventListener("click", async () => {
    const st = document.getElementById("sim-status");
    st.textContent = "INJECTING & RUNNING AI PIPELINE...";
    const payload = {
      period_days: Number(document.getElementById("sim-p").value),
      rp_rs: Number(document.getElementById("sim-k").value),
      duration_hr: Number(document.getElementById("sim-dur").value),
      noise_ppm: Number(document.getElementById("sim-noise").value),
      centroid_shift_px: Number(document.getElementById("sim-cent").value),
      secondary_depth: Number(document.getElementById("sim-sec").value),
    };
    const resp = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    st.textContent = "DONE";
    document.getElementById("sim-results").classList.remove("hidden");
    const badge = document.getElementById("sim-class");
    badge.textContent = data.predicted_class;
    badge.className = `badge badge-${data.predicted_class}`;
    document.getElementById("sim-conf").textContent = `Confidence: ${(data.overall_confidence * 100).toFixed(1)}%`;
    document.getElementById("sim-period").textContent = `${data.params.period_days.toFixed(5)} ± ${data.params.period_err_days.toFixed(5)} d`;
    document.getElementById("sim-dur-out").textContent = `${data.params.duration_hr.toFixed(2)} ± ${data.params.duration_err_hr.toFixed(2)} hr`;
    document.getElementById("sim-depth").textContent = `${data.params.depth_ppm.toFixed(0)} ± ${data.params.depth_err_ppm.toFixed(0)} ppm`;
    document.getElementById("sim-snr").textContent = `${data.red_noise_snr.toFixed(1)}`;

    const pl = data.plots;
    Plotly.newPlot(
      "sim-plot-phase",
      [
        { x: pl.phase_hr, y: pl.phase_flux_ppm, mode: "markers", type: "scattergl", marker: { size: 4, color: "#64748b", opacity: 0.45 }, name: "Cadences" },
        { x: pl.model_hr, y: pl.model_ppm, mode: "lines", line: { color: "#10b981", width: 2.5 }, name: "Recovered Model" },
      ],
      { ...PLOTLY_LAYOUT_BASE, title: "Injected Light Curve & Recovered Physical Fit", showlegend: false },
      { responsive: true }
    );
    const shap = (data.shap_reasons || []).slice().reverse();
    Plotly.newPlot(
      "sim-plot-shap",
      [{
        type: "bar",
        orientation: "h",
        x: shap.map((s) => s.shap_impact),
        y: shap.map((s) => s.feature),
        marker: { color: shap.map((s) => (s.shap_impact >= 0 ? "#10b981" : "#f43f5e")) },
      }],
      { ...PLOTLY_LAYOUT_BASE, title: `SHAP Drivers for '${data.predicted_class}'`, margin: { l: 155, r: 20, t: 36, b: 36 } },
      { responsive: true, displayModeBar: false }
    );
  });
}

async function fetchAndInspectTic(ticVal) {
  const st = document.getElementById("mast-status");
  st.textContent = `FETCHING TIC ${ticVal} FROM NASA/STScI...`;
  const resp = await fetch("/api/fetch-tic", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tic_id: ticVal }),
  });
  const data = await resp.json();
  if (data.error) {
    st.textContent = `ERROR: ${data.error}`;
    return;
  }
  st.textContent = `LIVE RESULT -> ${data.predicted_class} (${(data.overall_confidence * 100).toFixed(1)}%)`;
  document.getElementById("inspector-empty").classList.add("hidden");
  document.getElementById("inspector-content").classList.remove("hidden");
  renderInspection(data);
}

async function init() {
  startTransitCanvas();
  setupTabs();
  setupUploadAndSimulator();

  const resp = await fetch("/api/overview");
  const ov = await resp.json();
  STATE.overview = ov;

  document.getElementById("status-text").textContent = ov.pipeline_ready
    ? "AI PIPELINE ONLINE • MODEL READY"
    : "MODEL WEIGHTS MISSING";
  document.getElementById("kpi-curated").textContent = ov.n_curated;
  document.getElementById("kpi-prauc").textContent = ov.ensemble.transit_pr_auc.toFixed(3);
  document.getElementById("kpi-rocauc").textContent = ov.ensemble.transit_roc_auc.toFixed(3);
  document.getElementById("kpi-blind").textContent = ov.n_science;
  document.getElementById("btn-ds-curated").textContent = `Curated (${ov.n_curated})`;
  document.getElementById("btn-ds-science").textContent = `Blind S6 (${ov.n_science})`;

  if (ov.subset_metrics && ov.subset_metrics.n_stars) {
    document.getElementById("subset-note").innerHTML =
      `On the <strong>${ov.subset_metrics.n_stars}-star</strong> BLS periodic-dip subset, the Ensemble achieves ` +
      `<strong>Transit PR-AUC = ${ov.subset_metrics.transit_pr_auc.toFixed(3)}</strong> and ` +
      `<strong>ROC-AUC = ${ov.subset_metrics.transit_roc_auc.toFixed(3)}</strong> (Macro-F1 = ${ov.subset_metrics.macro_f1.toFixed(3)}).`;
  }

  renderCatalogTable();
  renderBenchmarks(ov);

  if (ov.curated_targets && ov.curated_targets.length) {
    const firstTransit = ov.curated_targets.find((r) => r.true_class === "Transit" && r.predicted_class === "Transit") || ov.curated_targets[0];
    loadStarDetail("curated", firstTransit.tic_id);
  }
}

init();
