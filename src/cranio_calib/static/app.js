/* CranioCalib Local Web Studio Interactive Frontend */

const state = {
  session: null,
  initialFrontLandmarks: null,
  initialSideLandmarks: null,
  customRubricYaml: "",
  canvasMode: "interactive", // "interactive" | "overlay"
  pillarFilter: "ALL",
  manualTierOverrides: {},
  lastAuditedHybridRatings: null,
  frontImgObj: null,
  sideImgObj: null,
};

const el = (id) => document.getElementById(id);

function showBanner(msg, isError = false) {
  const b = el("alertBanner");
  if (!msg) {
    b.classList.add("hidden");
    return;
  }
  b.textContent = msg;
  b.style.borderColor = isError ? "rgba(239,68,68,0.6)" : "rgba(245,158,11,0.5)";
  b.style.color = isError ? "#fca5a5" : "#fcd34d";
  b.classList.remove("hidden");
}

function deepClone(obj) {
  return obj ? JSON.parse(JSON.stringify(obj)) : null;
}

async function initStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    const mpOk = data.models.find((m) => m.key === "face_landmarker")?.cached;
    const biOk = data.models.find((m) => m.key === "bisenet_onnx")?.cached;
    const pcOk = data.models.find((m) => m.key === "profile_ceph_onnx")?.cached;
    const fbOk = data.models.find((m) => m.key === "frontal_boundary_onnx")?.cached;
    const vlmOk = data.mlx_vlm_available;
    el("modelStatusBadge").textContent =
      `MediaPipe ${mpOk ? "✓" : "…"} · BiSeNet ${biOk ? "✓" : "…"} · Profile DSNT ${pcOk ? "✓" : "–"} · Frontal DSNT ${fbOk ? "✓" : "–"} · MLX-VLM ${vlmOk ? "Ready" : "Optional"}`;
    if (el("backendSelect") && data.landmark_backend) {
      el("backendSelect").value = data.landmark_backend;
    }

    const sel = el("rubricSelect");
    const prevRubric = sel.value;
    sel.innerHTML = "";
    for (const r of data.rubrics) {
      const opt = document.createElement("option");
      opt.value = r.id;
      opt.textContent = `${r.name} (${r.num_metrics} metrics)`;
      sel.appendChild(opt);
    }
    if (prevRubric && Array.from(sel.options).some((o) => o.value === prevRubric)) {
      sel.value = prevRubric;
    }
    el("btnRunVlm").disabled = !vlmOk || !state.session;
  } catch (err) {
    showBanner(`Backend status check failed: ${err.message}`, true);
  }
}

function loadImageElement(dataUrl) {
  return new Promise((resolve, reject) => {
    if (!dataUrl) return resolve(null);
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = dataUrl;
  });
}

async function applySessionPayload(payload, preserveRawImages = false) {
  if (preserveRawImages && state.session) {
    payload.front_raw_url = state.session.front_raw_url;
    payload.side_raw_url = state.session.side_raw_url;
  } else {
    state.initialFrontLandmarks = deepClone(payload.vision.front_landmarks);
    state.initialSideLandmarks = deepClone(payload.vision.side_landmarks);
    state.manualTierOverrides = {};
    state.frontImgObj = await loadImageElement(payload.front_raw_url);
    state.sideImgObj = await loadImageElement(payload.side_raw_url);
  }
  state.session = payload;

  el("btnExportMd").disabled = false;
  el("btnExportJson").disabled = false;
  el("btnResetLandmarks").disabled = false;
  initStatus();

  renderScoreAndPillars();
  renderMeasurementsTable();
  renderMetricsInspector();
  el("promptPacketArea").value = payload.prompt_packet || "";
  renderCanvases();
}

function renderScoreAndPillars() {
  const rep = state.session.report;
  const q = state.session.vision.quality;
  el("trueScoreDisplay").textContent = `${rep.true_score_2dp.toFixed(2)} / 10`;
  el("trueScore4dp").textContent = `4-d.p. trace: ${rep.true_score_4dp.toFixed(4)} · W_total = ${rep.w_total.toFixed(4)}`;
  el("rarityDisplay").textContent = rep.rarity_label;

  const grid = el("pillarsGrid");
  grid.innerHTML = "";
  for (const pid of ["HARM", "MISC", "ANGU", "DIMO"]) {
    const p = rep.pillars[pid];
    const pct = Math.max(0, Math.min(100, p.score_10 * 10));
    const card = document.createElement("div");
    card.className = "pillar-card";
    card.innerHTML = `
      <div class="pillar-top">
        <span class="pillar-id">${pid}</span>
        <span class="pillar-score">${p.score_10.toFixed(2)}/10</span>
      </div>
      <div class="pillar-bar"><div class="pillar-bar-fill" style="width:${pct}%"></div></div>
      <div class="pillar-meta">
        <span>raw ${p.raw_sum.toFixed(2)} / ${p.max_raw.toFixed(0)}</span>
        <span>pf ${p.penalty_factor.toFixed(3)} · w ${(p.normalized_weight * 100).toFixed(1)}%</span>
      </div>
    `;
    grid.appendChild(card);
  }

  const qc = el("qcBox");
  const poseText =
    q.yaw_deg !== null
      ? `3D Pose: yaw ${q.yaw_deg > 0 ? "+" : ""}${q.yaw_deg}°, pitch ${q.pitch_deg > 0 ? "+" : ""}${q.pitch_deg}°, roll ${q.roll_deg > 0 ? "+" : ""}${q.roll_deg}°`
      : "3D Pose: N/A";
  const irisText = q.iris_diameter_px
    ? `Iris HVID: ${q.iris_diameter_px} px (${q.mm_per_px} mm/px)`
    : "";
  const limText =
    rep.photo_limitations && rep.photo_limitations.length
      ? `Limitations: ${rep.photo_limitations.join(" · ")}`
      : "Limitations: None detected (clean front & side reference views)";
  qc.textContent = [poseText, irisText, limText].filter(Boolean).join("  |  ");
  qc.classList.remove("hidden");
}

function renderMeasurementsTable() {
  if (!state.session) return;
  const q = (el("measSearch").value || "").toLowerCase().trim();
  const tbody = el("measTable").querySelector("tbody");
  tbody.innerHTML = "";
  for (const mv of Object.values(state.session.vision.measurements)) {
    if (
      q &&
      !mv.label.toLowerCase().includes(q) &&
      !mv.key.toLowerCase().includes(q) &&
      !mv.display.toLowerCase().includes(q)
    ) {
      continue;
    }
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${mv.label}</strong></td>
      <td class="mono">${mv.view}</td>
      <td class="mono">${mv.occluded ? '<span class="badge badge-occluded">[OCCLUDED]</span>' : mv.display}</td>
      <td class="mono">${mv.ideal_display}</td>
    `;
    tbody.appendChild(tr);
  }
}

function sourceBadge(r) {
  if (r.occluded || r.source === "occluded_fallback") {
    return '<span class="badge badge-occluded">OCCLUDED</span>';
  }
  if (r.source === "cv_exact") {
    return '<span class="badge badge-exact">CV-EXACT</span>';
  }
  if (r.source === "manual_override" || r.source === "local_vlm" || r.source === "external_ai") {
    return `<span class="badge badge-manual">${r.source.toUpperCase()}</span>`;
  }
  return '<span class="badge badge-signal">CV-SIGNAL</span>';
}

function renderMetricsInspector() {
  if (!state.session) return;
  const q = (el("metricSearch").value || "").toLowerCase().trim();
  const specsById = Object.fromEntries(state.session.rubric.metrics.map((m) => [m.id, m]));
  const tbody = el("metricsTable").querySelector("tbody");
  tbody.innerHTML = "";

  for (const r of state.session.report.ratings) {
    if (state.pillarFilter !== "ALL" && r.pillar !== state.pillarFilter) continue;
    if (
      q &&
      !r.name.toLowerCase().includes(q) &&
      !r.justification.toLowerCase().includes(q) &&
      !r.pillar.toLowerCase().includes(q)
    ) {
      continue;
    }
    const spec = specsById[r.metric_id];
    const tr = document.createElement("tr");

    const opts = spec.tiers
      .map((pts, idx) => {
        const t = idx + 1;
        const sign = pts > 0 ? `+${pts}` : `${pts}`;
        return `<option value="${t}" ${t === r.tier ? "selected" : ""}>T${t} (${sign})</option>`;
      })
      .join("");

    const ptsStr = r.points > 0 ? `+${r.points}` : `${r.points}`;
    tr.innerHTML = `
      <td class="mono">${r.pillar}${r.subsection ? "·" + r.subsection : ""}</td>
      <td><strong>${r.name}</strong></td>
      <td><select class="tier-select" data-mid="${r.metric_id}">${opts}</select></td>
      <td class="mono">${ptsStr}</td>
      <td>${sourceBadge(r)}</td>
      <td>${r.justification}</td>
    `;
    tbody.appendChild(tr);
  }

  tbody.querySelectorAll(".tier-select").forEach((sel) => {
    sel.addEventListener("change", async (e) => {
      const mid = e.target.getAttribute("data-mid");
      const newTier = parseInt(e.target.value, 10);
      state.manualTierOverrides[mid] = newTier;
      await updateSingleTierScore(mid, newTier);
    });
  });
}

async function updateSingleTierScore(metricId, newTier) {
  const specsById = Object.fromEntries(state.session.rubric.metrics.map((m) => [m.id, m]));
  const spec = specsById[metricId];
  const ratings = state.session.report.ratings.map((r) => {
    if (r.metric_id !== metricId) return r;
    return {
      ...r,
      tier: newTier,
      points: spec.tiers[newTier - 1],
      source: "manual_override",
      occluded: false,
      locked_by_cv: false,
      justification: `[MANUAL] Set to Tier ${newTier} in Inspector (prev: ${r.justification})`,
    };
  });

  const res = await fetch("/api/score-ratings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      rubric_id: el("rubricSelect").value,
      custom_rubric_yaml: state.customRubricYaml || null,
      ratings,
      photo_limitations: state.session.report.photo_limitations,
    }),
  });
  if (res.ok) {
    const data = await res.json();
    state.session.report = data.report;
    renderScoreAndPillars();
    renderMetricsInspector();
  }
}

/* ==================== INTERACTIVE LANDMARK CANVAS ==================== */

function renderCanvases() {
  if (!state.session) return;
  const isOverlay = state.canvasMode === "overlay";

  // Front view
  const fCanvas = el("frontCanvas");
  const fImg = el("frontOverlayImg");
  const fEmpty = el("frontEmpty");
  if (state.frontImgObj && state.session.vision.front_landmarks) {
    fEmpty.classList.add("hidden");
    if (isOverlay && state.session.front_overlay_url) {
      fCanvas.classList.add("hidden");
      fImg.src = state.session.front_overlay_url;
      fImg.classList.remove("hidden");
    } else {
      fImg.classList.add("hidden");
      fCanvas.classList.remove("hidden");
      drawInteractiveLandmarkCanvas(fCanvas, state.frontImgObj, state.session.vision.front_landmarks, "front");
    }
  }

  // Side view
  const sCanvas = el("sideCanvas");
  const sImg = el("sideOverlayImg");
  const sEmpty = el("sideEmpty");
  if (state.sideImgObj && state.session.vision.side_landmarks) {
    sEmpty.classList.add("hidden");
    if (isOverlay && state.session.side_overlay_url) {
      sCanvas.classList.add("hidden");
      sImg.src = state.session.side_overlay_url;
      sImg.classList.remove("hidden");
    } else {
      sImg.classList.add("hidden");
      sCanvas.classList.remove("hidden");
      drawInteractiveLandmarkCanvas(sCanvas, state.sideImgObj, state.session.vision.side_landmarks, "side");
    }
  } else if (state.sideImgObj) {
    sCanvas.classList.add("hidden");
    sEmpty.classList.add("hidden");
    sImg.src = state.session.side_raw_url;
    sImg.classList.remove("hidden");
  } else {
    sCanvas.classList.add("hidden");
    sImg.classList.add("hidden");
    sEmpty.textContent =
      "No Side Profile image selected — choose a file in '2. Lateral Side Profile' above (Rule 4 neutral fallback active for side-only metrics)";
    sEmpty.classList.remove("hidden");
  }
}

function drawInteractiveLandmarkCanvas(canvas, imgObj, lmSet, viewKind, hoveredId = null) {
  canvas.width = imgObj.naturalWidth;
  canvas.height = imgObj.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(imgObj, 0, 0);

  const pts = lmSet.points;
  const lw = Math.max(1.5, Math.min(canvas.width, canvas.height) / 420);
  const rad = Math.max(4, Math.min(canvas.width, canvas.height) / 170);

  const line = (k1, k2, color) => {
    const a = pts[k1];
    const b = pts[k2];
    if (!a || !b || a.occluded || b.occluded) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  };

  if (viewKind === "front") {
    line("temp_r", "temp_l", "rgba(125, 211, 252, 0.85)");
    line("zygo_r", "zygo_l", "rgba(45, 212, 191, 0.9)");
    line("alar_r", "alar_l", "rgba(251, 191, 36, 0.9)");
    line("cheilion_r", "cheilion_l", "rgba(244, 114, 182, 0.9)");
    line("gonion_r", "gonion_l", "rgba(96, 165, 250, 0.9)");
    line("gonion_r", "chin_r", "rgba(250, 204, 21, 0.95)");
    line("chin_r", "menton", "rgba(250, 204, 21, 0.95)");
    line("gonion_l", "chin_l", "rgba(250, 204, 21, 0.95)");
    line("chin_l", "menton", "rgba(250, 204, 21, 0.95)");
    line("neck_r", "neck_l", "rgba(192, 132, 252, 0.85)");
    line("endo_r", "exo_r", "rgba(74, 222, 128, 0.95)");
    line("endo_l", "exo_l", "rgba(74, 222, 128, 0.95)");
    line("trichion", "menton", "rgba(226, 232, 240, 0.45)");
  } else {
    const chain = [
      "forehead_sup",
      "glabella_side",
      "nasion_side",
      "dorsum_side",
      "pronasale_side",
      "columella_side",
      "subnasale_side",
      "labiale_superius_side",
      "stomion_side",
      "labiale_inferius_side",
      "supramentale_side",
      "pogonion_side",
      "menton_side",
    ];
    for (let i = 0; i < chain.length - 1; i++) {
      line(chain[i], chain[i + 1], "rgba(251, 191, 36, 0.9)");
    }
    line("articulare_side", "gonion_side", "rgba(74, 222, 128, 0.95)");
    line("gonion_side", "menton_side", "rgba(74, 222, 128, 0.95)");
    line("porion_side", "orbitale_side", "rgba(148, 163, 184, 0.7)");
  }

  for (const p of Object.values(pts)) {
    const isHover = p.id === hoveredId;
    ctx.beginPath();
    ctx.arc(p.x, p.y, isHover ? rad * 1.45 : rad, 0, Math.PI * 2);
    ctx.fillStyle = p.occluded ? "#64748b" : isHover ? "#facc15" : "#2dd4bf";
    ctx.fill();
    ctx.lineWidth = Math.max(1, lw * 0.7);
    ctx.strokeStyle = "#090d16";
    ctx.stroke();
  }
}

function attachCanvasInteraction(canvasId, hudId, viewKind) {
  const canvas = el(canvasId);
  const hud = el(hudId);
  let draggingId = null;

  const getLmSet = () =>
    state.session
      ? viewKind === "front"
        ? state.session.vision.front_landmarks
        : state.session.vision.side_landmarks
      : null;

  const getImgObj = () => (viewKind === "front" ? state.frontImgObj : state.sideImgObj);

  const eventToImageXY = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const sx = canvas.width / Math.max(1, rect.width);
    const sy = canvas.height / Math.max(1, rect.height);
    return {
      x: (ev.clientX - rect.left) * sx,
      y: (ev.clientY - rect.top) * sy,
    };
  };

  const findNearestPoint = (xy) => {
    const lmSet = getLmSet();
    if (!lmSet) return null;
    const hitRadius = Math.max(10, Math.min(canvas.width, canvas.height) / 55);
    let best = null;
    let bestDist = hitRadius;
    for (const p of Object.values(lmSet.points)) {
      const d = Math.hypot(p.x - xy.x, p.y - xy.y);
      if (d <= bestDist) {
        bestDist = d;
        best = p;
      }
    }
    return best;
  };

  canvas.addEventListener("pointerdown", async (ev) => {
    const lmSet = getLmSet();
    if (!lmSet) return;
    const xy = eventToImageXY(ev);
    const hit = findNearestPoint(xy);
    if (!hit) return;

    if (ev.shiftKey) {
      hit.occluded = !hit.occluded;
      drawInteractiveLandmarkCanvas(canvas, getImgObj(), lmSet, viewKind, hit.id);
      await recomputeFromLandmarks();
      return;
    }
    draggingId = hit.id;
    canvas.setPointerCapture(ev.pointerId);
  });

  canvas.addEventListener("pointermove", (ev) => {
    const lmSet = getLmSet();
    const imgObj = getImgObj();
    if (!lmSet || !imgObj) return;
    const xy = eventToImageXY(ev);

    if (draggingId && lmSet.points[draggingId]) {
      const p = lmSet.points[draggingId];
      p.x = Math.max(0, Math.min(canvas.width, Math.round(xy.x * 10) / 10));
      p.y = Math.max(0, Math.min(canvas.height, Math.round(xy.y * 10) / 10));
      hud.textContent = `Dragging ${p.label}: (${p.x.toFixed(1)}, ${p.y.toFixed(1)})`;
      drawInteractiveLandmarkCanvas(canvas, imgObj, lmSet, viewKind, draggingId);
      return;
    }

    const hit = findNearestPoint(xy);
    if (hit) {
      hud.textContent = `${hit.label} (${hit.x.toFixed(0)}, ${hit.y.toFixed(0)})${hit.occluded ? " [OCCLUDED]" : ""}`;
      drawInteractiveLandmarkCanvas(canvas, imgObj, lmSet, viewKind, hit.id);
    } else {
      hud.textContent = `(${xy.x.toFixed(0)}, ${xy.y.toFixed(0)})`;
      drawInteractiveLandmarkCanvas(canvas, imgObj, lmSet, viewKind, null);
    }
  });

  canvas.addEventListener("pointerup", async (ev) => {
    if (!draggingId) return;
    draggingId = null;
    try {
      canvas.releasePointerCapture(ev.pointerId);
    } catch (_) {}
    await recomputeFromLandmarks();
  });
}

async function recomputeFromLandmarks() {
  if (!state.session) return;
  try {
    const res = await fetch("/api/recompute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        rubric_id: el("rubricSelect").value,
        custom_rubric_yaml: state.customRubricYaml || null,
        front_raw_url: state.session.front_raw_url,
        side_raw_url: state.session.side_raw_url,
        front_landmarks: state.session.vision.front_landmarks,
        side_landmarks: state.session.vision.side_landmarks,
        quality: state.session.vision.quality,
        colorimetry: state.session.vision.colorimetry,
        manual_tier_overrides: state.manualTierOverrides,
      }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Recompute failed");
    }
    const payload = await res.json();
    await applySessionPayload(payload, true);
    showBanner("");
  } catch (err) {
    showBanner(`Landmark recompute error: ${err.message}`, true);
  }
}

/* ==================== EVENT WIRING ==================== */

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    el(btn.dataset.tab).classList.add("active");
  });
});

el("pillarFilter").querySelectorAll(".seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    el("pillarFilter").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.pillarFilter = btn.dataset.pillar;
    renderMetricsInspector();
  });
});

el("modeInteractive").addEventListener("click", () => {
  state.canvasMode = "interactive";
  el("modeInteractive").classList.add("active");
  el("modeOverlay").classList.remove("active");
  renderCanvases();
});

el("modeOverlay").addEventListener("click", () => {
  state.canvasMode = "overlay";
  el("modeOverlay").classList.add("active");
  el("modeInteractive").classList.remove("active");
  renderCanvases();
});

el("btnResetLandmarks").addEventListener("click", async () => {
  if (!state.session) return;
  state.session.vision.front_landmarks = deepClone(state.initialFrontLandmarks);
  state.session.vision.side_landmarks = deepClone(state.initialSideLandmarks);
  state.manualTierOverrides = {};
  await recomputeFromLandmarks();
});

el("measSearch").addEventListener("input", renderMeasurementsTable);
el("metricSearch").addEventListener("input", renderMetricsInspector);

el("customRubricInput").addEventListener("change", async (ev) => {
  const file = ev.target.files[0];
  if (!file) {
    state.customRubricYaml = "";
    return;
  }
  state.customRubricYaml = await file.text();
  showBanner(`Loaded custom rubric config '${file.name}'. Click Run Analysis or drag a landmark to apply.`);
  if (state.session) await recomputeFromLandmarks();
});

el("rubricSelect").addEventListener("change", async () => {
  state.customRubricYaml = "";
  el("customRubricInput").value = "";
  if (state.session) await recomputeFromLandmarks();
});

if (el("backendSelect")) {
  el("backendSelect").addEventListener("change", async () => {
    const mode = el("backendSelect").value || "hybrid";
    try {
      const res = await fetch("/api/landmark-backend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backend: mode }),
      });
      if (!res.ok) throw new Error((await res.json()).detail || "Failed to switch landmark backend");
      await initStatus();
      if (state.session) {
        showBanner(`Landmark backend set to '${mode}'. Re-run analysis or click Load IRB-Safe Demo Subject to extract landmarks with '${mode}'.`);
      } else {
        showBanner("");
      }
    } catch (err) {
      showBanner(err.message, true);
    }
  });
}

el("btnLoadDemo").addEventListener("click", async () => {
  el("btnLoadDemo").disabled = true;
  const backend = el("backendSelect") ? el("backendSelect").value : "hybrid";
  showBanner(`Running local CV analysis (${backend} backend) on IRB-safe demo subject…`);
  try {
    const rubricId = el("rubricSelect").value || "calibrated_96_male";
    const res = await fetch(
      `/api/analyze-demo?rubric_id=${encodeURIComponent(rubricId)}&landmark_backend=${encodeURIComponent(backend)}`,
      { method: "POST" }
    );
    if (!res.ok) throw new Error((await res.json()).detail || "Demo failed");
    const payload = await res.json();
    await applySessionPayload(payload, false);
    showBanner("");
  } catch (err) {
    showBanner(err.message, true);
  } finally {
    el("btnLoadDemo").disabled = false;
  }
});

// Auto-run analysis when Side Profile is selected if Front View is already chosen
el("sideInput").addEventListener("change", () => {
  if (el("sideInput").files[0] && el("frontInput").files[0]) {
    el("analyzeForm").requestSubmit();
  } else if (el("sideInput").files[0] && !el("frontInput").files[0]) {
    showBanner("Side Profile selected — now choose '1. Neutral Front View' and click Run Local CV Analysis.");
  }
});

el("analyzeForm").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const frontFile = el("frontInput").files[0];
  const sideFile = el("sideInput").files[0];
  if (!frontFile) {
    showBanner("Please select a Neutral Front View image (or click 'Load IRB-Safe Demo Subject').", true);
    return;
  }
  el("btnAnalyze").disabled = true;
  showBanner("Extracting 478 3D landmarks, iris physical scale, semantic face masks, and 96 metrics…");
  try {
    const fd = new FormData();
    fd.append("front", frontFile);
    if (sideFile) fd.append("side", sideFile);
    fd.append("rubric_id", el("rubricSelect").value || "calibrated_96_male");
    fd.append("custom_rubric_yaml", state.customRubricYaml || "");
    if (el("backendSelect")) {
      fd.append("landmark_backend", el("backendSelect").value || "hybrid");
    }

    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    if (!res.ok) throw new Error((await res.json()).detail || "Analysis failed");
    const payload = await res.json();
    await applySessionPayload(payload, false);
    showBanner("");
  } catch (err) {
    showBanner(err.message, true);
  } finally {
    el("btnAnalyze").disabled = false;
  }
});

el("btnRunVlm").addEventListener("click", async () => {
  if (!state.session) return;
  el("btnRunVlm").disabled = true;
  showBanner("Running offline Apple Silicon MLX VLM grading pass on soft-tissue & morphological metrics…");
  try {
    const res = await fetch("/api/run-local-vlm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        rubric_id: el("rubricSelect").value,
        custom_rubric_yaml: state.customRubricYaml || null,
        front_raw_url: state.session.front_raw_url,
        side_raw_url: state.session.side_raw_url,
        vision: state.session.vision,
        current_ratings: state.session.report.ratings,
      }),
    });
    if (!res.ok) throw new Error((await res.json()).detail || "Local VLM failed");
    const data = await res.json();
    state.session.report = data.report;
    state.session.prompt_packet = data.prompt_packet;
    renderScoreAndPillars();
    renderMetricsInspector();
    el("promptPacketArea").value = data.prompt_packet;
    showBanner("");
  } catch (err) {
    showBanner(err.message, true);
  } finally {
    initStatus();
  }
});

function downloadBlob(filename, content, mime = "text/markdown;charset=utf-8") {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

el("btnExportMd").addEventListener("click", () => {
  if (!state.session) return;
  downloadBlob("cranio_calib_96_report.md", state.session.report.formatted_markdown);
});

el("btnExportJson").addEventListener("click", () => {
  if (!state.session) return;
  const clean = {
    rubric_id: state.session.rubric.id,
    vision: state.session.vision,
    report: state.session.report,
  };
  downloadBlob("cranio_calib_analysis.json", JSON.stringify(clean, null, 2), "application/json");
});

el("btnCopyPrompt").addEventListener("click", async () => {
  const txt = el("promptPacketArea").value;
  if (!txt) return;
  await navigator.clipboard.writeText(txt);
  el("btnCopyPrompt").textContent = "Copied!";
  setTimeout(() => (el("btnCopyPrompt").textContent = "Copy Full Prompt Packet"), 1600);
});

el("btnDownloadPrompt").addEventListener("click", () => {
  const txt = el("promptPacketArea").value;
  if (!txt) return;
  downloadBlob("grounded_facial_analysis_prompt_packet.md", txt);
});

el("btnLoadSelfReport").addEventListener("click", () => {
  if (!state.session) {
    showBanner("Run or load demo analysis first.", true);
    return;
  }
  el("aiPasteArea").value = state.session.report.formatted_markdown;
});

el("btnRunAudit").addEventListener("click", async () => {
  const raw = el("aiPasteArea").value.trim();
  if (!raw) {
    showBanner("Paste an AI Markdown or JSON response to audit.", true);
    return;
  }
  try {
    const res = await fetch("/api/audit-ai", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        rubric_id: el("rubricSelect").value,
        custom_rubric_yaml: state.customRubricYaml || null,
        ai_text: raw,
        cv_ratings: state.session ? state.session.report.ratings : [],
        enforce_cv_locks: el("chkEnforceCvLocks").checked,
      }),
    });
    if (!res.ok) throw new Error((await res.json()).detail || "Audit failed");
    const audit = await res.json();
    const box = el("auditResultBox");
    const claimed =
      audit.claimed_true_score !== null ? `${audit.claimed_true_score.toFixed(2)}/10` : "Not stated";
    const verScore = `${audit.verified_ai_report.true_score_2dp.toFixed(2)}/10 (${audit.verified_ai_report.true_score_4dp.toFixed(4)})`;
    const hybScore = audit.cv_hybrid_report
      ? `${audit.cv_hybrid_report.true_score_2dp.toFixed(2)}/10 (${audit.cv_hybrid_report.true_score_4dp.toFixed(4)})`
      : "N/A (no active CV session)";

    let issuesHtml = "";
    if (audit.point_mismatches.length) {
      issuesHtml += `<div><strong>Point Hallucinations Caught (${audit.point_mismatches.length}):</strong><ul class="audit-list">${audit.point_mismatches.map((x) => `<li>${x}</li>`).join("")}</ul></div>`;
    }
    if (audit.cv_lock_overrides.length) {
      issuesHtml += `<div style="margin-top:8px"><strong>CV-Locked Geometric Overrides (${audit.cv_lock_overrides.length}):</strong><ul class="audit-list">${audit.cv_lock_overrides.slice(0, 12).map((x) => `<li>${x}</li>`).join("")}</ul></div>`;
    }
    if (!issuesHtml) {
      issuesHtml = `<div style="color:#6ee7b7">Zero tier-point mismatches or CV geometric conflicts detected across ${audit.matched_count}/96 parsed metrics.</div>`;
    }

    box.innerHTML = `
      <div class="audit-grid">
        <div class="audit-stat"><div class="field-label">AI Claimed TRUE_SCORE</div><div class="mono" style="font-size:16px;font-weight:700">${claimed}</div></div>
        <div class="audit-stat"><div class="field-label">Arithmetic-Verified AI Score</div><div class="mono" style="font-size:16px;font-weight:700;color:#93c5fd">${verScore}</div></div>
        <div class="audit-stat"><div class="field-label">CV-Grounded Hybrid Score</div><div class="mono" style="font-size:16px;font-weight:700;color:#2dd4bf">${hybScore}</div></div>
      </div>
      <div style="margin-bottom:6px" class="mono">Parsed: ${audit.matched_count}/96 sub-metrics · Missing (filled via Rule 4 neutral): ${audit.missing_metric_ids.length}</div>
      ${issuesHtml}
    `;
    box.classList.remove("hidden");

    const applyBtn = el("btnApplyAuditHybrid");
    if (audit.cv_hybrid_report) {
      state.lastAuditedHybridRatings = audit.cv_hybrid_report;
      applyBtn.classList.remove("hidden");
    } else {
      state.lastAuditedHybridRatings = audit.verified_ai_report;
      if (state.session) applyBtn.classList.remove("hidden");
    }
    showBanner("");
  } catch (err) {
    showBanner(err.message, true);
  }
});

el("btnApplyAuditHybrid").addEventListener("click", () => {
  if (!state.session || !state.lastAuditedHybridRatings) return;
  state.session.report = state.lastAuditedHybridRatings;
  renderScoreAndPillars();
  renderMetricsInspector();
  document.querySelector('[data-tab="tab-metrics"]').click();
});

attachCanvasInteraction("frontCanvas", "frontCoordHud", "front");
attachCanvasInteraction("sideCanvas", "sideCoordHud", "side");
initStatus();
