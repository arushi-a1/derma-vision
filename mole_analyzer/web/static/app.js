"use strict";

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";

const BAND_COLORS = {
  "Low concern": "var(--low)",
  "Moderate concern": "var(--moderate)",
  "Elevated concern": "var(--elevated)",
  "Not assessed": "var(--na)",
};

const BAND_BLURB = {
  "Low concern": "The measured ABCD features look like a typical benign mole.",
  "Moderate concern": "Some ABCD features are atypical. Worth keeping an eye on.",
  "Elevated concern": "Several ABCD features are atypical. A dermatologist should look at this.",
};

const CRITERIA_META = {
  "Asymmetry": { letter: "A", what: "Mirror overlap across principal axes" },
  "Border irregularity": { letter: "B", what: "Deviation from a smooth circular outline" },
  "Color variation": { letter: "C", what: "Distinct color clusters (k-means)" },
  "Diameter": { letter: "D", what: "Minimum enclosing circle" },
};

const state = {
  source: null,      // { kind: "sample", id } | { kind: "file", file }
  box: null,         // [x0, y0, x1, y1] in image pixels, or null for whole image
  natural: { w: 0, h: 0 },
  lastResult: null,
  requestId: 0,
};

// ---------------------------------------------------------------- samples
async function loadSamples() {
  const res = await fetch("/api/samples");
  const samples = await res.json();
  const wrap = $("samples");
  for (const s of samples) {
    const btn = document.createElement("button");
    btn.className = "sample";
    btn.type = "button";
    btn.dataset.id = s.id;
    btn.title = `${s.id}, ${s.diagnosis} (ISIC Archive, ${s.license})`;
    const isMel = s.diagnosis.toLowerCase().includes("melanoma");
    btn.innerHTML = `<img src="${s.url}" alt="${s.diagnosis} sample ${s.id}" loading="lazy">
      <span class="sample-tag ${isMel ? "mel" : ""}">${s.diagnosis}</span>`;
    btn.addEventListener("click", () => selectSample(s));
    wrap.appendChild(btn);
  }
}

function markActiveSample(id) {
  document.querySelectorAll(".sample").forEach((el) => el.classList.toggle("active", el.dataset.id === id));
}

function selectSample(sample) {
  state.source = { kind: "sample", id: sample.id };
  markActiveSample(sample.id);
  $("stage-title").textContent = `${sample.id}`;
  const confirmed = sample.confirmed_by ? ` (${sample.confirmed_by}-confirmed)` : "";
  $("stage-sub").textContent = `${sample.diagnosis}${confirmed} · ISIC Archive · ${sample.license}`;
  showImage(sample.url);
}

// ----------------------------------------------------------------- upload
function selectFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    showError("Please choose an image file.");
    return;
  }
  state.source = { kind: "file", file };
  markActiveSample(null);
  $("stage-title").textContent = file.name;
  $("stage-sub").textContent = `${(file.size / 1024 / 1024).toFixed(1)} MB upload`;
  showImage(URL.createObjectURL(file));
}

$("file-input").addEventListener("change", (e) => selectFile(e.target.files[0]));

const stage = $("stage");
["dragenter", "dragover"].forEach((t) => stage.addEventListener(t, (e) => {
  e.preventDefault();
  stage.classList.add("dragover");
}));
["dragleave", "drop"].forEach((t) => stage.addEventListener(t, (e) => {
  e.preventDefault();
  stage.classList.remove("dragover");
}));
stage.addEventListener("drop", (e) => {
  // Only react to files dropped from outside the page.
  if (e.dataTransfer && e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]);
});

// ------------------------------------------------------------------ image
function showImage(src) {
  const img = $("photo");
  hideError();
  clearOverlay();
  dragStart = null;
  img.onload = () => {
    state.natural = { w: img.naturalWidth, h: img.naturalHeight };
    $("overlay").setAttribute("viewBox", `0 0 ${img.naturalWidth} ${img.naturalHeight}`);
    stage.classList.remove("empty");
    $("dropzone").hidden = true;
    $("figure").hidden = false;
    $("select-hint").hidden = false;
    state.box = null;
    setSelection(null);
    analyze();
  };
  img.src = src;
}

function clearOverlay() {
  const contour = $("contour");
  contour.setAttribute("points", "");
  contour.classList.remove("draw");
  $("enc-circle").classList.remove("show");
  $("diam-label").classList.remove("show");
}

// -------------------------------------------------------------- selection
const figure = $("figure");
let dragStart = null;

function toImageXY(e) {
  const r = figure.getBoundingClientRect();
  const x = ((e.clientX - r.left) / r.width) * state.natural.w;
  const y = ((e.clientY - r.top) / r.height) * state.natural.h;
  return [Math.max(0, Math.min(state.natural.w, x)), Math.max(0, Math.min(state.natural.h, y))];
}

function setSelection(box) {
  const overlay = $("overlay");
  const rect = $("sel-rect");
  const hole = $("sel-mask-hole");
  if (!box) {
    overlay.classList.remove("has-selection");
    return;
  }
  const [x0, y0, x1, y1] = box;
  const attrs = { x: Math.min(x0, x1), y: Math.min(y0, y1), width: Math.abs(x1 - x0), height: Math.abs(y1 - y0) };
  for (const [k, v] of Object.entries(attrs)) {
    rect.setAttribute(k, v);
    hole.setAttribute(k, v);
  }
  overlay.classList.add("has-selection");
}

figure.addEventListener("pointerdown", (e) => {
  if (!state.natural.w) return;
  figure.setPointerCapture(e.pointerId);
  dragStart = toImageXY(e);
  clearOverlay();
  setSelection([...dragStart, ...dragStart]);
});

figure.addEventListener("pointermove", (e) => {
  if (!dragStart) return;
  setSelection([...dragStart, ...toImageXY(e)]);
});

// Never let the browser start a native image drag from the photo.
figure.addEventListener("dragstart", (e) => e.preventDefault());
figure.addEventListener("pointercancel", () => {
  dragStart = null;
  setSelection(state.box);
});

figure.addEventListener("pointerup", (e) => {
  if (!dragStart) return;
  const [x1, y1] = toImageXY(e);
  const [x0, y0] = dragStart;
  dragStart = null;
  const minSide = Math.min(state.natural.w, state.natural.h) * 0.04;
  if (Math.abs(x1 - x0) < minSide || Math.abs(y1 - y0) < minSide) {
    // A click (or tiny drag) resets to the whole image.
    state.box = null;
    setSelection(null);
  } else {
    state.box = [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)].map(Math.round);
    setSelection(state.box);
  }
  analyze();
});

// ---------------------------------------------------------------- analyze
async function analyze() {
  if (!state.source) return;
  const id = ++state.requestId;
  const form = new FormData();
  if (state.source.kind === "file") form.append("file", state.source.file);
  else form.append("sample_id", state.source.id);
  if (state.box) form.append("box", state.box.join(","));
  const ppm = parseFloat($("ppm").value);
  if (ppm > 0) form.append("pixels_per_mm", String(ppm));

  hideError();
  $("scan").hidden = false;
  const started = performance.now();
  try {
    const [res] = await Promise.all([
      fetch("/api/analyze", { method: "POST", body: form }),
      new Promise((r) => setTimeout(r, 650)), // let the scan animation read as a scan
    ]);
    const data = await res.json();
    if (id !== state.requestId) return; // a newer request superseded this one
    if (!res.ok) throw new Error(data.detail || "Analysis failed.");
    state.lastResult = data;
    render(data, performance.now() - started);
  } catch (err) {
    if (id === state.requestId) showError(err.message);
  } finally {
    if (id === state.requestId) $("scan").hidden = true;
  }
}

// ----------------------------------------------------------------- render
function render(data, ms) {
  renderOverlay(data);
  renderOverall(data);
  renderCriteria(data);
  renderPipeline(data.pipeline);
  $("results-empty").hidden = true;
  $("results").hidden = false;
  $("timing").textContent = `analyzed in ${Math.round(ms)} ms`;
}

function renderOverlay(data) {
  const contour = $("contour");
  contour.setAttribute("points", data.contour.map((p) => p.join(",")).join(" "));
  const len = contour.getTotalLength ? contour.getTotalLength() : 4000;
  contour.style.setProperty("--len", len);
  contour.style.strokeDasharray = len;
  contour.classList.remove("draw");
  void contour.getBoundingClientRect(); // restart animation
  contour.classList.add("draw");

  const { cx, cy, r } = data.enclosing_circle;
  const circle = $("enc-circle");
  circle.setAttribute("cx", cx);
  circle.setAttribute("cy", cy);
  circle.setAttribute("r", r);
  circle.classList.add("show");

  const f = data.features;
  const label = $("diam-label");
  const fontSize = Math.max(12, state.natural.w / 55);
  const text = label.querySelector("text");
  text.textContent = f.diameter_is_estimated
    ? `Ø ${Math.round(f.diameter_px)} px`
    : `Ø ${f.diameter_mm.toFixed(1)} mm`;
  text.setAttribute("font-size", fontSize);
  // Pin the label to the circle's upper-right, kept inside the image.
  const approxW = fontSize * 0.62 * text.textContent.length + fontSize * 1.2;
  const tx = Math.max(fontSize * 0.5, Math.min(state.natural.w - approxW - fontSize * 0.5, cx + r * 0.72));
  const ty = Math.max(fontSize * 1.4, Math.min(state.natural.h - fontSize, cy - r * 0.72));
  text.setAttribute("x", tx + fontSize * 0.6);
  text.setAttribute("y", ty + fontSize * 0.35);
  const bg = label.querySelector("rect");
  bg.setAttribute("x", tx);
  bg.setAttribute("y", ty - fontSize * 0.85);
  bg.setAttribute("width", approxW);
  bg.setAttribute("height", fontSize * 1.7);
  bg.setAttribute("rx", fontSize * 0.4);
  label.classList.add("show");
}

function countUp(el, to, digits = 2, ms = 1100) {
  const start = performance.now();
  const step = (now) => {
    const t = Math.min(1, (now - start) / ms);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = (to * eased).toFixed(digits);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function renderOverall(data) {
  const band = data.overall_band;
  const color = BAND_COLORS[band] || "var(--accent)";
  const gauge = $("gauge-fill");
  gauge.style.setProperty("--band", color);
  gauge.style.strokeDashoffset = 314.16;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    gauge.style.strokeDashoffset = 314.16 * (1 - Math.min(1, data.overall_score));
  }));
  countUp($("overall-score"), data.overall_score);
  const chip = $("overall-band");
  chip.textContent = band;
  chip.style.setProperty("--band", color);
  $("overall-blurb").textContent = BAND_BLURB[band] || "";
}

function criterionValue(c, f) {
  switch (c.name) {
    case "Asymmetry": return c.score.toFixed(2);
    case "Border irregularity": return c.score.toFixed(2);
    case "Color variation": return `${f.color_cluster_count} color${f.color_cluster_count === 1 ? "" : "s"}`;
    case "Diameter": return f.diameter_is_estimated ? `${Math.round(f.diameter_px)} px` : `${f.diameter_mm.toFixed(1)} mm`;
    default: return c.score.toFixed(2);
  }
}

function renderCriteria(data) {
  const wrap = $("criteria");
  wrap.innerHTML = "";
  data.criteria.forEach((c, i) => {
    const meta = CRITERIA_META[c.name] || { letter: "?", what: "" };
    const color = BAND_COLORS[c.band] || "var(--accent)";
    const el = document.createElement("div");
    el.className = "criterion";
    el.style.setProperty("--band", color);
    el.style.animationDelay = `${120 + i * 90}ms`;

    const notAssessed = c.band === "Not assessed";
    const bandLabel = notAssessed ? "Needs calibration" : c.band.replace(" concern", "");
    el.innerHTML = `
      <div class="crit-letter">${meta.letter}</div>
      <div class="crit-name">${c.name}</div>
      <div class="crit-value">${criterionValue(c, data.features)}</div>
      ${c.name === "Color variation" ? `<div class="palette"></div>` : `<div class="crit-bar"><span></span></div>`}
      <div class="crit-detail"><span>${meta.what}</span><span class="crit-band">${bandLabel}</span></div>`;
    wrap.appendChild(el);

    if (c.name === "Color variation") {
      const palette = el.querySelector(".palette");
      for (const p of data.features.color_palette) {
        const sw = document.createElement("span");
        sw.style.background = `rgb(${p.rgb.join(",")})`;
        sw.style.flexGrow = p.share;
        sw.title = `rgb(${p.rgb.join(", ")}): ${(p.share * 100).toFixed(0)}% of lesion`;
        palette.appendChild(sw);
      }
    } else {
      const bar = el.querySelector(".crit-bar span");
      const pct = notAssessed ? 0 : Math.min(1, c.score) * 100;
      setTimeout(() => { bar.style.width = `${pct}%`; }, 150 + i * 90);
    }
  });
}

function renderPipeline(steps) {
  const wrap = $("pipeline");
  wrap.innerHTML = "";
  steps.forEach((s, i) => {
    const el = document.createElement("figure");
    el.className = "step";
    el.style.margin = "0";
    el.innerHTML = `<img src="${s.src}" alt="${s.title}">
      <div class="step-num">0${i + 1}</div>
      <div class="step-title">${s.title}</div>
      <div class="muted small">${s.caption}</div>`;
    wrap.appendChild(el);
  });
  $("pipeline-panel").hidden = false;
}

// ----------------------------------------------------------------- misc UI
function showError(msg) {
  const el = $("error");
  el.textContent = msg;
  el.hidden = false;
}
function hideError() {
  $("error").hidden = true;
}

$("apply-ppm").addEventListener("click", analyze);
$("ppm").addEventListener("keydown", (e) => { if (e.key === "Enter") analyze(); });

$("export").addEventListener("click", () => {
  if (!state.lastResult) return;
  const { pipeline, ...report } = state.lastResult;
  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "dermavision-report.json";
  a.click();
  URL.revokeObjectURL(a.href);
});

loadSamples().catch(() => showError("Could not load sample images."));
