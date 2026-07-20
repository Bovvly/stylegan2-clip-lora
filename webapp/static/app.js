/* ============================================================
   StyleCLIP Studio — клиентская логика
   ============================================================ */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const state = {
  status: null,
  presets: null,
  models: [],
  baseId: "__base__",
  activeModel: null,
  currentPreset: null,
  presetName: "light_style",
  upload: null,
  pollTimer: null,
  job: null,
};

/* ---------- API ---------- */
async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) {}
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return res.json();
}
const getJSON = (p) => api(p);
const postJSON = (p, body) =>
  api(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

/* ---------- Тост ---------- */
let toastTimer = null;
function toast(message, isError = false) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.toggle("is-error", isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (el.hidden = true), 3200);
}

/* ---------- Инициализация ---------- */
async function init() {
  wireTabs();
  wireBanner();
  wireModal();
  wireStudioControls();
  wireTrainForm();

  try {
    const [status, presets, models] = await Promise.all([
      getJSON("/api/status"),
      getJSON("/api/presets"),
      getJSON("/api/models"),
    ]);
    state.status = status;
    state.presets = presets;
    state.models = models.models;
    state.baseId = models.base_id;
    renderStatus();
    renderGallery();
    buildTrainForm();
    applyHash();
  } catch (err) {
    toast("Не удалось загрузить данные: " + err.message, true);
  }
}

/* ---------- Роутинг по hash (deep-link) ---------- */
function activateTab(name) {
  $$(".tab").forEach((t) => t.classList.toggle("is-active", t.dataset.tab === name));
  $$(".view").forEach((v) => v.classList.toggle("is-active", v.id === "view-" + name));
}
function applyHash() {
  const hash = location.hash.slice(1);
  if (hash.startsWith("model/")) {
    const model = state.models.find((m) => m.id === decodeURIComponent(hash.slice(6)));
    if (model) { activateTab("gallery"); openStudio(model); return; }
  }
  if (hash === "train") activateTab("train");
}
window.addEventListener("hashchange", applyHash);

/* ---------- Вкладки ---------- */
function wireTabs() {
  $$(".tab").forEach((tab) =>
    tab.addEventListener("click", () => {
      activateTab(tab.dataset.tab);
      history.replaceState(null, "", "#" + tab.dataset.tab);
    })
  );
}

function wireBanner() {
  $("#bannerClose").addEventListener("click", () => ($("#demoBanner").hidden = true));
}

/* ---------- Статус ---------- */
function renderStatus() {
  const s = state.status;
  const pill = $("#statusPill");
  const text = $("#statusText");
  if (s.ready) {
    pill.classList.add("is-ready");
    text.textContent = `готов · ${s.device.toUpperCase()}`;
  } else {
    pill.classList.add("is-demo");
    text.textContent = "демо-режим";
    $("#demoBanner").hidden = false;
    if (!s.torch) $("#demoReason").textContent =
      "PyTorch недоступен в этом окружении — генерация и обучение симулируются.";
    else if (!s.base_ckpt_present) $("#demoReason").textContent =
      "Базовый чекпоинт StyleGAN2-FFHQ не найден. Положите stylegan2-ffhq-config-f.pt в корень проекта и перезапустите сервис для реального инференса.";
  }
}

/* ---------- Галерея ---------- */
function renderGallery() {
  const grid = $("#gallery");
  grid.innerHTML = "";
  state.models.forEach((m) => grid.appendChild(modelCard(m)));
}

function modelCard(m) {
  const card = document.createElement("article");
  card.className = "model-card";
  const tagClass = m.source === "trained" ? (m.demo ? "model-card__tag--demo" : "model-card__tag--trained") : "";
  const tagText = m.source === "trained" ? (m.demo ? "демо-модель" : "обучена") : "витрина";
  const chips = (m.preset_chips || []).slice(0, 3)
    .map((c) => `<span class="mini-chip">${escapeHtml(c.label)}: ${escapeHtml(c.value)}</span>`).join("");
  card.innerHTML = `
    <div class="model-card__media">
      <span class="model-card__tag ${tagClass}">${tagText}</span>
      <img loading="lazy" src="/api/models/${encodeURIComponent(m.id)}/preview" alt="${escapeHtml(m.title)}"
           onerror="this.style.opacity=0.15" />
    </div>
    <div class="model-card__body">
      <div class="model-card__title"><h3>${escapeHtml(m.title)}</h3></div>
      <span class="model-card__domain">${escapeHtml(m.domain || "")}</span>
      <p class="model-card__tagline">${escapeHtml(m.tagline || "")}</p>
      <div class="mini-chips">${chips}</div>
    </div>`;
  card.addEventListener("click", () => openStudio(m));
  return card;
}

/* ---------- Студия ---------- */
function wireModal() {
  $$("[data-close]").forEach((el) => el.addEventListener("click", closeStudio));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("#studio").hidden) closeStudio();
  });
  $("#baseModelBtn").addEventListener("click", () =>
    openStudio({
      id: state.baseId, title: "Базовый FFHQ-генератор", domain: "StyleGAN2",
      tagline: "Исходный генератор лиц без доменной адаптации.",
      target_prompt: "—", negative_prompt: "", preset_chips: [], has_weights: false, source: "base",
    })
  );
}

function openStudio(model) {
  state.activeModel = model;
  state.upload = null;
  $("#studioTitle").textContent = model.title;
  $("#studioTagline").textContent = model.tagline || "";
  $("#studioBadge").textContent = model.domain || "домен";
  $("#studioTarget").textContent = model.target_prompt || "—";

  const negWrap = $("#studioNegWrap");
  if (model.negative_prompt) {
    negWrap.hidden = false;
    $("#studioNegative").textContent = model.negative_prompt;
  } else negWrap.hidden = true;

  $("#studioChips").innerHTML = (model.preset_chips || [])
    .map((c) => `<span class="chip"><b>${escapeHtml(c.label)}</b>${escapeHtml(c.value)}</span>`).join("");

  const dl = $("#studioDownload");
  if (model.has_weights) {
    dl.hidden = false;
    dl.href = `/api/models/${encodeURIComponent(model.id)}/download`;
  } else dl.hidden = true;

  // сброс результата и режима
  setMode("generate");
  resetResult();
  resetUpload();
  $("#studio").hidden = false;
  history.replaceState(null, "", "#model/" + encodeURIComponent(model.id));
}
function closeStudio() {
  $("#studio").hidden = true;
  history.replaceState(null, "", "#gallery");
}

function wireStudioControls() {
  $("#truncInput").addEventListener("input", (e) => ($("#truncVal").textContent = (+e.target.value).toFixed(2)));
  $("#batchInput").addEventListener("input", (e) => ($("#batchVal").textContent = e.target.value));
  $("#diceBtn").addEventListener("click", () => ($("#seedInput").value = Math.floor(Math.random() * 100000)));

  $$("#modeToggle .seg").forEach((btn) =>
    btn.addEventListener("click", () => setMode(btn.dataset.mode)));

  $("#generateBtn").addEventListener("click", runGenerate);
  $("#projectBtn").addEventListener("click", runProject);
  wireDropzone();
}

function setMode(mode) {
  $$("#modeToggle .seg").forEach((s) => s.classList.toggle("is-active", s.dataset.mode === mode));
  $$(".studio-pane").forEach((p) => p.classList.toggle("is-active", p.dataset.pane === mode));
  resetResult();
}

/* ---------- Генерация ---------- */
async function runGenerate() {
  const m = state.activeModel;
  const btn = $("#generateBtn");
  const originalLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Генерация…";
  showSpinner("генерация лиц…");
  startElapsedTimer("генерация лиц…");
  try {
    const body = {
      model_id: m.id,
      seed: parseInt($("#seedInput").value || "0", 10),
      truncation: parseFloat($("#truncInput").value),
      batch: parseInt($("#batchInput").value, 10),
      compare: $("#compareToggle").checked,
    };
    const blob = await fetchImage("/api/generate", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    showResult(blob);
  } catch (err) { showError(err); }
  finally {
    stopElapsedTimer();
    btn.disabled = false;
    btn.textContent = originalLabel;
  }
}

/* ---------- Проекция фото ---------- */
function wireDropzone() {
  const dz = $("#dropzone");
  const input = $("#fileInput");
  dz.addEventListener("click", () => input.click());
  input.addEventListener("change", () => input.files[0] && setUpload(input.files[0]));
  ["dragover", "dragenter"].forEach((ev) =>
    dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("is-drag"); }));
  ["dragleave", "drop"].forEach((ev) =>
    dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("is-drag"); }));
  dz.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    if (file) setUpload(file);
  });
}
function setUpload(file) {
  state.upload = file;
  const thumb = $("#uploadThumb");
  thumb.src = URL.createObjectURL(file);
  thumb.hidden = false;
  $("#dropzone").querySelector(".dropzone__inner").style.display = "none";
  $("#projectBtn").disabled = false;
}
function resetUpload() {
  state.upload = null;
  $("#uploadThumb").hidden = true;
  const inner = $("#dropzone").querySelector(".dropzone__inner");
  if (inner) inner.style.display = "";
  $("#projectBtn").disabled = true;
  $("#fileInput").value = "";
}
async function runProject() {
  if (!state.upload) return;
  const btn = $("#projectBtn");
  const originalLabel = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Проекция…";
  showSpinner("проекция в латент…");
  startElapsedTimer("проекция в латент…");
  try {
    const fd = new FormData();
    fd.append("file", state.upload);
    fd.append("model_id", state.activeModel.id);
    fd.append("seed", "0");
    const blob = await fetchImage("/api/project", { method: "POST", body: fd });
    showResult(blob);
  } catch (err) { showError(err); }
  finally {
    stopElapsedTimer();
    btn.disabled = !state.upload;
    btn.textContent = originalLabel;
  }
}

/* ---------- Обёртка получения изображения ---------- */
async function fetchImage(url, opts) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) {}
    const err = new Error(detail); err.status = res.status; throw err;
  }
  return res.blob();
}
function showSpinner(text) {
  resetResult();
  $("#resultPlaceholder").hidden = true;
  $("#spinnerText").textContent = text || "генерация…";
  $("#resultSpinner").hidden = false;
}
function showResult(blob) {
  resetResult();
  $("#resultPlaceholder").hidden = true;
  const img = $("#resultImg");
  img.src = URL.createObjectURL(blob);
  img.hidden = false;
}
function showError(err) {
  resetResult();
  $("#resultPlaceholder").hidden = true;
  const box = $("#resultError");
  box.textContent = err.status === 503
    ? "⚠ " + err.message
    : "Ошибка: " + err.message;
  box.hidden = false;
}
function resetResult() {
  stopElapsedTimer();
  $("#resultImg").hidden = true;
  $("#resultSpinner").hidden = true;
  $("#resultError").hidden = true;
  $("#resultPlaceholder").hidden = false;
}

/* ---------- Таймер прошедшего времени в спиннере ---------- */
let elapsedTimer = null;
function startElapsedTimer(baseText) {
  stopElapsedTimer();
  const startedAt = Date.now();
  const el = $("#spinnerText");
  const isCpu = state.status && state.status.device === "cpu";
  const tick = () => {
    const sec = Math.round((Date.now() - startedAt) / 1000);
    let text = `${baseText} · ${sec} с`;
    if (isCpu && sec >= 8) text += " · на CPU это может занять до минуты, не закрывайте вкладку";
    el.textContent = text;
  };
  tick();
  elapsedTimer = setInterval(tick, 1000);
}
function stopElapsedTimer() {
  if (elapsedTimer) { clearInterval(elapsedTimer); elapsedTimer = null; }
}

/* ============================================================
   ОБУЧЕНИЕ
   ============================================================ */
const ADV_FIELDS = [
  { key: "iterations", label: "Итерации", step: 10 },
  { key: "batch_size", label: "Batch", step: 1 },
  { key: "coarse_rank", label: "Rank coarse", step: 1 },
  { key: "middle_rank", label: "Rank middle", step: 1 },
  { key: "fine_rank", label: "Rank fine", step: 1 },
  { key: "rgb_rank", label: "Rank to_rgb", step: 1 },
  { key: "lambda_dir", label: "λ directional", step: 0.05 },
  { key: "lambda_id", label: "λ identity", step: 0.01 },
  { key: "lambda_neg", label: "λ negative", step: 0.05 },
  { key: "crop_scale_min", label: "Crop scale min", step: 0.05 },
];

function buildTrainForm() {
  renderPresetCards();
  applyPreset(state.presetName);
  renderClipPicker();
  renderExamples();
}

function renderPresetCards() {
  const wrap = $("#presetCards");
  wrap.innerHTML = "";
  Object.entries(state.presets.standard).forEach(([name, info]) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "preset-card" + (name === state.presetName ? " is-active" : "");
    card.dataset.name = name;
    card.innerHTML = `<strong>${escapeHtml(info.label)}</strong><span>${escapeHtml(info.description)}</span>`;
    card.addEventListener("click", () => applyPreset(name));
    wrap.appendChild(card);
  });
}

function applyPreset(name) {
  state.presetName = name;
  state.currentPreset = JSON.parse(JSON.stringify(state.presets.standard[name].preset));
  $$("#presetCards .preset-card").forEach((c) => c.classList.toggle("is-active", c.dataset.name === name));
  renderAdvanced();
  renderClipPicker();
}

function renderAdvanced() {
  const grid = $("#advancedGrid");
  grid.innerHTML = "";
  ADV_FIELDS.forEach((f) => {
    const label = document.createElement("label");
    label.className = "field";
    label.innerHTML = `<span>${f.label}</span>
      <input type="number" step="${f.step}" value="${state.currentPreset[f.key]}" data-key="${f.key}" />`;
    label.querySelector("input").addEventListener("input", (e) => {
      const v = parseFloat(e.target.value);
      if (!Number.isNaN(v)) state.currentPreset[f.key] = f.step >= 1 ? Math.round(v) : v;
    });
    grid.appendChild(label);
  });
}

function renderClipPicker() {
  const wrap = $("#clipPicker");
  wrap.innerHTML = "";
  const active = new Set(state.currentPreset.clip_models);
  state.presets.clip_options.forEach((name) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-toggle" + (active.has(name) ? " is-on" : "");
    btn.textContent = name;
    btn.addEventListener("click", () => {
      const set = new Set(state.currentPreset.clip_models);
      set.has(name) ? set.delete(name) : set.add(name);
      if (set.size === 0) set.add(name); // хотя бы одна модель
      state.currentPreset.clip_models = [...set];
      renderClipPicker();
    });
    wrap.appendChild(btn);
  });
}

function renderExamples() {
  const sel = $("#exampleSelect");
  state.presets.examples.forEach((ex) => {
    const opt = document.createElement("option");
    opt.value = ex.key;
    opt.textContent = ex.title || ex.key;
    sel.appendChild(opt);
  });
  sel.addEventListener("change", () => {
    const ex = state.presets.examples.find((e) => e.key === sel.value);
    if (!ex) return;
    $("#f-title").value = prettify(ex.key);
    $("#f-target").value = ex.target_prompt;
    $("#f-negative").value = ex.negative_prompt;
    if (ex.preset_name) applyPreset(ex.preset_name);
  });
}

function wireTrainForm() {
  $("#trainForm").addEventListener("submit", startTraining);
  $("#cancelBtn").addEventListener("click", cancelTraining);
  $("#saveBtn").addEventListener("click", saveTrained);
}

async function startTraining(e) {
  e.preventDefault();
  const title = $("#f-title").value.trim();
  const target = $("#f-target").value.trim();
  if (!title || target.length < 3) { toast("Заполните название и целевой промпт", true); return; }

  const body = {
    title,
    domain: $("#f-domain").value.trim() || "Пользовательский",
    target_prompt: target,
    negative_prompt: $("#f-negative").value.trim(),
    preset: state.currentPreset,
    seed: null,
  };
  $("#trainStart").disabled = true;
  try {
    const job = await postJSON("/api/train", body);
    state.job = job;
    showProgressPanel(job);
    startPolling(job.job_id);
  } catch (err) {
    toast("Не удалось запустить: " + err.message, true);
  } finally {
    $("#trainStart").disabled = false;
  }
}

function showProgressPanel(job) {
  $("#progressEmpty").hidden = true;
  $("#progressLive").hidden = false;
  $("#jobTitle").textContent = job.title;
  $("#jobLog").textContent = "";
  $("#lossSpark").innerHTML = "";
  $("#lossValue").textContent = "—";
  $("#jobPreview").classList.remove("is-visible");
  $("#previewPlaceholder").hidden = false;
  $("#saveBtn").hidden = true;
  $("#downloadTrainedBtn").hidden = true;
  $("#cancelBtn").hidden = false;
  $("#barFill").style.width = "0%";
}

function startPolling(jobId) {
  clearInterval(state.pollTimer);
  state.pollTimer = setInterval(() => pollJob(jobId), 800);
  pollJob(jobId);
}

async function pollJob(jobId) {
  let job;
  try { job = await getJSON(`/api/train/${jobId}`); }
  catch (_) { return; }
  state.job = job;
  renderJob(job);
  if (["done", "error", "cancelled"].includes(job.status)) {
    clearInterval(state.pollTimer);
    finishJob(job);
  }
}

function renderJob(job) {
  $("#barFill").style.width = job.percent + "%";
  $("#jobStep").textContent = `шаг ${job.current_step} / ${job.total_steps}`;
  const badge = $("#jobBadge");
  badge.textContent = job.status;
  badge.dataset.status = job.status;

  $("#jobLog").textContent = job.log_lines.join("\n");
  $("#jobLog").scrollTop = $("#jobLog").scrollHeight;

  if (job.loss_history.length) {
    const last = job.loss_history[job.loss_history.length - 1];
    $("#lossValue").textContent = last.loss.toFixed(4);
    drawSparkline(job.loss_history);
  }

  if (job.preview_version > 0) {
    const img = $("#jobPreview");
    const url = `/api/train/${job.job_id}/preview?v=${job.preview_version}`;
    if (img.dataset.v !== String(job.preview_version)) {
      img.dataset.v = job.preview_version;
      img.onload = () => { img.classList.add("is-visible"); $("#previewPlaceholder").hidden = true; };
      img.src = url;
    }
  }
}

function finishJob(job) {
  $("#cancelBtn").hidden = true;
  if (job.status === "done") {
    $("#saveBtn").hidden = false;
    toast("Обучение завершено 🎉");
  } else if (job.status === "error") {
    toast("Обучение завершилось с ошибкой", true);
  }
}

async function cancelTraining() {
  if (!state.job) return;
  try { await postJSON(`/api/train/${state.job.job_id}/cancel`, {}); }
  catch (_) {}
}

async function saveTrained() {
  if (!state.job) return;
  $("#saveBtn").disabled = true;
  try {
    const res = await postJSON(`/api/train/${state.job.job_id}/save`, {});
    const model = res.model;
    toast("Модель сохранена в галерею");
    if (model.has_weights) {
      const dl = $("#downloadTrainedBtn");
      dl.hidden = false;
      dl.href = `/api/models/${encodeURIComponent(model.id)}/download`;
      dl.setAttribute("download", `${model.id}.pt`);
    }
    // обновить галерею
    const models = await getJSON("/api/models");
    state.models = models.models;
    renderGallery();
  } catch (err) {
    toast("Ошибка сохранения: " + err.message, true);
  } finally {
    $("#saveBtn").disabled = false;
  }
}

/* ---------- Спарклайн лосса ---------- */
function drawSparkline(history) {
  const svg = $("#lossSpark");
  const W = 320, H = 72, pad = 4;
  const losses = history.map((p) => p.loss);
  const min = Math.min(...losses), max = Math.max(...losses);
  const range = max - min || 1;
  const n = losses.length;
  const pts = losses.map((v, i) => {
    const x = pad + (i / Math.max(1, n - 1)) * (W - 2 * pad);
    const y = pad + (1 - (v - min) / range) * (H - 2 * pad);
    return [x, y];
  });
  const line = pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
  const area = `M${pts[0][0].toFixed(1)},${H} L` + line.replace(/ /g, " L") + ` L${pts[n - 1][0].toFixed(1)},${H} Z`;
  svg.innerHTML = `
    <defs><linearGradient id="sparkFill" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="var(--accent)"/><stop offset="1" stop-color="transparent"/>
    </linearGradient></defs>
    <path d="${area}" />
    <polyline points="${line}" />`;
}

/* ---------- Утилиты ---------- */
function escapeHtml(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function prettify(key) {
  return key.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

init();
