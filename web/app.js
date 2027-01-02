const state = {
  rootDir: "",
  modelsDir: "",
  sourcePath: "",
  architecture: "WAN 2.2",
  allFormats: [],
  quantCapabilities: {},
  strategy: "Optimizer-driven",
  workflowMode: "quantize",
  formats: new Set(),
  browserMode: "file",
  pendingLoraSlot: -1,
  loras: [],
  browserPath: "",
  browserItems: [],
  browserSearchQuery: "",
  browserSearchRecursive: false,
  jobId: "",
  events: null,
  logBuffer: "",
  logFlushPending: false,
  selectedLoraPaths: new Set(),
  pickerDirectories: {...QuantStationUI.EMPTY_PICKER_DIRECTORIES},
  browserSort: {key: "name", direction: "asc"},
  appVersion: "",
  mmOverlayPath: "",
  mmSelectedBlocks: new Set(Array.from({length: 20}, (_, index) => index + 30)),
  mmRecipe: "h3_hybrid",
  mmRank: 1024,
  mmStrength: 1,
  h3ReferencePath: "",
  h3TargetPath: "",
  h3AdapterPath: "",
  h3CurvePath: "",
  normLoras: [],
  extractMergedPath: "",
  extractPrunedPath: "",
  extractBlocks: [],
  extractSelectedBlocks: new Set(),
  extractScannedPath: "",
  extractSelectionSaved: false,
};

const JOB_PERSIST_KEY = "dasiwa_active_job";
let consoleLogPersisted = "";
const LOG_PERSIST_KEY = "dasiwa_console_log";

const SETTINGS_COOKIE = "dasiwa_settings";
const SETTINGS_STORAGE_KEY = "dasiwa_settings_v2";
const PICKER_ROLE = Object.freeze({
  file: "source",
  lora: "lora",
  "mm-overlay": "model-overlay",
  "extract-merged": "extract-modified",
  "extract-pruned": "extract-pruned",
  "h3-reference": "source",
  "h3-target": "source",
  "h3-adapter": "lora",
  "h3-curve": "lora",
  "norm-lora": "lora",
});
const PING_INTERVAL_MS = 30000;
const MAX_EFFECTIVE_LORA_STRENGTH = 3;

let pingTimer = null;

function currentSettings() {
  return {
    schema: 2,
    mode: state.workflowMode,
    architecture: state.architecture,
    strategy: state.strategy,
    mergeMethods: 2, // marks settings saved after "Same as ComfyUI" became the default
    formats: [...state.formats],
    sourcePath: state.sourcePath,
    outputDir: state.outputDir || "",
    modelName: $("model-name").value,
    fullCheckpoint: $("full-checkpoint").checked,
    lowVram: $("low-vram").checked,
    watermark: $("watermark").checked,
    preserveLoaderMetadata: $("preserve-loader-metadata").checked,
    dryRun: $("mm-dry-run").checked,
    h3: {referencePath: state.h3ReferencePath, targetPath: state.h3TargetPath, adapterPath: state.h3AdapterPath, curvePath: state.h3CurvePath, representation: $("h3-representation").value, energy: $("h3-energy").value, maxRank: $("h3-max-rank").value, foldMode: $("h3-fold-mode").value, outputPath: state.h3OutputPath || "", outputName: state.h3OutputName || ""},
    quant: {h3QuantPolicy: $("h3-quant-policy").value, verboseLevel: $("quant-verbose").value},
    lora: {
      globalStrength: $("lora-global-strength").value,
      mergeDevice: $("lora-merge-device").value,
      cudaDevice: $("lora-cuda-device").value,
      vramHeadroom: $("lora-vram-headroom").value,
      mergeAlgorithm: $("lora-merge-algorithm").value,
      adaptive: $("lora-adaptive").checked,
      strict: $("lora-strict").checked,
      allowPartial: $("lora-allow-partial").checked,
      krea2Unchain: $("krea2-unchain").checked,
      h3TurboComplete: $("h3-turbo-complete").checked,
      mossTurboComplete: $("moss-turbo-complete").checked,
      protectTokenRefiner: $("protect-token-refiner").checked,
      rows: state.loras.map((lora) => ({...lora})),
    },
    compose: {
      mergeAlgorithm: $("compose-merge-algorithm").value,
      outputAdapter: $("compose-output-adapter").value,
      outputRank: $("compose-output-rank").value,
      energy: $("compose-energy").value,
      mismatch: $("compose-mismatch").value,
    },
    modelMerge: {
      overlayPath: state.mmOverlayPath,
      recipe: $("mm-recipe").value,
      rank: $("mm-rank").value,
      strength: $("mm-strength").value,
      allowQuant: $("mm-allow-quant").checked,
      preserveStructural: $("mm-preserve-structural").checked,
      blockRangeStart: $("mm-block-start").value,
      blockRangeEnd: $("mm-block-end").value,
      blockSelection: $("mm-block-selection").value,
      overlayBlocks: [...state.mmSelectedBlocks].sort((a, b) => a - b),
      finalAdalnFromOverlay: $("mm-final-adaln").checked,
      modalityMode: $("mm-modality-mode").value,
      audioBlocks: $("mm-audio-blocks").value,
      textBlocks: $("mm-text-blocks").value,
      audioOutFromOverlay: $("mm-audio-out").checked,
      blendMode: $("mm-blend-mode").value,
    },
    normalize: {
      paths: (state.normLoras || []).map((entry) => entry.path),
      energy: $("norm-energy").value,
      maxRank: $("norm-max-rank").value,
      diffEnergy: $("norm-diff-energy").value,
      keepText: $("norm-keep-text").checked,
    },
    extract: {
      outputPath: state.extractOutputPath || "",
      outputName: state.extractOutputName || "",
      modifiedPath: state.extractMergedPath,
      prunedPath: state.extractPrunedPath,
      recipe: $("extract-mode").value,
      energy: $("extract-energy").value,
      minRank: $("extract-min-rank").value,
      maxRank: $("extract-max-rank").value,
      blockFilter: $("extract-block-filter").checked,
      blockBase: state.sourcePath,
      selectedBlocks: [...state.extractSelectedBlocks],
    },
    pickerDirectories: state.pickerDirectories,
    browserSort: state.browserSort,
  };
}

function saveSettings() {
  try {
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(currentSettings()));
  } catch {}
}

function readLegacySettingsCookie() {
  const prefix = `${SETTINGS_COOKIE}=`;
  for (const cookie of document.cookie.split(";")) {
    const value = cookie.trim();
    if (!value.startsWith(prefix)) continue;
    try {
      return JSON.parse(decodeURIComponent(value.slice(prefix.length)));
    } catch {
      return null;
    }
  }
  return null;
}

function loadSettings() {
  let stored = null;
  try { stored = QuantStationUI.decodeStoredSettings(localStorage.getItem(SETTINGS_STORAGE_KEY)); } catch {}
  const legacy = !stored ? readLegacySettingsCookie() : null;
  const s = QuantStationUI.migrateSettings(stored || legacy);
  if (!stored && !legacy) return false;

  state.workflowMode = s.mode || "quantize";
  state.architecture = s.architecture || s.arch || "WAN 2.2";
  state.strategy = s.strategy || "Optimizer-driven";
  state.formats = new Set(s.formats || []);
  state.sourcePath = s.sourcePath || "";
  state.pickerDirectories = {...QuantStationUI.EMPTY_PICKER_DIRECTORIES, ...(s.pickerDirectories || {})};
  state.browserSort = {...state.browserSort, ...(s.browserSort || {})};

  $("model-name").value = s.modelName || "";
  $("full-checkpoint").checked = !!s.fullCheckpoint;
  $("low-vram").checked = !!s.lowVram;
  $("watermark").checked = s.watermark ?? true;
  $("preserve-loader-metadata").checked = s.preserveLoaderMetadata ?? true;
  $("mm-dry-run").checked = s.dryRun ?? s.mmDryRun ?? s.loraDryRun ?? true;

  const h3 = s.h3 || {};
  state.outputDir = s.outputDir || "";
  state.h3OutputPath = h3.outputPath || "";
  state.h3OutputName = h3.outputName || "";
  state.h3ReferencePath = h3.referencePath || "";
  state.h3TargetPath = h3.targetPath || "";
  state.h3AdapterPath = h3.adapterPath || "";
  state.h3CurvePath = h3.curvePath || "";
  $("h3-representation").value = h3.representation === "svd" ? "svd" : "exact";
  $("h3-energy").value = h3.energy ?? 0.999;
  $("h3-max-rank").value = h3.maxRank ?? 0;
  $("h3-fold-mode").value = h3.foldMode === "independent" ? "independent" : "reference";
  $("h3-quant-policy").value = s.quant?.h3QuantPolicy || "preserve_structural";
  $("quant-verbose").value = s.quant?.verboseLevel || "";
  ["reference", "target", "adapter", "curve"].forEach((role) => setPathLabel(`h3-${role}-label`, state[{reference:"h3ReferencePath",target:"h3TargetPath",adapter:"h3AdapterPath",curve:"h3CurvePath"}[role]], "Pick…"));
  const normalize = s.normalize || {};
  const normPaths = normalize.paths || (normalize.loraPath ? [normalize.loraPath] : []);
  state.normLoras = normPaths.filter(Boolean).map((path) => ({path}));
  $("norm-energy").value = normalize.energy ?? 0;
  $("norm-max-rank").value = normalize.maxRank ?? 0;
  $("norm-diff-energy").value = normalize.diffEnergy ?? 0;
  $("norm-keep-text").checked = Boolean(normalize.keepText);
  if (typeof renderNormList === "function") renderNormList();
  const lora = s.lora || {};
  $("lora-global-strength").value = lora.globalStrength ?? s.loraGlobalStrength ?? 1;
  $("lora-merge-device").value = lora.mergeDevice || s.loraMergeDevice || "auto";
  $("lora-cuda-device").value = lora.cudaDevice || s.loraCudaDevice || "cuda:0";
  $("lora-vram-headroom").value = lora.vramHeadroom ?? s.loraVramHeadroom ?? 1024;
  // One-time move from the old default, which was never identical to ComfyUI.
  const oldBakeDefault = !s.mergeMethods && (lora.mergeAlgorithm || "additive") === "additive" && !(lora.adaptive ?? s.loraAdaptive);
  $("lora-merge-algorithm").value = oldBakeDefault ? "comfyui" : lora.mergeAlgorithm === "graviton" ? "additive" : lora.mergeAlgorithm || "comfyui"; // GRAVITON equaled Additive for LoRAs
  if (oldBakeDefault && lora.mergeAlgorithm) log("LoRA Merge now defaults to \"Same as ComfyUI\". Choose Additive for the previous behavior.\n");
  $("lora-adaptive").checked = lora.adaptive ?? s.loraAdaptive ?? false;
  $("lora-strict").checked = lora.strict ?? s.loraStrict ?? true;
  $("lora-allow-partial").checked = lora.allowPartial ?? s.loraAllowPartial ?? false;
  $("krea2-unchain").checked = lora.krea2Unchain ?? s.krea2Unchain ?? false;
  $("h3-turbo-complete").checked = lora.h3TurboComplete ?? false;
  $("moss-turbo-complete").checked = lora.mossTurboComplete ?? false;
  $("protect-token-refiner").checked = lora.protectTokenRefiner ?? false;
  const rows = lora.rows || s.loras;
  if (Array.isArray(rows)) {
    state.loras = rows.map((row) => ({
      path: row.path || "",
      strength: row.strength ?? 0.65,
      strategy: row.strategy || defaultLoraStrategy(state.architecture),
      enabled: row.enabled ?? true,
    }));
  }

  const compose = s.compose || {};
  const oldComposeDefault = !s.mergeMethods && (compose.mergeAlgorithm || "consensus") === "consensus";
  $("compose-merge-algorithm").value = oldComposeDefault ? "comfyui" : compose.mergeAlgorithm === "graviton" ? "additive" : compose.mergeAlgorithm || "comfyui";
  if (oldComposeDefault && compose.mergeAlgorithm) log("Merge LoRAs now defaults to \"Same as ComfyUI\". Choose Consensus for the previous behavior.\n");
  $("compose-output-adapter").value = compose.outputAdapter || "auto";
  $("compose-output-rank").value = compose.outputRank ?? 0;
  $("compose-energy").value = compose.energy ?? 0.99;
  $("compose-mismatch").value = compose.mismatch || "error";

  const modelMerge = s.modelMerge || {};
  state.mmOverlayPath = modelMerge.overlayPath || s.mmOverlayPath || "";
  $("mm-recipe").value = modelMerge.recipe || s.mmRecipe || "h3_hybrid";
  $("mm-rank").value = modelMerge.rank ?? s.mmRank ?? 1024;
  $("mm-strength").value = modelMerge.strength ?? s.mmStrength ?? 1;
  $("mm-allow-quant").checked = modelMerge.allowQuant ?? s.mmAllowQuant ?? false;
  $("mm-preserve-structural").checked = modelMerge.preserveStructural ?? s.mmPreserveStructural ?? true;
  $("mm-block-start").value = modelMerge.blockRangeStart ?? 30;
  $("mm-block-end").value = modelMerge.blockRangeEnd ?? 49;
  $("mm-block-selection").value = modelMerge.blockSelection === "custom" ? "custom" : "range";
  if (Array.isArray(modelMerge.overlayBlocks) && modelMerge.overlayBlocks.every(
    (block) => Number.isInteger(block) && block >= 0 && block < 50
  )) {
    state.mmSelectedBlocks = new Set(modelMerge.overlayBlocks);
  }
  renderModelMergeBlockGrid();
  updateModelMergeBlockSelection();
  $("mm-final-adaln").checked = !!modelMerge.finalAdalnFromOverlay;
  $("mm-modality-mode").value = modelMerge.modalityMode === "split" ? "split" : "whole";
  $("mm-audio-blocks").value = ["all", "selected", "base"].includes(modelMerge.audioBlocks) ? modelMerge.audioBlocks : "all";
  $("mm-text-blocks").value = ["all", "selected", "base"].includes(modelMerge.textBlocks) ? modelMerge.textBlocks : "all";
  $("mm-audio-out").checked = !!modelMerge.audioOutFromOverlay;
  updateModelMergeModalityVisibility();
  $("mm-blend-mode").value = "binary";

  const extract = s.extract || {};
  state.extractOutputPath = extract.outputPath || "";
  state.extractOutputName = extract.outputName || "";
  state.extractMergedPath = extract.modifiedPath || "";
  state.extractPrunedPath = extract.prunedPath || "";
  $("extract-mode").value = extract.recipe || s.extractRecipe || "generic";
  $("extract-energy").value = extract.energy ?? s.extractEnergy ?? 0.99;
  $("extract-min-rank").value = extract.minRank ?? s.extractMinRank ?? 1;
  $("extract-max-rank").value = extract.maxRank ?? s.extractMaxRank ?? 0;
  $("extract-block-filter").checked = !!extract.blockFilter;
  if (extract.blockBase === state.sourcePath && Array.isArray(extract.selectedBlocks)) {
    state.extractSelectedBlocks = new Set(extract.selectedBlocks);
    state.extractSelectionSaved = true;
  }
  updateExtractBlockVisibility();

  setPathLabel("source-label", state.sourcePath, "Choose file");
  setPathLabel("mm-overlay-label", state.mmOverlayPath);
  setPathLabel("extract-merged-label", state.extractMergedPath);
  setPathLabel("extract-pruned-label", state.extractPrunedPath);
  updateDeltaOptionsVisibility();
  updateExtractRecipeVisibility();

  try {
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(currentSettings()));
    if (legacy) document.cookie = `${SETTINGS_COOKIE}=;max-age=0;path=/;SameSite=Lax`;
  } catch {}
  return true;
}

const $ = (id) => document.getElementById(id);

function setPathLabel(id, path, emptyText = "Pick…") {
  const element = $(id);
  element.textContent = path ? shortPath(path) : emptyText;
  element.title = path || emptyText;
}

function rememberPickerDirectory(mode, path) {
  const role = PICKER_ROLE[mode];
  const slash = path.lastIndexOf("/");
  if (!role || slash < 1) return;
  state.pickerDirectories = QuantStationUI.rememberDirectory(
    state.pickerDirectories, role, path.slice(0, slash));
}

// Remember an absolute directory (the folder the picker is currently showing)
// for its role, so each selector reopens where it last was.
function rememberPickerPath(mode, dir) {
  const role = PICKER_ROLE[mode];
  if (!role || !dir) return;
  state.pickerDirectories = QuantStationUI.rememberDirectory(
    state.pickerDirectories, role, dir);
}

// --- Job persistence helpers ---------------------------------------------------
function saveActiveJob() {
  try { localStorage.setItem(JOB_PERSIST_KEY, state.jobId); } catch {}
}
function loadPersistedJob() {
  try { return localStorage.getItem(JOB_PERSIST_KEY); } catch { return null; }
}
function clearPersistedJob(id) {
  if (id && id === localStorage.getItem(JOB_PERSIST_KEY)) {
    try { localStorage.removeItem(JOB_PERSIST_KEY); } catch {}
  }
}

// --- Console log persistence ---------------------------------------------------
function persistConsoleLog() {
  const el = $("console");
  if (!el) return;
  const text = el.textContent || "";
  // Truncate to last 30k chars so localStorage stays under the ~5MB budget.
  const truncated = text.length > 30000 ? text.slice(-30000) : text;
  try { localStorage.setItem(LOG_PERSIST_KEY, truncated); } catch {}
}

async function restoreConsoleLog() {
  let saved = "";
  try { saved = localStorage.getItem(LOG_PERSIST_KEY) || ""; } catch {}
  if (saved) {
    const el = $("console");
    if (el) el.textContent = saved;
  }
}

// --- Job status polling --------------------------------------------------------
const POLL_INTERVAL_MS = 60_000; // every minute in background
let pollTimerId = null;         // monotonically increasing counter for clearTimeout
function startPolling() {
  stopPolling();
  if (state.jobId) doJobStatusCheck(state.jobId);
}

async function doJobStatusCheck(jobIdToCheck) {
  try {
    const data = await api(`/api/jobs/${jobIdToCheck}/summary`);
    // Update UI only when the job is still running — don't overwrite a "finished" state.
    if (data.status && !["finished", "stopped", "failed"].includes(data.status)) {
      setStatus(data.status || data.summary_status);
    } else if (data.id) {
      // Job completed while we were polling → clean up persisted job + events
      clearPersistedJob(state.jobId);
      if (state.events && state.events.readyState !== EventSource.CLOSED) {
        state.events.close();
      }
      state.jobId = "";
    }
  } catch {} // silently fail — user sees stale status but app stays responsive.
}

function stopPolling() {
  const idToClear = pollTimerId;
  if (idToClear !== null) clearTimeout(idToClear);
  pollTimerId = null;
}
// --- /Job status polling -------------------------------------------------------

// "Add to Queue" reuses every mode's own validation and payload builder: while
// queueCapture is set, the first workflow POST is redirected into the server-side
// queue instead of starting a job, and the caller unwinds via a queued sentinel.
const ROUTE_MODE = Object.freeze({
  "/api/quantize": "quantize",
  "/api/lora/merge": "lora-merge",
  "/api/lora/compose": "lora-compose",
  "/api/lora/extract": "lora-extract",
  "/api/lora/normalize": "lora-normalize",
  "/api/moss/convert-lora": "moss-lora-convert",
  "/api/model-merge": "model-merge",
  "/api/h3/prune": "h3-prune",
  "/api/h3/adapter-convert": "h3-adapter-convert",
  "/api/h3/diffusers-lora": "h3-diffusers-lora",
});

function baseName(path) {
  return String(path || "").split("/").filter(Boolean).pop() || String(path || "");
}

function queueLabel(mode, body) {
  const name = body.output_name || body.model_name;
  switch (mode) {
    case "quantize": return `Quantize ${body.model_name} (${(body.formats || []).join(", ")})`;
    case "lora-merge": return `Bake ${body.loras.length} adapter(s) → ${name}`;
    case "lora-compose": return `Compose ${body.loras.length} adapters → ${name}`;
    case "lora-extract": return `Extract (${body.recipe}) ${baseName(body.base_path)} → ${name || QuantStationUI.derivedStem(body.merged_path, "extract")}`;
    case "lora-normalize": return `Normalize ${(body.input_paths || [body.input_path]).length} adapter(s)`;
    case "moss-lora-convert": return `MOSS→fused ${(body.input_paths || [body.input_path]).length} adapter(s)`;
    case "model-merge": return `Model merge → ${name}`;
    case "h3-prune": return `H3 prune → ${name || QuantStationUI.derivedStem(body.base_path, "pruned")}`;
    case "h3-adapter-convert": return `H3 adapter convert → ${name || QuantStationUI.derivedStem(body.adapter_path, "gauge")}`;
    case "h3-diffusers-lora": return `Diffusers→H3 ${baseName(body.adapter_path)}`;
    default: return mode;
  }
}

async function api(path, opts = {}) {
  if (state.queueCapture && opts.method === "POST" && ROUTE_MODE[path]) {
    const mode = ROUTE_MODE[path];
    const payload = opts.body;
    const label = queueLabel(mode, JSON.parse(payload));
    await fetch("/api/queue", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({mode, label, payload: JSON.parse(payload)}),
    });
    state.queueCapture = false;
    state.queueCaptured = {mode, label};
    const err = new Error(`queued: ${label}`);
    err.queued = true;
    throw err;
  }
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).error || msg; } catch {}
    throw new Error(msg);
  }
  return res.json();
}

function log(text) {
  state.logBuffer += text;
  if (state.logFlushPending) return;
  state.logFlushPending = true;
  requestAnimationFrame(flushLog);
}

function flushLog() {
  const el = $("console");
  if (!el) return;
  if (state.logBuffer) {
    el.append(document.createTextNode(state.logBuffer));
    state.logBuffer = "";
  }
  const maxChars = 250000;
  if (el.textContent.length > maxChars) {
    el.textContent = el.textContent.slice(-maxChars);
  }
  el.scrollTop = el.scrollHeight;
  persistConsoleLog(); // save to localStorage after every flush
  state.logFlushPending = false;
}

function setStatus(text) {
  const el = $("status");
  if (el) el.textContent = text;
  startPolling(); // keep polling once a job is running.
}

// Progress ticks (type === "progress") never touch the scrollback <pre> or
// the topbar status line: they overwrite this single line in place, so the
// rest of the console window stays intact while a job streams progress.
function showProgressLine(text) {
  const el = $("console-progress");
  if (!el) return;
  el.textContent = text || "";
  el.hidden = false;
}

function clearProgressLine() {
  const el = $("console-progress");
  if (!el) return;
  el.hidden = true;
  el.textContent = "";
}

function shortPath(path) {
  if (!path) return "";
  const parts = path.split("/");
  return parts.slice(-2).join("/");
}

// Format strength with English decimal separator (always ".") and up to 2 decimals
function formatStrength(v) {
  return Number(v || 0).toFixed(2);
}

async function init() {
  const cfg = await api("/api/config");
  state.config = cfg;
  state.rootDir = cfg.root_dir;
  state.modelsDir = cfg.models_dir;
  state.browserPath = cfg.models_dir;
  state.appVersion = cfg.version || "unknown";

  const arch = $("architecture");
  state.quantCapabilities = cfg.quant_capabilities || {};
  cfg.architectures.forEach((name) => {
    const opt = document.createElement("option");
    opt.value = name;
    opt.textContent = name;
    arch.appendChild(opt);
  });

  // Try to restore settings from cookie (version-gated)
  const restored = loadSettings();
  if (!restored) {
    renderModelMergeBlockGrid();
    updateModelMergeBlockSelection();
    updateModelMergeModalityVisibility();
  }

  arch.value = state.architecture;

  renderFormats(cfg.formats);
  // Re-highlight format chips that were restored
  if (restored) {
    document.querySelectorAll(".chip").forEach((btn) => {
      btn.classList.toggle("active", state.formats.has(btn.dataset.value));
    });
    // Restore strategy button highlight
    document.querySelectorAll("#strategy button").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.value === state.strategy);
    });
    // Apply workflow mode to UI
    setWorkflowMode(state.workflowMode);
  }

  wireEvents();
  updateArchDependentUI();
  refreshMetadata();
  refreshSystem();
  refreshWatermarkStatus();
  refreshModelMergeHint();
  setInterval(refreshSystem, 5000);

  // Restore persisted console log so progress isn't lost across reloads.
  restoreConsoleLog().then(() => {
    // After logs are restored, check if there was a job running and try to reconnect.
    const savedJobId = loadPersistedJob();
    if (savedJobId) {
      state.jobId = savedJobId;
      attachEvents(savedJobId);
    }
  });

  // Background ping updates the green status dot next to the headline.
  // Uses self-scheduling setTimeout instead of setInterval so visibility
  // changes can force an immediate ping without creating duplicate loops.
  schedulePing(0);

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
      schedulePing(0);
      tryReconnectEvents();
    }
  });

  // A queue can keep running server-side across page reloads; restore its count
  // and re-attach the live stream if an item is currently running.
  refreshQueueCount();
}

async function pingServer() {
  try {
    await fetch("/api/ping", {cache: "no-store"});
    $("status-dot").classList.add("online");
  } catch {
    $("status-dot").classList.remove("online");
  } finally {
    schedulePing();
  }
}

function schedulePing(delay = PING_INTERVAL_MS) {
  if (pingTimer !== null) clearTimeout(pingTimer);
  pingTimer = setTimeout(pingServer, delay);
}

function renderFormats(formats) {
  state.allFormats = formats;
  renderFormatsForArch(state.allFormats, state.architecture);
}

function renderFormatsForArch(formats, architecture) {
  const normalized = QuantStationUI.normalizeQuantSelection({
    formats: [...state.formats], architecture, strategy: state.strategy,
  }, state.quantCapabilities);
  const dropped = state.formats.size - normalized.formats.length;
  state.formats = new Set(normalized.formats);
  state.strategy = normalized.strategy || "Simple";

  const root = $("formats");
  root.textContent = "";
  const groups = [
    {title: "Safetensors", items: formats.filter((fmt) => !fmt.value.startsWith("GGUF_"))},
    {title: "GGUF", items: formats.filter((fmt) => fmt.value.startsWith("GGUF_"))},
  ];
  groups.forEach((group) => {
    const section = document.createElement("section");
    section.className = "format-group";
    const title = document.createElement("h4");
    title.textContent = group.title;
    const list = document.createElement("div");
    list.className = "format-list";
    group.items.forEach((fmt) => {
      const allowed = QuantStationUI.formatAllowed(fmt.value, architecture, state.quantCapabilities);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.textContent = compactFormatLabel(fmt.label);
      btn.dataset.value = fmt.value;
      btn.disabled = !allowed;
      btn.setAttribute("aria-disabled", String(!allowed));
      btn.title = allowed
        ? (formatTitle(fmt.value) || "")
        : `${fmt.label} is not available for ${architecture}.`;
      btn.classList.toggle("active", state.formats.has(fmt.value));
      btn.addEventListener("click", () => {
        if (state.formats.has(fmt.value)) state.formats.delete(fmt.value);
        else state.formats.add(fmt.value);
        renderFormatsForArch(state.allFormats, state.architecture);
        saveSettings();
      });
      list.appendChild(btn);
    });
    section.appendChild(title);
    section.appendChild(list);
    root.appendChild(section);
  });
  updateQuantStrategyUI();
  if (dropped) {
    log(`Architecture "${architecture}" dropped ${dropped} unsupported format selection(s).\n`);
    saveSettings();
  }
}

function updateQuantStrategyUI() {
  const selected = [...state.formats];
  const allowed = QuantStationUI.allowedStrategies(selected, state.quantCapabilities);
  if (!allowed.includes(state.strategy)) state.strategy = allowed[0] || "Simple";
  document.querySelectorAll("#strategy button").forEach((button) => {
    const enabled = allowed.includes(button.dataset.value);
    button.disabled = !enabled;
    button.classList.toggle("active", button.dataset.value === state.strategy);
    button.title = enabled
      ? button.dataset.description
      : `${button.dataset.value} is unavailable for the selected format combination.`;
  });
  const rail = $("compatibility-rail");
  if (!rail) return;
  const formatText = selected.length === 0
    ? "No format selected"
    : selected.length === 1 ? selected[0] : `${selected.length} formats selected`;
  const strategyText = allowed.length === 1 ? `${allowed[0]} required` : "Optimizer or Simple";
  rail.textContent = `${state.architecture} · ${formatText} · ${strategyText}`;
}

function applyArchFormatFilter() {
  if (!state.allFormats || !state.allFormats.length) return;
  renderFormatsForArch(state.allFormats, state.architecture);
}

function compactFormatLabel(label) {
  return label
    .replace("Safetensors: ", "")
    .replace("GGUF ", "")
    .replace("NVFP4 HQ (H3 mixed profile)", "NVFP4 HQ")
    .replace("INT8 Row-wise ConvRot (runtime)", "INT8 ConvRot")
    .replace("INT4 ConvRot (LTX/WAN/Krea/H3 experimental)", "INT4 ConvRot")
    .replace("W4A8 asymmetric ConvRot (MiniMax H3)", "W4A8 ConvRot")
    .replace("W6A8 ConvRot (MiniMax H3, group 32)", "W6A8 ConvRot")
    .replace("INT8 Tensor-wise", "INT8 Tensor")
    .replace("GGUF ", "");
}

const FORMAT_TITLES = {
  FP8:              "FP8 — Balanced mixed-precision quantization. Best quality/size trade-off for most use cases.",
  NVFP4:            "NVFP4 (E2M1) — Low-bit tensor format for Blackwell GPUs (RTX 5090). Smallest size, good quality on supported hardware.",
  "NVFP4 HQ":       "NVFP4 HQ — MiniMax H3 mixed profile. Same dedicated NVFP4 path, but 30 per-block heavy linears (27 out_proj + 3 fc2, community-verified HQ plan) are kept at source precision; all other heavy linears are NVFP4-packed.",
  MXFP8:            "MXFP8 (Block FP8) — Block-norm quantized FP8. Good balance of compression and fidelity, works across GPU generations.",
  "Hybrid MXFP8":   "Hybrid MXFP8 — Combines block-norm and per-channel scaling for improved accuracy over pure MXFP8.",
  "INT8 Tensor-wise": "INT8 (Tensor-wise) — Per-tensor scale quantization to INT8. Fastest inference, slightly lower quality than FP8.",
  "INT8 Row-wise ConvRot Runtime": "INT8 ConvRot (Row-wise) — Per-row scaling with Hadamard rotation at runtime. Best INT8 fidelity; requires ConvRot support in the loader (e.g., ComfyUI).",
  "INT4 ConvRot Runtime": "INT4 ConvRot — Experimental LTX-2.3, WAN 2.2 MoE High/Low, Krea 2, and MiniMax H3 ComfyUI format. Requires a current ComfyUI ConvRot runtime and an Ampere-or-newer NVIDIA GPU. Uses ConvRot group 256 and INT4 group 64.",
  "W4A8": "W4A8 asymmetric ConvRot — MiniMax H3 low-bit format (asym_w4a8_int8): packed 4-bit INT8 weights with a 16-value codebook, FP8 group scales, and ConvRot group 256. Only the heavy linears (qkv/out/fc1/fc2) are packed; structural layers stay at source precision. Output matches the reference MiniMax w4a8 quants and loads in ComfyUI with a ConvRot-capable runtime on Ampere-or-newer GPUs.",
  "W6A8": "W6A8 ConvRot — MiniMax H3, Simple only. Uniform symmetric 6-bit weights, INT8 activations, FP8 group scales (group 32), FP32 channel scales, ConvRot 256 and scale search. Only block qkv/out/fc1/fc2 weights are packed; structural and final layers stay at source precision. Requires unquantized BF16/FP16 weights and W6-capable ComfyUI/comfy-kitchen.",
  "GGUF_F32":       "GGUF F32 — Full FP32 precision stored in GGUF format. Largest file size, maximum compatibility.",
  "GGUF_BF16":      "GGUF BF16 — Bfloat16 quantization (one bit less than FP16). Negligible quality loss vs full FP16; good for modern GPUs.",
  "GGUF_F16":       "GGUF F16 — Float16. Good compatibility across GGUF-based runners like llama.cpp, Ollama, etc.",
  "GGUF_Q8_0":      "GGUF Q8_0 — High-quality quantization (~7 bits). Very close to original quality; recommended for most GGUF use cases.",
  "GGUF_Q6_K":      "GGUF Q6_K — Good compression with minimal quality loss. Decent balance of size and fidelity.",
  "GGUF_Q5_K":      "GGUF Q5_K — Medium quantization (~4 bits). Noticeable quality drop but much smaller files; acceptable for many models.",
  "GGUF_Q4_K":      "GGUF Q4_K — Popular compression point. Good balance of size and quality for GGUF runners on consumer GPUs.",
  "GGUF_Q3_K":      "GGUF Q3_K — Aggressive quantization (~3 bits). Significant quality loss; use only when file size is critical.",
  "GGUF_Q2_K":      "GGUF Q2_K — Extreme compression. Only for very constrained environments (e.g., mobile, edge devices).",
};

function formatTitle(value) {
  return FORMAT_TITLES[value] || null;
}

function updateArchDependentUI() {
  applyArchFormatFilter();
  $("protect-token-refiner-label").style.display = ["MiniMax H3", "Krea 2"].includes(state.architecture) ? "" : "none";
  updateMergeMethodUI();
  if (state.workflowMode === "model") refreshModelMergeHint();
  updateNormalizeVisibility();
}

// Show only the options the selected merge method uses, and say what it does.
function updateMergeMethodUI() {
  const show = (id, visible) => { const element = $(id); if (element) element.style.display = visible ? "" : "none"; };
  const arch = state.architecture;
  const bake = $("lora-merge-algorithm").value;
  const compose = $("compose-merge-algorithm").value;
  show("lora-adaptive-label", bake === "additive");
  show("lora-strict-label", bake !== "comfyui");
  show("h3-turbo-complete-label", bake === "additive" && arch === "MiniMax H3");
  show("moss-turbo-complete-label", bake !== "comfyui" && arch === "MOSS Image");
  const unchain = arch === "Krea 2" && ["comfyui", "additive"].includes(bake);
  show("krea2-unchain-label", unchain);
  for (const id of ["compose-output-adapter-field", "compose-output-rank-field", "compose-energy-field", "compose-output-indicator", "compose-lokr-note"]) show(id, compose !== "comfyui");
  const loras = state.loras.filter((lora) => lora.enabled && lora.path);
  const refiner = ["MiniMax H3", "Krea 2"].includes(arch) && $("protect-token-refiner").checked;
  for (const [id, note] of [
    ["lora-method-note", QuantStationUI.mergeMethodNote("lora", bake, {loras, protectRefiner: refiner, unchain: unchain && $("krea2-unchain").checked})],
    ["compose-method-note", QuantStationUI.mergeMethodNote("compose", compose, {loras})],
  ]) {
    $(id).textContent = note.text;
    $(id).classList.toggle("warn", note.warn);
  }
}

// --- Model Merge (model-level, not LoRA) ------------------------------------

function selectModelMergeOverlay(path) {
  state.mmOverlayPath = path;
  rememberPickerDirectory("mm-overlay", path);
  setPathLabel("mm-overlay-label", path);
  $("browser").close();
  saveSettings();
  refreshModelMergeHint();
}

function refreshModelMergeHint() {
  const hint = $("mm-hint");
  if (!hint) return;
  const base = state.sourcePath;
  const overlay = state.mmOverlayPath;
  // Recipe descriptions live in the field info dialogs; this slot carries
  // only selection warnings.
  let text = "", warn = false;
  const ltxRecipe = $("mm-recipe").value === "ltx_blend";
  if (ltxRecipe && !["LTX-2.3", "LTX-2.5"].includes(state.architecture)) {
    warn = true;
    text = "LTX Blend requires LTX-2.3 or LTX-2.5 as the architecture (base owns the output layout).";
  } else if (!ltxRecipe && state.architecture !== "MiniMax H3") {
    warn = true;
    text = "MiniMax H3 model merge requires two MiniMax H3 checkpoints. " +
      "Select MiniMax H3 as the architecture (or pick an H3 checkpoint in the Source panel).";
  } else if (!base || !overlay) {
    warn = true;
    text = !base
      ? "Pick a base (fl2va) checkpoint in the Source panel to start."
      : "Pick the second (ref2va) checkpoint to start.";
  } else if (base === overlay) {
    warn = true;
    text = "Base (Source panel) and second checkpoint must be two different files.";
  }
  hint.textContent = text;
  hint.classList.toggle("warn", warn);
}

function renderModelMergeBlockGrid() {
  const grid = $("mm-block-grid");
  const fragment = document.createDocumentFragment();
  for (let block = 0; block < 50; block++) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = String(block).padStart(2, "0");
    button.dataset.block = String(block);
    button.title = `Block ${block}: ${state.mmSelectedBlocks.has(block) ? "ref2va" : "fl2va"} AdaLN`;
    button.setAttribute("aria-label", `Block ${block}: ${state.mmSelectedBlocks.has(block) ? "ref2va" : "fl2va"}`);
    button.setAttribute("aria-pressed", String(state.mmSelectedBlocks.has(block)));
    button.classList.toggle("selected", state.mmSelectedBlocks.has(block));
    fragment.appendChild(button);
  }
  grid.replaceChildren(fragment);
  $("mm-block-count").textContent = `${state.mmSelectedBlocks.size} / 50 blocks from ref2va`;
}

function updateModelMergeModalityVisibility() {
  const split = $("mm-modality-mode").value === "split";
  $("mm-modality-options").style.display = split ? "" : "none";
  const hint = document.querySelector("#mm-custom-controls .hint");
  hint.textContent = split
    ? "Selected = ref2va video rows; audio/text rows use their own controls. Experimental, not proven audio-preserving."
    : "Selected = ref2va AdaLN; unselected = fl2va. Sparse selections are experimental and may affect audio/reference fidelity.";
  $("mm-block-grid").setAttribute("aria-label", split ? "Ref2VA video AdaLN blocks 0 through 49" : "Ref2VA AdaLN overlay blocks 0 through 49");
}

function updateModelMergeBlockSelection() {
  const custom = $("mm-block-selection").value === "custom";
  $("mm-range-controls").style.display = custom ? "none" : "";
  $("mm-custom-controls").style.display = custom ? "" : "none";
}

function applyModelMergeBlockPreset(preset) {
  const start = Number($("mm-block-start").value);
  const end = Number($("mm-block-end").value);
  if (preset === "range" && (!Number.isInteger(start) || !Number.isInteger(end)
      || start < 0 || end > 49 || end < start)) {
    return log("Select a valid block range before applying the Range grid preset.\n");
  }
  state.mmSelectedBlocks = new Set(Array.from({length: 50}, (_, block) => block).filter((block) => {
    if (preset === "range") return block >= start && block <= end;
    if (preset === "even") return block % 2 === 0;
    if (preset === "odd") return block % 2 === 1;
    return preset === "all";
  }));
  renderModelMergeBlockGrid();
  saveSettings();
}

function updateDeltaOptionsVisibility() {
  const hybridWrap = $("mm-hybrid-options");
  const deltaWrap = $("mm-delta-options");
  if (hybridWrap) hybridWrap.style.display = $("mm-recipe").value === "h3_hybrid" ? "" : "none";
  if (deltaWrap) deltaWrap.style.display = ["h3_delta", "h3_graviton", "ltx_blend"].includes($("mm-recipe").value) ? "" : "none";
  const rankField = $("mm-rank")?.closest("label");
  if (rankField) rankField.style.display = $("mm-recipe").value === "ltx_blend" ? "none" : "";
  const allowQuantWrap = $("mm-allow-quant-wrap");
  if (allowQuantWrap) allowQuantWrap.style.display = $("mm-recipe").value === "h3_graviton" ? "" : "none";
}

const MM_RECIPE_DEFAULTS = {
  h3_hybrid:   { rank: 1024, strength: 1 },   // rank/strength ignored by hybrid
  h3_delta:    { rank: 0,    strength: 1 },   // 0 = exact full delta
  h3_graviton: { rank: -1,   strength: 0.5 }, // docs-recommended auto GD threshold, balanced mix
  ltx_blend:   { rank: 0,    strength: 0.5 }, // rank unused; strength = overlay weight, clamped 0-1
};

function applyMmRecipeDefaults(recipe) {
  const d = MM_RECIPE_DEFAULTS[recipe];
  if (!d) return;
  $("mm-rank").value = d.rank;
  $("mm-strength").value = d.strength;
  if ($("mm-allow-quant")) $("mm-allow-quant").checked = false;
}

const MM_INFO_CONTENT = {
  rank: {
    title: "Delta rank — recommendations",
    sections: {
      h3_graviton: [
        ["-1", "Gavish-Donoho auto threshold per tensor — RECOMMENDED (docs). Adapts the cutoff to each layer's aspect ratio and spectrum; forced automatically for W6A8 inputs."],
        ["64", "Community default from the original recipe card. Fixed randomized-SVD cap; independent of layer geometry."],
        ["0", "No spectral filter - pure polar geodesic merge (direction + magnitude only)."],
      ],
      h3_delta: [
        ["0", "Exact full delta - RECOMMENDED. ref2va-equivalent behavior, full output size."],
        ["N", "Randomized-SVD rank cap on trunk deltas: approximation, smaller + faster. Norms, biases and timestep conditioning stay exact either way."],
      ],
    },
    note: "Higher N keeps more of the delta. GRAVITON detail: doc/graviton-whitepaper.md (Stage 1).",
  },
  strength: {
    title: "Delta strength — recommendations",
    sections: {
      h3_graviton: [
        ["t", "Weight of the second checkpoint (overlay). Clamped to 0-1; 0 counts as unset -> 0.5 balanced mix."],
        ["0.45-0.55", "Base + Turbo, balanced (optimal around 12-14 steps)"],
        ["0.20-0.30", "Turbo + Base, 8-step lock (keeps turbo schedule, injects base textures)"],
        ["0.30-0.70", "Base + Base (two finetunes)"],
        ["0.40-0.60", "Turbo + Turbo"],
        ["0.35-0.50", "Float + W6A8 (quantization floor handles grid noise)"],
      ],
      h3_delta: [
        ["1.0", "Full delta - RECOMMENDED (0 counts as 1.0)."],
        ["0.5", "Blends halfway back toward the base."],
        [">1.0", "Delta extrapolation - NOT recommended: AdaLN/timestep over-scaling caused black-video regressions."],
      ],
      ltx_blend: [
        ["s", "Weight of the overlay (second checkpoint). Clamped to 0-1; 0 counts as unset -> 0.5 balanced mix. Output keeps the base's layout/dtypes."],
        ["0.5", "Balanced 2.3/2.5 mix - start here, A/B render against both parents."],
      ],
    },
    note: "Ranges are guidance, not measured optima - A/B renders against BOTH parents are the acceptance test. Source: doc/graviton-whitepaper.md.",
  },
};

function openMmInfoDialog(key) {
  const content = MM_INFO_CONTENT[key];
  if (!content) return;
  const recipe = $("mm-recipe").value;
  const rows = content.sections[recipe] || content.sections.h3_graviton;
  $("mm-info-title").textContent = content.title;
  const body = $("mm-info-body");
  body.replaceChildren();
  const h4 = document.createElement("h4");
  h4.textContent = recipe;
  body.appendChild(h4);
  for (const [value, meaning] of rows) {
    const row = document.createElement("div");
    row.className = "info-row";
    const code = document.createElement("code");
    code.textContent = value;
    const span = document.createElement("span");
    span.textContent = meaning;
    row.append(code, span);
    body.appendChild(row);
  }
  const note = document.createElement("p");
  note.textContent = content.note;
  body.appendChild(note);
  $("mm-info-dialog").showModal();
}

function updateModelMergeVisibility() {
  refreshModelMergeHint();
}

function updateExtractRecipeVisibility() {
  const pruned = $("extract-mode").value === "h3_pruned";
  $("extract-pick-pruned").style.display = pruned ? "" : "none";
}

function updateExtractBlockVisibility() {
  $("extract-block-controls").style.display = $("extract-block-filter").checked ? "" : "none";
}

function renderExtractBlocks() {
  const fragment = document.createDocumentFragment();
  let family = "";
  let row;
  for (const block of state.extractBlocks) {
    const dot = block.lastIndexOf(".");
    const blockFamily = block.slice(0, dot);
    if (blockFamily !== family) {
      family = blockFamily;
      const heading = document.createElement("p");
      heading.className = "hint";
      heading.textContent = family;
      fragment.appendChild(heading);
      row = document.createElement("div");
      row.className = "mm-block-grid";
      fragment.appendChild(row);
    }
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.block = block;
    button.textContent = block.slice(dot + 1).padStart(2, "0");
    button.title = `Extract ${block}`;
    button.setAttribute("aria-label", `Extract ${block}`);
    button.setAttribute("aria-pressed", String(state.extractSelectedBlocks.has(block)));
    button.classList.toggle("selected", state.extractSelectedBlocks.has(block));
    row.appendChild(button);
  }
  $("extract-block-grid").replaceChildren(fragment);
  $("extract-block-count").textContent = state.extractBlocks.length
    ? `${state.extractSelectedBlocks.size} / ${state.extractBlocks.length} blocks selected (non-block tensors excluded)`
    : "No blocks found in base checkpoint.";
}

async function scanExtractBlocks() {
  const path = state.sourcePath;
  if (!path || !path.toLowerCase().endsWith(".safetensors")) {
    state.extractScannedPath = "";
    state.extractBlocks = [];
    $("extract-block-grid").replaceChildren();
    $("extract-block-count").textContent = "Pick a safetensors base checkpoint to scan blocks.";
    return;
  }
  state.extractScannedPath = "";
  $("extract-block-count").textContent = "Scanning base checkpoint…";
  try {
    const data = await api(`/api/lora/extract/blocks?path=${encodeURIComponent(path)}`);
    if (state.sourcePath !== path) return;
    const selection = state.extractSelectedBlocks;
    state.extractBlocks = data.blocks;
    state.extractSelectedBlocks = state.extractSelectionSaved
      ? new Set(data.blocks.filter((block) => selection.has(block)))
      : new Set(data.blocks);
    state.extractSelectionSaved = true;
    state.extractScannedPath = path;
    renderExtractBlocks();
    saveSettings();
  } catch (err) {
    if (state.sourcePath !== path) return;
    state.extractBlocks = [];
    $("extract-block-grid").replaceChildren();
    $("extract-block-count").textContent = `Block scan failed: ${err.message}`;
  }
}

async function startModelMerge() {
  const base = state.sourcePath;
  const overlay = state.mmOverlayPath;
  if (!base) return log("Pick a base (fl2va) checkpoint in the Source panel first.\n");
  if (!overlay) return log("Pick an overlay (ref2va) checkpoint in the Model Merge sidebar first.\n");
  const dryRun = $("mm-dry-run").checked;
  const recipe = $("mm-recipe").value;
  if (recipe === "ltx_blend" && !["LTX-2.3", "LTX-2.5"].includes(state.architecture)) {
    return log("LTX Blend needs LTX-2.3 or LTX-2.5 as the architecture. Pick an LTX checkpoint or set the architecture to LTX-2.3 / LTX-2.5.\n");
  }
  if (recipe !== "ltx_blend" && state.architecture !== "MiniMax H3") {
    return log("MiniMax H3 model merge needs MiniMax H3 as the architecture. Pick an H3 checkpoint or set the architecture to MiniMax H3.\n");
  }
  const outputName = $("model-name").value.trim();
  if (!dryRun && !outputName) return log("Enter a Display Name before writing a merged checkpoint.\n");
  let rank = 0;
  let strength = 1.0;
  let blockRangeStart = 30;
  let blockRangeEnd = 49;
  let finalAdalnFromOverlay = false;
  let blendMode = "binary";
  let overlayBlocks;
  let modalityMode = "whole";
  let audioBlocks = "all";
  let textBlocks = "all";
  let audioOutFromOverlay = false;
  const allowQuantized = recipe === "h3_graviton" && $("mm-allow-quant").checked;
  const preserveStructural = $("mm-preserve-structural").checked;
  if (recipe === "h3_delta" || recipe === "h3_graviton" || recipe === "ltx_blend") {
    const r = parseInt($("mm-rank").value, 10);
    const minRank = recipe === "h3_graviton" ? -1 : 0;
    rank = Number.isFinite(r) && r >= minRank ? r : (recipe === "h3_graviton" ? 64 : 0);
    const s = parseFloat($("mm-strength").value);
    strength = Number.isFinite(s) && s > 0 ? s : (recipe === "h3_graviton" || recipe === "ltx_blend" ? 0.5 : 1.0);
    if ((recipe === "h3_graviton" || recipe === "ltx_blend") && strength > 1) strength = 1;
  } else if (recipe === "h3_hybrid") {
    const bs = parseInt($("mm-block-start").value, 10);
    blockRangeStart = Number.isFinite(bs) && bs >= 0 ? bs : 30;
    const be = parseInt($("mm-block-end").value, 10);
    blockRangeEnd = Number.isFinite(be) && be >= blockRangeStart ? be : 49;
    finalAdalnFromOverlay = $("mm-final-adaln").checked;
    modalityMode = $("mm-modality-mode").value;
    if (modalityMode === "split") {
      audioBlocks = $("mm-audio-blocks").value;
      textBlocks = $("mm-text-blocks").value;
      audioOutFromOverlay = $("mm-audio-out").checked;
    }
    blendMode = "binary";
    if ($("mm-block-selection").value === "custom") {
      overlayBlocks = [...state.mmSelectedBlocks].sort((a, b) => a - b);
      if (!overlayBlocks.length) return log("Select at least one ref2va block in the grid before merging.\n");
    }
  }

  $("start").disabled = true;
  $("stop").disabled = false;
  setStatus(dryRun ? "Starting model merge dry run" : "Starting model merge");
  log(`\nStarting ${dryRun ? "model merge dry run" : "model merge"} (recipe ${recipe}${recipe === "ltx_blend" ? `, strength ${strength}` : ["h3_delta", "h3_graviton"].includes(recipe) ? `, rank ${rank}, strength ${strength}` : ""}, output "${outputName || "(dry run)"}")...\n`);

  try {
    const data = await api("/api/model-merge", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        base_path: base,
        overlay_path: overlay,
        models_dir: state.modelsDir,
        output_name: outputName,
        architecture: state.architecture,
        recipe,
        rank,
        strength,
        allow_quantized_inputs: allowQuantized,
        preserve_structural: preserveStructural,
        block_range_start: blockRangeStart,
        block_range_end: blockRangeEnd,
        ...(overlayBlocks !== undefined ? {overlay_blocks: overlayBlocks} : {}),
        final_adaln_from_overlay: finalAdalnFromOverlay,
        modality_mode: modalityMode,
        audio_blocks: audioBlocks,
        text_blocks: textBlocks,
        audio_out_from_overlay: audioOutFromOverlay,
        blend_mode: blendMode,
        dry_run: dryRun,
        preserve_loader_metadata: $("preserve-loader-metadata").checked,
        watermark: $("watermark").checked,
      }),
    });
    state.jobId = data.job_id;
    attachEvents(data.job_id);
  } catch (err) {
    if (err && err.queued) return;
    log(`Model merge error: ${err.message}\n`);
    $("start").disabled = false;
    $("stop").disabled = true;
    setStatus("Error");
  }
}

function wireEvents() {
  $("pick-source").addEventListener("click", () => openBrowser("file"));
  wireDropTarget($("pick-source"), "source");
  wireDropTarget($("lora-list"), "lora");
  wireDropTarget($("add-lora"), "lora");

  // Global OS file-manager drop support.
  document.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    ev.dataTransfer.dropEffect = "copy";
  });
  document.addEventListener("drop", (ev) => {
    ev.preventDefault();
    const paths = pathsFromDrop(ev.dataTransfer);
    if (paths.length === 0) return;
    const isSidebar = ev.target.closest(".side") !== null;
    if (isSidebar) {
      if (paths.length > 1) log(`Dropped ${paths.length} files on sidebar; using the first as the checkpoint.\n`);
      selectSource(paths[0]);
    } else {
      addLoraPaths(paths);
    }
  });
  document.querySelectorAll("#workflow-mode button").forEach((btn) => {
    btn.addEventListener("click", () => setWorkflowMode(btn.dataset.mode));
  });
  $("add-lora").addEventListener("click", () => openBrowser("lora"));
  $("compose-output-adapter").addEventListener("change", () => {
    updateComposeOutputIndicator();
    saveSettings();
  });
  updateComposeOutputIndicator();
  $("load-recipe-btn").addEventListener("click", loadRecipe);

  renderLoras();
  $("browser-close").addEventListener("click", () => {
    $("browser-search-input").value = "";
    state.browserSearchQuery = "";
    state.browserSearchRecursive = false;
    $("browser").close();
  });
  $("browser-up").addEventListener("click", () => browse($("browser").dataset.parent || state.browserPath));
  $("browser-sort-key").addEventListener("change", () => {
    state.browserSort.key = $("browser-sort-key").value;
    renderBrowserList();
    saveSettings();
  });
  $("browser-sort-direction").addEventListener("click", () => {
    state.browserSort.direction = state.browserSort.direction === "asc" ? "desc" : "asc";
    updateSortDirectionButton();
    renderBrowserList();
    saveSettings();
  });

  $("browser-add-all").addEventListener("click", () => {
    const paths = state.browserItems.filter((item) => !item.is_dir).map((item) => item.path);
    for (const p of paths) {
      state.selectedLoraPaths.add(p);
    }
    renderBrowserList();
  });

  $("browser-add-selected").addEventListener("click", () => {
    if (state.selectedLoraPaths.size > 0) {
      if (state.browserMode === "norm-lora") addNormPaths(Array.from(state.selectedLoraPaths));
      else addLoraPaths(Array.from(state.selectedLoraPaths));
      state.selectedLoraPaths.clear();
      $("browser").close();
    } else {
      log("No LoRA files selected.\n");
    }
  });

  // Search/filter in browser dialog
  $("browser-search-input").addEventListener("input", () => {
    state.browserSearchQuery = $("browser-search-input").value.trim();
    state.browserSearchRecursive = false;
    renderBrowserList();
  });
  $("browser-search-input").addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      state.browserSearchQuery = $("browser-search-input").value.trim();
      if (state.browserSearchQuery) {
        state.browserSearchRecursive = true;
        searchFiles(state.browserSearchQuery, state.browserPath);
      }
    }
    if (ev.key === "Escape") {
      clearSearch();
    }
  });
  $("browser-clear-search").addEventListener("click", clearSearch);

  $("refresh-files").addEventListener("click", async () => {
    try {
      const cfg = await api("/api/config");
      renderFormats(cfg.formats);
      log("Format list refreshed.\n");
    } catch (err) {
      log(`Refresh failed: ${err.message}\n`);
    }
  });
  $("clear-console").addEventListener("click", () => {
    const currentJobId = state.jobId;
    state.logBuffer = "";
    $("console").textContent = "";
    clearProgressLine();
    try { localStorage.removeItem(LOG_PERSIST_KEY); } catch {}
    if (currentJobId) clearPersistedJob(currentJobId);
  });

  // Copy the console window (scrollback + live progress line, if shown)
  // to the clipboard; flashes the "Copied" state briefly.
  let copyResetTimer = null;
  async function copyConsole() {
    const pre = $("console");
    let text = pre ? (pre.textContent || "") : "";
    const prog = $("console-progress");
    if (prog && !prog.hidden && prog.textContent) {
      text = (text ? text + "\n" : "") + prog.textContent;
    }
    let ok = false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        ok = true;
      }
    } catch {}
    if (!ok && text) {
      // Fallback for contexts without the async Clipboard API.
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try { ok = document.execCommand("copy"); } catch {}
      ta.remove();
    }
    const btn = $("copy-console");
    if (!btn) return;
    btn.classList.add("copied");
    btn.querySelector(".copy-label").textContent = ok ? "Copied" : "Copy failed";
    if (copyResetTimer) clearTimeout(copyResetTimer);
    copyResetTimer = setTimeout(() => {
      btn.classList.remove("copied");
      btn.querySelector(".copy-label").textContent = "";
    }, 1600);
  }
  $("copy-console").addEventListener("click", copyConsole);
  $("refresh-meta").addEventListener("click", refreshMetadata);
  $("read-meta").addEventListener("click", readMetadata);
  $("inject-meta").addEventListener("click", injectMetadata);
  $("copy-meta").addEventListener("click", () => navigator.clipboard.writeText($("metadata").value));

  $("architecture").addEventListener("change", () => {
    state.architecture = $("architecture").value;
    refreshMetadata();
    updateArchDependentUI();
    saveSettings();
  });
  $("model-name").addEventListener("input", () => { refreshMetadata(); saveSettings(); });
  $("full-checkpoint").addEventListener("change", () => { refreshMetadata(); saveSettings(); });
  $("low-vram").addEventListener("change", saveSettings);
  $("watermark").addEventListener("change", () => { refreshWatermarkStatus(); saveSettings(); });
  $("preserve-loader-metadata").addEventListener("change", saveSettings);

  document.querySelectorAll("#strategy button").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#strategy button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.strategy = btn.dataset.value;
      saveSettings();
    });
  });

  // LoRA control change listeners
  $("lora-global-strength").addEventListener("input", saveSettings);
  $("lora-merge-device").addEventListener("change", saveSettings);
  $("lora-cuda-device").addEventListener("input", saveSettings);
  $("lora-vram-headroom").addEventListener("input", saveSettings);
  $("lora-merge-algorithm").addEventListener("change", saveSettings);
  $("lora-adaptive").addEventListener("change", saveSettings);
  $("lora-strict").addEventListener("change", saveSettings);
  $("lora-allow-partial").addEventListener("change", saveSettings);
  $("krea2-unchain").addEventListener("change", saveSettings);
  $("protect-token-refiner").addEventListener("change", saveSettings);

  // Model Merge (model-level) — base reuses the Source panel; only overlay is picked here
  $("mm-pick-overlay").addEventListener("click", () => openBrowser("mm-overlay"));
  wireDropTarget($("mm-pick-overlay"), "mm-overlay");
  $("mm-rank-info").addEventListener("click", () => openMmInfoDialog("rank"));
  $("mm-str-info").addEventListener("click", () => openMmInfoDialog("strength"));
  $("mm-info-close").addEventListener("click", () => $("mm-info-dialog").close());
  $("mm-info-dialog").addEventListener("click", (e) => { if (e.target.id === "mm-info-dialog") $("mm-info-dialog").close(); });
  $("mm-recipe").addEventListener("change", () => {
    applyMmRecipeDefaults($("mm-recipe").value);
    updateDeltaOptionsVisibility();
    refreshModelMergeHint();
    saveSettings();
  });
  $("mm-block-selection").addEventListener("change", () => {
    updateModelMergeBlockSelection();
    saveSettings();
  });
  $("mm-block-grid").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-block]");
    if (!button) return;
    const block = Number(button.dataset.block);
    if (state.mmSelectedBlocks.has(block)) state.mmSelectedBlocks.delete(block);
    else state.mmSelectedBlocks.add(block);
    renderModelMergeBlockGrid();
    saveSettings();
  });
  document.querySelectorAll("[data-mm-preset]").forEach((button) => {
    button.addEventListener("click", () => applyModelMergeBlockPreset(button.dataset.mmPreset));
  });
  $("mm-modality-mode").addEventListener("change", () => {
    updateModelMergeModalityVisibility();
    refreshModelMergeHint();
    saveSettings();
  });
  ["mm-audio-blocks", "mm-text-blocks", "mm-audio-out"].forEach((id) => {
    $(id).addEventListener("change", saveSettings);
  });
  ["mm-block-start", "mm-block-end", "mm-final-adaln"].forEach((id) => {
    $(id).addEventListener("change", saveSettings);
  });
  $("mm-rank").addEventListener("change", saveSettings);
  $("mm-strength").addEventListener("change", saveSettings);
  $("mm-dry-run").addEventListener("change", saveSettings);
  ["compose-merge-algorithm", "compose-output-adapter", "compose-output-rank", "compose-energy", "compose-mismatch"]
    .forEach((id) => $(id).addEventListener("change", saveSettings));
  $("extract-mode").addEventListener("change", () => {
    updateExtractRecipeVisibility();
    saveSettings();
  });
  $("extract-block-filter").addEventListener("change", () => {
    updateExtractBlockVisibility();
    if ($("extract-block-filter").checked && state.extractScannedPath !== state.sourcePath) scanExtractBlocks();
    saveSettings();
  });
  $("extract-block-grid").addEventListener("click", (event) => {
    const button = event.target.closest("button[data-block]");
    if (!button) return;
    const block = button.dataset.block;
    if (state.extractSelectedBlocks.has(block)) state.extractSelectedBlocks.delete(block);
    else state.extractSelectedBlocks.add(block);
    renderExtractBlocks();
    saveSettings();
  });
  document.querySelectorAll("[data-extract-preset]").forEach((button) => button.addEventListener("click", () => {
    state.extractSelectedBlocks = new Set(button.dataset.extractPreset === "all" ? state.extractBlocks : []);
    renderExtractBlocks();
    saveSettings();
  }));
  ["extract-energy", "extract-min-rank", "extract-max-rank"].forEach((id) => $(id).addEventListener("change", saveSettings));
  $("extract-pick-merged").addEventListener("click", () => openBrowser("extract-merged"));
  $("extract-pick-pruned").addEventListener("click", () => openBrowser("extract-pruned"));
  wireDropTarget($("extract-pick-merged"), "extract-merged");
  wireDropTarget($("extract-pick-pruned"), "extract-pruned");

  ["reference", "target", "adapter", "curve"].forEach((role) => {
    $(`h3-pick-${role}`).addEventListener("click", () => openBrowser(`h3-${role}`));
    wireDropTarget($(`h3-pick-${role}`), `h3-${role}`);
  });
  $("h3-fold-mode").addEventListener("change", () => {updateH3Visibility(); saveSettings();});
  $("h3-representation").addEventListener("change", () => {updateH3Visibility(); saveSettings();});
  $("norm-pick-lora").addEventListener("click", () => openBrowser("norm-lora"));
  ["norm-energy", "norm-max-rank", "norm-diff-energy", "norm-keep-text"].forEach((id) => $(id).addEventListener("change", () => {updateNormalizeVisibility(); saveSettings();}));

  $("queue-add").addEventListener("click", async () => {
    state.queueCapture = true;
    state.queueCaptured = null;
    try { await state.onRunClick(); } catch {}
    state.queueCapture = false;
    if (state.queueCaptured) {
      log(`Added to queue: ${state.queueCaptured.label}\n`);
      $("start").disabled = false;
      $("stop").disabled = true;
      setStatus("Ready");
      refreshQueueCount();
    }
  });
  $("queue-open").addEventListener("click", async () => {
    $("queue-detail").hidden = true;
    await pollQueue();
    $("queue-dialog").showModal();
    startQueuePolling();
  });
  $("queue-close").addEventListener("click", () => {
    $("queue-dialog").close();
    stopQueuePolling();
    refreshQueueCount();
  });
  $("queue-run").addEventListener("click", async () => {
    try { await api("/api/queue/run", {method: "POST"}); } catch (err) { log(`Queue run failed: ${err.message}\n`); }
    pollQueue();
  });
  $("queue-stop").addEventListener("click", async () => {
    try { await api("/api/queue/stop", {method: "POST"}); } catch (err) { log(`Queue stop failed: ${err.message}\n`); }
    pollQueue();
  });
  $("queue-clear").addEventListener("click", async () => {
    try { await api("/api/queue/clear", {method: "POST"}); } catch {}
    $("queue-detail").hidden = true;
    pollQueue();
  });
  $("h3-clear-optional").addEventListener("click", () => {
    state.h3TargetPath = state.h3CurvePath = "";
    setPathLabel("h3-target-label", "", "Pick…"); setPathLabel("h3-curve-label", "", "Pick…");
    saveSettings();
  });
  ["compose-merge-algorithm", "lora-merge-algorithm", "protect-token-refiner", "krea2-unchain"]
    .forEach((id) => $(id).addEventListener("change", updateMergeMethodUI));
  ["h3-turbo-complete", "moss-turbo-complete", "h3-quant-policy", "quant-verbose", "h3-energy", "h3-max-rank"].forEach((id) => $(id).addEventListener("change", saveSettings));
  $("h3-load-recipe").addEventListener("click", loadRecipe);
  $("start").addEventListener("click", () => { onRunClick(); });

  async function onRunClick() {
    if (state.workflowMode.startsWith("h3-")) await startH3Workflow();
    else if (state.workflowMode === "lora") await startLoraMerge();
    else if (state.workflowMode === "compose") await startLoraCompose();
    else if (state.workflowMode === "extract") await startLoraExtract();
    else if (state.workflowMode === "normalize") await startLoraNormalize();
    else if (state.workflowMode === "model") await startModelMerge();
    else await startJob();
  }
  state.onRunClick = onRunClick;
  $("stop").addEventListener("click", stopJob);
  $("clean-memory").addEventListener("click", cleanMemory);
  $("update-app").addEventListener("click", updateApp);
  $("quit-btn").addEventListener("click", shutdownServer);
  $("scan").addEventListener("click", () => runTool("scan"));
  $("audit").addEventListener("click", () => runTool("audit"));
}

async function shutdownServer() {
  try {
    await fetch("/api/shutdown", {method: "POST"});
  } catch {} finally {
    // Try to close the tab — works for tabs opened by scripts, and leaves a hint otherwise.
    window.close();
    document.body.innerHTML = "<div style='display:flex;align-items:center;justify-content:center;height:100vh;background:#101214;color:#edf2f7;font-family:sans-serif'>Server shut down.</div>";
  }
}

function applyControlVisibility(mode) {
  const applicable = QuantStationUI.applicableControls(mode);
  document.querySelectorAll("[data-control]").forEach((element) => {
    element.classList.toggle("hidden", !applicable.has(element.dataset.control));
  });
}

function updateComposeOutputIndicator() {
  const indicator = $("compose-output-indicator");
  if (!indicator) return;
  const output = $("compose-output-adapter").value;
  const messages = {
    lora: "Output: LoRA adapter",
    lokr: "Output: direct LoKr adapter",
    auto: "Output: Auto — LoKr for layers with a compatible direct-LoKr anchor; LoRA for the rest.",
  };
  indicator.textContent = messages[output] || "Output: adapter type not selected";
}

function selectNormInput(path) {
  if (!state.normLoras.some((entry) => entry.path === path)) state.normLoras.push({path});
  rememberPickerDirectory("norm-lora", path);
  renderNormList();
  saveSettings();
}

function addNormPaths(paths) {
  let added = 0;
  for (const path of paths) {
    if (!path.toLowerCase().endsWith(".safetensors")) continue;
    if (state.normLoras.some((entry) => entry.path === path)) continue;
    state.normLoras.push({path});
    added += 1;
  }
  if (!added) return log("No new adapter files added.\n");
  renderNormList();
  saveSettings();
}

function renderNormList() {
  const list = $("norm-list");
  const label = $("norm-lora-label");
  if (!list || !list.appendChild || !document.createElement) return;
  list.textContent = "";
  if (label) label.textContent = state.normLoras.length ? `${state.normLoras.length} adapter(s)` : "Pick…";
  for (const entry of state.normLoras) {
    const chip = document.createElement("span");
    chip.className = "norm-chip";
    chip.title = entry.path;
    const name = document.createElement("b");
    name.textContent = baseName(entry.path);
    chip.appendChild(name);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "icon";
    remove.textContent = "x";
    remove.title = "Remove from list";
    remove.addEventListener("click", () => {
      state.normLoras = state.normLoras.filter((item) => item.path !== entry.path);
      renderNormList();
      saveSettings();
    });
    chip.appendChild(remove);
    list.appendChild(chip);
  }
}

function renderNormResults() {
  const box = document.getElementById("norm-results");
  if (!box) return;
  const batch = state.normBatch;
  if (!batch || !batch.items.length) { box.hidden = true; return; }
  box.hidden = false;
  box.textContent = "";
  const head = document.createElement("p");
  head.className = "muted-note";
  head.textContent = `Last run: ${batch.items.filter((item) => item.status === "done").length}/${batch.items.length} succeeded (click an item to replay its log)`;
  box.appendChild(head);
  batch.items.forEach((item, index) => {
    const row = document.createElement("button");
    row.type = "button";
    row.className = `norm-result ${item.status}`;
    row.textContent = `${item.status === "done" ? "\u2713" : item.status === "failed" ? "\u2717" : "\u2026"} ${item.name}${item.output ? ` \u2192 ${baseName(item.output)}` : ""}`;
    row.title = item.error || "Click to replay this item's full log";
    row.addEventListener("click", () => {
      log(`\n\u2501\u2501 ${item.name} (${item.status}) \u2501\u2501\n${(batch.segments[index] || []).join("")}\n`);
    });
    box.appendChild(row);
  });
}

let queuePollTimer = null;

async function refreshQueueCount() {
  try {
    const q = await api("/api/queue");
    const count = $("queue-count");
    if (count) count.textContent = q.items.length;
    state.queueRunning = q.running;
  } catch {}
}

async function pollQueue() {
  let q;
  try { q = await api("/api/queue"); } catch { return; }
  state.queueRunning = q.running;
  const count = $("queue-count");
  if (count) count.textContent = q.items.length;
  if (!document.getElementById || !document.getElementById("queue-dialog") || !$("queue-dialog").open) return;
  const pending = q.items.filter((item) => item.status === "pending").length;
  setStatusText(q);
  $("queue-run").disabled = q.running || !pending;
  $("queue-stop").disabled = !q.running;
  if (q.running) $("stop").disabled = false;
  renderQueueList(q.items);
  const running = q.items.find((item) => item.status === "running");
  if (running && running.job_id && state.jobId !== running.job_id) {
    state.jobId = running.job_id;
    attachEvents(running.job_id);
  }
}

function setStatusText(q) {
  const pending = q.items.filter((item) => item.status === "pending").length;
  const status = $("queue-status");
  if (!status) return;
  status.textContent = q.running ? "Running\u2026" : (pending ? `${pending} pending` : "");
}

function renderQueueList(items) {
  const list = $("queue-list");
  list.textContent = "";
  const icons = {pending: "\u25cb", running: "\u25b6", done: "\u2713", failed: "\u2717", stopped: "\u25a0"};
  for (const item of items) {
    const row = document.createElement("div");
    row.className = `queue-item ${item.status}`;
    const main = document.createElement("button");
    main.type = "button";
    main.className = "queue-item-main";
    main.textContent = `${icons[item.status] || "?"} ${item.label}`;
    main.title = "Click to show this item's report";
    main.addEventListener("click", () => showQueueItemLog(item));
    row.appendChild(main);
    const meta = document.createElement("span");
    meta.className = "browser-meta";
    meta.textContent = `${item.mode}${item.error ? ` \u2014 ${item.error}` : ""}`;
    row.appendChild(meta);
    if (item.status !== "running") {
      const del = document.createElement("button");
      del.type = "button";
      del.className = "icon";
      del.textContent = "x";
      del.title = "Remove this item";
      del.addEventListener("click", async () => {
        try { await api(`/api/queue/items/${item.id}`, {method: "DELETE"}); } catch {}
        pollQueue();
      });
      row.appendChild(del);
    }
    list.appendChild(row);
  }
}

async function showQueueItemLog(item) {
  const detail = $("queue-detail");
  detail.hidden = false;
  if (!item.job_id) {
    detail.textContent = `${item.label}\nstatus: ${item.status} \u2014 not started yet\npayload: ${item.payload ? JSON.stringify(item.payload) : ""}`;
    return;
  }
  let data;
  try { data = await api(`/api/jobs/${item.job_id}/log`); } catch (err) { detail.textContent = `Log unavailable: ${err.message}`; return; }
  const lines = (data.events || []).map((ev) => {
    if (ev.type === "item_start") return `\u2501\u2501 ${ev.data.name} \u2501\u2501\n`;
    if (ev.type === "item_done") return `\u2501\u2501 ${ev.data.name}: done \u2501\u2501\n`;
    if (ev.type === "item_error") return `\u2501\u2501 ${ev.data.name}: FAILED \u2014 ${ev.data.error} \u2501\u2501\n`;
    if (ev.text) return ev.text;
    if (ev.status) return `[${ev.status}]\n`;
    return "";
  });
  detail.textContent = `${item.label} \u2014 ${item.status}${item.error ? ` (${item.error})` : ""}\n\n${lines.join("")}`;
  detail.scrollTop = 0;
}

function startQueuePolling() {
  stopQueuePolling();
  queuePollTimer = setInterval(pollQueue, 1500);
}

function stopQueuePolling() {
  if (queuePollTimer) clearInterval(queuePollTimer);
  queuePollTimer = null;
}

async function updateNormalizeVisibility() {
  const note = $("norm-mode-note");
  if (!note || !$("norm-diff-energy-label")) return;
  const moss = state.architecture === "MOSS Image";
  $("norm-keep-text-label").style.display = moss ? "" : "none";
  if (moss) {
    $("norm-diff-energy-label").style.display = "none";
    note.textContent = "MOSS Image: split q/k/v LoRAs are stacked into the checkpoint's fused QKV exactly (no approximation). SVD re-rank is optional. Keep text part makes the LoRA react more to prompt and trigger words; styles normally do not need it. Output: the original file name plus _fused (_fused_text with the text part) next to each input.";
  } else {
    $("norm-diff-energy-label").style.display = "";
    note.textContent = "Architecture is auto-detected from the adapter when the Architecture field is left unset. Key canonicalization, alpha folding and factorized LoKr materialization are lossless; SVD conversions are opt-in and reported. Output: the original file name plus _norm next to each input.";
  }
}

function selectH3Input(role, path) {
  const keys = {reference: "h3ReferencePath", target: "h3TargetPath", adapter: "h3AdapterPath", curve: "h3CurvePath"};
  if (!keys[role]) throw new Error("Unknown H3 picker role");
  state[keys[role]] = path;
  rememberPickerDirectory(`h3-${role}`, path);
  setPathLabel(`h3-${role}-label`, path);
  saveSettings();
}

function updateH3Visibility() {
  const mode = state.workflowMode;
  const pruning = mode === "h3-prune";
  const converting = mode === "h3-adapter-convert";
  const diffusers = mode === "h3-diffusers-lora";
  const svd = $("h3-representation").value === "svd";
  $("h3-side-panel").classList.toggle("hidden", !(pruning || converting || diffusers));
  $("h3-fold-label").style.display = pruning ? "" : "none";
  $("h3-pick-reference").style.display = pruning && $("h3-fold-mode").value === "reference" ? "" : "none";
  $("h3-pick-target").style.display = converting || diffusers ? "" : "none";
  $("h3-pick-adapter").style.display = converting || diffusers ? "" : "none";
  $("h3-target-hint").textContent = diffusers ? "Target checkpoint (optional)" : "Pruned target";
  $("h3-adapter-hint").textContent = diffusers ? "Diffusers LoRA" : "Full adapter";
  for (const id of ["h3-pick-curve", "h3-diffusers-options", "h3-clear-optional"]) $(id).style.display = diffusers ? "" : "none";
  $("h3-energy-label").style.display = svd ? "" : "none";
  $("h3-max-rank-label").style.display = svd ? "" : "none";
  // Diffusers SVD runs on CPU, so only prune/convert take the shared compute controls.
  const compute = $("lora-merge-device").closest("fieldset");
  if (pruning || converting) $("shared-compute").appendChild(compute);
  else $("lora-bake-controls").insertBefore(compute, $("lora-bake-controls").firstChild);
}

function setWorkflowMode(mode) {
  const workflows = {
    quantize: {title: "Quantize", description: "Reduce checkpoint size and memory usage by converting it to selected safetensors or GGUF formats.", action: "Start Batch", actionHint: "Start quantization for all selected formats"},
    lora: {title: "LoRA Merge", description: "Bake one or more LoRA or LoKr adapters into a base checkpoint to create a merged checkpoint.", action: "Start Merge", actionHint: "Bake the selected adapters into the base checkpoint"},
    compose: {title: "Merge LoRAs", description: "Combine several LoRAs into one reusable LoRA file. No base checkpoint needed.", action: "Merge Adapters", actionHint: "Merge the selected adapters into a reusable adapter"},
    extract: {title: "LoRA Extract", description: "Extract a LoRA from the difference between a base and a compatible modified checkpoint; H3 also supports a pruned-target recipe.", action: "Start Extract", actionHint: "Extract an adapter from the selected checkpoint difference"},
    "h3-prune": {title: "H3 Prune", description: "Create a pruned MiniMax H3 checkpoint from a full floating-point base, using compatible reference coordinates or advanced independent SVD.", action: "Start Prune", actionHint: "Prune the full MiniMax H3 checkpoint using the selected fold coordinates"},
    "h3-adapter-convert": {title: "Convert Adapter", description: "Convert a full-width MiniMax H3 adapter for the exact pruned target checkpoint, using its fold coordinates.", action: "Convert Adapter", actionHint: "Convert the full H3 adapter for the selected pruned target"},
    "h3-diffusers-lora": {title: "Diffusers → H3", description: "Convert a Diffusers-format MiniMax H3 LoRA to ComfyUI-native H3 keys (fused q/k/v, SwiGLU halves swapped), exactly or SVD re-ranked.", action: "Convert LoRA", actionHint: "Convert the Diffusers H3 LoRA to native ComfyUI H3 keys"},
    normalize: {title: "Normalize LoRA", description: "Standardize any adapter into the target checkpoint's native keys: alpha folded in, factorized LoKr materialized, MOSS split q/k/v stacked to exact fused QKV. Optional reported SVD re-rank and diff-to-LoRA conversion.", action: "Normalize Adapter", actionHint: "Rewrite the adapter into canonical checkpoint-native keys without a base checkpoint"},
    model: {title: "Model Merge", description: "Merge MiniMax H3 checkpoints with a hybrid AdaLN overlay or delta-fusion recipe, rather than applying LoRA adapters.", action: "Start Model Merge", actionHint: "Merge the base and second checkpoint using the selected recipe"},
  };
  const workflow = workflows[mode];
  if (!workflow) return;
  state.workflowMode = mode;
  $("workflow-title").textContent = workflow.title;
  $("workflow-description").textContent = workflow.description;
  document.querySelectorAll("#workflow-mode button").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });
  document.querySelectorAll("[data-workflow-panel]").forEach((panel) => {
    const panelMode = panel.dataset.workflowPanel;
    panel.classList.toggle("hidden", panelMode !== mode && !(mode === "compose" && panelMode === "lora"));
  });
  const composing = mode === "compose";
  $("compose-controls").style.display = composing ? "" : "none";
  $("lora-bake-controls").style.display = composing ? "none" : "";
  updateComposeOutputIndicator();
  // Show the sidebar Model Merge section only in model mode.
  $("mm-side-panel").classList.toggle("hidden", mode !== "model");
  $("extract-side-panel").classList.toggle("hidden", mode !== "extract");
  $("norm-side-panel").classList.toggle("hidden", mode !== "normalize");
  updateNormalizeVisibility();
  if (mode === "extract" && state.sourcePath && state.extractScannedPath !== state.sourcePath) scanExtractBlocks();
  updateExtractRecipeVisibility();
  updateDeltaOptionsVisibility();
  updateH3Visibility();
  updateMergeMethodUI();
  applyControlVisibility(mode);
  // Show start button in all modes; label changes to match context.
  const startBtn = $("start");
  startBtn.classList.remove("hidden");
  startBtn.textContent = workflow.action;
  startBtn.title = workflow.actionHint;
  // Update checkpoint hint label per mode.
  const hint = $("source-label-hint");
  if (hint) {
    hint.textContent = mode === "lora" ? "Base checkpoint" : mode === "extract" ? "Full base checkpoint" : mode === "model" ? "Checkpoint (base)" : "Checkpoint";
  }
  // Show Model Merge hint only when arch is MiniMax H3.
  updateModelMergeVisibility();
  if (!state.jobId) setStatus("Ready");
  saveSettings();
}

async function openBrowser(mode) {
  state.browserMode = mode;
  const titleMap = { lora: "Choose LoRA", "mm-overlay": "Pick overlay checkpoint (ref2va)", "norm-lora": "Choose adapter to normalize" };
  $("browser-title").textContent = titleMap[mode] || "Choose Checkpoint";
  const addSel = $("browser-add-selected");
  const addAllBtn = $("browser-add-all");
  if (addAllBtn) addAllBtn.style.display = (mode === "lora" || mode === "norm-lora") ? "" : "none";
  if (addSel) addSel.style.display = (mode === "lora" || mode === "norm-lora") ? "" : "none";
  state.selectedLoraPaths.clear();
  state.browserSearchQuery = "";
  state.browserSearchRecursive = false;
  $("browser-search-input").value = "";

  const role = PICKER_ROLE[mode];
  const startPath = QuantStationUI.directoryForMode(
    state.pickerDirectories, role, state.modelsDir || state.rootDir);
  $("browser-sort-key").value = state.browserSort.key;
  updateSortDirectionButton();

  await browse(startPath);
  $("browser").showModal();
}

async function browse(path) {
  try {
    const data = await api(`/api/browse?path=${encodeURIComponent(path || state.modelsDir)}`);
    state.browserPath = data.path;
    rememberPickerPath(state.browserMode, data.path);
    saveSettings();
    $("browser").dataset.parent = data.parent;
    $("browser-path").textContent = data.path;
    state.browserItems = data.items;
    state.browserSearchQuery = "";
    state.browserSearchRecursive = false;
    $("browser-search-input").value = "";
    renderBrowserList();
  } catch (err) {
    log(`Browse error: ${err.message}\n`);
  }
}

// Recursive search across all subdirectories (always from models root)
async function searchFiles(query, path) {
  try {
    const data = await api(`/api/search?path=${encodeURIComponent(state.modelsDir)}&q=${encodeURIComponent(query)}`);
    state.browserPath = data.path;
    $("browser-path").textContent = `Search "${query}" in ${data.path}`;
    // Convert search results to browser-item format with relative paths
    const root = state.modelsDir;
    state.browserItems = data.items.map((item) => ({
      name: item.path.startsWith(root + "/")
        ? item.path.slice(root.length + 1)
        : item.name,
      path: item.path,
      is_dir: false,
      is_symlink: item.is_symlink,
      size: item.size,
      modified_at: item.modified_at,
    }));
    state.browserSearchRecursive = true;
    renderBrowserList();
  } catch (err) {
    log(`Search error: ${err.message}\n`);
  }
}

function updateSortDirectionButton() {
  const button = $("browser-sort-direction");
  const ascending = state.browserSort.direction === "asc";
  button.textContent = ascending ? "↑" : "↓";
  button.setAttribute("aria-label", ascending ? "Sort ascending" : "Sort descending");
  button.title = ascending ? "Currently ascending; click for descending" : "Currently descending; click for ascending";
}

// Render the browser list from state.browserItems, optionally filtered by search query
function renderBrowserList() {
  const list = $("browser-list");
  list.textContent = "";
  const query = state.browserSearchQuery.toLowerCase();

  let items = state.browserItems;
  if (query && !state.browserSearchRecursive) {
    items = items.filter((item) => item.name.toLowerCase().includes(query));
  }
  items = QuantStationUI.sortBrowserItems(items, state.browserSort.key, state.browserSort.direction);

  if (!items.length && query) {
    const empty = document.createElement("p");
    empty.className = "muted-note";
    empty.textContent = state.browserSearchRecursive
      ? `No files matching "${state.browserSearchQuery}" found.`
      : `No items matching "${state.browserSearchQuery}" in this folder.`;
    list.appendChild(empty);
    return;
  }

  items.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "browser-item";
    if (state.browserMode === "lora" && !item.is_dir && state.selectedLoraPaths.has(item.path)) {
      btn.classList.add("selected");
    }
    btn.draggable = !item.is_dir;
    btn.addEventListener("dragstart", (ev) => {
      ev.dataTransfer.effectAllowed = "copy";
      ev.dataTransfer.setData("text/plain", item.path);
      ev.dataTransfer.setData("text/uri-list", `file://${item.path}`);
    });

    if ((state.browserMode === "lora" || state.browserMode === "norm-lora") && !item.is_dir) {
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = state.selectedLoraPaths.has(item.path);
      cb.addEventListener("click", (ev) => ev.stopPropagation());
      cb.addEventListener("change", () => {
        if (cb.checked) state.selectedLoraPaths.add(item.path);
        else state.selectedLoraPaths.delete(item.path);
      });
      btn.appendChild(cb);
    }

    const nameSpan = document.createElement("span");
    nameSpan.className = "browser-name";
    nameSpan.textContent = item.name;
    nameSpan.title = item.path;
    btn.appendChild(nameSpan);

    const dateSpan = document.createElement("span");
    dateSpan.className = "browser-meta browser-date";
    dateSpan.textContent = QuantStationUI.formatDate(item.modified_at);
    btn.appendChild(dateSpan);

    const sizeSpan = document.createElement("span");
    sizeSpan.className = "browser-meta browser-size";
    sizeSpan.textContent = QuantStationUI.formatBytes(item.size, item.is_dir);
    btn.appendChild(sizeSpan);

    const kindSpan = document.createElement("span");
    kindSpan.className = "kind";
    kindSpan.textContent = item.is_symlink
      ? (item.is_dir ? "link · folder" : "link · file")
      : (item.is_dir ? "folder" : "file");
    kindSpan.title = item.is_symlink ? "Symbolic link (opens its target)" : "";
    btn.appendChild(kindSpan);

    btn.addEventListener("click", () => {
      if (item.is_dir && !state.browserSearchRecursive) {
        browse(item.path);
      } else if (state.browserMode === "file") {
        selectSource(item.path);
      } else if (state.browserMode.startsWith("h3-") && !item.is_dir) {
        selectH3Input(state.browserMode.slice(3), item.path);
        $("browser").close();
      } else if (state.browserMode === "norm-lora" && !item.is_dir) {
        selectNormInput(item.path);
      } else if (state.browserMode === "mm-overlay" && !item.is_dir) {
        selectModelMergeOverlay(item.path);
      } else if (state.browserMode === "extract-merged" && !item.is_dir) {
        state.extractMergedPath = item.path;
        rememberPickerDirectory("extract-merged", item.path);
        setPathLabel("extract-merged-label", item.path);
        saveSettings();
        $("browser").close();
      } else if (state.browserMode === "extract-pruned" && !item.is_dir) {
        state.extractPrunedPath = item.path;
        rememberPickerDirectory("extract-pruned", item.path);
        setPathLabel("extract-pruned-label", item.path);
        saveSettings();
        $("browser").close();
      } else if ((state.browserMode === "lora" || state.browserMode === "norm-lora") && !item.is_dir) {
        // Toggle selection instead of immediately adding
        const cb = btn.querySelector('input[type="checkbox"]');
        if (cb) {
          cb.checked = !cb.checked;
          if (cb.checked) {
            state.selectedLoraPaths.add(item.path);
            btn.classList.add("selected");
          } else {
            state.selectedLoraPaths.delete(item.path);
            btn.classList.remove("selected");
          }
        }
      }
    });
    list.appendChild(btn);
  });
}

function clearSearch() {
  state.browserSearchQuery = "";
  state.browserSearchRecursive = false;
  $("browser-search-input").value = "";
  renderBrowserList();
}

function wireDropTarget(el, kind) {
  if (!el) return;
  ["dragenter", "dragover"].forEach((eventName) => {
    el.addEventListener(eventName, (ev) => {
      ev.preventDefault();
      ev.dataTransfer.dropEffect = "copy";
      el.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((eventName) => {
    el.addEventListener(eventName, () => el.classList.remove("drag-over"));
  });
  el.addEventListener("drop", (ev) => {
    ev.preventDefault();
    const paths = pathsFromDrop(ev.dataTransfer);
    if (paths.length === 0) {
      log("Drop did not expose file paths. Drag from the in-app browser, or use the picker if your browser hides local paths.\n");
      return;
    }
    if (kind === "source") {
      if (paths.length > 1) log(`Dropped ${paths.length} files; using the first as the checkpoint.\n`);
      selectSource(paths[0]);
    } else if (kind === "mm-overlay") {
      if (paths.length > 1) log(`Dropped ${paths.length} files; using the first as the overlay checkpoint.\n`);
      selectModelMergeOverlay(paths[0]);
    } else if (kind.startsWith("h3-")) {
      selectH3Input(kind.slice(3), paths[0]);
    } else {
      addLoraPaths(paths);
    }
  });
}

function pathsFromDrop(dataTransfer) {
  const values = [];
  const addTextPaths = (text) => {
    String(text || "").split(/\r?\n/).forEach((line) => {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith("#")) return;
      values.push(trimmed);
    });
  };
  addTextPaths(dataTransfer.getData("text/uri-list"));
  addTextPaths(dataTransfer.getData("text/plain"));

  // Some Chromium/Electron contexts expose File.path for local drops. Normal
  // browsers usually hide full local paths, so this is best-effort only.
  Array.from(dataTransfer.files || []).forEach((file) => {
    if (file.path) values.push(file.path);
    else if (file.mozFullPath) values.push(file.mozFullPath);
    else if (file.webkitRelativePath) values.push(`${state.modelsDir}/${file.webkitRelativePath}`);
  });

  const seen = new Set();
  return values
    .map(normalizeDroppedPath)
    .filter(Boolean)
    .filter((path) => {
      if (seen.has(path)) return false;
      seen.add(path);
      return true;
    });
}

function normalizeDroppedPath(value) {
  let path = String(value || "").trim();
  if (!path) return "";
  if (path.startsWith("file://")) {
    try {
      path = decodeURIComponent(new URL(path).pathname);
    } catch {
      path = decodeURIComponent(path.replace(/^file:\/\//, ""));
    }
  }
  return path.startsWith("/") ? path : "";
}

function defaultLoraStrategy(architecture = state.architecture) {
  return ["LTX-2.3", "LTX-2.5"].includes(architecture) ? "All" : "Balanced";
}

function selectLora(path) {
  rememberPickerDirectory("lora", path);
  if (state.pendingLoraSlot >= 0 && state.loras[state.pendingLoraSlot]) {
    state.loras[state.pendingLoraSlot].path = path;
  } else {
    state.loras.push({path, strength: 1, strategy: defaultLoraStrategy(), enabled: true});
  }
  state.pendingLoraSlot = -1;
  renderLoras();
  saveSettings();
  $("browser").close();
}

function addLoraPaths(paths) {
  const existing = new Set(state.loras.map((lora) => lora.path).filter(Boolean));
  const added = [];
  paths.forEach((path) => {
    if (!path || existing.has(path)) return;
    state.loras.push({path, strength: 1, strategy: defaultLoraStrategy(), enabled: true});
    rememberPickerDirectory("lora", path);
    existing.add(path);
    added.push(path);
  });
  renderLoras();
  if (added.length > 0) log(`Added ${added.length} LoRA file(s) from drop.\n`);
  saveSettings();
}

function renderLoras() {
  updateMergeMethodUI();
  const root = $("lora-list");
  root.textContent = "";
  if (state.loras.length === 0) {
    const empty = document.createElement("p");
    empty.className = "muted-note";
    empty.textContent = "No LoRAs selected. Drag files from the in-app browser, or click + Add LoRA.";
    root.appendChild(empty);
    return;
  }
  // LTX mirrors its ComfyUI loader: all weights, video branch, or audio branch.
  const ltxStrategies = ["All", "Video", "Audio"];
  const wan22Strategies = ["Balanced", "Motion", "Visuals"];
  const krea2Strategies = ["Balanced", "Style", "Content"];
  const h3Strategies = ["Balanced", "Motion", "Visuals"];
  const mossStrategies = ["Balanced", "Attention", "Feed-forward"];
  const strategies = state.architecture === "Krea 2"
    ? krea2Strategies
    : state.architecture === "WAN 2.2"
      ? wan22Strategies
      : state.architecture === "MiniMax H3"
        ? h3Strategies
        : state.architecture === "MOSS Image"
          ? mossStrategies
          : ltxStrategies;
  state.loras.forEach((lora, idx) => {
    if (!strategies.includes(lora.strategy)) lora.strategy = defaultLoraStrategy();
    const row = document.createElement("div");
    row.className = "lora-row";
    row.innerHTML = `
      <label class="checkline" title="Enable this LoRA for the merge"><input type="checkbox" ${lora.enabled ? "checked" : ""} data-role="enabled"><span>Merge</span></label>
      <button class="ghost lora-pick" type="button" title="Choose a LoRA file">${lora.path ? shortPath(lora.path) : "Choose LoRA"}</button>
      <select data-role="strategy" title="Which layers of the model this LoRA may change">${strategies.map((s) => `<option value="${s}" ${s === lora.strategy ? "selected" : ""}>${QuantStationUI.layerLabel(state.architecture, s)}</option>`).join("")}</select>
      <div class="strength-control" title="Per-LoRA strength multiplier (-3..3; negative subtracts the LoRA, 0=none, 1=full)">
        <input data-role="strength-slider" type="range" min="-3" max="3" step="0.05" value="${lora.strength}">
        <input class="strength-num" type="number" min="-3" max="3" step="0.01" value="${formatStrength(lora.strength)}" title="Type a value directly (-3..3)">
      </div>
      <button class="ghost" data-role="remove" type="button" title="Remove this LoRA from the list">Remove</button>
    `;
    row.querySelector(".lora-pick").addEventListener("click", () => {
      state.pendingLoraSlot = idx;
      openBrowser("lora");
    });
    row.querySelector('[data-role="enabled"]').addEventListener("change", (ev) => { lora.enabled = ev.target.checked; updateMergeMethodUI(); saveSettings(); });
    row.querySelector('[data-role="strategy"]').addEventListener("change", (ev) => { lora.strategy = ev.target.value; updateMergeMethodUI(); saveSettings(); });
    const sliderEl = row.querySelector('[data-role="strength-slider"]');
    const numInput = row.querySelector('.strength-num');
    function syncFromValue(cause) {
      // cause: 'slider' or 'num' — update the other control without recursion
      numInput.value = formatStrength(lora.strength);
      sliderEl.value = lora.strength;
    }
    sliderEl.addEventListener("input", (ev) => {
      lora.strength = Number(ev.target.value);
      syncFromValue('slider');
      saveSettings();
    });
    numInput.addEventListener("change", (ev) => {
      const v = parseFloat(String(Number(ev.target.value).toFixed(2)));
      if (!isNaN(v)) {
        lora.strength = Math.max(-3, Math.min(3, v));
        syncFromValue('num');
        saveSettings();
      } else {
        // Invalid input — revert to current value
        numInput.value = formatStrength(lora.strength);
      }
    });
    row.querySelector('[data-role="remove"]').addEventListener("click", () => {
      state.loras.splice(idx, 1);
      renderLoras();
      saveSettings();
    });
    root.appendChild(row);
  });
}

async function selectSource(path) {
  if (state.sourcePath !== path) {
    state.extractBlocks = [];
    state.extractSelectedBlocks.clear();
    state.extractScannedPath = "";
    state.extractSelectionSaved = false;
  }
  rememberPickerDirectory("file", path);
  state.sourcePath = path;
  setPathLabel("source-label", path, "Choose file");
  $("browser").close();
  saveSettings();
  if (!$("model-name").value) {
    $("model-name").value = path.split("/").pop().replace(/\.(safetensors|gguf|ckpt|pt|bin)$/i, "");
  }
  if (path.endsWith(".safetensors")) {
    try {
      const info = await api(`/api/inspect?path=${encodeURIComponent(path)}`);
      if (["WAN 2.2", "LTX-2.3", "Krea 2", "MiniMax H3"].includes(info.architecture)) {
        state.architecture = info.architecture;
        $("architecture").value = info.architecture;
        updateArchDependentUI();
      }
      $("full-checkpoint").checked = !!info.full_checkpoint;
      log(`Source inspected: ${path}\nArchitecture: ${info.architecture}\nFull checkpoint: ${info.full_checkpoint ? "yes" : "no"}\n\n`);
      refreshMetadata();
    } catch (err) {
      log(`Source inspection failed: ${err.message}\n`);
    }
  }
  saveSettings();
  if (state.workflowMode === "model") refreshModelMergeHint();
  if (state.workflowMode === "extract") scanExtractBlocks();
}

async function refreshMetadata() {
  const name = $("model-name").value || "TreasureChest";
  const arch = $("architecture").value || "WAN 2.2";
  const full = $("full-checkpoint").checked;
  try {
    const data = await api(`/api/metadata-preview?name=${encodeURIComponent(name)}&architecture=${encodeURIComponent(arch)}&full=${full}`);
    $("metadata").value = data.metadata;
  } catch {
    // Keep typing smooth if metadata generation is temporarily unavailable.
  }
}

async function startH3Workflow() {
  const converting = state.workflowMode === "h3-adapter-convert";
  const diffusers = state.workflowMode === "h3-diffusers-lora";
  const fold = converting ? "reference" : $("h3-fold-mode").value;
  if (state.architecture !== "MiniMax H3") return log("Select MiniMax H3 architecture.\n");
  if (diffusers && !state.h3AdapterPath) return log("Select the Diffusers H3 LoRA.\n");
  if (diffusers && state.h3CurvePath && !state.h3TargetPath) return log("Curve branches need the target checkpoint.\n");
  if (!diffusers && !state.sourcePath) return log("Select the full floating source checkpoint.\n");
  if (converting && (!state.h3TargetPath || !state.h3AdapterPath)) return log("Select the exact pruned target and full adapter.\n");
  if (!converting && !diffusers && fold === "reference" && !state.h3ReferencePath) return log("Select a compatible pruned reference.\n");
  const destination = {
    output_name: $("model-name").value, architecture: state.architecture, dry_run: $("mm-dry-run").checked,
    output_dir: state.outputDir || state.config?.output_dir || "",
    output_path: state.h3OutputPath && state.h3OutputName === $("model-name").value ? state.h3OutputPath : "",
  };
  const svd = $("h3-representation").value === "svd";
  const body = diffusers ? {
    ...destination, adapter_path: state.h3AdapterPath, representation: $("h3-representation").value,
    ...(state.h3TargetPath && {checkpoint_path: state.h3TargetPath}), ...(state.h3CurvePath && {curve_path: state.h3CurvePath}),
    ...(svd && {energy: Number($("h3-energy").value), max_rank: Number($("h3-max-rank").value)}),
  } : {
    ...destination, base_path: state.sourcePath,
    fold_mode: fold, reference_path: !converting && fold === "reference" ? state.h3ReferencePath : "",
    pruned_target_path: converting ? state.h3TargetPath : "", adapter_path: converting ? state.h3AdapterPath : "",
    merge_device: $("lora-merge-device").value, cuda_device: $("lora-cuda-device").value || "cuda:0",
    vram_headroom_mb: Number($("lora-vram-headroom").value),
  };
  $("start").disabled = true; $("stop").disabled = false;
  try {
    const route = diffusers ? "/api/h3/diffusers-lora" : converting ? "/api/h3/adapter-convert" : "/api/h3/prune";
    const data = await api(route, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    state.jobId = data.job_id; attachEvents(data.job_id);
  } catch (err) { if (err && err.queued) return; log(`H3 workflow failed to start: ${err.message}\n`); $("start").disabled = false; $("stop").disabled = true;}
}

async function startLoraMerge() {
  const basePath = state.sourcePath;
  const selected = state.loras.filter((lora) => lora.enabled && lora.path);
  if (!basePath) return log("Select a base checkpoint in the sidebar first.\n");
  if (selected.length === 0) return log("Add and enable at least one LoRA.\n");
  const dryRun = $("mm-dry-run").checked;
  const globalStrength = Number($("lora-global-strength").value);
  if (!Number.isFinite(globalStrength)) return log("Global strength must be finite.\n");
  const unsafe = selected.find((lora) => Math.abs((Number(lora.strength) || 0) * globalStrength) > MAX_EFFECTIVE_LORA_STRENGTH);
  if (unsafe) {
    return log(`${shortPath(unsafe.path)} effective strength is too high. Keep per-LoRA × global strength within ±${MAX_EFFECTIVE_LORA_STRENGTH}.\n`);
  }
  if (!dryRun && !$("model-name").value) return log("Enter a Display Name before writing a merged checkpoint.\n");
  // Options a method does not use are hidden; a stale tick must not reach the server.
  const algorithm = $("lora-merge-algorithm").value;
  if (algorithm === "consensus" && selected.length < 2) return log("Consensus merge requires at least two LoRAs.\n");

  $("start").disabled = true;
  $("stop").disabled = false;
  setStatus(dryRun ? "Starting LoRA dry run" : "Starting LoRA merge");
  log(`\nStarting ${dryRun ? "LoRA dry run" : "LoRA merge"} with ${selected.length} LoRA(s)...\n`);

  try {
    const data = await api("/api/lora/merge", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        base_path: basePath,
        models_dir: state.modelsDir,
        output_name: $("model-name").value,
        loras: selected.map((lora) => ({
          path: lora.path,
          strength: Number(lora.strength) || 0,
          strategy: lora.strategy,
        })),
        strategy: defaultLoraStrategy(),
        architecture: state.architecture,
        global_strength: globalStrength,
        merge_device: $("lora-merge-device").value,
        cuda_device: $("lora-cuda-device").value || "cuda:0",
        vram_headroom_mb: Number($("lora-vram-headroom").value) || 1024,
        merge_algorithm: algorithm,
        adaptive: algorithm === "additive" && $("lora-adaptive").checked,
        dry_run: dryRun,
        strict_matching: $("lora-strict").checked,
        allow_partial_unmatched: $("lora-allow-partial").checked,
        krea2_unchain: ["comfyui", "additive"].includes(algorithm) && state.architecture === "Krea 2" && $("krea2-unchain").checked,
        h3_turbo_complete: algorithm === "additive" && $("h3-turbo-complete").checked && state.architecture === "MiniMax H3",
        moss_turbo_complete: algorithm !== "comfyui" && $("moss-turbo-complete").checked && state.architecture === "MOSS Image",
        protect_token_refiner: $("protect-token-refiner").checked,
        preserve_loader_metadata: $("preserve-loader-metadata").checked,
        watermark: $("watermark").checked,
      }),
    });
    state.jobId = data.job_id;
    attachEvents(data.job_id);
  } catch (err) {
    if (err && err.queued) return;
    log(`LoRA merge failed to start: ${err.message}\n`);
    $("start").disabled = false;
    $("stop").disabled = true;
    setStatus("Error");
  }
}

async function startLoraCompose() {
  const selected = state.loras.filter((lora) => lora.path && lora.enabled !== false);
  if (selected.length < 2) return log("Select at least two LoRA/LoKr adapters.\n");
  const dryRun = $("mm-dry-run").checked;
  if (!dryRun && !$("model-name").value) return log("Enter a Display & Output Name.\n");
  $("start").disabled = true; $("stop").disabled = false;
  try {
    const data = await api("/api/lora/compose", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({
      models_dir: state.modelsDir, output_name: $("model-name").value,
      loras: selected.map((lora) => ({path: lora.path, strength: Number(lora.strength) || 0, strategy: lora.strategy})),
      architecture: state.architecture, global_strength: 1,
      output_adapter: $("compose-output-adapter").value, output_rank: Number($("compose-output-rank").value) || 0,
      frobenius_energy: Number($("compose-energy").value) || 0.99,
      merge_algorithm: $("compose-merge-algorithm").value || "consensus",
      mismatch_mode: $("compose-mismatch").value, merge_device: $("lora-merge-device").value,
      cuda_device: $("lora-cuda-device").value || "cuda:0", vram_headroom_mb: Number($("lora-vram-headroom").value) || 1024,
      dry_run: dryRun,
    })});
    state.jobId = data.job_id; attachEvents(data.job_id);
  } catch (err) { if (err && err.queued) return; log(`LoRA composition failed to start: ${err.message}\n`); $("start").disabled = false; $("stop").disabled = true; }
}

async function startLoraNormalize() {
  if (!state.normLoras.length) return log("Select at least one adapter to normalize.\n");
  const dryRun = $("mm-dry-run").checked;
  const arch = state.architecture === "Not set" ? "" : state.architecture;
  const moss = arch === "MOSS Image";
  const energy = Number($("norm-energy").value) || 0;
  const maxRank = Number($("norm-max-rank").value) || 0;
  const diffEnergy = Number($("norm-diff-energy").value) || 0;
  if ((energy && (energy < 0.5 || energy > 1)) || (diffEnergy && (diffEnergy < 0.5 || diffEnergy > 1))) return log("SVD energy targets must be 0 (off) or between 0.5 and 1.\n");
  const body = {
    input_paths: state.normLoras.map((entry) => entry.path),
    output_dir: "",
    dry_run: dryRun,
  };
  let route;
  if (moss) {
    route = "/api/moss/convert-lora";
    Object.assign(body, {svd_energy: energy, svd_max_rank: maxRank, keep_text_part: Boolean($("norm-keep-text").checked)});
  } else {
    route = "/api/lora/normalize";
    Object.assign(body, {architecture: arch, diff_to_lora_energy: diffEnergy, lokr_to_lora_energy: energy});
  }
  $("start").disabled = true; $("stop").disabled = false;
  try {
    const data = await api(route, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    state.jobId = data.job_id; attachEvents(data.job_id);
  } catch (err) { if (err && err.queued) return; log(`LoRA normalize failed to start: ${err.message}\n`); $("start").disabled = false; $("stop").disabled = true; }
}

async function startLoraExtract() {
  const recipe = $("extract-mode").value;
  if (recipe !== "generic" && state.architecture !== "MiniMax H3") return log("MiniMax H3 extraction recipes require the MiniMax H3 architecture.\n");
  if (!state.sourcePath || !state.extractMergedPath) return log("Select the base and modified checkpoints.\n");
  if (recipe === "h3_pruned" && !state.extractPrunedPath) return log("Select the target pruned checkpoint for the MiniMax H3 pruned recipe.\n");
  const limitBlocks = $("extract-block-filter").checked;
  if (limitBlocks && state.extractScannedPath !== state.sourcePath) return log("Wait for base block scan before extracting.\n");
  if (limitBlocks && !state.extractSelectedBlocks.size) return log("Select at least one block to extract.\n");
  $("start").disabled = true; $("stop").disabled = false;
  try {
    const data = await api("/api/lora/extract", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({
      base_path: state.sourcePath, merged_path: state.extractMergedPath, pruned_target_path: state.extractPrunedPath,
      output_path: state.extractOutputPath && state.extractOutputName === $("model-name").value ? state.extractOutputPath : "",
      models_dir: state.modelsDir, output_name: $("model-name").value, architecture: state.architecture, recipe: recipe,
      frobenius_energy: Number($("extract-energy").value), min_rank: Number($("extract-min-rank").value),
      max_rank: Number($("extract-max-rank").value), dry_run: $("mm-dry-run").checked,
      ...(limitBlocks ? {selected_blocks: [...state.extractSelectedBlocks]} : {}),
    })});
    state.jobId = data.job_id; attachEvents(data.job_id);
  } catch (err) { if (err && err.queued) return; log(`LoRA extract failed to start: ${err.message}\n`); $("start").disabled = false; $("stop").disabled = true; }
}

async function startJob() {
  if (!state.sourcePath) return log("Select a source checkpoint first.\n");
  if (!$("model-name").value) return log("Enter a display name.\n");
  if (state.formats.size === 0) return log("Choose at least one target format.\n");

  $("start").disabled = true;
  $("stop").disabled = false;
  setStatus("Starting");
  log("\nStarting quantization job...\n");

  try {
    const data = await api("/api/quantize", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        models_dir: state.modelsDir,
        source_path: state.sourcePath,
        model_name: $("model-name").value,
        formats: [...state.formats],
        architecture: $("architecture").value,
        strategy: state.strategy,
        h3_quant_policy: state.architecture === "MiniMax H3" ? $("h3-quant-policy").value : "preserve_structural",
        verbose_level: $("quant-verbose")?.value || "",
        optimizer: "prodigy",
        low_vram: $("low-vram").checked,
        full_checkpoint: $("full-checkpoint").checked,
        preserve_loader_metadata: $("preserve-loader-metadata").checked,
        watermark: $("watermark").checked,
      }),
    });
    state.jobId = data.job_id;
    attachEvents(data.job_id);
  } catch (err) {
    if (err && err.queued) return;
    log(`Start failed: ${err.message}\n`);
    $("start").disabled = false;
    $("stop").disabled = true;
    setStatus("Error");
  }
}

function attachEvents(id) {
  saveActiveJob(); // persist jobId so reloads can reconnect to running jobs.
  if (state.events) state.events.close();
  clearProgressLine(); // stale line from a finished job must not linger.
  state.events = new EventSource(`/api/jobs/${id}/events`);
  let doneHandled = false;
  let batch = null; // structured item events from batch engines (normalize/moss convert)

  function markDone() {
    if (doneHandled) return;
    doneHandled = true;
    clearPersistedJob(id);
    stopPolling();
  }

  state.events.onmessage = (msg) => {
    const ev = JSON.parse(msg.data);
    if (ev.type === "item_start") {
      batch = batch || {items: [], segments: {}, index: -1, job: id};
      batch.index = ev.data.index;
      batch.items[ev.data.index] = {name: ev.data.name, status: "running"};
      batch.segments[ev.data.index] = [];
      log(`\n\u2501\u2501 Item ${ev.data.index + 1}/${ev.data.total}: ${ev.data.name} \u2501\u2501\n`);
    } else if (ev.type === "item_done") {
      const item = batch && batch.items[ev.data.index];
      if (item) {
        item.status = "done";
        const wrote = (batch.segments[ev.data.index].join("").match(/Wrote [^\n]*?: (\/\S+)/) || [])[1];
        if (wrote) item.output = wrote;
      }
      log(`\u2501\u2501 ${ev.data.name}: done \u2501\u2501\n`);
    } else if (ev.type === "item_error") {
      const item = batch && batch.items[ev.data.index];
      if (item) { item.status = "failed"; item.error = ev.data.error; }
      log(`\u2501\u2501 ${ev.data.name}: FAILED \u2014 ${ev.data.error} \u2501\u2501\n`);
    } else if (ev.type === "batch_done") {
      log(`\u2501\u2501 Batch complete: ${ev.data.done}/${ev.data.total} succeeded \u2501\u2501\n`);
      if (batch) { state.normBatch = batch; renderNormResults(); }
    } else if (ev.type === "progress") {
      // Self-updating single line inside the console window. Deliberately NOT
      // appended to the scrollback and NOT written to the topbar status line.
      showProgressLine(ev.text);
    } else {
      if (batch && batch.index >= 0 && ev.type === "log" && batch.segments[batch.index]) batch.segments[batch.index].push(ev.text);
      if (ev.text) log(ev.text);
      if (ev.status) setStatus(ev.status);
    }
    if (ev.type === "done" || ev.type === "error") {
      markDone();
      clearProgressLine(); // progress is over; keep the final log lines only.
      if (ev.type === "error" && ev.text) log(`Error: ${ev.text}\n`);
      $("start").disabled = false;
      $("stop").disabled = true;
      $("update-app").disabled = false;
      state.events.close();
      if (ev.status === "restarting") {
        setTimeout(() => window.location.reload(), 1800);
      }
    }
  };
  // Do NOT close on error — let the browser's built-in auto-reconnect handle it.
  // Visibilitychange + tryReconnectEvents() provides an extra push when tab comes back.
  state.events.onerror = () => {
    log("Log stream disconnected (will retry automatically).\n");
  };

  // Periodic poll to catch completion if SSE drops while page is open but idle.
  let pollIntervalId = setInterval(() => doJobStatusCheck(id), POLL_INTERVAL_MS);
  const origClose = state.events.close.bind(state.events);
  state.events.close = () => {
    clearInterval(pollIntervalId);
    markDone();
    origClose();
  };
}

function tryReconnectEvents() {
  // If there's no active event stream but we still have a job ID, reconnect.
  if (state.jobId && (!state.events || state.events.readyState === EventSource.CLOSED)) {
    log("Tab visible again — reconnecting to log stream...\n");
    attachEvents(state.jobId);
  }
}

async function stopJob() {
  if (!state.jobId && state.queueRunning) {
    await api("/api/queue/stop", {method: "POST"});
    setStatus("Stopping queue");
    pollQueue();
    return;
  }
  if (!state.jobId) return;
  await api(`/api/jobs/${state.jobId}/stop`, {method: "POST"});
  setStatus("Stopping");
}

async function updateApp() {
  if (!confirm("Run dependency update, rebuild the Go app, and restart DaSiWa?")) return;
  $("update-app").disabled = true;
  $("start").disabled = true;
  $("stop").disabled = false;
  setStatus("Updating");
  log("\nStarting app update...\n");

  try {
    const data = await api("/api/update", {method: "POST"});
    state.jobId = data.job_id;
    attachEvents(data.job_id);
  } catch (err) {
    log(`Update failed to start: ${err.message}\n`);
    $("update-app").disabled = false;
    $("start").disabled = false;
    $("stop").disabled = true;
    setStatus("Error");
  }
}

async function cleanMemory() {
  const btn = $("clean-memory");
  btn.disabled = true;
  setStatus("Cleaning memory");
  log("\nCleaning RAM / VRAM caches...\n");

  try {
    const data = await api("/api/memory/clean", {method: "POST"});
    log(`\n${data.text}\n`);
    await refreshSystem();
    setStatus("Idle");
  } catch (err) {
    log(`Memory cleanup failed: ${err.message}\n`);
    setStatus("Error");
  } finally {
    btn.disabled = false;
  }
}

async function runTool(kind) {
  if (!state.sourcePath) return log("Select a source checkpoint first.\n");
  const url = kind === "scan" ? "/api/tools/scan" : "/api/tools/audit";
  const payload = kind === "scan"
    ? {path: state.sourcePath}
    : {path: state.sourcePath, architecture: $("architecture").value};
  try {
    const data = await api(url, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    log(`\n${data.text}\n`);
  } catch (err) {
    log(`${kind} failed: ${err.message}\n`);
  }
}

async function readMetadata() {
  if (!state.sourcePath) return log("Select a source checkpoint first.\n");
  try {
    const data = await api("/api/metadata/read", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({path: state.sourcePath}),
    });
    log(`\n${data.text}\n`);
  } catch (err) {
    log(`Read metadata failed: ${err.message}\n`);
  }
}

async function injectMetadata() {
  if (!state.sourcePath) return log("Select a source checkpoint first.\n");
  try {
    JSON.parse($("metadata").value);
  } catch (err) {
    return log(`Metadata JSON is invalid: ${err.message}\n`);
  }

  try {
    const data = await api("/api/metadata/inject", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        path: state.sourcePath,
        metadata: $("metadata").value,
      }),
    });
    log(`\n${data.ok ? "Metadata injected" : "Metadata injection failed"}: ${data.text}\n`);
  } catch (err) {
    log(`Inject metadata failed: ${err.message}\n`);
  }
}

async function refreshSystem() {
  try {
    const s = await api("/api/system");
    const cpuPct = clampPercent(s.cpu_percent || 0);
    const ramPct = s.ram_total_gb ? clampPercent((s.ram_used_gb / s.ram_total_gb) * 100) : 0;
    const gpuPct = clampPercent(s.gpu_percent || parseFirstPercent(s.gpu));
    const vramPct = clampPercent(s.vram_percent || parseVramPercent(s.vram));

    $("cpu").textContent = `${Math.round(cpuPct)}%`;
    $("ram").textContent = `${Math.round(ramPct)}% ${s.ram_used_gb.toFixed(1)}/${s.ram_total_gb.toFixed(1)}GB`;
    $("gpu").textContent = s.gpu && s.gpu !== "Idle" ? `${Math.round(gpuPct)}% ${s.gpu}` : "Idle";
    $("vram").textContent = vramPct > 0 ? `${Math.round(vramPct)}% ${s.vram}` : s.vram;

    setBar("cpu-bar", cpuPct);
    setBar("ram-bar", ramPct);
    setBar("gpu-bar", gpuPct);
    setBar("vram-bar", vramPct);
  } catch {
    $("cpu").textContent = "--";
  }
}

async function refreshWatermarkStatus() {
  const hint = $("watermark-hint");
  const box = $("watermark");
  if (!hint || !box) return;
  let status;
  try {
    status = await api("/api/watermark");
  } catch {
    return;
  }
  const enabled = box.checked;
  // enabled-but-inert: box checked but no key -> pulse the label red.
  const danger = enabled && !status.available;
  const line = box.closest(".checkline");
  if (line) line.classList.toggle("danger", danger);
  let text, warn = false;
  if (!enabled) {
    text = "Watermarking off for this run — outputs will NOT carry a modelspec.watermark token.";
  } else if (status.available) {
    text = `Watermark key available (${status.source}); outputs will carry modelspec.watermark.`;
  } else {
    warn = true;
    text = "No watermark key configured — outputs will NOT carry modelspec.watermark. " +
      "Set DASIWA_WATERMARK_PASSPHRASE (or run `go_bridge.py watermark-key`) to enable provenance.";
  }
  hint.textContent = text;
  hint.classList.toggle("warn", warn);
  hint.classList.remove("hidden");
}

function clampPercent(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.max(0, Math.min(100, n));
}

function setBar(id, percent) {
  $(id).style.width = `${clampPercent(percent)}%`;
}

function parseFirstPercent(text) {
  const match = String(text || "").match(/(\d+(?:\.\d+)?)%/);
  return match ? clampPercent(Number(match[1])) : 0;
}

function parseVramPercent(text) {
  const match = String(text || "").match(/(\d+(?:\.\d+)?)\/(\d+(?:\.\d+)?)GB/);
  if (!match) return parseFirstPercent(text);
  const used = Number(match[1]);
  const total = Number(match[2]);
  return total > 0 ? clampPercent((used / total) * 100) : 0;
}

function loadRecipe() {
  const input = document.createElement("input");
  input.type = "file";
  input.accept = ".txt";
  var picker = input; // keep ref for cleanup in error path.
  input.addEventListener("change", async (ev) => {
    const file = ev.target.files[0];
    if (!file) return;
    try {
      const text = await file.text();
      await parseRecipeAndApply(text, file.name);
    } catch (err) {
      log("Load recipe failed: " + err.message + "\n");
    } finally {
      picker.remove();
    }
  });
  document.body.appendChild(input);
  input.click();
}

async function resolveRecipeModelPath(name, kind) {
  var trimmed = String(name || "").trim();
  if (!trimmed) return "";
  if (trimmed.startsWith("/")) return trimmed;

  try {
    var data = await api(`/api/search?path=${encodeURIComponent(state.modelsDir)}&q=${encodeURIComponent(trimmed)}`);
    var exact = (data.items || []).filter((item) => item.name === trimmed);
    if (exact.length === 1) return exact[0].path;
    if (exact.length > 1) {
      log(`Recipe ${kind} "${trimmed}" matched multiple files; using ${exact[0].path}\n`);
      return exact[0].path;
    }
    log(`Recipe ${kind} "${trimmed}" was not found under ${state.modelsDir}; keeping filename only.\n`);
  } catch (err) {
    log(`Recipe ${kind} lookup failed for "${trimmed}": ${err.message}\n`);
  }
  return trimmed;
}

async function parseRecipeAndApply(recipeText, fileName) {
  if (recipeText.startsWith("DaSiWa Quantization Recipe") && /^Format:\s*W6A8 \(w6a8_int8\)\s*$/m.test(recipeText)) {
    const read = (label) => recipeText.split("\n").find((line) => line.startsWith(label + ":"))?.slice(label.length + 1).trim() || "";
    const source = read("Source path");
    if (!source || read("Architecture") !== "MiniMax H3" || read("Strategy") !== "Simple") throw new Error("Invalid W6A8 recipe");
    await selectSource(await resolveRecipeModelPath(source, "source checkpoint"));
    state.architecture = "MiniMax H3";
    $("architecture").value = state.architecture;
    state.formats = new Set(["W6A8"]);
    state.strategy = "Simple";
    $("quant-strategy").value = "Simple";
    $("model-name").value = read("Model name");
    $("full-checkpoint").checked = read("Full checkpoint") === "yes";
    const output = read("Output path");
    state.outputDir = output.slice(0, output.lastIndexOf("/"));
    $("preserve-loader-metadata").checked = read("Preserve loader metadata") !== "no";
    updateArchDependentUI();
    setWorkflowMode("quantize");
    saveSettings();
    log(`Loaded W6A8 recipe "${fileName}"; existing outputs will not be overwritten.\n`);
    return;
  }
  if (recipeText.includes("DaSiWa Quant Station LoRA Extract Recipe")) {
    const read = (label) => {
      const line = recipeText.split("\n").find((line) => line.startsWith(label + ":"));
      return line ? line.slice(label.length + 1).trim() : "";
    };
    const recipe = read("Recipe") || (read("Output mode") === "pruned" ? "h3_pruned" : "h3_full");
    if (!["generic", "h3_full", "h3_pruned"].includes(recipe)) throw new Error("Invalid extraction recipe");
    const base = read("Base checkpoint"), modified = read("Modified checkpoint");
    if (!base || !modified) throw new Error("Extraction recipe requires base and modified checkpoints");
    await selectSource(await resolveRecipeModelPath(base, "base checkpoint"));
    state.architecture = read("Architecture") || state.architecture;
    $("architecture").value = state.architecture;
    state.extractMergedPath = await resolveRecipeModelPath(modified, "modified checkpoint");
    const target = read("Pruned target");
    state.extractPrunedPath = target && target !== "none" ? await resolveRecipeModelPath(target, "pruned target") : "";
    setPathLabel("extract-merged-label", state.extractMergedPath);
    setPathLabel("extract-pruned-label", state.extractPrunedPath);
    $("extract-mode").value = recipe;
    $("extract-energy").value = read("Frobenius energy") || "0.99";
    $("extract-min-rank").value = read("Minimum rank") || "1";
    $("extract-max-rank").value = read("Maximum rank") || "0";
    const selected = read("Selected blocks");
    const filterEnabled = read("Block filter enabled");
    $("extract-block-filter").checked = filterEnabled ? filterEnabled === "yes" : !!selected && selected !== "all tensors";
    const blocks = selected.startsWith("[") ? JSON.parse(selected) : selected === "all tensors" || !selected ? [] : selected.split(",").map((s) => s.trim()).filter(Boolean);
    if (!Array.isArray(blocks) || !blocks.every((s) => typeof s === "string")) throw new Error("Invalid extraction block selection");
    state.extractSelectedBlocks = new Set(blocks);
    state.extractSelectionSaved = $("extract-block-filter").checked;
    const output = read("Output");
    state.extractOutputPath = output;
    if (output) $("model-name").value = output.split("/").pop().replace(/\.safetensors$/i, "");
    state.extractOutputName = $("model-name").value;
    $("mm-dry-run").checked = read("Dry run first") ? read("Dry run first") === "yes" : true;
    updateArchDependentUI();
    setWorkflowMode("extract");
    updateExtractRecipeVisibility();
    updateExtractBlockVisibility();
    await scanExtractBlocks();
    saveSettings();
    log(`Loaded extraction recipe "${fileName}"; saved destination restored.\n`);
    return;
  }
  if (recipeText.startsWith("DaSiWa H3 Diffusers LoRA Conversion Recipe")) {
    const s = JSON.parse(recipeText.slice(recipeText.indexOf("{"))).settings;
    if (!s || typeof s.adapter_path !== "string") throw new Error("Invalid H3 Diffusers LoRA recipe settings");
    state.architecture = "MiniMax H3"; $("architecture").value = state.architecture;
    state.h3AdapterPath = s.adapter_path;
    state.h3TargetPath = s.checkpoint_path || "";
    state.h3CurvePath = s.curve_path || "";
    ["target", "adapter", "curve"].forEach((role) => setPathLabel(`h3-${role}-label`, state[{target:"h3TargetPath",adapter:"h3AdapterPath",curve:"h3CurvePath"}[role]], "Pick…"));
    $("h3-representation").value = s.representation === "svd" ? "svd" : "exact";
    $("h3-energy").value = s.energy ?? 0.999;
    $("h3-max-rank").value = s.max_rank ?? 0;
    $("mm-dry-run").checked = true;
    $("model-name").value = String(s.output_path || "").split("/").pop().replace(/\.safetensors$/i, "");
    state.h3OutputPath = s.output_path || "";
    state.h3OutputName = $("model-name").value;
    state.outputDir = state.h3OutputPath.slice(0, state.h3OutputPath.lastIndexOf("/"));
    setWorkflowMode("h3-diffusers-lora");
    saveSettings();
    log(`Loaded H3 Diffusers LoRA recipe "${fileName}"; dry run is on and existing artifacts will not be overwritten.\n`);
    return;
  }
  if (recipeText.startsWith("DaSiWa H3 Prune Recipe") || recipeText.startsWith("DaSiWa H3 Adapter Conversion Recipe")) {
    const data = JSON.parse(recipeText.slice(recipeText.indexOf("{")));
    const s = data.settings;
    if (!s || typeof s.base_path !== "string") throw new Error("Invalid H3 recipe settings");
    state.architecture = "MiniMax H3"; $("architecture").value = state.architecture;
    await selectSource(s.base_path);
    state.h3ReferencePath = s.reference_path || "";
    state.h3TargetPath = s.pruned_target_path || "";
    state.h3AdapterPath = s.adapter_path || "";
    ["reference", "target", "adapter", "curve"].forEach((role) => setPathLabel(`h3-${role}-label`, state[{reference:"h3ReferencePath",target:"h3TargetPath",adapter:"h3AdapterPath",curve:"h3CurvePath"}[role]], "Pick…"));
    $("h3-fold-mode").value = s.fold_mode || "reference";
    $("lora-merge-device").value = s.merge_device || "auto";
    $("lora-cuda-device").value = s.cuda_device ?? "cuda:0";
    $("lora-vram-headroom").value = s.vram_headroom_mb ?? 1024;
    $("mm-dry-run").checked = s.dry_run ?? true;
    $("model-name").value = (s.output_name || String(s.output_path || "").split("/").pop()).replace(/\.safetensors$/i, "");
    state.h3OutputPath = s.output_path || "";
    state.h3OutputName = $("model-name").value;
    state.outputDir = s.output_dir || state.h3OutputPath.slice(0, state.h3OutputPath.lastIndexOf("/")) || "";
    setWorkflowMode(recipeText.startsWith("DaSiWa H3 Prune Recipe") ? "h3-prune" : "h3-adapter-convert");
    saveSettings();
    log(`Loaded H3 recipe "${fileName}"; saved destination restored (existing artifacts will not be overwritten).\n`);
    return;
  }
  // Old recipes name a weighting; a different one cannot be reproduced any more.
  const warnRemovedPreset = (method, preset) => {
    if (method === "consensus" && preset && preset !== "balanced") log(`This recipe used the removed Consensus preset "${preset}". Consensus now always uses Balanced, so the result will differ.\n`);
  };
  const recipeMethod = (method) => {
    if (method !== "graviton") return method;
    log("This recipe used GRAVITON, which was removed for LoRAs. Additive gives the same result for normal LoRAs and is selected instead.\n");
    return "additive";
  };
  var lines = recipeText.split("\n");
  const preserveMatch = recipeText.match(/^Preserve loader metadata:\s*(yes|no)\s*$/m);
  $("preserve-loader-metadata").checked = !preserveMatch || preserveMatch[1] === "yes";

  if (recipeText.includes("DaSiWa LoRA Compose Recipe")) {
    const read = (label) => {
      const escaped = label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const match = recipeText.match(new RegExp("^" + escaped + ":\\s*(.*)$", "m"));
      return match ? match[1].trim() : "";
    };
    const architecture = read("Architecture");
    if (architecture) { state.architecture = architecture; $("architecture").value = architecture; }
    $("compose-merge-algorithm").value = recipeMethod(read("Merge algorithm")) || "consensus";
    warnRemovedPreset($("compose-merge-algorithm").value, read("Consensus preset"));
    $("compose-output-adapter").value = read("Output adapter") || "auto";
    $("compose-output-rank").value = read("Output rank") || "0";
    $("compose-energy").value = read("Frobenius energy") || "0.99";
    const output = read("Output");
    if (output) $("model-name").value = output.replace(/\.safetensors$/i, "");
    state.loras = [];
    const entry = /^\s*\d+\.\s+(.+)\n\s*Strength:\s*(.+)$/gm;
    let match;
    while ((match = entry.exec(recipeText)) !== null) {
      const resolved = await resolveRecipeModelPath(match[1].trim(), "adapter");
      const strength = Number(match[2]);
      state.loras.push({path: resolved, strength: Number.isFinite(strength) ? strength : 1, strategy: defaultLoraStrategy(), enabled: true});
    }
    const gravitonSettings = read("GRAVITON settings"); // old recipes only
    if (gravitonSettings) {
      const saved = JSON.parse(gravitonSettings);
      $("lora-global-strength").value = saved.global_strength ?? 1;
      $("lora-merge-device").value = saved.merge_device || "auto";
      $("lora-cuda-device").value = saved.cuda_device || "cuda:0";
      $("lora-vram-headroom").value = saved.vram_headroom_mb ?? 1024;
      $("compose-mismatch").value = saved.mismatch_mode || "error";
      state.loras.forEach((item, i) => {
        item.strategy = saved.loras?.[i]?.strategy || defaultLoraStrategy();
        // Composition UI has no global control; restore equivalent effective strengths.
        item.strength *= saved.global_strength ?? 1;
      });
    }
    setWorkflowMode("compose");
    renderLoras();
    saveSettings();
    log(`Loaded composition recipe "${fileName}": ${state.loras.length} adapter(s), arch=${state.architecture}\n`);
    return;
  }

  // Helper: read a "Key: value" line by searching for the label.
  var i = 0;
  function field(label) {
    var escaped = label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    for (var headerLine = headerStart + 1; headerLine < lines.length; headerLine++) {
      if (lines[headerLine].trim() === "LoRAs") break;
      var m = lines[headerLine].match(new RegExp("^\\s*" + escaped + "[: ]+(.*)"));
      if (m) return m[1].trim();
    }
    return "";
  }

  // Scan for the recipe header block.
  var headerStart = -1;
  for (var j = 0; j < lines.length; j++) {
    if (~lines[j].indexOf("DaSiWa LoRA Merge Recipe")) { headerStart = j; break; }
  }

  if (headerStart >= 0) {
    i = headerStart + 1;
    var outputName        = field("Output");
    var baseCheckpoint    = field("Base checkpoint");
    var architecture      = field("Architecture");
    var defaultStrategy   = field("Default strategy") || "Balanced";
    var globalStrengthStr = field("Global strength");
    var adaptive          = field("Adaptive scaling") === "yes";
    var dryRun            = field("Dry run first") === "yes";
    var strictMatch       = field("Strict matching") === "yes";
    var krea2Unchain      = field("Krea2 unchain") === "yes";
    var protectTokenRefiner = field("Protect Token Refiner") === "yes";

    // Move to the LoRA section before parsing entries. Header field scanning
    // intentionally stops before the separator, so skip section labels/blanks.
    while (i < lines.length && lines[i].indexOf("LoRAs") < 0) i++;
    if (i < lines.length) i++;
    while (i < lines.length && (!lines[i].trim() || lines[i].indexOf("-".repeat(8)) >= 0)) i++;

    // Parse LoRAs (each starts with a number and filename).
    state.loras = [];
    while (i < lines.length) {
      var mLine = lines[i];
      if (!mLine || !mLine.trim()) { i++; continue; }
      if (mLine.indexOf("-".repeat(8)) >= 0) break;
      var loraMatch = mLine.match(/^\s*(\d+)\.\s+(.+)/);
      if (loraMatch) {
        i++; // skip the "1. filename" line
        var name = loraMatch[2].trim();
        var strength = 0.65;
        var strategy = defaultStrategy;

        while (i < lines.length) {
          var sM = lines[i].match(/^\s*Strength:\s+(.*)/);
          if (sM) {
            i++;
            var parsedStrength = parseFloat(sM[1]);
            strength = isNaN(parsedStrength) ? 0.65 : parsedStrength;
            continue;
          }
          var stM = lines[i].match(/^\s*Strategy:\s+(.*)/);
          if (stM) { i++; strategy = stM[1] || defaultStrategy; continue; }
          break;
        }

        state.loras.push({ path: name, strength: strength, strategy: strategy, enabled: true });
      } else {
        i++;
      }
    }

    // Apply to UI.
    if (architecture) {
      var archSel = $("architecture");
      for (var k = 0; k < archSel.options.length; k++) {
        var opt = archSel.options[k];
        if (opt.value === architecture) { state.architecture = opt.value; archSel.value = opt.value; break; }
      }
    }

    if (baseCheckpoint) {
      var resolvedBase = await resolveRecipeModelPath(baseCheckpoint, "base checkpoint");
      await selectSource(resolvedBase);
    }

    if (outputName) {
      $("model-name").value = outputName.replace(/\.(safetensors|gguf|ckpt|pt|bin)$/i, "");
    }

    for (var r = 0; r < state.loras.length; r++) {
      state.loras[r].path = await resolveRecipeModelPath(state.loras[r].path, "LoRA");
    }

    var globalStrVal = Number(globalStrengthStr);
    if (!isNaN(globalStrVal)) $("lora-global-strength").value = globalStrVal;
    $("lora-adaptive").checked = adaptive;
    $("mm-dry-run").checked = dryRun;
    $("lora-strict").checked = strictMatch;
    $("lora-allow-partial").checked = field("Allow partial LoRA matches") === "yes";
    $("lora-merge-algorithm").value = recipeMethod(field("Merge algorithm")) || "additive";
    warnRemovedPreset($("lora-merge-algorithm").value, field("Consensus preset"));
    $("protect-token-refiner").checked = protectTokenRefiner;
    $("h3-turbo-complete").checked = field("H3 Turbo complete") === "yes";
    $("moss-turbo-complete").checked = field("MOSS Turbo complete") === "yes";

    $("krea2-unchain").checked = krea2Unchain;
    updateArchDependentUI();

    renderLoras();
    saveSettings();
    log("Loaded recipe \"" + fileName + "\": " + (state.sourcePath ? "base=" + shortPath(state.sourcePath) + ", " : "") + state.loras.length + " LoRA(s), arch=" + state.architecture + ", strength=" + globalStrVal + "\n");
  } else {
    log("Not a DaSiWa LoRA Merge Recipe file.\n");
    return;
  }
}


init().catch(function(err) { log("Initialization failed: " + err.message + "\n"); });
