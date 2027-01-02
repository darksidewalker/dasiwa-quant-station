(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.QuantStationUI = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const STRATEGIES = ["Optimizer-driven", "Simple"];
  const EMPTY_PICKER_DIRECTORIES = Object.freeze({
    source: "",
    lora: "",
    "model-overlay": "",
    "extract-modified": "",
    "extract-pruned": "",
  });
  const WORKFLOW_CONTROLS = Object.freeze({
    quantize: ["source", "architecture", "output-name", "full-checkpoint", "quant-strategy", "low-vram", "watermark", "preserve-metadata"],
    lora: ["source", "architecture", "output-name", "full-checkpoint", "dry-run", "watermark", "preserve-metadata"],
    compose: ["architecture", "output-name", "dry-run"],
    extract: ["source", "architecture", "output-name", "full-checkpoint", "dry-run"],
    "h3-prune": ["source", "architecture", "output-name", "dry-run"],
    "h3-adapter-convert": ["source", "architecture", "output-name", "dry-run"],
    "h3-diffusers-lora": ["architecture", "output-name", "dry-run"],
    normalize: ["architecture", "dry-run"],
    model: ["source", "architecture", "output-name", "full-checkpoint", "dry-run", "watermark", "preserve-metadata"],
  });

  // Mirrors derived_name() in core/output_naming.py (queue labels only).
  function derivedStem(path, tag) {
    const stem = String(path || "").split("/").pop().replace(/\.safetensors$/i, "");
    const sep = stem.split("_").length > stem.split("-").length ? "_" : "-";
    return `${stem}${sep}${tag}`;
  }

  function allowedStrategies(formats, capabilities) {
    if (!formats.length) return STRATEGIES.slice();
    return STRATEGIES.filter((strategy) => formats.every((format) =>
      (capabilities[format]?.strategies || []).includes(strategy)));
  }

  function formatAllowed(format, architecture, capabilities) {
    const rule = capabilities[format];
    if (!rule) return false;
    return !rule.architectures?.length || rule.architectures.includes(architecture);
  }

  function normalizeQuantSelection(selection, capabilities) {
    const formats = selection.formats.filter((format) =>
      formatAllowed(format, selection.architecture, capabilities));
    const strategies = allowedStrategies(formats, capabilities);
    return {
      formats,
      strategy: strategies.includes(selection.strategy) ? selection.strategy : strategies[0],
    };
  }

  function sortBrowserItems(items, key, direction) {
    const sign = direction === "desc" ? -1 : 1;
    return items.slice().sort((a, b) => {
      if (a.is_dir !== b.is_dir) return a.is_dir ? -1 : 1;
      if (key === "size") return sign * ((a.size || 0) - (b.size || 0));
      if (key === "date") return sign * (dateValue(a.modified_at) - dateValue(b.modified_at));
      return sign * a.name.localeCompare(b.name, undefined, {sensitivity: "base", numeric: true});
    });
  }

  function dateValue(value) {
    const parsed = Date.parse(value || "");
    return Number.isFinite(parsed) ? parsed : 0;
  }

  function directoryForMode(directories, mode, fallback) {
    return directories[mode] || fallback;
  }

  function rememberDirectory(directories, mode, path) {
    return {...directories, [mode]: path};
  }

  function decodeStoredSettings(raw) {
    if (!raw) return null;
    try {
      const value = typeof raw === "string" ? JSON.parse(raw) : raw;
      return value && typeof value === "object" ? value : null;
    } catch (_) {
      return null;
    }
  }

  function migrateSettings(settings) {
    const source = settings || {};
    if (source.schema === 2) {
      return {
        ...source,
        pickerDirectories: {...EMPTY_PICKER_DIRECTORIES, ...(source.pickerDirectories || {})},
      };
    }
    return {
      ...source,
      schema: 2,
      pickerDirectories: {
        ...EMPTY_PICKER_DIRECTORIES,
        source: source.lastFileDir || "",
        lora: source.lastLoraDir || "",
        "model-overlay": source.lastOverlayDir || "",
      },
    };
  }

  function applicableControls(mode) {
    return new Set(WORKFLOW_CONTROLS[mode] || []);
  }

  function formatBytes(size, isDirectory) {
    if (isDirectory) return "—";
    const bytes = Number(size) || 0;
    if (bytes < 1024) return `${bytes} B`;
    const units = ["KiB", "MiB", "GiB", "TiB"];
    let value = bytes / 1024;
    let unit = units[0];
    for (let index = 1; value >= 1024 && index < units.length; index += 1) {
      value /= 1024;
      unit = units[index];
    }
    const digits = value >= 10 ? 0 : 1;
    return `${value.toFixed(digits)} ${unit}`;
  }

  function formatDate(value) {
    const parsed = Date.parse(value || "");
    if (!Number.isFinite(parsed)) return "—";
    return new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeStyle: "short"}).format(parsed);
  }

  // Strength figures are measured on real Krea 2 and H3 LoRAs, see doc/lora-merge-strategies.md.
  const CONSENSUS_NOTE = "Averages the LoRAs instead of adding them, so each one gets weaker: about 60% strength with two LoRAs, about 35% with four. Meant for several versions of the same LoRA, not for combining different ones.";
  const MERGE_METHOD_NOTES = {
    lora: {
      comfyui: "Recommended. Same result as loading these LoRAs one after another in ComfyUI: every layer a LoRA contains is applied, at the strength you set.",
      additive: "Adds the LoRAs at the strength you set, but skips protected layers (timestep, input/output, norms). Differs from ComfyUI when a LoRA trains those layers, as many turbo LoRAs do.",
      consensus: CONSENSUS_NOTE,
    },
    compose: {
      comfyui: "Recommended. Writes one LoRA that does the same as loading all of them at these strengths; load it at strength 1. Nothing is compressed, so the ranks and file sizes add up.",
      additive: "Adds the LoRAs, then compresses the sum. Smaller file, slightly different result; the log reports the error. Max rank 0 keeps the largest input rank.",
      consensus: CONSENSUS_NOTE,
    },
  };

  const LAYER_LABELS = {
    All: "All layers", Balanced: "All layers", Attention: "Attention only", "Feed-forward": "Feed-forward only",
    Style: "Attention only", Content: "Feed-forward only", Video: "Video only", Audio: "Audio only",
  };

  function layerLabel(architecture, strategy) {
    if (strategy === "Motion") return "Attention only";
    if (strategy === "Visuals") return architecture === "MiniMax H3" ? "Main blocks, no token refiner" : "Feed-forward only";
    return LAYER_LABELS[strategy] || strategy;
  }

  // One explanation per method, or what currently breaks ComfyUI parity.
  function mergeMethodNote(mode, method, {loras = [], protectRefiner = false, unchain = false} = {}) {
    const text = MERGE_METHOD_NOTES[mode]?.[method] || "";
    if (method !== "comfyui") return {text, warn: method === "consensus"};
    const reasons = [];
    if (loras.some((lora) => !["All", "Balanced"].includes(lora.strategy || "All"))) reasons.push("a LoRA is limited to some layers");
    if (protectRefiner) reasons.push("Protect Token Refiner is on");
    if (unchain) reasons.push("Unchain is on");
    return reasons.length ? {text: `Not the same as plain ComfyUI loading right now: ${reasons.join(", ")}.`, warn: true} : {text, warn: false};
  }

  return {
    EMPTY_PICKER_DIRECTORIES,
    STRATEGIES,
    WORKFLOW_CONTROLS,
    allowedStrategies,
    applicableControls,
    decodeStoredSettings,
    derivedStem,
    directoryForMode,
    formatAllowed,
    formatBytes,
    formatDate,
    layerLabel,
    mergeMethodNote,
    migrateSettings,
    normalizeQuantSelection,
    rememberDirectory,
    sortBrowserItems,
  };
});
