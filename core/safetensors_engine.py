# core/safetensors_engine.py
import os, subprocess, sys, datetime
from core.metadata_manager import inject_metadata, merge_custom_metadata, read_source_metadata
from core.layer_config_builder import write_layer_config
from core.output_naming import FORMAT_TAGS, quant_stem, recipe_path as recipe_path_for
from utils.arch_detector import verify_architecture_match
from config import ROOT_DIR
from utils.file_ops import save_log

FILTERS_DIR = os.path.join(ROOT_DIR, "filters")


def write_quant_recipe(output_path, source_path, model_name, architecture, fmt,
                       strategy, optimizer_choice, low_vram, actcal,
                       is_full_checkpoint, layer_config_path, command,
                       metadata_injected, metadata_message, preserve_loader_metadata=True):
    """Write a human-readable quantization recipe next to a quant output."""
    recipe_path = recipe_path_for(output_path)
    # A BF16 GGUF next to the BF16 safetensors it came from shares its stem;
    # never replace that checkpoint's own recipe.
    if (not output_path.endswith(".safetensors")
            and os.path.exists(os.path.splitext(output_path)[0] + ".safetensors")):
        recipe_path = output_path + ".txt"
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 64,
        "  DaSiWa Quantization Recipe",
        "=" * 64,
        "",
        f"Date:              {now}",
        f"Output:            {os.path.basename(output_path)}",
        f"Output path:       {os.path.realpath(os.path.expanduser(output_path))}",
        f"Source:            {os.path.basename(source_path)}",
        f"Source path:       {os.path.realpath(os.path.expanduser(source_path))}",
        f"Model name:        {model_name}",
        f"Architecture:      {architecture}",
        f"Format:            {fmt}",
        f"Strategy:          {strategy}",
        f"Optimizer:         {optimizer_choice if strategy == 'Optimizer-driven' else 'n/a'}",
        f"Low VRAM:          {'yes' if low_vram else 'no'}",
        f"Activation calib:  {'yes' if actcal else 'no'}",
        f"Full checkpoint:   {'yes' if is_full_checkpoint else 'no'}",
        f"Layer config:      {layer_config_path or 'none'}",
        f"Metadata injected: {'yes' if metadata_injected else 'no'}",
        f"Metadata message:  {metadata_message}",
        f"Preserve loader metadata: {'yes' if preserve_loader_metadata else 'no'}",
        "",
        "-" * 64,
        "  Command",
        "-" * 64,
        " ".join(command),
        "",
    ]
    with open(recipe_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return recipe_path


def h3_ctq_capability():
    """Check the installed CLI source, not a guessed version or an empty wrapper help."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.find_spec('convert_to_quant')
    if spec is None or not spec.origin:
        return False, 'convert_to_quant is not installed'
    root = Path(spec.origin).parent
    try:
        parser = (root / 'cli' / 'argument_parser.py').read_text()
        presets = (root / 'constants.py').read_text()
    except OSError as exc:
        return False, f'Unable to verify converter capability: {exc}'
    supported = 'minimaxh3' in presets and ('MODEL_FILTERS' in parser or 'minimaxh3' in parser)
    return supported, 'verified --minimaxh3 preset' if supported else 'missing --minimaxh3'


def run_safe_conversion(MODELS_DIR, source_path, formats, model_name, model_type,
                        optimizer_choice, options, log_acc, low_vram=False, actcal=False,
                        is_full_checkpoint=False, custom_metadata=None, preserve_loader_metadata=True,
                        h3_quant_policy="preserve_structural", verbose_level=None):

    if model_type == 'MiniMax H3':
        supported, detail = h3_ctq_capability()
        if not supported:
            yield log_acc + detail + '\n', 'Aborted: unsupported converter'
            return
    upstream_h3 = h3_quant_policy == "upstream_int8_convrot"
    if h3_quant_policy not in {"preserve_structural", "upstream_int8_convrot"}:
        yield log_acc + "Invalid H3 quant policy\n", "Aborted: invalid H3 quant policy"
        return
    if verbose_level is not None and verbose_level not in {"DEBUG", "VERBOSE", "NORMAL", "MINIMAL"}:
        yield log_acc + "Invalid verbose level\n", "Aborted: invalid verbose level"
        return
    if upstream_h3 and (model_type != "MiniMax H3" or options != "Simple"
                        or not formats or any(f != "INT8 Row-wise ConvRot Runtime" for f in formats)):
        yield log_acc + "Upstream policy requires H3 INT8 Row-wise ConvRot Runtime Simple\n", "Aborted: incompatible H3 quant policy"
        return
    effective_low_vram = low_vram or upstream_h3
    effective_verbose = verbose_level if verbose_level is not None else ("VERBOSE" if upstream_h3 else None)
    log_acc += f"H3 quant policy: {h3_quant_policy}\n"

    # Mapping UI selection to CLI flags
    FLAG_MAP = {
        "FP8": ["--comfy_quant"],
        "INT8 Tensor-wise": [
            "--int8",
            "--scaling_mode", "tensor",
            "--comfy_quant",
        ],
        "INT8 Row-wise ConvRot Runtime": [
            "--int8",
            "--scaling_mode", "row",
            "--convrot",
            "--convrot-group-size", "256",
            "--comfy_quant",
        ],
        # Backward-compatible alias for stale UI/session values. This now
        # intentionally maps to the safe non-ConvRot path.
        "INT8 Row-wise ConvRot": [
            "--int8",
            "--scaling_mode", "tensor",
            "--comfy_quant",
        ],
        "NVFP4": ["--nvfp4", "--comfy_quant"],
        # NVFP4 HQ: same dedicated NVFP4 path. The quality difference (mixed
        # per-block profile) comes entirely from the layer config, which
        # layer_config_builder attaches with H3's HQ preserves.
        "NVFP4 HQ": ["--nvfp4", "--comfy_quant"],
        "MXFP8": ["--mxfp8", "--comfy_quant"],
    }

    # Base formats where the automatic layer config is meaningful.
    # Preserve patterns always stay at source precision; rescue patterns use
    # the FP8 base as-is and are bumped to FP8 for NVFP4 / INT8.
    LAYER_CONFIG_ELIGIBLE = {
        "FP8",
        "NVFP4",
        "NVFP4 HQ",
        "MXFP8",
        "Hybrid MXFP8",
        "INT8 Tensor-wise",
        "INT8 Row-wise ConvRot Runtime",
        "INT8 Row-wise ConvRot",
    }

    # Architecture registry. Single source of truth for:
    #   - the CLI flag passed to convert_to_quant
    #   - the optimizer-driven learned-rounding params for that arch
    # An entry with flag=None means "Not set": no preset is applied,
    # convert_to_quant runs with its own defaults. In that mode we also
    # bypass layer-config building and architecture verification, since
    # neither is meaningful without a declared architecture.
    #
    # Flag list verified against convert_to_quant --help output
    # (silveroxides/convert_to_quant, May 2026).
    #
    # Optimizer params track current convert_to_quant defaults explicitly:
    # Prodigy, 4000 iters, 3072 calibration samples, LR 1.0, plateau
    # schedule, and stall 2000. Keeping them explicit makes command logs
    # reproducible while avoiding stale local quality tuning.
    _OPTIMIZER_DEFAULT = [
        "--num_iter", "4000",
        "--calib_samples", "3072",
        "--lr", "1.0",
        "--lr_schedule", "plateau",
        "--early-stop-stall", "2000",
    ]

    ARCH_REGISTRY = {
        "Not set":           {"flag": None,                  "optimizer": _OPTIMIZER_DEFAULT},
        # Verified-pattern archs (have entries in layer_config_builder,
        # arch_detector, and assets.MODEL_METADATA_CONFIGS).
        "WAN 2.2":           {"flag": "--wan",               "optimizer": _OPTIMIZER_DEFAULT},
        "LTX-2.3":           {"flag": "--ltxv2",             "optimizer": _OPTIMIZER_DEFAULT},
        # convert_to_quant 1.4.1 has no --ltxv25 flag; --ltxv2's
        # high-precision list matches LTX-2.5's bare keys, and the local
        # LTX-2.5 layer config (layer_config_builder) is stricter.
        "LTX-2.5":           {"flag": "--ltxv2",             "optimizer": _OPTIMIZER_DEFAULT},
        # convert_to_quant main exposes --krea2. Keep our local layer config
        # active as the stricter source of truth for prefix/fullmatch-safe
        # structural preserves; the upstream flag is an additional safety net.
        "Krea 2":            {"flag": "--krea2",             "optimizer": _OPTIMIZER_DEFAULT},
        # Verified installed convert-to-quant 1.3.4 exposes --minimaxh3.
        # Local structural skips remain stricter than this upstream preset.
        "MiniMax H3":        {"flag": "--minimaxh3",          "optimizer": _OPTIMIZER_DEFAULT},
        # convert_to_quant 1.3.4 has no MOSS preset. Layer-config-only arch:
        # the local MOSS preserve table (layer_config_builder) carries every
        # structural/IO skip; zero upstream architecture flags.
        "MOSS Image":        {"flag": None,                  "optimizer": _OPTIMIZER_DEFAULT},
        # Other convert_to_quant presets. No verified layer-name patterns
        # in this project yet, so layer-config is skipped and we rely on
        # the convert_to_quant preset's own skip rules.
        "Flux.2":            {"flag": "--flux2",             "optimizer": _OPTIMIZER_DEFAULT},
        "Hunyuan Video":     {"flag": "--hunyuan",           "optimizer": _OPTIMIZER_DEFAULT},
        "Qwen Image":        {"flag": "--qwen",              "optimizer": _OPTIMIZER_DEFAULT},
        "Z-Image":           {"flag": "--zimage",            "optimizer": _OPTIMIZER_DEFAULT},
        "Z-Image Refiner":   {"flag": "--zimage_refiner",    "optimizer": _OPTIMIZER_DEFAULT},
        "Anima":             {"flag": "--anima",             "optimizer": _OPTIMIZER_DEFAULT},
        "Radiance":          {"flag": "--radiance",          "optimizer": _OPTIMIZER_DEFAULT},
        "Distillation Large":{"flag": "--distillation_large","optimizer": _OPTIMIZER_DEFAULT},
        "Distillation Small":{"flag": "--distillation_small","optimizer": _OPTIMIZER_DEFAULT},
        "NeRF Large":        {"flag": "--nerf_large",        "optimizer": _OPTIMIZER_DEFAULT},
        "NeRF Small":        {"flag": "--nerf_small",        "optimizer": _OPTIMIZER_DEFAULT},
        # Text-encoder / non-diffusion presets. Kept available for power
        # users who want to quantize companion models.
        "T5-XXL":            {"flag": "--t5xxl",             "optimizer": _OPTIMIZER_DEFAULT},
        "Qwen 3.5":          {"flag": "--qwen35",            "optimizer": _OPTIMIZER_DEFAULT},
        "Mistral":           {"flag": "--mistral",           "optimizer": _OPTIMIZER_DEFAULT},
        "Visual":            {"flag": "--visual",            "optimizer": _OPTIMIZER_DEFAULT},
        "Generic Text":      {"flag": "--generic_text",      "optimizer": _OPTIMIZER_DEFAULT},
    }

    # Backwards-compat views derived from the registry. Other code in the
    # codebase reads these directly (e.g. command guard below).
    ARCH_FLAGS = {k: v["flag"] for k, v in ARCH_REGISTRY.items()
                  if v["flag"] is not None}

    # === ARCHITECTURE VERIFICATION ===
    # Before doing anything else, verify the source file matches the user's
    # declared architecture. Mismatch (e.g. LTX file with WAN selected) causes
    # convert_to_quant to apply the wrong preset, quantizing structural layers
    # that should be preserved and producing damaged output.
    #
    # Skipped when model_type is "Not set" (no preset is declared, so there
    # is nothing to verify against) or when the arch has no registered
    # markers in arch_detector (unverified preset; user takes responsibility).
    if model_type == "Not set":
        log_acc += "ℹ️  Architecture verification skipped (Not set).\n"
        yield log_acc, "Architecture: not set"
    else:
        log_acc += "🔎 Verifying source architecture...\n"
        yield log_acc, "Verifying architecture"
        arch_ok, arch_msg = verify_architecture_match(source_path, model_type)
        log_acc += f"{arch_msg}\n"
        if not arch_ok:
            yield log_acc, "Aborted: architecture mismatch"
            return
        yield log_acc, "Architecture verified"

    h3_variant = None
    if model_type == "MiniMax H3" and "INT8 Row-wise ConvRot Runtime" in formats:
        # Shared strict manifest contract: never derive full/pruned from names.
        from core.h3_curve import inspect_h3_variant
        try:
            h3_variant = inspect_h3_variant(source_path)["variant"]
        except (ValueError, OSError) as exc:
            yield log_acc + f"Invalid H3 source: {exc}\n", "Aborted: invalid H3 variant"
            return
        log_acc += f"H3 variant: {h3_variant}\n"

    for fmt in formats:
        # Output path is finalized AFTER layer config resolution because a
        # reference-derived config adds the "exact" tag.

        # --- 1. RESOLVE LAYER CONFIG (deferred path decision) ---
        layer_config_path = None
        layer_config_log = []
        is_exact_config = False

        # "Not set" disables every layer-config path: we explicitly chose
        # to let convert_to_quant run with its own defaults, with no
        # per-layer overrides from us. Exact configs are also bypassed
        # because they're keyed to a specific reference architecture.
        layer_config_enabled = (model_type != "Not set" and not upstream_h3)

        # Exact configs (built from a reference FP8) take precedence over
        # auto/manual regex configs. They live at filters/_exact_*.json
        # and are produced by utils/exact_config.py from the UI.
        # We look for one matching the current base format.
        if layer_config_enabled and fmt in LAYER_CONFIG_ELIGIBLE:
            fmt_slug = fmt.replace(" ", "_").lower()
            # Glob for any _exact_*_{fmt_slug}.json file in filters/
            if os.path.isdir(FILTERS_DIR):
                for fn in os.listdir(FILTERS_DIR):
                    if fn.startswith("_exact_") and fn.endswith(f"_{fmt_slug}.json"):
                        layer_config_path = os.path.join(FILTERS_DIR, fn)
                        is_exact_config = True
                        layer_config_log.append(
                            f"[layer-config] EXACT mode: using {fn}"
                        )
                        layer_config_log.append(
                            f"[layer-config] (Regex-based auto config is bypassed "
                            f"because an exact config exists.)"
                        )
                        break

        if layer_config_enabled and not is_exact_config and fmt in LAYER_CONFIG_ELIGIBLE:
            layer_config_path, build_log = write_layer_config(
                model_type, fmt, out_dir=FILTERS_DIR
            )
            layer_config_log.extend(build_log)
        elif not layer_config_enabled and fmt in LAYER_CONFIG_ELIGIBLE:
            layer_config_log.append(
                "[layer-config] Skipped: architecture is 'Not set'. "
                "Running convert_to_quant with no layer overrides."
            )
        
        # Regex layer configs are the normal case and stay out of the name (the
        # recipe records them); only reference-derived outputs are marked.
        tag = FORMAT_TAGS.get(fmt, fmt.replace(" ", "-").lower())
        if is_exact_config:
            tag = f"{tag}-exact"

        final_path = os.path.join(MODELS_DIR, f"{quant_stem(model_name, tag)}.safetensors")
        if os.path.realpath(final_path) == os.path.realpath(source_path):
            log_acc += f"❌ Output would overwrite the source: {final_path}. Choose another Display & Output Name.\n"
            yield log_acc, "Aborted: output aliases source"
            return
        if os.path.exists(final_path):
            log_acc += f"⚠️ Replacing existing file: {os.path.basename(final_path)}\n"

        # Ensure target directory exists (handles cases where model_name contains subfolders)
        os.makedirs(os.path.dirname(final_path), exist_ok=True)
        
        # --- 2. BUILD COMMAND ---
        cmd = ["convert_to_quant", "-i", source_path, "-o", final_path, "--save-quant-metadata"]
        
        if effective_low_vram:
            cmd.append("--low-memory")
        if effective_verbose is not None:
            cmd.extend(["--verbose", effective_verbose])
        
        if fmt in FLAG_MAP:
            cmd.extend(FLAG_MAP[fmt])

        # convert_to_quant has two NVFP4 implementations:
        #   1) the dedicated --nvfp4 path writes real Comfy/NVIDIA NVFP4:
        #      *.weight=U8 packed, *.weight_scale=F8 block scales,
        #      *.weight_scale_2=F32 tensor scale.
        #   2) the unified mixed path (--nvfp4 --custom-type nvfp4) currently
        #      writes FP8 weights plus scalar weight_scale and marks them nvfp4,
        #      which ComfyUI rejects with dim/view errors.
        # Never force the unified path for NVFP4. Architecture flags such as
        # --krea2 provide the high-precision preserves for the dedicated path.
        if layer_config_path and fmt == "MXFP8":
            cmd.extend(["--custom-type", "mxfp8"])

        if fmt == "INT8 Row-wise ConvRot Runtime":
            if h3_variant == "pruned":
                cmd.extend(["--exclude_layers", "(adaln_t_table|adaln_proj)"])
            elif h3_variant == 'full' and not upstream_h3:
                # Native output-dtype finalization also casts skipped 2D
                # weights. Explicit dtype preservation keeps the full F32 curve.
                cmd.extend(['--preserve-layers', '(time_embedder)'])
            log_acc += (
                "NOTE: INT8 Row-wise ConvRot requires a runtime that reads "
                ".comfy_quant convrot metadata and rotates activations.\n"
            )

        # --- 2b. HYBRID MXFP8 TWO-PASS HANDLING ---
        # Hybrid MXFP8 is a two-pass process:
        #   Pass 1: Quantize source → temporary MXFP8 file (same flags as plain MXFP8)
        #   Pass 2: convert_to_quant --make-hybrid-mxfp8 on the MXFP8 temp, stealing
        #           tensorwise scales from a separate FP8 quantization.
        is_hybrid_mxfp8 = fmt == "Hybrid MXFP8"

        if is_hybrid_mxfp8:
            log_acc += "[Hybrid MXFP8] Starting two-pass workflow...\n"
            yield log_acc, f"[1/2] Quantizing source → temporary MXFP8..."

            # Build the pass-1 command (plain MXFP8) — inherits layer config + arch + strategy
            cmd_pass1 = list(cmd)  # already assembled above with --mxfp8 flags from FLAG_MAP? No.
            # Hybrid is NOT in FLAG_MAP, so rebuild manually for pass 1:
            cmd_pass1 = ["convert_to_quant", "-i", source_path]

            temp_mxfp8_path = final_path.rsplit(".", 1)[0] + "_temp.mxfp8.safetensors"
            cmd_pass1.extend(["-o", temp_mxfp8_path, "--save-quant-metadata"])

            if low_vram:
                cmd_pass1.append("--low-memory")

            # MXFP8 flags (same as plain MXFP8)
            cmd_pass1.extend(FLAG_MAP["MXFP8"])

            # Layer config for pass 1
            if layer_config_path:
                cmd_pass1.extend(["--layer-config", layer_config_path])

            # Architecture flag
            arch_entry = ARCH_REGISTRY.get(model_type)
            if arch_entry is None:
                log_acc += f"❌ FATAL: Unknown architecture '{model_type}'. Aborting batch.\n"
                yield log_acc, "Aborted: unknown architecture"
                return
            arch_flag_h1 = arch_entry["flag"]
            if arch_flag_h1 is not None:
                cmd_pass1.append(arch_flag_h1)

            # Strategy flags for pass 1
            if options == "Simple":
                cmd_pass1.append("--simple")
            elif options == "Optimizer-driven":
                opt_params = arch_entry["optimizer"]
                cmd_pass1.extend(["--optimizer", optimizer_choice])
                cmd_pass1.extend(opt_params)

            log_acc += f"[Hybrid MXFP8] Pass 1 command: {' '.join(cmd_pass1)}\n"
            yield log_acc, f"[1/2] Quantizing source → temporary MXFP8..."

            # Run pass 1 subprocess
            proc = subprocess.Popen(
                cmd_pass1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, universal_newlines=True
            )
            cur_line = ""
            while True:
                ch = proc.stdout.read(1)
                if not ch and proc.poll() is not None:
                    break
                if ch in ['\n', '\r']:
                    clean = cur_line.strip()
                    is_spam = any(x in clean.lower() for x in ["optimizing", "step", "worse_count", "%|"])
                    if clean and "100%" in clean:
                        log_acc += f"[Hybrid MXFP8] Pass 1 complete.\n"
                        yield log_acc, "[2/3] Generating FP8 scale reference..."
                    elif clean and not is_spam:
                        log_acc += f"{clean}\n"
                        yield log_acc, "[1/2] Quantizing source → temporary MXFP8..."
                    cur_line = ""
                else:
                    cur_line += ch
            proc.wait()

            if proc.returncode != 0 or not os.path.exists(temp_mxfp8_path):
                log_acc += f"❌ Hybrid MXFP8 Pass 1 failed (rc={proc.returncode}). Aborting.\n"
                yield log_acc, "Aborted: hybrid pass-1 failed"
                # Clean up temp file if it exists
                try:
                    os.remove(temp_mxfp8_path)
                except OSError:
                    pass
                return

            # --- Pass 2 needs FP8 tensorwise scales ---
            log_acc += "[Hybrid MXFP8] Generating temporary FP8 for tensorwise scales...\n"
            yield log_acc, "Generating FP8 scale reference..."

            temp_fp8_path = final_path.rsplit(".", 1)[0] + "_temp.fp8.safetensors"
            cmd_fp8_scales = ["convert_to_quant", "-i", source_path,
                              "-o", temp_fp8_path, "--save-quant-metadata"]
            if low_vram:
                cmd_fp8_scales.append("--low-memory")
            # Plain FP8 (tensorwise) for scales — no optimizer needed, just --simple + --comfy_quant
            cmd_fp8_scales.extend(FLAG_MAP["FP8"])
            cmd_fp8_scales.append("--simple")

            log_acc += f"[Hybrid MXFP8] FP8 scales command: {' '.join(cmd_fp8_scales)}\n"
            yield log_acc, "Generating FP8 scale reference..."

            proc_fp8 = subprocess.Popen(
                cmd_fp8_scales, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, universal_newlines=True
            )
            cur_line = ""
            while True:
                ch = proc_fp8.stdout.read(1)
                if not ch and proc_fp8.poll() is not None:
                    break
                if ch in ['\n', '\r']:
                    clean = cur_line.strip()
                    is_spam = any(x in clean.lower() for x in ["optimizing", "step", "worse_count", "%|"])
                    if clean and "100%" in clean:
                        log_acc += "[Hybrid MXFP8] FP8 scale reference complete.\n"
                        yield log_acc, "[3/3] Converting MXFP8 → Hybrid MXFP8..."
                    elif clean and not is_spam:
                        log_acc += f"{clean}\n"
                        yield log_acc, "[2/3] Generating FP8 scale reference..."
                    cur_line = ""
                else:
                    cur_line += ch
            proc_fp8.wait()

            if proc_fp8.returncode != 0 or not os.path.exists(temp_fp8_path):
                log_acc += f"❌ FP8 scale generation failed (rc={proc_fp8.returncode}). Aborting.\n"
                yield log_acc, "Aborted: fp8-scale generation failed"
                for tmp in [temp_mxfp8_path, temp_fp8_path]:
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                return

            # --- Pass 2: --make-hybrid-mxfp8 on MXFP8 file with FP8 scales ---
            log_acc += "[Hybrid MXFP8] Converting to Hybrid (pass 2)...\n"
            yield log_acc, "[3/3] Converting MXFP8 → Hybrid MXFP8..."

            cmd_pass2 = [
                "convert_to_quant", "-i", temp_mxfp8_path,
                "-o", final_path, "--save-quant-metadata",
                "--make-hybrid-mxfp8",
                "--tensor-scales", temp_fp8_path,
            ]

            log_acc += f"[Hybrid MXFP8] Pass 2 command: {' '.join(cmd_pass2)}\n"
            yield log_acc, "[3/3] Converting MXFP8 → Hybrid MXFP8..."

            proc_h = subprocess.Popen(
                cmd_pass2, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, universal_newlines=True
            )
            has_done = False
            cur_line = ""  # Reset from FP8 phase; stale content would bleed into Pass 2
            while True:
                ch = proc_h.stdout.read(1)
                if not ch and proc_h.poll() is not None:
                    break
                if ch in ['\n', '\r']:
                    clean = cur_line.strip()
                    is_spam = any(x in clean.lower() for x in ["optimizing", "step"])
                    if clean and "100%" in clean and not has_done:
                        log_acc += f"[Hybrid MXFP8] Pass 2 complete.\n"
                        yield log_acc, "Cleaning up temporary files..."
                        has_done = True
                    elif clean and not is_spam:
                        log_acc += f"{clean}\n"
                        yield log_acc, "[3/3] Converting MXFP8 → Hybrid MXFP8..."
                    cur_line = ""
                else:
                    cur_line += ch
            proc_h.wait()

            # Clean up temporary files
            for tmp in [temp_mxfp8_path, temp_fp8_path]:
                try:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                        log_acc += f"[Hybrid MXFP8] Removed temp file {os.path.basename(tmp)}\n"
                except OSError:
                    pass

            # Check final result and inject metadata / recipe
            if proc_h.returncode == 0 and os.path.exists(final_path):
                meta = merge_custom_metadata(
                    model_type, model_name, final_path,
                    bits=fmt,
                    custom_meta=custom_metadata,
                source_metadata=read_source_metadata(source_path),
                preserve_loader_metadata=preserve_loader_metadata,
                    is_full=is_full_checkpoint,
                )
                success, msg = inject_metadata(final_path, meta)

                if success:
                    log_acc += f"📝 Meta Injected [{model_type}]: {os.path.basename(final_path)}\n"
                    yield log_acc, "Metadata injected successfully"
                else:
                    log_acc += f"⚠️ Metadata injection failed: {msg}\n"
                    yield log_acc, f"Warning: metadata injection failed ({msg})"

                recipe_path = write_quant_recipe(
                    final_path, source_path, model_name, model_type, fmt,
                    options, optimizer_choice, low_vram, actcal,
                    is_full_checkpoint, layer_config_path, cmd_pass2,
                    success, msg, preserve_loader_metadata=preserve_loader_metadata,
                )
                log_acc += f"🧾 Quant recipe written: {os.path.basename(recipe_path)}\n"
                yield log_acc, "Recipe file written"

            else:
                log_acc += f"❌ Hybrid MXFP8 Pass 2 failed. Return code: {proc_h.returncode}\n"

            save_log(model_name, log_acc)
            yield log_acc, "Finished Batch"
            continue  # Skip the normal single-pass path below
        
        # Flush layer config log and attach the flag if resolved
        for line in layer_config_log:
            log_acc += line + "\n"
        if layer_config_path:
            cmd.extend(["--layer-config", layer_config_path])
            yield log_acc, "Building layer config..."
        elif fmt in LAYER_CONFIG_ELIGIBLE and model_type != "Not set":
            # No layer config attached. Could be either:
            #   - arch has no patterns registered (expected for unverified
            #     archs - convert_to_quant's preset handles skips), or
            #   - the builder actually failed (rare, logged above).
            # The detail is in layer_config_log; the headline note here
            # stays neutral so unverified archs don't look broken.
            log_acc += f"NOTE: no layer config attached; running plain {fmt}\n"
            yield log_acc, "Plain quantization (no layer config)"
        
        # --- 3. ARCHITECTURE FLAG ---
        # Resolved from the registry. "Not set" maps to flag=None, in which
        # case no architecture flag is appended and convert_to_quant uses
        # its own defaults.
        arch_entry = ARCH_REGISTRY.get(model_type)
        if arch_entry is None:
            log_acc += f"❌ FATAL: Unknown architecture '{model_type}'. Aborting batch.\n"
            yield log_acc, "Aborted: unknown architecture"
            return
        arch_flag = arch_entry["flag"]
        if arch_flag is not None:
            cmd.append(arch_flag)

        # --- 4. STRATEGY FLAGS (independent of architecture) ---
        if options == "Simple":
            cmd.append("--simple")
        elif options == "Optimizer-driven":
            opt_params = arch_entry["optimizer"]
            cmd.extend(["--optimizer", optimizer_choice])
            cmd.extend(opt_params)
        else:
            log_acc += f"❌ FATAL: Unknown strategy '{options}'. Aborting batch.\n"
            yield log_acc, "Aborted: unknown strategy"
            return

        # --- 5. SAFETY GUARD ---
        # Validate the assembled command before launching the subprocess.
        # The guard catches the class of bug where a refactor silently drops
        # the architecture flag or the strategy preset (which causes
        # convert_to_quant to fall back to its own defaults and quantize
        # tensors the architecture preset would have skipped, producing
        # damaged output that LOOKS valid but is multiple GB lighter).
        #
        # "Not set" is an intentional, user-acknowledged version of this
        # behavior, so the guard allows zero architecture flags in that
        # mode only.
        guard_errors = []
        # Dedupe: LTX-2.3 and LTX-2.5 share --ltxv2 (no upstream 2.5 flag).
        all_arch_flags = list(dict.fromkeys(ARCH_FLAGS.values()))
        present_arch = [f for f in all_arch_flags if f in cmd]
        if arch_flag is None:
            # "Not set" and verified local-only archs such as Krea 2 expect
            # zero upstream architecture flags; multiple would be a bug.
            if len(present_arch) > 0:
                guard_errors.append(
                    f"unexpected architecture flag(s) with '{model_type}': {present_arch}"
                )
        else:
            if len(present_arch) == 0:
                guard_errors.append(f"missing architecture flag (expected one of {all_arch_flags})")
            elif len(present_arch) > 1:
                guard_errors.append(f"multiple architecture flags present: {present_arch}")
            elif cmd.count(arch_flag) != 1:
                guard_errors.append(f"{arch_flag} appears {cmd.count(arch_flag)} times (expected 1)")

        strategy_flags = ["--simple", "--optimizer"]
        present_strategy = [f for f in strategy_flags if f in cmd]
        if len(present_strategy) == 0:
            guard_errors.append("missing strategy flag (--simple/--optimizer)")
        if "--optimizer" in cmd and "--simple" in cmd:
            guard_errors.append("--optimizer combined with --simple")

        if fmt in ("NVFP4", "NVFP4 HQ") and "--custom-type" in cmd:
            guard_errors.append(
                "NVFP4 must use convert_to_quant's dedicated --nvfp4 path; "
                "--custom-type routes to the unified FP8 path and produces "
                "FP8-shaped tensors mislabeled as nvfp4"
            )

        if guard_errors:
            log_acc += f"❌ FATAL command guard for {fmt}:\n"
            for err in guard_errors:
                log_acc += f"   - {err}\n"
            log_acc += f"   Command would have been: {' '.join(cmd)}\n"
            log_acc += f"   Skipping {fmt} to prevent damaged output.\n"
            yield log_acc, f"Aborted {fmt}: command validation failed"
            continue

        log_acc += f"\n🛠️ CONFIG: {model_type} | FMT: {fmt} | TWEAK: {options}\n"
        log_acc += f"▶️ COMMAND: {' '.join(cmd)}\n"
        yield log_acc, f"Quantizing {fmt}..."

        # Subprocess execution
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, 
            text=True, bufsize=1, universal_newlines=True
        )

        current_line = ""
        has_finished = False # Flag to prevent multiple 100% lines
        
        while True:
            char = process.stdout.read(1)
            if not char and process.poll() is not None: 
                break
            
            if char in ['\n', '\r']:
                clean_line = current_line.strip()
                
                # Identify if this is a spammy optimization line
                is_progress_spam = any(x in clean_line.lower() for x in ["optimizing", "step", "worse_count", "%|"])
                
                # Case 1: Standard logs (Errors, initialization, etc.)
                if clean_line and not is_progress_spam:
                    log_acc += clean_line + "\n"
                    yield log_acc, f"Quantizing {fmt}..."
                
                # Case 2: The very first 100% line we encounter
                elif "100%" in clean_line and not has_finished:
                    log_acc += clean_line + "\n"
                    yield log_acc, f"Quantization of {fmt} Complete."
                    has_finished = True # Lock it so no more 100% lines pass through

                current_line = ""
            else:
                current_line += char

        process.wait()

        # --- 4. FINALIZATION & METADATA ---
        if process.returncode == 0 and os.path.exists(final_path):
            # Build metadata: merge_custom_metadata preserves required LTX 2.3
            # functional fields while allowing user-edited custom metadata to
            # overlay on top.
            meta = merge_custom_metadata(
                model_type, model_name, final_path,
                bits=fmt,
                custom_meta=custom_metadata,
                source_metadata=read_source_metadata(source_path),
                preserve_loader_metadata=preserve_loader_metadata,
                is_full=is_full_checkpoint,
            )
            
            # Inject the resulting dictionary into the safetensor
            success, msg = inject_metadata(final_path, meta)
            
            if success:
                log_acc += f"📝 Meta Injected [{model_type}]: {os.path.basename(final_path)}\n"
            else:
                log_acc += f"⚠️ Metadata injection failed: {msg}\n"

            recipe_path = write_quant_recipe(
                final_path, source_path, model_name, model_type, fmt,
                options, optimizer_choice, effective_low_vram, actcal,
                is_full_checkpoint, layer_config_path, cmd,
                success, msg, preserve_loader_metadata=preserve_loader_metadata,
            )
            log_acc += f"🧾 Quant recipe written: {os.path.basename(recipe_path)}\n"
        else:
            log_acc += f"❌ Quantization Failed. Return code: {process.returncode}\n"

    save_log(model_name, log_acc)       
    yield log_acc, "Finished Batch"
