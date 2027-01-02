import json
import math
import os
import re
import struct
from contextlib import ExitStack
from typing import Any, Dict, Iterable, List, Tuple

import torch
from safetensors import safe_open
from core.output_naming import derived_name, recipe_path as recipe_path_for
from core.safetensors_stream import TensorReader, TensorSpool, destination, read_header

from utils.lora_inspector import discover_lora_pairs, discover_diff_patches, read_safetensors_manifest
from core.metadata_manager import merge_custom_metadata, read_source_metadata, reject_quantized_merge_source
from core.consensus_merge import ConsensusStats, check_consensus_preset, merge_consensus_rows


MAX_EFFECTIVE_LORA_STRENGTH = 3.0


def _get_profile(arch: str):
    """Return (is_preserved, classify, strategy_mult) for *arch*."""
    if arch == "MiniMax H3":
        from utils.minimax_h3_layer_profiles import (
            classify_minimax_h3_key as classify,
            is_minimax_h3_preserved_key as is_preserved,
            strategy_multiplier as strat_mult,
        )
        return is_preserved, classify, strat_mult
    if arch == "MOSS Image":
        from utils.moss_layer_profiles import (
            classify_moss_key as classify,
            is_moss_preserved_key as is_preserved,
            strategy_multiplier as strat_mult,
        )
        return is_preserved, classify, strat_mult
    if arch == "Krea 2":
        from utils.krea2_layer_profiles import (
            classify_krea2_key as classify,
            is_krea2_preserved_key as is_preserved,
            strategy_multiplier as strat_mult,
        )
        return is_preserved, classify, strat_mult
    if arch == "WAN 2.2":
        from utils.wan22_layer_profiles import (
            classify_wan22_key as classify,
            is_wan22_preserved_key as is_preserved,
            strategy_multiplier as strat_mult,
        )
        return is_preserved, classify, strat_mult
    # LTX-2.5 shares LTX-2.3's leaf key names (verified against the
    # ltx25_v1.1 header); classification/strategies are leaf-based, but
    # the preserve gate uses the 2.5 table (keyframes_abs_pos_embedding).
    # Default to LTX-2.3 (original behaviour).
    from utils.ltx23_layer_profiles import (
        classify_ltx23_key as classify,
        strategy_multiplier as strat_mult,
    )
    if arch == "LTX-2.5":
        from utils.ltx23_layer_profiles import is_ltx25_preserved_key as is_preserved
    else:
        from utils.ltx23_layer_profiles import is_ltx23_preserved_key as is_preserved
    return is_preserved, classify, strat_mult


def is_token_refiner_key(key: str, architecture: str) -> bool:
    """Explicit known refiner modules only; never guess from tokenizer/text names."""
    if architecture == "MiniMax H3":
        return re.search(r"(?:^|\.)token_refiner(?:\.|$)", key) is not None
    if architecture == "Krea 2":
        return re.search(r"(?:^|\.)txtfusion\.refiner_blocks(?:\.|$)", key) is not None
    return False


def run_lora_merge(payload: Dict[str, Any]) -> Iterable[Dict[str, str]]:
    base_path = os.path.realpath(os.path.expanduser(payload["base_path"]))
    output_path = os.path.realpath(os.path.expanduser(payload.get("output_path") or _default_output_path(payload)))
    loras = payload.get("loras") or []
    architecture = payload.get("architecture") or "LTX-2.3"
    default_strategy = "All" if architecture in ("LTX-2.3", "LTX-2.5") else "Balanced"
    strategy = payload.get("strategy") or default_strategy
    global_strength = float(1.0 if payload.get("global_strength") is None else payload["global_strength"])
    # Default to ComfyUI parity: live LoRA application does not renormalize
    # deltas by target/base tensor norms. Adaptive scaling is still available
    # as an explicit creative/experimental option, but it must not silently
    # change the meaning of a user-entered LoRA weight.
    adaptive = bool(payload.get("adaptive", False))
    dry_run = bool(payload.get("dry_run", False))
    strict = bool(payload.get("strict_matching", True))
    merge_device = _normalize_merge_device(payload.get("merge_device"))
    cuda_device = payload.get("cuda_device") or "cuda:0"
    vram_headroom_mb = int(payload.get("vram_headroom_mb") or 1024)
    krea2_unchain = bool(payload.get("krea2_unchain", False))
    protect_token_refiner = bool(payload.get("protect_token_refiner", False))
    merge_algorithm = _normalize_merge_algorithm(payload.get("merge_algorithm"))
    turbo_complete = bool(payload.get("h3_turbo_complete", False))
    moss_turbo = bool(payload.get("moss_turbo_complete", False))
    if moss_turbo and architecture != "MOSS Image":
        raise ValueError("MOSS Turbo complete requires the MOSS Image architecture")
    if turbo_complete and (architecture != "MiniMax H3" or merge_algorithm != "additive"):
        raise ValueError("H3 Turbo complete requires MiniMax H3 and additive baking")
    if turbo_complete and adaptive:
        raise ValueError("H3 Turbo complete requires adaptive scaling disabled")
    if merge_algorithm == "consensus":
        check_consensus_preset(payload)
    if merge_algorithm == "consensus" and len(loras) < 2:
        raise ValueError("consensus merge requires at least two LoRAs")
    if merge_algorithm == "consensus" and adaptive:
        raise ValueError("adaptive scaling cannot be combined with consensus merge")
    if merge_algorithm == "consensus" and krea2_unchain:
        raise ValueError("Krea 2 unchain cannot be combined with consensus merge")

    if merge_algorithm == "comfyui" and adaptive:
        raise ValueError("ComfyUI mode cannot use adaptive scaling")
    _validate_lora_strengths(loras, global_strength)

    is_preserved, classify_key, strat_mult = _get_profile(architecture)
    if turbo_complete:
        from utils.minimax_h3_layer_profiles import is_h3_turbo_update_key
        default_preserved = is_preserved
        is_preserved = lambda key: default_preserved(key) and not is_h3_turbo_update_key(key)
    is_moss_turbo_key = lambda key: False
    if moss_turbo:
        from utils.moss_layer_profiles import is_moss_turbo_update_key as is_moss_turbo_key
        moss_preserved = is_preserved
        is_preserved = lambda key: moss_preserved(key) and not is_moss_turbo_key(key)

    yield _log(f"LoRA merge init\nBase: {base_path}\nArchitecture: {architecture}\nStrategy: {strategy}\nAlgorithm: {merge_algorithm}\nAdaptive: {'yes' if adaptive else 'no'}\nDry run: {'yes' if dry_run else 'no'}\nMerge device: requested={merge_device} cuda_device={cuda_device} headroom={vram_headroom_mb}MB\n")
    yield _log(f"Protect Token Refiner: {'yes' if protect_token_refiner else 'no'} (checkpoint baking only)\n")
    reject_quantized_merge_source(base_path)
    base_metadata = read_source_metadata(base_path)
    base_manifest = read_safetensors_manifest(base_path)
    base_keys = set(base_manifest)
    table_keys = [key for key in base_keys if key.split('.')[-1] == 'adaln_t_table']
    base_gauge = None
    if table_keys:
        if len(table_keys) != 1:
            raise ValueError("ambiguous H3 coordinate table")
        import hashlib
        with safe_open(base_path, framework='pt', device='cpu') as bf:
            table = bf.get_tensor(table_keys[0]).to(torch.float32).contiguous()
            base_gauge = hashlib.sha256(table.numpy().tobytes()).hexdigest()
    yield _status(f"Inspected base: {len(base_manifest)} tensors")
    comfy_keys = None
    extra_tensors: Dict[str, Tuple[str, str]] = {}  # output key -> (adapter, tensor name)
    if merge_algorithm == "comfyui":
        from core import comfy_stack
        comfy_keys = comfy_stack.build_key_map(base_manifest, architecture, base_metadata)
        yield _log("ComfyUI mode: every layer a LoRA targets is patched, in list order; nothing is protected.\n")

    reports: List[Dict[str, Any]] = []
    matched_ops: List[Dict[str, Any]] = []
    token_refiner_skipped = 0
    skipped = 0          # preserve-pattern skips
    strategy_skipped = 0 # tensors excluded by strategy multiplier (e.g. Video → audio)
    decomposed_skipped = 0  # factorized LoKr (lokr_w1_a/b, lokr_w2_a/b) — reported, not merged
    unmatched = 0
    ambiguous = 0
    duplicate_fanin_skipped = 0
    lora_gate: List[Dict[str, Any]] = []

    for lora_spec in loras:
        lora_path = os.path.realpath(os.path.expanduser(lora_spec["path"]))
        lora_strength = float(lora_spec.get("strength", 1.0))
        lora_strategy = lora_spec.get("strategy") or strategy
        lora_manifest = read_safetensors_manifest(lora_path)
        if comfy_keys is not None:
            effective = global_strength * lora_strength
            if effective == 0:  # ComfyUI's loader returns early, so set_weight is skipped too
                yield _log(f"LoRA: {os.path.basename(lora_path)} | strength 0, not applied\n")
                continue
            with safe_open(lora_path, framework="pt", device="cpu") as lf:
                adapter_gauge = (lf.metadata() or {}).get('adaln_coordinate_table_sha256')
            if adapter_gauge and adapter_gauge != base_gauge:
                raise ValueError("adapter gauge does not match base coordinate table")
            patches, mismatched, text_stems, unused, configs = comfy_stack.plan_lora(
                lora_manifest, comfy_keys, base_manifest)
            yield _log(f"LoRA: {os.path.basename(lora_path)} | strength={effective:g} | layers={lora_strategy} | patches={len(patches)}\n")
            if base_gauge and not adapter_gauge and any("adaln_proj" in p["target_key"] for p in patches):
                yield _log("WARNING: this LoRA changes AdaLN on a pruned H3 base but does not say which pruned table it was "
                           "made for. ComfyUI applies it anyway, so it is baked; test the result.\n")
            if text_stems:
                yield _log(f"WARNING: {len(text_stems)} text-encoder patches are not part of this checkpoint. "
                           "To match ComfyUI, keep loading this LoRA on the CLIP model.\n")
            for name, key, detail in mismatched:
                reports.append(_report(name, key, "shape_mismatch", lora_path, detail=detail))
            for name in unused:
                reports.append(_report(name, None, "unmatched", lora_path, detail="ComfyUI does not load this key"))
            unmatched += len(mismatched) + len(unused)
            lora_gate.append({"lora": os.path.basename(lora_path), "pairs": len(patches) + len(mismatched) + len(unused),
                              "unmatched": len(mismatched) + len(unused)})
            for patch in patches:
                target_key = patch["target_key"]
                category = classify_key(target_key)
                mult = comfy_stack.layer_filter(architecture, lora_strategy, target_key, classify_key, strat_mult)
                if protect_token_refiner and is_token_refiner_key(target_key, architecture):
                    token_refiner_skipped += 1
                    reports.append(_report(patch["name"], target_key, "skipped_token_refiner", lora_path))
                elif mult == 0.0:
                    strategy_skipped += 1
                    reports.append(_report(patch["name"], target_key, "skipped_strategy", lora_path,
                                           category=category, strategy=lora_strategy, mult=mult))
                else:
                    matched_ops.append(dict(patch, lora_path=lora_path, strategy=lora_strategy, category=category,
                                            scale=effective * mult, row_span=patch["span"]))
                    reports.append(_report(patch["name"], target_key, "matched", lora_path, category=category,
                                           strategy=lora_strategy, scale=effective * mult, kind=patch["type"]))
            prefix = comfy_stack.unet_prefix(base_manifest)
            for name, source in configs.items():
                key = prefix + name[len("diffusion_model."):]
                if any(k.startswith(key[:-len("comfy_attention.config")]) for k in base_keys):
                    extra_tensors[key] = (lora_path, source)
            continue
        pairs = discover_lora_pairs(lora_manifest)
        diff_patches = discover_diff_patches(lora_manifest)
        gate = {"lora": os.path.basename(lora_path), "pairs": len(pairs) + len(diff_patches), "unmatched": 0}
        if gate["pairs"] == 0 and lora_manifest:
            yield _log(f"WARNING: {os.path.basename(lora_path)}: no LoRA/LoKr/.diff pairs detected in "
                       f"{len(lora_manifest)} tensors — this file contributes nothing to the merge.\n")
        ignored = [k for k in lora_manifest if k.endswith((".dora_scale", ".set_weight", ".lora_mid.weight", ".w_norm", ".b_norm"))
                   or ".hada_" in k]
        if ignored:
            yield _log(f"WARNING: {os.path.basename(lora_path)}: {len(ignored)} DoRA/LoHa/norm tensors are ignored by "
                       f"{merge_algorithm} merging (e.g. {ignored[0]}). Use the ComfyUI mode for this LoRA.\n")
        fanin_pending: List[Tuple[Any, Tuple[str, Tuple[int, int]]]] = []
        if turbo_complete:
            accounted = {key for pair in pairs for key in
                         (pair.down_key, pair.up_key, pair.alpha_key) if key}
            accounted.update(dp.diff_key for dp in diff_patches)
            for key in sorted(set(lora_manifest) - accounted):
                unmatched += 1
                reports.append(_report(key, None, 'unhandled_source_tensor', lora_path))
        kind_counts: Dict[str, int] = {}
        for p in pairs:
            kind_counts[p.kind] = kind_counts.get(p.kind, 0) + 1
        kind_note = " | ".join(f"{k}={v}" for k, v in sorted(kind_counts.items()) if k != "lora")
        yield _log(f"LoRA: {os.path.basename(lora_path)} | strategy={lora_strategy} | tensors={len(lora_manifest)} | pairs={len(pairs)}{(' | ' + kind_note) if kind_note else ''} | diff_patches={len(diff_patches)}\n")
        with safe_open(lora_path, framework="pt", device="cpu") as lf:
            adapter_gauge = (lf.metadata() or {}).get('adaln_coordinate_table_sha256')
            if adapter_gauge and adapter_gauge != base_gauge:
                raise ValueError("adapter gauge does not match base coordinate table")
            # Only AdaLN updates depend on the pruned curve coordinates.
            # Ordinary attention/MLP/refiner adapters need no table provenance.
            touches_adaln = any(
                re.search(r"(?:^|[._])adaln(?:_proj)?(?:[._]|$)", key)
                for key in lora_manifest
            )
            if turbo_complete and base_gauge and touches_adaln and adapter_gauge != base_gauge:
                raise ValueError("pruned H3 complete baking requires converted adapter with matching gauge metadata")
            for pair in pairs:
                if getattr(pair, "kind", "lora") == "lokr_decomposed":
                    # Factorized LoKr (lokr_w1_a/b, lokr_w2_a/b, optional t2):
                    # ComfyUI rebuilds w1/w2 on the fly; the merge engine does
                    # not materialize the rebuild. Report it so users see why
                    # the LoRA contributes nothing instead of it vanishing.
                    decomposed_skipped += 1
                    reports.append(_report(pair.base_name, None, "skipped_decomposed", lora_path,
                                           detail="factorized LoKr (lokr_w1_a/b, lokr_w2_a/b) — not mergeable by engine"))
                    continue
                candidates = [c for c in pair.target_candidates if c in base_keys]
                if len(candidates) == 0:
                    plan = _fused_qkv_plan(pair, base_keys, base_manifest)
                    if plan:
                        # Split q/k/v adapter onto a fused-qkv base checkpoint
                        # (MOSS Image and similar): deferred until all direct
                        # matches of this LoRA are known so duplicates with a
                        # direct .qkv pair can be suppressed.
                        fanin_pending.append((pair, plan))
                        continue
                    unmatched += 1
                    gate["unmatched"] += 1
                    reports.append(_report(pair.base_name, None, "unmatched", lora_path))
                    continue
                if len(candidates) > 1:
                    ambiguous += 1
                    reports.append(_report(pair.base_name, None, "ambiguous", lora_path, candidates=candidates))
                    if strict:
                        gate["unmatched"] += 1
                        continue
                target_key = candidates[0]
                if protect_token_refiner and is_token_refiner_key(target_key, architecture):
                    token_refiner_skipped += 1
                    reports.append(_report(pair.base_name, target_key, "skipped_token_refiner", lora_path))
                    continue
                if is_preserved(target_key):
                    skipped += 1
                    reports.append(_report(pair.base_name, target_key, "skipped_preserve", lora_path))
                    continue
                base_shape = base_manifest[target_key].shape
                delta_shape = _delta_shape(pair.down_shape, pair.up_shape, getattr(pair, "kind", "lora"))
                if tuple(base_shape) != tuple(delta_shape):
                    unmatched += 1
                    gate["unmatched"] += 1
                    reports.append(_report(pair.base_name, target_key, "shape_mismatch", lora_path, base_shape=base_shape, delta_shape=delta_shape))
                    continue
                category = classify_key(target_key)
                raw_mult = 1.0 if turbo_complete or is_moss_turbo_key(target_key) else strat_mult(lora_strategy, category)
                scale = global_strength * lora_strength * raw_mult
                if raw_mult == 0.0:
                    # Strategy explicitly excluded this tensor — report as skipped, not matched.
                    strategy_skipped += 1
                    reports.append(_report(pair.base_name, target_key, "skipped_strategy", lora_path,
                                           category=category, strategy=lora_strategy, mult=raw_mult))
                else:
                    matched_ops.append({
                        "lora_path": lora_path,
                        "strategy": lora_strategy,
                        "kind": getattr(pair, "kind", "lora"),
                        "down_key": pair.down_key,
                        "up_key": pair.up_key,
                        "alpha_key": pair.alpha_key,
                        "rank": pair.rank,
                        "target_key": target_key,
                        "category": category,
                        "scale": scale,
                    })
                    reports.append(_report(pair.base_name, target_key, "matched", lora_path,
                                           category=category, strategy=lora_strategy, scale=scale, rank=pair.rank,
                                           kind=getattr(pair, "kind", "lora")))

            if fanin_pending:
                # A direct .qkv pair in the same LoRA already covers the fused
                # tensor; applying split q/k/v fan-in on top would double-bake
                # the attention update (kohya/musubi exports ship both).
                direct_targets = {op["target_key"] for op in matched_ops
                                  if op["lora_path"] == lora_path and not op.get("row_span")}
                for pair, (target_key, row_span) in fanin_pending:
                    if target_key in direct_targets:
                        duplicate_fanin_skipped += 1
                        reports.append(_report(pair.base_name, target_key, "skipped_duplicate_fanin", lora_path,
                                               detail="a direct .qkv adapter pair in the same LoRA already targets this tensor"))
                        continue
                    if protect_token_refiner and is_token_refiner_key(target_key, architecture):
                        token_refiner_skipped += 1
                        reports.append(_report(pair.base_name, target_key, "skipped_token_refiner", lora_path))
                        continue
                    if is_preserved(target_key):
                        skipped += 1
                        reports.append(_report(pair.base_name, target_key, "skipped_preserve", lora_path))
                        continue
                    category = classify_key(target_key)
                    raw_mult = 1.0 if turbo_complete else strat_mult(lora_strategy, category)
                    scale = global_strength * lora_strength * raw_mult
                    if raw_mult == 0.0:
                        strategy_skipped += 1
                        reports.append(_report(pair.base_name, target_key, "skipped_strategy", lora_path,
                                               category=category, strategy=lora_strategy, mult=raw_mult))
                    else:
                        matched_ops.append({
                            "lora_path": lora_path,
                            "strategy": lora_strategy,
                            "kind": "lora",
                            "down_key": pair.down_key,
                            "up_key": pair.up_key,
                            "alpha_key": pair.alpha_key,
                            "rank": pair.rank,
                            "target_key": target_key,
                            "category": category,
                            "scale": scale,
                            "row_span": row_span,
                        })
                        reports.append(_report(pair.base_name, target_key, "matched", lora_path,
                                               category=category, strategy=lora_strategy, scale=scale,
                                               rank=pair.rank, kind="lora", fused_qkv=True, row_span=list(row_span)))

            lora_gate.append(gate)

            # Process .diff patches (direct additive deltas, ComfyUI format)
            for dp in diff_patches:
                if dp.target_kind == 'buffer':
                    raise ValueError("table-changing patches cannot be baked as reusable adapters")
                dp_candidates = [c for c in dp.target_candidates if c in base_keys]
                if len(dp_candidates) == 0:
                    # Bias-less architecture variant (e.g. LTX-2.5 ff_bias=False
                    # vs LTX-2.3 ff biases): the sibling .weight target exists
                    # but the base has no bias to patch. Skip with a report
                    # instead of failing the whole bake — this is version
                    # skew, not a bad adapter.
                    if dp.target_kind == "bias" and any(
                        c[:-len(".bias")] + ".weight" in base_keys
                        for c in dp.target_candidates if c.endswith(".bias")
                    ):
                        skipped += 1
                        reports.append(_report(dp.diff_key, None, "skipped_missing_bias", lora_path,
                                               detail="base checkpoint has no bias for this target (bias-less variant)"))
                        continue
                    unmatched += 1
                    gate["unmatched"] += 1
                    reports.append(_report(dp.diff_key, None, "unmatched_diff", lora_path))
                    continue
                if len(dp_candidates) > 1:
                    ambiguous += 1
                    reports.append(_report(dp.diff_key, None, "ambiguous_diff", lora_path, candidates=dp_candidates))
                    if strict:
                        gate["unmatched"] += 1
                        continue
                dp_target = dp_candidates[0]
                if protect_token_refiner and is_token_refiner_key(dp_target, architecture):
                    token_refiner_skipped += 1
                    reports.append(_report(dp.diff_key, dp_target, "skipped_token_refiner", lora_path))
                    continue
                if is_preserved(dp_target):
                    skipped += 1
                    reports.append(_report(dp.diff_key, dp_target, "skipped_preserve_diff", lora_path))
                    continue
                base_shape = base_manifest[dp_target].shape
                if tuple(base_shape) != tuple(dp.diff_shape):
                    unmatched += 1
                    gate["unmatched"] += 1
                    reports.append(_report(dp.diff_key, dp_target, "shape_mismatch_diff", lora_path, base_shape=base_shape, diff_shape=dp.diff_shape))
                    continue
                matched_ops.append({
                    "lora_path": lora_path,
                    "strategy": lora_strategy,
                    "diff_key": dp.diff_key,
                    "target_key": dp_target,
                    "category": "diff_patch",
                    "scale": global_strength * lora_strength,
                    "is_diff": True,
                })
                reports.append(_report(dp.diff_key, dp_target, "matched_diff", lora_path, scale=global_strength * lora_strength))

    # Partial-match safety gate: a LoRA whose keys mostly miss the base is
    # almost always a format/architecture mismatch (e.g. split q/k/v adapter
    # against a fused-qkv checkpoint with an unsupporting profile). Silently
    # baking half a LoRA produces a plausible-looking but broken checkpoint,
    # so fail unless the user explicitly opts into partial merges.
    allow_partial = bool(payload.get("allow_partial_unmatched", False))
    for stat in lora_gate:
        if not stat["pairs"]:
            continue
        ratio = stat["unmatched"] / stat["pairs"]
        if stat["unmatched"]:
            yield _log(f"WARNING: {stat['lora']}: {stat['unmatched']}/{stat['pairs']} adapter pairs did not match "
                       f"the base checkpoint ({ratio:.0%}); the baked result will be missing those contributions.\n")
        if ratio >= 0.5 and not allow_partial:
            if comfy_keys is not None:
                raise ValueError(
                    f"{stat['lora']}: ComfyUI would not load {stat['unmatched']} of {stat['pairs']} layers of this LoRA "
                    "(unknown names or wrong shapes), so it is not baked. Check the architecture, run the file through "
                    "'Normalize LoRA' first, or enable 'Allow partial LoRA matches'.")
            raise ValueError(
                f"{stat['lora']}: {stat['unmatched']} of {stat['pairs']} adapter pairs are unmatched "
                f"({ratio:.0%} of this LoRA would be silently dropped). Verify the architecture selection and "
                f"the LoRA file (e.g. split q/k/v adapters need a profile with fused-QKV fan-in), or enable "
                f"'Allow partial LoRA matches' to merge anyway."
            )

    # Built-in Krea 2 unchain: negate txtfusion.projector.weight positions 8–10
    if krea2_unchain and architecture == "Krea 2":
        unchain_target = "txtfusion.projector.weight"
        if unchain_target in base_keys:
            unchain_base_shape = base_manifest[unchain_target].shape
            if tuple(unchain_base_shape) == (1, 12):
                unchain_strength = 1.05
                matched_ops.append({
                    "lora_path": "__builtin_unchain__",
                    "strategy": "Balanced",
                    "diff_key": "__builtin_unchain__",
                    "target_key": unchain_target,
                    "category": "diff_patch",
                    "scale": global_strength * unchain_strength,
                    "is_diff": True,
                    "is_builtin_unchain": True,
                })
                reports.append(_report(unchain_target, unchain_target, "matched_builtin_unchain", "__builtin__", scale=global_strength * unchain_strength))
                yield _log(f"Builtin unchain patch: {unchain_target} positions 8–10 negated (strength={unchain_strength})\n")
            else:
                yield _log(f"Skipping unchain: {unchain_target} shape {unchain_base_shape} != (1, 12)\n")
        else:
            yield _log(f"Skipping unchain: {unchain_target} not found in base checkpoint\n")

    if moss_turbo:
        applied = [op for op in matched_ops if is_moss_turbo_key(op["target_key"])]
        sources = sorted({os.path.basename(op["lora_path"]) for op in applied})
        yield _log(f"MOSS Turbo complete: {len(applied)} timestep-conditioning updates from "
                   f"{', '.join(sources) or 'no adapter'}\n")
        if not applied:
            yield _log("WARNING: MOSS Turbo complete is ON but no adapter carries timestep-conditioning layers.\n")
    if turbo_complete:
        omissions = [r for r in reports if r['status'] not in {'matched', 'matched_diff', 'skipped_token_refiner'}]
        if strict and omissions:
            raise ValueError("H3 Turbo complete required omissions: " + json.dumps(omissions))
        yield _log(f"H3 Turbo application: {'partial' if omissions or token_refiner_skipped else 'complete'}; "
                   f"omissions={len(omissions)} protected_refiner={token_refiner_skipped}\n")
        payload = dict(payload, _h3_turbo_audit={'application': 'partial' if omissions or token_refiner_skipped else 'complete',
                                               'omissions': omissions, 'protected_refiner': token_refiner_skipped})
        if token_refiner_skipped:
            yield _log("WARNING: partial Turbo bake: Protect Token Refiner is ON; runtime parity is not claimed.\n")
    if dry_run:
        # Build per-LoRA summary for dry run (computed but not yet displayed)
        from collections import Counter, defaultdict
        lora_stats = defaultdict(lambda: {"matched": 0, "skipped_preserve": 0, "skipped_strategy": 0, "skipped_decomposed": 0, "skipped_token_refiner": 0, "skipped_duplicate_fanin": 0, "unmatched": 0, "categories": Counter()})
        unmatched_by_lora = defaultdict(list)
        for rpt in reports:
            ln = rpt["lora"]
            st = rpt["status"]
            if st in {"matched", "matched_diff", "matched_builtin_unchain"}:
                lora_stats[ln]["matched"] += 1
                lora_stats[ln]["categories"][rpt.get("category", "?")] += 1
            elif st.startswith("skipped_preserve"):
                lora_stats[ln]["skipped_preserve"] += 1
            elif st == "skipped_token_refiner":
                lora_stats[ln]["skipped_token_refiner"] += 1
            elif st == "skipped_strategy":
                lora_stats[ln]["skipped_strategy"] += 1
            elif st == "skipped_decomposed":
                lora_stats[ln]["skipped_decomposed"] += 1
            elif st == "skipped_duplicate_fanin":
                lora_stats[ln]["skipped_duplicate_fanin"] += 1
            elif st == "skipped_missing_bias":
                lora_stats[ln]["skipped_missing_bias"] = lora_stats[ln].get("skipped_missing_bias", 0) + 1
            else:
                lora_stats[ln]["unmatched"] += 1
                unmatched_by_lora[ln].append(rpt["base_name"])

        summary = {}
        for ln, st in lora_stats.items():
            total_skipped = (st["skipped_preserve"] + st["skipped_strategy"] + st["skipped_decomposed"]
                             + st["skipped_token_refiner"] + st["skipped_duplicate_fanin"]
                             + st.get("skipped_missing_bias", 0))
            summary[ln] = {
                "matched": st["matched"],
                "skipped": total_skipped,
                "skipped_breakdown": {
                    "token_refiner": st["skipped_token_refiner"],
                    "preserve": st["skipped_preserve"],
                    "strategy": st["skipped_strategy"],
                    "decomposed": st["skipped_decomposed"],
                    "duplicate_fanin": st["skipped_duplicate_fanin"],
                    "missing_bias": st.get("skipped_missing_bias", 0),
                },
                "unmatched": st["unmatched"],
                "categories": dict(st["categories"]),
                "unmatched_sample": unmatched_by_lora[ln][:10],
            }

        # Output all reports first (details)
        yield _log(json.dumps({
            "per_lora_summary": summary,
            "reports": reports[:200],
            "report_count": len(reports),
        }, indent=2) + "\n")

        # Quick human-readable summary right before done so it's visible at the bottom.
        yield _log(
            f"Dry run summary: matched={len(matched_ops)} "
            f"skipped_token_refiner={token_refiner_skipped} skipped_preserve={skipped} skipped_strategy={strategy_skipped} "
            f"skipped_decomposed={decomposed_skipped} unmatched={unmatched} ambiguous={ambiguous} "
            f"fused_qkv_fanin={sum(1 for op in matched_ops if op.get('row_span'))} "
            f"duplicate_fanin_skipped={duplicate_fanin_skipped}\n"
        )
        yield _status("Dry run complete")
        yield {"type": "done", "status": "dry-run complete"}
        return

    if extra_tensors:
        yield _log(f"Attention settings carried by the LoRAs are stored in the checkpoint: {len(extra_tensors)} tensors\n")
    if not matched_ops and not extra_tensors:
        yield _log("No matching LoRA tensors to merge; no output written.\n")
        yield {"type": "done", "status": "no matches"}
        return

    output_path = destination(dict(payload, output_path=output_path), derived_name(base_path, "merged"),
                              [base_path] + [spec['path'] for spec in loras])
    source_header, source_data_start = read_header(base_path)
    ops_by_target: Dict[str, List[Dict[str, Any]]] = {}
    for op in matched_ops:
        ops_by_target.setdefault(op["target_key"], []).append(op)

    device_summary = {
        "requested": merge_device,
        "cuda_device": cuda_device,
        "cuda_tensors": 0,
        "cpu_tensors": 0,
        "cuda_unavailable": 0,
        "insufficient_vram": 0,
        "cuda_oom": 0,
    }
    merge_summary = {
        "matched_ops": len(matched_ops),
        "applied_ops": 0,
        "target_tensors": len(ops_by_target),
        "altered_targets": 0,
        "unaltered_targets": 0,
    }

    output_name = os.path.basename(output_path)
    meta = merge_custom_metadata(
        architecture,
        output_name.replace(".safetensors", ""),
        output_path,
        bits="BF16 merged",
        custom_meta=payload.get("custom_metadata"),
        source_metadata=base_metadata,
        preserve_loader_metadata=payload.get("preserve_loader_metadata", True),
    )
    total_tensors = len(base_manifest)
    progress_every = max(1, total_tensors // 100)
    with TensorSpool(output_path) as spool, ExitStack() as stack:
        lora_handles = {
            path: stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            for path in sorted({op["lora_path"] for op in matched_ops if op["lora_path"] != "__builtin_unchain__"}
                               | {path for path, _ in extra_tensors.values()})
        }
        with TensorReader(base_path) as bf:
            bf.plan(key for key in bf.keys() if ops_by_target.get(key) and key not in extra_tensors)
            for index, key in enumerate(bf.keys(), 1):
                if key in extra_tensors:
                    continue
                ops = ops_by_target.get(key)
                if not ops:
                    spool.copy(key, base_path, source_header[key], source_data_start)
                    if index % progress_every == 0 or index == total_tensors:
                        yield _progress(
                            f"LoRA merge: {index}/{total_tensors} tensors "
                            f"({index * 100 // total_tensors}%) · {merge_summary['altered_targets']}/"
                            f"{merge_summary['target_tensors']} targets altered"
                        )
                    continue
                base = bf.get_tensor(key)
                tensor, used_device, fallback_reason = _merge_target_with_policy(
                    base, ops, lora_handles, adaptive, merge_device, cuda_device, vram_headroom_mb,
                    merge_algorithm,
                )
                merge_summary["applied_ops"] += len(ops)
                if _tensor_was_altered(base, tensor):
                    merge_summary["altered_targets"] += 1
                else:
                    merge_summary["unaltered_targets"] += 1
                spool.tensor(key, tensor)
                del base, tensor
                if used_device == "cuda":
                    device_summary["cuda_tensors"] += 1
                else:
                    device_summary["cpu_tensors"] += 1
                if fallback_reason:
                    device_summary[fallback_reason] += 1
                if index % progress_every == 0 or index == total_tensors:
                    yield _progress(
                        f"LoRA merge: {index}/{total_tensors} tensors "
                        f"({index * 100 // total_tensors}%) · {merge_summary['altered_targets']}/"
                        f"{merge_summary['target_tensors']} targets altered"
                    )
        for key, (path, source) in extra_tensors.items():
            spool.tensor(key, lora_handles[path].get_tensor(source))
        recipe_text = _write_recipe(output_path, payload, loras, strategy,
                                    global_strength, adaptive, matched_ops,
                                    skipped, unmatched, ambiguous, device_summary, merge_summary,
                                    strategy_skipped, decomposed_skipped, token_refiner_skipped,
                                    duplicate_fanin_skipped,
                                    render_only=True)
        recipe_path = spool.publish(meta, recipe_text)

    yield _log(
        "LoRA merge device summary: "
        f"requested={device_summary['requested']} cuda={device_summary['cuda_tensors']} "
        f"cpu={device_summary['cpu_tensors']} cuda_unavailable={device_summary['cuda_unavailable']} "
        f"insufficient_vram={device_summary['insufficient_vram']} oom={device_summary['cuda_oom']}\n"
    )
    all_applied = merge_summary["applied_ops"] == merge_summary["matched_ops"]
    yield _log(
        "LoRA merge success summary: "
        f"all_matched_applied={'yes' if all_applied else 'no'} "
        f"altered_targets={merge_summary['altered_targets']}/{merge_summary['target_tensors']} "
        f"applied_ops={merge_summary['applied_ops']}/{merge_summary['matched_ops']}\n"
    )
    if merge_summary["unaltered_targets"]:
        yield _log(f"WARNING: {merge_summary['unaltered_targets']} matched target tensor(s) were not altered. Check zero-strength LoRAs, zero deltas, or strategy multipliers.\n")
    yield _status(f"LoRA merge complete: {merge_summary['altered_targets']}/{merge_summary['target_tensors']} targets altered")


    yield _log(f"Wrote merged checkpoint: {output_path}\n")
    yield _log(f"Wrote merge recipe: {recipe_path}\n")

    # Post-merge match summary (unconditional, for logs and tests).
    yield _log(
        f"Merge report: matched={len(matched_ops)} "
        f"skipped_token_refiner={token_refiner_skipped} skipped_preserve={skipped} skipped_strategy={strategy_skipped} "
        f"skipped_decomposed={decomposed_skipped} unmatched={unmatched} ambiguous={ambiguous} "
        f"fused_qkv_fanin={sum(1 for op in matched_ops if op.get('row_span'))} "
        f"duplicate_fanin_skipped={duplicate_fanin_skipped}\n"
    )

    yield _status("LoRA merge complete")
    yield {"type": "done", "status": "finished"}


def _default_output_path(payload: Dict[str, Any]) -> str:
    output_dir = payload.get("output_dir") or payload.get("models_dir") or os.path.dirname(payload["base_path"])
    output_name = payload.get("output_name") or derived_name(payload["base_path"], "merged")
    if not output_name.endswith(".safetensors"):
        output_name += ".safetensors"
    return os.path.join(output_dir, output_name)


def _log(text: str) -> Dict[str, str]:
    return {"type": "log", "text": text}


def _status(status: str) -> Dict[str, str]:
    return {"type": "status", "status": status}


def _progress(text: str) -> Dict[str, str]:
    return {"type": "progress", "text": text}


def _report(base_name: str, target_key: str | None, status: str, lora_path: str, **extra: Any) -> Dict[str, Any]:
    obj = {"base_name": base_name, "target_key": target_key, "status": status, "lora": os.path.basename(lora_path)}
    obj.update(extra)
    return obj


_SAFETENSORS_DTYPE = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}


def _build_safetensors_header(manifest: Dict[str, Any], metadata: Dict[str, str]) -> bytes:
    header: Dict[str, Any] = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}}
    offset = 0
    for key, info in manifest.items():
        dtype = _safetensors_dtype(info.dtype)
        size = _numel(tuple(info.shape)) * _dtype_size(dtype)
        header[key] = {"dtype": dtype, "shape": list(info.shape), "data_offsets": [offset, offset + size]}
        offset += size
    return json.dumps(header, separators=(",", ":")).encode("utf-8")


def _safetensors_dtype(dtype: str) -> str:
    normalized = dtype.replace("torch.", "").upper()
    aliases = {
        "FLOAT64": "F64",
        "FLOAT32": "F32",
        "FLOAT16": "F16",
        "BFLOAT16": "BF16",
        "INT64": "I64",
        "INT32": "I32",
        "INT16": "I16",
        "INT8": "I8",
        "UINT8": "U8",
        "BOOL": "BOOL",
        "F8_E4M3": "F8_E4M3",
        "F8_E5M2": "F8_E5M2",
        "FLOAT8_E4M3FN": "F8_E4M3",
        "FLOAT8_E5M2": "F8_E5M2",
    }
    if normalized in aliases:
        return aliases[normalized]
    if normalized in set(aliases.values()):
        return normalized
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def _dtype_size(dtype: str) -> int:
    sizes = {
        "BOOL": 1,
        "U8": 1,
        "I8": 1,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "I16": 2,
        "I32": 4,
        "I64": 8,
        "F16": 2,
        "BF16": 2,
        "F32": 4,
        "F64": 8,
    }
    return sizes[dtype]


def _write_tensor_bytes(out_f: Any, tensor: torch.Tensor) -> None:
    contiguous = tensor.detach().cpu().contiguous()
    contiguous.view(torch.uint8).numpy().tofile(out_f)


def _tensor_was_altered(before: torch.Tensor, after: torch.Tensor) -> bool:
    return not torch.equal(before.detach().cpu(), after.detach().cpu())


def _normalize_merge_algorithm(value: str | None) -> str:
    algorithm = (value or "additive").strip().lower()
    if algorithm == "graviton":
        raise ValueError("GRAVITON was removed from LoRA merging because it gave the same result as additive; use additive or comfyui")
    if algorithm not in {"comfyui", "additive", "consensus"}:
        raise ValueError(f"merge_algorithm must be comfyui, additive, or consensus; got {value!r}")
    return algorithm


def _normalize_merge_device(value: str | None) -> str:
    device = (value or "auto").strip().lower()
    if device not in {"cpu", "auto", "cuda"}:
        raise ValueError(f"merge_device must be one of cpu, auto, cuda; got {value!r}")
    return device


def _validate_lora_strengths(loras: List[Dict[str, Any]], global_strength: float) -> None:
    """Reject unsafe LoRA strengths before touching the checkpoint.

    Extremely high strengths can overwhelm Krea 2 gate/MLP tensors and produce
    black images while still looking like a technically successful merge. Keep
    the effective strength bounded and fail loudly instead of writing a broken
    checkpoint.
    """
    for spec in loras:
        lora_path = os.path.realpath(os.path.expanduser(spec.get("path", "")))
        strength = float(spec.get("strength", 1.0))
        effective = global_strength * strength
        if not math.isfinite(effective):
            raise ValueError("adapter strengths must be finite")
        if abs(effective) > MAX_EFFECTIVE_LORA_STRENGTH:
            name = os.path.basename(lora_path) or "LoRA"
            raise ValueError(
                f"{name} effective strength {effective:g} exceeds safe limit "
                f"±{MAX_EFFECTIVE_LORA_STRENGTH:g}. Reduce per-LoRA/global strength before merging."
            )


def _cuda_available(device: str) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        torch.device(device)
        return True
    except (RuntimeError, ValueError):
        return False


def _vram_free_total(device: str) -> Tuple[int, int]:
    """Return (free, total) VRAM bytes on `device`. Returns (0, 0) if the query
    fails (e.g. driver OOM on a busy GPU, no CUDA, or transient cuMemGetInfo error) —
    callers then treat CUDA as unavailable and fall back to CPU."""
    try:
        return torch.cuda.mem_get_info(device)
    except Exception:
        return 0, 0


def _estimate_lora_merge_peak_bytes(base_shape: Tuple[int, ...], down_shape: Tuple[int, ...], up_shape: Tuple[int, ...]) -> int:
    target_numel = _numel(base_shape)
    down_numel = _numel(down_shape)
    up_numel = _numel(up_shape)
    return target_numel * 4 * 4 + down_numel * 4 + up_numel * 4


def _numel(shape: Tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def _has_cuda_headroom(device: str, estimated_bytes: int, headroom_mb: int) -> bool:
    free_bytes, _ = _vram_free_total(device)
    return free_bytes > estimated_bytes + max(headroom_mb, 0) * 1024 * 1024


def _delta_shape(down_shape: Tuple[int, ...], up_shape: Tuple[int, ...], kind: str = "lora") -> Tuple[int, ...]:
    if kind == "lokr":
        # Direct LoKr factors: delta = kron(w1, w2). For linear layers
        # w1=(out_l, in_m), w2=(out_k, in_n) → full weight (out_l*out_k, in_m*in_n).
        if len(down_shape) == 2 and len(up_shape) == 2:
            return (down_shape[0] * up_shape[0], down_shape[1] * up_shape[1])
        return tuple(int(v) for v in (down_shape[i] * up_shape[i] for i in range(min(len(down_shape), len(up_shape)))))
    if len(down_shape) == 2 and len(up_shape) == 2:
        return (up_shape[0], down_shape[1])
    return up_shape[:-1] + down_shape[1:]


_QKV_SLOT = {"q": 0, "k": 1, "v": 2}


def _fused_qkv_plan(pair, base_keys, base_manifest):
    """Map a split q/k/v adapter pair onto a fused ``*.qkv`` base tensor.

    Returns ``(fused_target_key, (row_start, row_end))`` or None. Only plain
    rank-r LoRA pairs qualify, the fused matrix must be exactly three equal
    row slots (uniform MHA: q|k|v concatenation, as in MOSS Image), and the
    column counts must match.
    """
    if getattr(pair, "kind", "lora") != "lora":
        return None
    for cand in pair.target_candidates:
        if not cand.endswith(".weight"):
            continue
        stem = cand[: -len(".weight")]
        leaf = stem.rsplit(".", 1)[-1]
        if leaf not in _QKV_SLOT:
            continue
        fused = stem[: len(stem) - len(leaf) - 1] + ".qkv.weight"
        if fused not in base_keys:
            continue
        target_shape = tuple(base_manifest[fused].shape)
        delta = _delta_shape(pair.down_shape, pair.up_shape, "lora")
        if len(target_shape) != 2 or len(delta) != 2:
            continue
        rows, cols = delta
        if cols != target_shape[1] or target_shape[0] != 3 * rows:
            continue
        slot = _QKV_SLOT[leaf]
        return fused, (slot * rows, (slot + 1) * rows)
    return None


def _delta_for_op(op: Dict[str, Any], down: torch.Tensor, up: torch.Tensor,
                  target_shape: Tuple[int, ...], kind: str = "lora") -> torch.Tensor:
    """Compute a scaled-patch delta: for fused-QKV fan-in ops the (small)
    up factor is zero-padded to the fused row count so every merge path
    (CPU/CUDA/consensus) keeps using the plain full-shape math."""
    span = op.get("row_span")
    if span and (up.shape[0], down.shape[1]) != tuple(target_shape[:2]):
        padded = torch.zeros(target_shape[0], up.shape[1], dtype=up.dtype, device=up.device)
        padded[span[0]:span[1]] = up
        up = padded
    return _compute_delta(down, up, tuple(target_shape), kind)


def _compute_delta(down: torch.Tensor, up: torch.Tensor, target_shape: Tuple[int, ...], kind: str = "lora") -> torch.Tensor:
    if down.ndim == 2 and up.ndim == 2:
        if kind == "lokr":
            # ComfyUI parity (lokr.py): delta = kron(w1, w2) reshaped to the
            # base weight shape. Here down_key=w1 and up_key=w2, so kron(down, up).
            # NOTE: kron is NOT commutative in layout — order matters.
            delta = torch.kron(down, up).reshape(target_shape)
        else:
            delta = up @ down
    else:
        raise ValueError(f"Only 2D LoRA tensors are supported initially, got {tuple(down.shape)} and {tuple(up.shape)}")
    if tuple(delta.shape) != target_shape:
        raise ValueError(f"Delta shape {tuple(delta.shape)} does not match target {tuple(target_shape)}")
    return delta


def _merge_target_cpu(base: torch.Tensor, ops: List[Dict[str, Any]], lora_handles: Dict[str, Any], adaptive: bool) -> torch.Tensor:
    original_dtype = base.dtype
    # Round to the checkpoint dtype once at the end; rounding per LoRA accumulates error.
    merged = base.to(torch.float32, copy=True)
    for op in ops:
        if op.get("is_builtin_unchain"):
            # Built-in Krea 2 unchain: multiply positions 8–10 by (1 + scale)
            # Equivalent to adding a diff equal to the base value * scale
            for pos in [8, 9, 10]:
                merged[0, pos] = merged[0, pos] * (1 + op["scale"])
        elif op.get("is_diff"):
            # Direct additive delta (ComfyUI .diff format) — no matrix multiply, no adaptive
            lf = lora_handles[op["lora_path"]]
            diff = lf.get_tensor(op["diff_key"]).to(torch.float32)
            merged = merged + diff * op["scale"]
        else:
            lf = lora_handles[op["lora_path"]]
            down = lf.get_tensor(op["down_key"]).to(torch.float32)
            up = lf.get_tensor(op["up_key"]).to(torch.float32)
            kind = op.get("kind", "lora")
            delta = _delta_for_op(op, down, up, merged.shape, kind)
            scale = op["scale"] * _alpha_scale(lf, op["alpha_key"], op["rank"], kind)
            if adaptive:
                scale *= _adaptive_multiplier(merged, delta)
            merged = merged + delta * scale
    return merged.to(original_dtype)


def _merge_target_cuda(base: torch.Tensor, ops: List[Dict[str, Any]], lora_handles: Dict[str, Any], adaptive: bool, device: str) -> torch.Tensor:
    original_dtype = base.dtype
    target_shape = tuple(base.shape)
    with torch.no_grad():
        merged = base.to(device).to(torch.float32)
        for op in ops:
            if op.get("is_builtin_unchain"):
                # Built-in Krea 2 unchain: multiply positions 8–10 by (1 + scale)
                for pos in [8, 9, 10]:
                    merged[0, pos] = merged[0, pos] * (1 + op["scale"])
            elif op.get("is_diff"):
                # Direct additive delta
                lf = lora_handles[op["lora_path"]]
                diff = lf.get_tensor(op["diff_key"]).to(device=device, dtype=torch.float32)
                merged = merged + diff * op["scale"]
                del diff
            else:
                lf = lora_handles[op["lora_path"]]
                down = lf.get_tensor(op["down_key"]).to(device=device, dtype=torch.float32)
                up = lf.get_tensor(op["up_key"]).to(device=device, dtype=torch.float32)
                kind = op.get("kind", "lora")
                delta = _delta_for_op(op, down, up, target_shape, kind)
                scale = op["scale"] * _alpha_scale(lf, op["alpha_key"], op["rank"], kind)
                if adaptive:
                    scale *= _adaptive_multiplier(merged, delta)
                merged = merged + delta * scale
                del down, up, delta
        result = merged.to(original_dtype).cpu()
        del merged
        return result


def _materialize_effective_delta(op: Dict[str, Any], lora_handles: Dict[str, Any], target_shape: Tuple[int, ...], device: str) -> torch.Tensor:
    if op.get("is_diff"):
        lf = lora_handles[op["lora_path"]]
        return lf.get_tensor(op["diff_key"]).to(device=device, dtype=torch.float32) * op["scale"]
    lf = lora_handles[op["lora_path"]]
    down = lf.get_tensor(op["down_key"]).to(device=device, dtype=torch.float32)
    up = lf.get_tensor(op["up_key"]).to(device=device, dtype=torch.float32)
    kind = op.get("kind", "lora")
    delta = _delta_for_op(op, down, up, target_shape, kind)
    return delta * op["scale"] * _alpha_scale(lf, op["alpha_key"], op["rank"], kind)


def _merge_target_consensus(base: torch.Tensor, ops: List[Dict[str, Any]], lora_handles: Dict[str, Any], device: str) -> torch.Tensor:
    from core.consensus_merge import factor_delta_rows
    original_dtype = base.dtype
    shape = tuple(base.shape)
    result = torch.empty_like(base, device='cpu')
    for start in range(0, shape[0], 256):
        end = min(shape[0], start + 256)
        deltas = []
        for op in ops:
            handle = lora_handles[op['lora_path']]
            if op.get('is_diff'):
                delta = handle.get_slice(op['diff_key'])[start:end].to(device=device, dtype=torch.float32) * op['scale']
            else:
                kind = op.get('kind', 'lora')
                span = op.get('row_span')
                if span:
                    rows = torch.zeros((end - start,) + tuple(base.shape[1:]), device=device, dtype=torch.float32)
                    lo, hi = max(start, span[0]), min(end, span[1])
                    if hi > lo:
                        rows[lo - start:hi - start] = factor_delta_rows(
                            handle, op['down_key'], op['up_key'], lo - span[0], hi - span[0], kind, device
                        ).reshape((hi - lo,) + tuple(base.shape[1:]))
                    delta = rows
                else:
                    delta = factor_delta_rows(handle, op['down_key'], op['up_key'], start, end, kind, device)
                delta *= op['scale'] * _alpha_scale(handle, op['alpha_key'], op['rank'], kind)
            deltas.append(delta.reshape(end-start, -1))
        merged_delta = deltas[0] if len(deltas) == 1 else merge_consensus_rows(torch.stack(deltas))
        result[start:end] = (base[start:end].to(device=device, dtype=torch.float32) +
                            merged_delta.reshape(base[start:end].shape)).to(device='cpu', dtype=original_dtype)
    return result


def _merge_target_with_policy(base: torch.Tensor, ops: List[Dict[str, Any]], lora_handles: Dict[str, Any], adaptive: bool, policy: str, device: str, headroom_mb: int, algorithm: str = "additive") -> Tuple[torch.Tensor, str, str | None]:
    def merge_on(target_device: str) -> torch.Tensor:
        if algorithm == "comfyui":
            from core.comfy_stack import apply_stack
            return apply_stack(base, ops, lora_handles, target_device)
        if algorithm == "consensus":
            return _merge_target_consensus(base, ops, lora_handles, target_device)
        if target_device == "cpu":
            return _merge_target_cpu(base, ops, lora_handles, adaptive)
        return _merge_target_cuda(base, ops, lora_handles, adaptive, target_device)

    if policy == "cpu":
        return merge_on("cpu"), "cpu", None
    if not _cuda_available(device):
        return merge_on("cpu"), "cpu", "cuda_unavailable"

    estimated = 0
    for op in ops:
        if algorithm == "comfyui":  # weight, delta and DoRA scratch; factors are small beside them
            estimated = base.numel() * 4 * 6
            break
        if op.get("is_diff"):
            diff_bytes = base.numel() * 4
            estimated = estimated + diff_bytes if algorithm == "consensus" else max(estimated, diff_bytes)
            continue
        lf = lora_handles[op["lora_path"]]
        down_shape = tuple(lf.get_slice(op["down_key"]).get_shape())
        up_shape = tuple(lf.get_slice(op["up_key"]).get_shape())
        estimate = _estimate_lora_merge_peak_bytes(tuple(base.shape), down_shape, up_shape)
        estimated = estimated + estimate if algorithm == "consensus" else max(estimated, estimate)
    if not _has_cuda_headroom(device, estimated, headroom_mb):
        return merge_on("cpu"), "cpu", "insufficient_vram"

    try:
        return merge_on(device), "cuda", None
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return merge_on("cpu"), "cpu", "cuda_oom"


def _alpha_scale(lf: safe_open, alpha_key: str | None, rank: int, kind: str = "lora") -> float:
    if kind == "lokr":
        # ComfyUI parity (lokr.calculate_weight): for direct w1/w2 factors the
        # decomposed rank `dim` is None, so the stored .alpha scalar is ignored
        # and the multiplier is 1.0. This also neutralizes the `alpha=inf`
        # sentinel some LoKr trainers write (which would otherwise → NaN).
        return 1.0
    if not alpha_key:
        return 1.0
    alpha = float(lf.get_tensor(alpha_key).reshape(-1)[0].item())
    if not math.isfinite(alpha):
        # Non-finite sentinel (inf/NaN) — treat as no alpha scaling rather than
        # propagating NaN through every merged tensor.
        return 1.0
    return alpha / max(rank, 1)


def _adaptive_multiplier(base: torch.Tensor, delta: torch.Tensor) -> float:
    base_norm = float(torch.linalg.vector_norm(base.to(torch.float32)).item())
    delta_norm = float(torch.linalg.vector_norm(delta.to(torch.float32)).item())
    if base_norm <= 1e-8 or delta_norm <= 1e-8:
        return 1.0
    ratio = delta_norm / base_norm
    target = 0.08
    mult = target / max(min(ratio, 1.0), 1e-4)
    return max(0.25, min(mult, 2.0))


def _write_recipe(output_path: str, payload: Dict[str, Any],
                  loras: List[Dict[str, Any]], strategy: str,
                  global_strength: float, adaptive: bool,
                  matched_ops: List[Dict[str, Any]],
                  skipped: int, unmatched: int, ambiguous: int,
                  device_summary: Dict[str, Any] | None = None,
                  merge_summary: Dict[str, Any] | None = None,
                  strategy_skipped: int = 0,
                  decomposed_skipped: int = 0,
                  token_refiner_skipped: int = 0,
                  duplicate_fanin_skipped: int = 0,
                  *, render_only: bool = False) -> str:
    """Write a human-readable merge recipe .txt next to the checkpoint."""
    import datetime

    recipe_path = recipe_path_for(output_path)
    base_path = payload.get("base_path", "unknown")
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    architecture = payload.get("architecture", "LTX-2.3")
    dry_run = bool(payload.get("dry_run"))
    strict = bool(payload.get("strict_matching"))
    krea2_unchain = bool(payload.get("krea2_unchain", False))

    lines = [
        "=" * 64,
        "  DaSiWa LoRA Merge Recipe",
        "=" * 64,
        "",
        f"Date:              {now}",
        f"Output:            {os.path.basename(output_path)}",
        f"Base checkpoint:   {base_path}",
        f"Architecture:      {architecture}",
        f"Default strategy:  {strategy}",
        f"Merge algorithm:   {_normalize_merge_algorithm(payload.get('merge_algorithm'))}",
        f"Global strength:   {global_strength}",
        f"Adaptive scaling:  {'yes' if adaptive else 'no'}",
        f"Dry run first:     {'yes' if dry_run else 'no'}",
        f"Strict matching:   {'yes' if strict else 'no'}",
        f"Allow partial LoRA matches: {'yes' if payload.get('allow_partial_unmatched') else 'no'}",
        f"Krea2 unchain:     {'yes' if krea2_unchain else 'no'}",
        f"Protect Token Refiner: {'yes' if payload.get('protect_token_refiner', False) else 'no'}",
        f"H3 Turbo complete: {'yes' if payload.get('h3_turbo_complete', False) else 'no'}",
        f"MOSS Turbo complete: {'yes' if payload.get('moss_turbo_complete', False) else 'no'}",
        f"Preserve loader metadata: {'yes' if payload.get('preserve_loader_metadata', True) else 'no'}",
        "",
        "-" * 64,
        "  LoRAs",
        "-" * 64,
        "",
    ]

    for i, spec in enumerate(loras, 1):
        lora_name = os.path.realpath(os.path.expanduser(spec["path"]))
        lora_strength = spec.get("strength", "1.0")
        lora_strategy = spec.get("strategy") or strategy
        lines.append(f"  {i}. {lora_name}")
        lines.append(f"     Strength:  {lora_strength}")
        lines.append(f"     Strategy:  {lora_strategy}")
        lines.append("")

    lines.extend([
        "-" * 64,
        "  Merge Summary",
        "-" * 64,
        "",
        f"  Matched tensors:  {len(matched_ops)}",
        f"  Skipped (Token Refiner): {token_refiner_skipped}",
        f"  Skipped (preserve): {skipped}",
        f"  Skipped (strategy): {strategy_skipped}",
        f"  Skipped (LoKr factorized): {decomposed_skipped}",
        f"  Unmatched:        {unmatched}",
        f"  Ambiguous:        {ambiguous}",
        f"  Fused-QKV fan-in pairs: {sum(1 for op in matched_ops if op.get('row_span'))}",
        f"  Duplicate fan-in skipped: {duplicate_fanin_skipped}",
        "",
    ])

    # Per-LoRA tensor breakdown
    by_lora: Dict[str, List[Dict[str, Any]]] = {}
    for op in matched_ops:
        by_lora.setdefault(os.path.basename(op["lora_path"]), []).append(op)

    if by_lora:
        lines.append("-" * 64)
        lines.append("  Per-LoRA Tensor Details")
        lines.append("-" * 64)
        lines.append("")

        for lora_name, ops in by_lora.items():
            lines.append(f"  {lora_name}  ({len(ops)} tensors merged)")
            # Group by category
            by_cat: Dict[str, int] = {}
            for op in ops:
                cat = op.get("category", "unknown")
                by_cat[cat] = by_cat.get(cat, 0) + 1
            for cat, count in sorted(by_cat.items()):
                lines.append(f"    {cat}: {count}")
            lines.append("")

    lines.extend([
        "-" * 64,
        "  Reproduce this merge",
        "-" * 64,
        "",
        "  1. Select the base checkpoint listed above.",
        "  2. Add each LoRA with the same strength and strategy.",
        "  3. Set global strength and adaptive scaling as shown.",
        "  4. Run the merge in DaSiWa Quant Station (LoRA Merge mode).",
        "",
        "=" * 64,
    ])

    if payload.get('_h3_turbo_audit'):
        lines.extend(['H3 Turbo source audit:', json.dumps(payload['_h3_turbo_audit'], indent=2)])
    text = '\n'.join(lines) + '\n'
    if render_only:
        return text
    with open(recipe_path, "w") as f:
        f.write(text)

    return recipe_path
