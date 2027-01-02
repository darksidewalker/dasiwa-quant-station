"""Architecture-aware LoRA normalization into canonical ComfyUI-native form.

Standardizes, for WAN 2.2 / LTX-2.3 / LTX-2.5 / Krea 2 / MiniMax H3 (MOSS has its own
engine with exact fused-QKV stacking):

1. Naming: kohya `lora_unet_*`, PEFT/Diffusers named adapters
   (`lora_A.<name>.weight`), `base_model.model.` / `model.` /
   `diffusion_model.` prefixes -> the checkpoint's own key convention.
2. Alpha: folded into the B factor; the output carries no .alpha keys, so
   strength semantics are unambiguous everywhere.
3. Types: factorized LoKr (lokr_w1_a/b, lokr_w2_a/b) is materialized into a
   direct LoKr (lokr_w1/w2) — previously "reported but unsupported". With
   `diff_to_lora_energy` set, direct .diff patches are additionally SVD'd
   into standard LoRA pairs (lossy, rank chosen by energy).

Everything except the optional .diff->LoRA SVD and forced LoKr->LoRA SVD is
lossless key renaming/scaling; the delta math is untouched.
"""
import json
import os
from typing import Any, Dict, Iterable, List

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from core.output_naming import derived_name
from core.safetensors_stream import destination
from utils.lora_inspector import discover_diff_patches, discover_lora_pairs, read_safetensors_manifest

# Canonical target-key conventions per supported architecture. `weak`
# patterns are checkpoint-shaped but shared between arches (blocks.*);
# `strong` patterns are architecture-specific leaves used to break ties
# during auto-detection.
_CANONICAL_PATTERNS = {
    "WAN 2.2": {"weak": [r"^blocks\.", r"^text_embedding\.", r"^time_projection\.", r"^head\.",
                          r"^patch_embedding\.", r"^time_embedding\."],
                 "strong": [r"^blocks\.\d+\.(?:self|cross)_attn\.", r"^blocks\.\d+\.ffn\.[02](?:\.|$)"]},
    "LTX-2.3": {"weak": [r"^model\.diffusion_model\."],
                 "strong": [r"^model\.diffusion_model\.transformer_blocks\."]},
    # LTX-2.5 ships bare keys (no model.diffusion_model. prefix):
    # transformer_blocks.*, adaln_single variants, connectors, IO modules.
    "LTX-2.5": {"weak": [r"^transformer_blocks\.", r"^[^.]*adaln_single\.", r"^[^.]*_embeddings_connector\.",
                          r"^(audio_)?(patchify_proj|proj_out|scale_shift_table)", r"^keyframes_abs_pos_embedding$"],
                 "strong": [r"^transformer_blocks\.\d+\.attn\d+\.to_[qkv]", r"^transformer_blocks\.\d+\.ff\.net\.[02]"]},
    "Krea 2": {"weak": [r"^blocks\.", r"^txtfusion\.", r"^(first|last)\.", r"^(tmlp|tproj|txtmlp)\.\d+\."],
                "strong": [r"\.attn\.(wq|wk|wv|wo)(?:\.|$)", r"\.mlp\.(gate|up|down)(?:\.|$)", r"^txtfusion\."]},
    "MiniMax H3": {"weak": [r"^blocks\.", r"^token_refiner\.", r"^adaln_t_table$", r"^time_embedder\.",
                             r"^final_layer\.", r"^audio_patch_proj\.", r"^adaln_(?:linear|table)\."],
                    "strong": [r"\.attn\.(qkv_proj|out_proj)(?:\.|$)", r"\.mlp\.fc[12](?:\.|$)", r"^token_refiner\."]},
}


def _patterns(architecture: str, kind: str):
    import re
    entry = _CANONICAL_PATTERNS.get(architecture) or {"weak": [], "strong": []}
    return [re.compile(p) for p in entry[kind]]


def _log(text: str) -> Dict[str, str]:
    return {"type": "log", "text": text}


def _status(status: str) -> Dict[str, str]:
    return {"type": "status", "status": status}


def _canonical_for(architecture: str, pair) -> str:
    # Weak patterns are checkpoint-shaped (^anchored); strong patterns are
    # detection-only and would happily match a `base_model.model.`-prefixed
    # candidate, which is exactly what must NOT be emitted.
    patterns = _patterns(architecture, "weak")
    for cand in pair.target_candidates:
        if any(p.search(cand) for p in patterns):
            return cand[: -len(".weight")] if cand.endswith(".weight") else cand
    return ""


def _detect_architecture(candidates: List[str]) -> str:
    best, best_score = "", 0
    for arch in _CANONICAL_PATTERNS:
        weak, strong = _patterns(arch, "weak"), _patterns(arch, "strong")
        score = 0
        for c in candidates:
            if any(p.search(c) for p in strong):
                score += 3
            elif any(p.search(c) for p in weak):
                score += 1
        if score > best_score:
            best, best_score = arch, score
    return best


def _alpha_scale(handle, alpha_key: str | None, rank: int) -> float:
    if not alpha_key:
        return 1.0
    value = float(handle.get_tensor(alpha_key).reshape(-1)[0].item())
    return value / max(rank, 1) if torch.isfinite(torch.tensor(value)) else 1.0


def _materialize_lokr(handle, base: str) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Direct factors from LoKr factorization: w = B @ A.

    Convention anchor: this repo treats direct factors as w1 [out_a, in_a]
    (see ComfyUI-parity kron in the merge engine), and factorized
    lokr_w1_a [in_a, r] / lokr_w1_b [out_a, r] must reproduce that shape
    under B @ A — identical to kohya/musubi-sd's lokr_up @ lokr_down."""
    try:
        w1_a = handle.get_tensor(f"{base}.lokr_w1_a")
        w1_b = handle.get_tensor(f"{base}.lokr_w1_b")
        w2_a = handle.get_tensor(f"{base}.lokr_w2_a")
        w2_b = handle.get_tensor(f"{base}.lokr_w2_b")
    except KeyError:
        return None
    if f"{base}.lokr_t2" in list(handle.keys()):
        return None  # t2-remixed LoKr stays unsupported; renaming it would lie
    w1 = w1_b.to(torch.float32) @ w1_a.to(torch.float32)
    w2 = w2_b.to(torch.float32) @ w2_a.to(torch.float32)
    if w1.ndim != 2 or w2.ndim != 2:
        return None
    return w1, w2


def run_lora_normalize(payload: Dict[str, Any]) -> Iterable[Dict[str, str]]:
    input_path = os.path.realpath(os.path.expanduser(payload["input_path"]))
    architecture = payload.get("architecture") or ""
    raw_out = str(payload.get("output_path") or "").strip()
    if raw_out and not raw_out.endswith(".safetensors"):
        raw_out += ".safetensors"
    output_path = os.path.realpath(os.path.expanduser(raw_out)) if raw_out else ""
    dry_run = bool(payload.get("dry_run", False))
    diff_energy = payload.get("diff_to_lora_energy")
    diff_energy = float(diff_energy) if diff_energy else None
    if diff_energy is not None and not 0.0 < diff_energy <= 1.0:
        raise ValueError("diff_to_lora_energy must be in (0, 1]")
    lokr_to_lora_energy = payload.get("lokr_to_lora_energy")
    lokr_to_lora_energy = float(lokr_to_lora_energy) if lokr_to_lora_energy else None
    if lokr_to_lora_energy is not None and not 0.0 < lokr_to_lora_energy <= 1.0:
        raise ValueError("lokr_to_lora_energy must be in (0, 1]")

    manifest = read_safetensors_manifest(input_path)
    if not manifest:
        raise ValueError(f"empty safetensors file: {input_path}")
    pairs = discover_lora_pairs(manifest)
    diff_keys = [k for k in manifest if k.endswith((".diff", ".diff_b"))]
    if not pairs and not diff_keys:
        raise ValueError(f"no LoRA/LoKr/.diff pairs detected in {input_path}")

    if not architecture:
        architecture = _detect_architecture([c for p in pairs for c in p.target_candidates])
        yield _log(f"Auto-detected normalization target architecture: {architecture or 'UNKNOWN'}\n")
    if architecture not in _CANONICAL_PATTERNS:
        raise ValueError(f"architecture must be one of {sorted(_CANONICAL_PATTERNS)} for generic normalization; "
                         "MOSS Image uses the dedicated MOSS LoRA converter")

    stats = {"renamed": 0, "kept": 0, "lokr_materialized": 0, "diffs": 0, "diff_to_lora": 0, "unmapped": []}
    out_tensors: Dict[str, torch.Tensor] = {}
    with safe_open(input_path, framework="pt", device="cpu") as handle:
        for pair in pairs:
            name = _canonical_for(architecture, pair)
            if not name:
                stats["unmapped"].append(pair.base_name)
                continue
            if pair.kind == "lokr_decomposed":
                factors = _materialize_lokr(handle, pair.base_name)
                if factors is None:
                    stats["unmapped"].append(pair.base_name + " (lokr factors incomplete or t2-remixed)")
                    continue
                w1, w2 = factors
                out_tensors[f"{name}.lokr_w1"] = w1.to(torch.bfloat16)
                out_tensors[f"{name}.lokr_w2"] = w2.to(torch.bfloat16)
                if lokr_to_lora_energy:
                    from core.adapter_factorization import factorize_lora
                    merged = torch.kron(w1, w2)
                    a, b, report = factorize_lora(merged, max_rank=0, energy=lokr_to_lora_energy)
                    out_tensors.pop(f"{name}.lokr_w1")
                    out_tensors.pop(f"{name}.lokr_w2")
                    out_tensors[f"{name}.lora_A.weight"] = a.to(torch.bfloat16)
                    out_tensors[f"{name}.lora_B.weight"] = b.to(torch.bfloat16)
                    stats["diff_to_lora"] += 0  # LoKr handling counted separately below
                    stats["lokr_to_lora"] = stats.get("lokr_to_lora", 0) + 1
                else:
                    stats["lokr_materialized"] += 1
                continue
            if pair.kind == "lokr":
                out_tensors[f"{name}.lokr_w1"] = handle.get_tensor(pair.down_key)
                out_tensors[f"{name}.lokr_w2"] = handle.get_tensor(pair.up_key)
                stats["kept"] += 1
                continue
            a = handle.get_tensor(pair.down_key).to(torch.float32)
            b = handle.get_tensor(pair.up_key).to(torch.float32)
            scale = _alpha_scale(handle, pair.alpha_key, pair.rank)
            out_tensors[f"{name}.lora_A.weight"] = a.to(torch.bfloat16)
            out_tensors[f"{name}.lora_B.weight"] = (b * scale).to(torch.bfloat16)
            if pair.base_name != name or pair.alpha_key:
                stats["renamed"] += 1
            else:
                stats["kept"] += 1
        for key in diff_keys:
            stem = key[: -len(".diff_b") if key.endswith(".diff_b") else -len(".diff")]
            patch = next(p for p in discover_diff_patches({key: manifest[key]}))
            canon_rx = _patterns(architecture, "weak")
            name = next((c[: -len(".weight")] if c.endswith(".weight") else c
                         for c in patch.target_candidates
                         if any(p.search(c) for p in canon_rx)), "")
            if not name:
                stats["unmapped"].append(key)
                continue
            if diff_energy:
                from core.adapter_factorization import factorize_lora
                d = handle.get_tensor(key).to(torch.float32)
                if d.ndim != 2:
                    out_tensors[key] = handle.get_tensor(key)
                else:
                    a, b, report = factorize_lora(d, max_rank=0, energy=diff_energy)
                    out_tensors[f"{name}.lora_A.weight"] = a.to(torch.bfloat16)
                    out_tensors[f"{name}.lora_B.weight"] = b.to(torch.bfloat16)
                    stats["diff_to_lora"] += 1
            else:
                out_tensors[key if key.startswith(name) else f"{name}{key[len(stem):]}"] = handle.get_tensor(key)
                stats["diffs"] += 1

    if stats["unmapped"]:
        yield _log(f"WARNING: {len(stats['unmapped'])} inputs did not map to canonical {architecture} keys and were "
                   f"dropped: {json.dumps(stats['unmapped'][:10])}\n")
    yield _log(f"LoRA normalize plan ({architecture}): {len(out_tensors)} tensors | "
               f"renamed/alpha-folded: {stats['renamed']} | kept: {stats['kept']} | "
               f"LoKr materialized: {stats['lokr_materialized']} | LoKr->LoRA SVD: {stats.get('lokr_to_lora', 0)} | "
               f"diffs kept: {stats['diffs']} | diffs->LoRA SVD: {stats['diff_to_lora']}\n")
    if dry_run:
        yield _status("Dry run complete")
        yield {"type": "done", "status": "dry-run complete"}
        return
    if not out_tensors:
        yield _log("Nothing mapped; no output written.\n")
        yield {"type": "done", "status": "no matches"}
        return
    output_path = destination(dict(payload, output_path=output_path), derived_name(input_path, 'norm'), [input_path])
    save_file(out_tensors, output_path, metadata={"lora_normalize": json.dumps({
        "source": os.path.basename(input_path), "architecture": architecture,
        "diff_to_lora_energy": diff_energy, "lokr_to_lora_energy": lokr_to_lora_energy,
        "stats": stats,
    })})
    yield _log(f"Wrote normalized LoRA: {output_path}\n")
    yield _status("LoRA normalize complete")
    yield {"type": "done", "status": "finished"}
