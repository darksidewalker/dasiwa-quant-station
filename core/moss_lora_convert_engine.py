"""Normalize MOSS Image LoRAs into one fused-QKV standard format.

MOSS LoRAs in the wild come in three key flavors (ai-toolkit split q/k/v,
direct fused qkv, kohya underscore names, PEFT named adapters) and only the
fused form matches the model's real `layers.N.proj.qkv` modules, so split
adapters are silently dead in ComfyUI live-LoRA mode.

This engine rewrites every adapter into the canonical fused form WITHOUT a
base checkpoint. The q/k/v → qkv stacking is exact linear algebra:

    A_out = [Aq; Ak; Av]                     (rows: rank_q+rank_k+rank_v)
    B_out = block-column placement of Bq/Bk/Bv in the q/k/v row bands

so B_out @ A_out == Bq@Aq ⊕ Bk@Ak ⊕ Bv@Av with zero reconstruction loss.
An optional SVD re-rank trades exactness for size. When a file carries both
a direct .qkv pair and split q/k/v pairs for the same layer (musubi/kohya
exports do), the split pairs are skipped — the same duplicate rule the
checkpoint baker applies, so converter output and baked checkpoints agree.
"""
import json
import os
import re
from typing import Any, Dict, Iterable, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from core.output_naming import derived_name
from core.safetensors_stream import destination
from utils.lora_inspector import discover_lora_pairs, read_safetensors_manifest

_MOSS_TARGET = re.compile(r"^layers\.\d+\.proj\.(qkv|q|k|v|o|ffn_up_gate|ffn_down)$")
# Optional text conditioning path (keep_text_part): the text_embedder refiner,
# same fused-qkv layout as the DiT layers.
_MOSS_TEXT_TARGET = re.compile(
    r"^text_embedder\.(proj|blocks\.\d+\.(qkv|q|k|v|proj|ffn_up|ffn_gate|ffn_down))$")
_QKV_SLOTS = {"q": 0, "k": 1, "v": 2}


def _log(text: str) -> Dict[str, str]:
    return {"type": "log", "text": text}


def _status(status: str) -> Dict[str, str]:
    return {"type": "status", "status": status}


def _canonical_name(pair, target=_MOSS_TARGET) -> str:
    """Collapse every naming flavor to the native module name (no .weight)."""
    for cand in pair.target_candidates:
        value = cand[: -len(".weight")] if cand.endswith(".weight") else cand
        if value.startswith("diffusion_model."):
            value = value[len("diffusion_model."):]
        if target.match(value):
            return value
    return ""


def _alpha_scale(handle, alpha_key: str | None, rank: int) -> float:
    if not alpha_key:
        return 1.0
    value = float(handle.get_tensor(alpha_key).reshape(-1)[0].item())
    return value / max(rank, 1) if torch.isfinite(torch.tensor(value)) else 1.0


def _stack_qkv(factors: List[Tuple[str, torch.Tensor, torch.Tensor, int]], fused_rows: int):
    """factors: [(leaf, A, B, scale)] with leaf in q/k/v. Exact stacked fused pair."""
    total_rank = sum(a.shape[0] for _, a, _, _ in factors)
    a_out = torch.cat([a for _, a, _, _ in factors], dim=0).to(torch.float32)
    b_out = torch.zeros(fused_rows, total_rank, dtype=torch.float32)
    row_off = 0
    for leaf, _a, b, scale in factors:
        slot = _QKV_SLOTS[leaf]
        band_rows = b.shape[0]
        if fused_rows != 3 * band_rows:
            raise ValueError(f"fused qkv row count {fused_rows} is not 3x{band_rows} (GQA/uneven slots unsupported)")
        b_out[slot * band_rows:(slot + 1) * band_rows, row_off:row_off + b.shape[1]] = b.to(torch.float32) * scale
        row_off += b.shape[1]
    return a_out, b_out


def run_moss_lora_convert(payload: Dict[str, Any]) -> Iterable[Dict[str, str]]:
    input_path = os.path.realpath(os.path.expanduser(payload["input_path"]))
    raw_out = str(payload.get("output_path") or "").strip()
    if raw_out and not raw_out.endswith(".safetensors"):
        raw_out += ".safetensors"
    output_path = os.path.realpath(os.path.expanduser(raw_out)) if raw_out else ""
    dry_run = bool(payload.get("dry_run", False))
    svd_energy = payload.get("svd_energy")
    svd_energy = float(svd_energy) if svd_energy else None
    if svd_energy is not None and not 0.0 < svd_energy <= 1.0:
        raise ValueError("svd_energy must be in (0, 1]")
    max_rank = int(payload.get("svd_max_rank") or 0)
    keep_text = bool(payload.get("keep_text_part", False))

    manifest = read_safetensors_manifest(input_path)
    if not manifest:
        raise ValueError(f"empty safetensors file: {input_path}")
    pairs = discover_lora_pairs(manifest)
    if not pairs:
        raise ValueError(f"no LoRA pairs detected in {input_path}")

    groups: Dict[str, List[Tuple[str, Any]]] = {}
    unknown: List[str] = []
    text_dropped = 0
    for pair in pairs:
        if pair.kind != "lora":
            unknown.append(pair.base_name)
            continue
        name = _canonical_name(pair)
        if not name:
            text_name = _canonical_name(pair, _MOSS_TEXT_TARGET)
            if text_name and not keep_text:
                text_dropped += 1
                continue
            name = text_name
        if not name:
            unknown.append(pair.base_name)
            continue
        leaf = name.split(".")[-1]
        if leaf in _QKV_SLOTS:
            key = f"{name.rsplit('.', 1)[0]}.qkv"
        else:
            key = name
        groups.setdefault(key, []).append((leaf if leaf in _QKV_SLOTS or leaf == "qkv" else "qkv", pair))

    if unknown:
        yield _log(f"WARNING: keys kept out of the fused standard (not recognized MOSS LoRA pairs): "
                   f"{len(unknown)} — e.g. {unknown[:5]}\n")

    if text_dropped:
        yield _log(f"Text part left out: {text_dropped} text_embedder pairs. Styles normally do not need it; "
                   "turn on 'Keep text part' if the result reacts too little to the prompt or trigger words.\n")

    fused_layers = sorted(n for n in groups if n.endswith(".qkv"))
    other_layers = sorted(n for n in groups if not n.endswith(".qkv"))
    stacked = sum(1 for n in fused_layers if len(groups[n]) > 1)
    duplicates = sum(1 for n in fused_layers
                     if any(leaf == "qkv" for leaf, _ in groups[n])
                     and any(leaf in _QKV_SLOTS for leaf, _ in groups[n]))
    yield _log(f"MOSS LoRA convert init\nInput: {input_path}\nPairs: {len(pairs)}\n"
               f"Fused-QKV layers: {len(fused_layers)} (stacked from split pairs: {stacked})\n"
               f"Other layers passed through: {len(other_layers)}\n"
               f"Text part (text_embedder): {'kept' if keep_text else 'left out'}\n"
               f"SVD re-rank: {'energy ' + format(svd_energy, '.3f') if svd_energy else 'off (exact stacking)'}\n"
               + ("NOTE: files carrying BOTH a direct .qkv pair and split q/k/v pairs for the same "
                  "layer keep the direct pair and drop the split duplicates (same rule as checkpoint baking).\n"
                  if duplicates else "")
    )

    out_tensors: Dict[str, torch.Tensor] = {}
    reports: List[Dict[str, Any]] = []
    with safe_open(input_path, framework="pt", device="cpu") as handle:
        for name in fused_layers:
            members = groups[name]
            direct = [p for leaf, p in members if leaf == "qkv"]
            split = [(leaf, p) for leaf, p in members if leaf in _QKV_SLOTS]
            if direct and split:
                for _leaf, pair in split:
                    reports.append({"layer": name, "action": "skipped_duplicate_split", "source": pair.base_name})
                members = [("qkv", direct[0])]
            factors = []
            for leaf, pair in sorted(members, key=lambda item: _QKV_SLOTS.get(item[0], 3)):
                a = handle.get_tensor(pair.down_key)
                b = handle.get_tensor(pair.up_key)
                if a.ndim != 2 or b.ndim != 2:
                    reports.append({"layer": name, "action": "skipped_nond2", "source": pair.base_name})
                    continue
                scale = _alpha_scale(handle, pair.alpha_key, pair.rank)
                factors.append((leaf, a, b, scale))
            if not factors:
                continue
            if all(leaf in _QKV_SLOTS for leaf, *_ in factors):
                # One, two or three split slots: stack into the fused matrix
                # with zero contribution outside the trained bands (exact).
                band_rows = factors[0][2].shape[0]
                a_out, b_out = _stack_qkv(factors, 3 * band_rows)
            else:
                leaf, a, b, scale = factors[0]
                a_out = a.to(torch.float32)
                b_out = b.to(torch.float32) * scale
            if svd_energy:
                from core.adapter_factorization import factorize_lora
                merged = b_out @ a_out
                a_out, b_out, report = factorize_lora(merged, max_rank=max_rank, energy=svd_energy)
                reports.append({"layer": name, "action": "svd", "rank": int(a_out.shape[0]),
                                "relative_error": round(report.relative_error, 4)})
            out_tensors[f"diffusion_model.{name}.lora_A.weight"] = a_out.to(torch.bfloat16)
            out_tensors[f"diffusion_model.{name}.lora_B.weight"] = b_out.to(torch.bfloat16)
            if svd_energy is None:
                reports.append({"layer": name, "action": "fused", "rank": int(a_out.shape[0])})
        for name in other_layers:
            leaf, pair = groups[name][0]
            a = handle.get_tensor(pair.down_key).to(torch.float32)
            b = handle.get_tensor(pair.up_key).to(torch.float32)
            scale = _alpha_scale(handle, pair.alpha_key, pair.rank)
            out_tensors[f"diffusion_model.{name}.lora_A.weight"] = a.to(torch.bfloat16)
            out_tensors[f"diffusion_model.{name}.lora_B.weight"] = (b * scale).to(torch.bfloat16)
            reports.append({"layer": name, "action": "passthrough", "rank": pair.rank})

    summary = (f"Conversion plan: {len(out_tensors) // 2} layers in fused standard format "
               f"(stacked: {stacked}, passthrough: {len(other_layers)}, duplicates dropped: {duplicates})\n")
    yield _log(summary)
    yield _log(json.dumps({"reports": reports[:80], "report_count": len(reports)}, indent=2) + "\n")
    if dry_run:
        yield _status("Dry run complete")
        yield {"type": "done", "status": "dry-run complete"}
        return
    if not out_tensors:
        yield _log("Nothing to convert; no output written.\n")
        yield {"type": "done", "status": "no matches"}
        return

    output_path = destination(dict(payload, output_path=output_path), derived_name(input_path, 'fused-text' if keep_text else 'fused'), [input_path])
    save_file(out_tensors, output_path, metadata={
        "moss_lora_convert": json.dumps({
            "source": os.path.basename(input_path),
            "svd_energy": svd_energy,
            "stacked": stacked,
            "duplicates_dropped": duplicates,
            "layers": len(out_tensors) // 2,
            "text_part": keep_text,
        })
    })
    yield _log(f"Wrote fused-format MOSS LoRA: {output_path}\n")
    yield _status("MOSS LoRA convert complete")
    yield {"type": "done", "status": "finished"}
