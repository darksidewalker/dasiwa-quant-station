"""Extract standard LoRAs from a base/modified checkpoint pair.

The generic recipe needs exactly two shape-compatible checkpoints and SVD-factorizes
changed 2-D tensors into standard LoRA pairs. MiniMax H3 additionally supports a
curve-pruned recipe. For that recipe, AdaLN deltas are rebased onto the exact
coordinate gauge stored by the selected pruned target:

    full(t) = delta_W @ (c + V @ q(t)) + delta_b
            = (delta_W @ V) @ q(t) + (delta_b + delta_W @ c)

The rebased AdaLN payload uses ``.diff`` and ``.diff_b`` because the constant
term cannot be represented by a conventional LoRA pair alone.
"""

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch
from safetensors import safe_open
from contextlib import nullcontext
from core.output_naming import derived_name, recipe_path as recipe_path_for
from core.safetensors_stream import TensorReader, TensorSpool, destination
from core.tensor_device import TensorDevice

from core.h3_curve import recover_gauge, finite
from utils.arch_detector import verify_architecture_match
from utils.lora_inspector import read_safetensors_manifest


_H3_TIME_KEYS = (
    "time_embedder.proj_in.weight",
    "time_embedder.proj_in.bias",
    "time_embedder.proj_out.weight",
    "time_embedder.proj_out.bias",
)
_ADALN_WEIGHT_SUFFIX = ".adaln_proj.linear.weight"
_ADALN_BIAS_SUFFIX = ".adaln_proj.linear.bias"
_BLOCK_KEY = re.compile(r"(?:^|\.)([a-zA-Z_]*blocks|layers)\.(\d+)\.")


def checkpoint_blocks(path: str) -> List[str]:
    """Find block families and indices from safetensors header, without tensor reads."""
    manifest = read_safetensors_manifest(_require_file(path, "Base checkpoint"))
    return sorted({f"{match.group(1)}.{match.group(2)}" for key in manifest
                   if (match := _BLOCK_KEY.search(key))},
                  key=lambda block: (block.rsplit(".", 1)[0], int(block.rsplit(".", 1)[1])))


def _block_for_key(key: str) -> str:
    match = _BLOCK_KEY.search(key)
    return f"{match.group(1)}.{match.group(2)}" if match else ""


def _event(kind: str, text: str = "", status: str = "") -> Dict[str, str]:
    event: Dict[str, str] = {"type": kind}
    if text:
        event["text"] = text
    if status:
        event["status"] = status
    return event


def _resolve(path: str) -> str:
    return os.path.realpath(os.path.expanduser(path))


def _require_file(path: str, label: str) -> str:
    resolved = _resolve(path)
    if not os.path.isfile(resolved):
        raise FileNotFoundError(f"{label} does not exist: {resolved}")
    if not resolved.lower().endswith(".safetensors"):
        raise ValueError(f"{label} must be a .safetensors file: {resolved}")
    return resolved


def _h3_prefix(manifest: Dict[str, Any], require_full: bool) -> str:
    matches = [key[:-len(_H3_TIME_KEYS[0])] for key in manifest if key.endswith(_H3_TIME_KEYS[0])]
    if require_full:
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one MiniMax H3 full time embedder, found {len(matches)}")
        prefix = matches[0]
        missing = [prefix + key for key in _H3_TIME_KEYS if prefix + key not in manifest]
        if missing:
            raise ValueError(f"Full MiniMax H3 checkpoint is missing time embedder tensors: {missing}")
        return prefix
    tables = [key[:-len("adaln_t_table")] for key in manifest if key.endswith("adaln_t_table")]
    if len(tables) != 1:
        raise ValueError(f"Expected exactly one MiniMax H3 pruned AdaLN table, found {len(tables)}")
    return tables[0]


def _adapter_module(key: str) -> str:
    """Return a portable adapter module name accepted by the merge loader."""
    module = key[:-len(".weight")] if key.endswith(".weight") else key
    if module.startswith("model.diffusion_model."):
        return module[len("model."):]
    if module.startswith("diffusion_model."):
        return module
    return "diffusion_model." + module



def _svd_factors(delta: torch.Tensor, energy: float, min_rank: int, max_rank: int) -> Tuple[torch.Tensor, torch.Tensor, int, float]:
    if delta.ndim != 2:
        raise ValueError(f"LoRA extraction supports only 2-D tensors, got {list(delta.shape)}")
    # Eigenvectors of the smaller Gram matrix instead of a dense SVD (about 15x
    # faster). Squaring costs the eigenvalues precision, so the energy is measured
    # on the projected delta itself, which is also the other factor.
    work = delta.to(torch.float32)
    tall = work.shape[0] >= work.shape[1]
    vectors = torch.linalg.eigh(work.T @ work if tall else work @ work.T)[1].flip(1)
    projected = work @ vectors if tall else work.T @ vectors
    singular = torch.linalg.vector_norm(projected, dim=0)
    total = singular.square().sum()
    if not torch.isfinite(total) or total <= 0:
        return torch.empty((0, delta.shape[1]), dtype=torch.bfloat16), torch.empty((delta.shape[0], 0), dtype=torch.bfloat16), 0, 1.0
    retained = torch.cumsum(singular.square(), dim=0) / total
    rank = int(torch.searchsorted(retained, torch.tensor(energy, device=retained.device)).item()) + 1
    rank = max(min_rank, rank)
    if max_rank > 0:
        rank = min(rank, max_rank)
    rank = min(rank, singular.numel())
    root = singular[:rank].sqrt().clamp_min(1e-20)
    near = vectors[:, :rank] * root
    far = projected[:, :rank] / root
    down, up = (near.T, far) if tall else (far.T, near)
    down = down.to(torch.bfloat16).contiguous()
    up = up.to(torch.bfloat16).contiguous()
    actual = float(retained[rank - 1].item())
    return down, up, rank, actual



def _write_recipe(output_path: str, payload: Dict[str, Any], table_hash: str, summary: Dict[str, Any], *, write=True) -> str:
    recipe_path = recipe_path_for(output_path)
    recipe = payload.get("recipe") or ("h3_pruned" if payload.get("output_mode", "pruned") == "pruned" else "h3_full")
    lines = [
        "DaSiWa Quant Station LoRA Extract Recipe",
        "",
        f"Recipe: {recipe}",
        f"Architecture: {payload.get('architecture', 'Not set')}",
        f"Base checkpoint: {payload['base_path']}",
        f"Modified checkpoint: {payload['merged_path']}",
        f"Pruned target: {payload.get('pruned_target_path') or 'none'}",
        f"Output mode: {payload.get('output_mode', 'pruned')}",
        f"Output: {output_path}",
        f"Dry run first: {'yes' if payload.get('dry_run', False) else 'no'}",
        f"Frobenius energy: {float(payload.get('frobenius_energy', 0.99)):.6f}",
        f"Minimum rank: {int(payload.get('min_rank', 1))}",
        f"Maximum rank: {int(payload.get('max_rank', 0))}",
        f"Selected blocks: {', '.join(payload['selected_blocks']) if payload.get('selected_blocks') is not None else 'all tensors'}",
        f"AdaLN table SHA256: {table_hash or 'not applicable'}",
        "",
        f"LoRA pairs: {summary['pairs']}",
        f"AdaLN direct patches: {summary['adaln']}",
        f"Bias direct patches: {summary.get('bias', 0)}",
        f"Skipped unchanged tensors: {summary['unchanged']}",
        f"Skipped unsupported tensors: {summary['unsupported']}",
        'Factorization audit (includes saved dtype rounding; not inference proof):',
        json.dumps(summary.get('factorization', []), allow_nan=False),
    ]
    if not write: return "\n".join(lines) + "\n"
    Path(recipe_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return recipe_path


def run_lora_extract(payload: Dict[str, Any]) -> Iterable[Dict[str, str]]:
    """Extract a standard or H3 curve-pruned adapter from two checkpoints."""
    architecture = payload.get("architecture") or "Not set"
    recipe = payload.get("recipe")
    if not recipe:
        legacy_mode = payload.get("output_mode") or "pruned"
        recipe = "h3_pruned" if legacy_mode == "pruned" else "h3_full"
    if recipe not in {"generic", "h3_full", "h3_pruned"}:
        raise ValueError("recipe must be 'generic', 'h3_full', or 'h3_pruned'")
    if recipe.startswith("h3_") and architecture != "MiniMax H3":
        raise ValueError("MiniMax H3 extraction recipes require the MiniMax H3 architecture")

    base_path = _require_file(payload["base_path"], "Base checkpoint")
    merged_path = _require_file(payload["merged_path"], "Modified checkpoint")
    output_mode = "pruned" if recipe == "h3_pruned" else "full"
    payload = dict(payload)
    payload["recipe"] = recipe
    payload["output_mode"] = output_mode
    # Default output keeps the modified checkpoint's name plus a short verb.
    default_name = derived_name(merged_path, "extract")
    output_path = destination(payload, default_name, (base_path, merged_path))
    energy = float(payload.get("frobenius_energy", 0.99))
    min_rank = int(payload.get("min_rank", 1))
    max_rank = int(payload.get("max_rank", 0))
    dry_run = bool(payload.get("dry_run", False))
    if not 0 < energy <= 1:
        raise ValueError("frobenius_energy must be in (0, 1]")
    if min_rank < 1 or max_rank < 0 or (max_rank and min_rank > max_rank):
        raise ValueError("min_rank must be >= 1 and not exceed a positive max_rank")

    ok, message = verify_architecture_match(base_path, architecture)
    if not ok:
        raise ValueError(message)
    ok, message = verify_architecture_match(merged_path, architecture)
    if not ok:
        raise ValueError(message)
    yield _event("log", f"LoRA Extract: {architecture} ({recipe})\nBase: {base_path}\nModified: {merged_path}\nFrobenius energy: {energy:.4f}\n")

    base_manifest = read_safetensors_manifest(base_path)
    merged_manifest = read_safetensors_manifest(merged_path)
    selected_blocks = payload.get("selected_blocks")
    if selected_blocks is not None:
        available = {_block_for_key(key) for key in base_manifest}
        if (not isinstance(selected_blocks, list) or not selected_blocks
                or any(not isinstance(block, str) or block not in available for block in selected_blocks)
                or len(set(selected_blocks)) != len(selected_blocks)):
            raise ValueError("selected_blocks must be a non-empty list of unique blocks present in the base checkpoint")
        selected_blocks = set(selected_blocks)
        yield _event("log", f"Extracting only blocks: {', '.join(sorted(selected_blocks))}\n")
    if set(base_manifest) != set(merged_manifest):
        only_base = sorted(set(base_manifest) - set(merged_manifest))[:3]
        only_merged = sorted(set(merged_manifest) - set(base_manifest))[:3]
        raise ValueError(f"Full base and merged checkpoints have different key sets (base-only={only_base}, merged-only={only_merged})")
    shape_mismatches = [key for key in base_manifest if base_manifest[key].shape != merged_manifest[key].shape]
    if shape_mismatches:
        raise ValueError(f"Full base and merged checkpoints have shape mismatches: {shape_mismatches[:3]}")
    base_prefix = ""
    if recipe == "h3_pruned":
        base_prefix = _h3_prefix(base_manifest, require_full=True)
        merged_prefix = _h3_prefix(merged_manifest, require_full=True)
        if base_prefix != merged_prefix:
            raise ValueError(f"Full base and merged prefixes differ: {base_prefix!r} vs {merged_prefix!r}")

    pruned_path = ""
    table_hash = ""
    device = torch.device("cpu")
    basis = center = None
    if output_mode == "pruned":
        pruned_path = _require_file(payload.get("pruned_target_path", ""), "Target pruned checkpoint")
        pruned_manifest = read_safetensors_manifest(pruned_path)
        ok, message = verify_architecture_match(pruned_path, "MiniMax H3")
        if not ok:
            raise ValueError(message)
        pruned_prefix = _h3_prefix(pruned_manifest, require_full=False)
        with safe_open(base_path, framework='pt', device='cpu') as before, safe_open(merged_path, framework='pt', device='cpu') as after:
            for key in _H3_TIME_KEYS:
                if not torch.equal(before.get_tensor(base_prefix + key), after.get_tensor(base_prefix + key)):
                    raise ValueError('Changed time embedder requires a paired-checkpoint fold, not fixed-gauge extraction')
        gauge = recover_gauge(base_path, pruned_path)
        basis, center = gauge['basis'], gauge['center']
        table_hash = gauge['table_sha256']
        yield _event("log", f"Recovered target AdaLN gauge: {table_hash}; residual {gauge['fit_relative_error']:.3e}\n")

    with (nullcontext(None) if dry_run else TensorSpool(output_path)) as output:
        summary = {"pairs": 0, "adaln": 0, "unchanged": 0, "unsupported": 0, "filtered": 0}
        ranks: List[int] = []
        devices = TensorDevice(payload)
        with TensorReader(base_path) as base_handle, TensorReader(merged_path) as merged_handle:
            keys = base_handle.keys()
            if selected_blocks is None and output_mode != "pruned":
                base_handle.plan(keys)
                merged_handle.plan(keys)
            total = len(keys)
            for index, key in enumerate(keys, start=1):
                if selected_blocks is not None and _block_for_key(key) not in selected_blocks:
                    summary["filtered"] += 1
                    if index % 100 == 0 or index == total:
                        yield _event("progress", f"Extracting tensors: {index}/{total}")
                    continue
                if key.endswith(_ADALN_BIAS_SUFFIX) and output_mode == "pruned":
                    continue
                if output_mode == 'pruned' and key.endswith(_ADALN_WEIGHT_SUFFIX):
                    bias_key = key[:-len('weight')] + 'bias'
                    if bias_key not in base_manifest:
                        raise ValueError(f'AdaLN weight has no matching bias: {key}')
                    row_count = base_manifest[key].shape[0]
                    row_size = max(1, min(int(payload.get('row_chunk_size', 256)), 1024))
                    def read_deltas(lo):
                        w0 = finite(base_handle.get_slice(key)[lo:lo + row_size].double(), key)
                        w1 = finite(merged_handle.get_slice(key)[lo:lo + row_size].double(), key)
                        b0 = finite(base_handle.get_slice(bias_key)[lo:lo + row_size].double(), bias_key)
                        b1 = finite(merged_handle.get_slice(bias_key)[lo:lo + row_size].double(), bias_key)
                        return w1 - w0, b1 - b0
                    changed = False
                    for lo in range(0, row_count, row_size):
                        dw, db = read_deltas(lo)
                        changed = changed or bool(torch.any(dw)) or bool(torch.any(db))
                    if not changed:
                        summary['unchanged'] += 1
                        continue
                    if not dry_run:
                        module = _adapter_module(key)
                        def weight_chunks():
                            for lo in range(0, row_count, row_size):
                                dw, _ = read_deltas(lo)
                                yield finite((dw @ basis).float(), key)
                        def bias_chunks():
                            for lo in range(0, row_count, row_size):
                                dw, db = read_deltas(lo)
                                yield finite((db + dw @ center).float(), bias_key)
                        output.chunks(module + '.diff', 'F32', [row_count, basis.shape[1]], weight_chunks())
                        output.chunks(module + '.diff_b', 'F32', [row_count], bias_chunks())
                    summary['adaln'] += 1
                    yield _event('progress', f'Extracting tensors: {index}/{total} (bounded AdaLN rows)')
                    continue
                base = base_handle.get_tensor(key)
                merged = merged_handle.get_tensor(key)
                if key.endswith('.bias') and base.ndim == 1 and base.is_floating_point() and merged.is_floating_point():
                    bias_delta = finite(merged.float(), key) - finite(base.float(), key)
                    if torch.any(bias_delta):
                        if not dry_run:
                            module = _adapter_module(key[:-len('.bias')] + '.weight')
                            output.tensor(module + '.diff_b', bias_delta)
                        summary['bias'] = summary.get('bias', 0) + 1
                    else:
                        summary['unchanged'] += 1
                    continue
                if (
                    base.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                    or base.ndim != 2
                    or (recipe == "generic" and not key.endswith(".weight"))
                ):
                    summary["unsupported"] += 1
                    continue

                def factor(device):
                    # Move first, then convert: the other way round converts on the CPU.
                    delta = (finite(merged.to(device).to(torch.float32), key)
                             - finite(base.to(device).to(torch.float32), key))
                    if not torch.any(delta):
                        return None, None, 0, 1.0, 0.0
                    down, up, rank, actual = _svd_factors(delta, energy, min_rank, max_rank)
                    error = (torch.linalg.vector_norm(up.float() @ down.float() - delta)
                             / torch.linalg.vector_norm(delta).clamp_min(1e-30))
                    return down.cpu(), up.cpu(), rank, actual, float(error)

                module = _adapter_module(key)
                down, up, rank, actual, serialized_error = devices.run(factor, base.numel(), 32)
                if rank == 0:
                    summary['unchanged'] += 1
                    continue
                if not dry_run:
                    output.tensor(f'{module}.lora_A.weight', down)
                    output.tensor(f'{module}.lora_B.weight', up)
                    output.tensor(f'{module}.alpha', torch.tensor(float(rank), dtype=torch.float32))
                summary['pairs'] += 1
                summary.setdefault('factorization', []).append({'layer': key, 'rank': rank, 'retained_energy': actual, 'serialized_relative_error': serialized_error, 'rank_cap_hit': bool(max_rank and rank == max_rank)})
                ranks.append(rank)
                if index % 10 == 0 or index == total:
                    yield _event("progress", f"Extracting tensors: {index}/{total}")

        if summary["pairs"] == 0 and summary["adaln"] == 0 and summary.get('bias', 0) == 0:
            raise ValueError("No changed supported weights or biases found between checkpoints")
        rank_note = f" ranks={min(ranks)}..{max(ranks)}" if ranks else ""
        yield _event("log", f"Extraction plan: LoRA pairs={summary['pairs']}, AdaLN rebased patches={summary['adaln']}, filtered={summary['filtered']},{rank_note}\n{devices.log()}")
        if dry_run:
            yield _event("done", status="dry-run complete")
            return

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        metadata = {
            "format": "dasiwa_checkpoint_delta_lora" if recipe == "generic" else "dasiwa_minimax_h3_extracted_lora",
            "architecture": architecture,
            "recipe": recipe,
            "output_mode": output_mode,
            "source_base": os.path.basename(base_path),
            "source_merged": os.path.basename(merged_path),
            "frobenius_energy": f"{energy:.6f}",
            "min_rank": str(min_rank),
            "max_rank": str(max_rank),
        }
        if selected_blocks is not None:
            metadata["selected_blocks"] = json.dumps(sorted(selected_blocks))
        if output_mode == "pruned":
            metadata.update({
                "adaln_patch_format": "diff+diff_b",
                "adaln_coordinate_table_sha256": table_hash,
                "adaln_source_width": str(basis.shape[0]),
                "adaln_target_width": str(basis.shape[1]),
                "adaln_target": os.path.basename(pruned_path),
            })
        recipe_path = output.publish(metadata, _write_recipe(output_path, payload, table_hash, summary, write=False))
        yield _event("log", f"Wrote extracted adapter: {output_path}\nWrote recipe: {recipe_path}\n")
        yield _event("done", status="finished")
