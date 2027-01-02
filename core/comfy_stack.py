"""Bake a LoRA stack the way ComfyUI applies it live.

Mirrors comfy/lora.py (``model_lora_keys_unet``, ``load_lora``, ``calculate_weight``)
and comfy/weight_adapter for the architectures this tool merges: the same names
load, the same names are ignored, no layer is protected, and patches run one after
another in list order. Anything ComfyUI would apply but this module cannot
reproduce raises instead of writing a checkpoint that looks right and is not.
"""
import json
import math
import re
from typing import Any, Dict, List, Tuple

import torch

UNET_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
ALL_LAYER_FILTERS = {"", "All", "Balanced"}
Target = Tuple[str, Tuple[int, int] | None]

# ComfyUI's krea2_to_diffusers, as diffusers leaf -> checkpoint leaf.
_KREA_LEAVES = {
    "attn.to_q": "attn.wq", "attn.to_k": "attn.wk", "attn.to_v": "attn.wv",
    "attn.to_gate": "attn.gate", "attn.to_out.0": "attn.wo", "attn.to_out": "attn.wo",
    "ff.gate": "mlp.gate", "ff.up": "mlp.up", "ff.down": "mlp.down",
}
_KREA_BLOCKS = (("transformer_blocks.", "blocks."),
                ("text_fusion.layerwise_blocks.", "txtfusion.layerwise_blocks."),
                ("text_fusion.refiner_blocks.", "txtfusion.refiner_blocks."))
_KREA_BASIC = {
    "img_in": "first", "time_embed.linear_1": "tmlp.0", "time_embed.linear_2": "tmlp.2",
    "time_mod_proj": "tproj.1", "txt_in.linear_1": "txtmlp.1", "txt_in.linear_2": "txtmlp.3",
    "text_fusion.projector": "txtfusion.projector", "final_layer.linear": "last.linear",
}
# (up, down) suffixes in ComfyUI's lookup order.
_LORA_SUFFIXES = (
    (".lora_up.weight", ".lora_down.weight"), ("_lora.up.weight", "_lora.down.weight"),
    (".lora_B.weight", ".lora_A.weight"), (".lora.up.weight", ".lora.down.weight"),
    (".lora_B", ".lora_A"), (".lora_linear_layer.up.weight", ".lora_linear_layer.down.weight"),
    (".lora_B.default.weight", ".lora_A.default.weight"),
)
_UNSUPPORTED = {
    ".lora_mid.weight": "LoCon mid weights", ".reshape_weight": "reshape_weight",
    ".hada_t1": "Tucker LoHa", ".lokr_t2": "Tucker LoKr", ".a1.weight": "GLoRA",
    ".oft_blocks": "OFT/BOFT",
}
_TEXT_ENCODER = re.compile(r"^(?:lora_te\d*_|lora_prior_te_|text_encoders?(?:_\d+)?\.|clip_[lgh]\.|t5xxl\.)")


def krea_native_stem(stem: str) -> str:
    """Checkpoint stem for a diffusers-style Krea 2 stem; other stems pass through."""
    if stem in _KREA_BASIC:
        return _KREA_BASIC[stem]
    for source, target in _KREA_BLOCKS:
        match = re.fullmatch(re.escape(source) + r"(\d+)\.(.+)", stem)
        if match and match.group(2) in _KREA_LEAVES:
            return f"{target}{match.group(1)}.{_KREA_LEAVES[match.group(2)]}"
    return stem


def live_stem(name: str, architecture: str) -> str | None:
    """Base-free twin of build_key_map: the ``diffusion_model.`` name ComfyUI resolves
    an (already dotted) adapter name to, or None when it would not load it."""
    native = krea_native_stem if architecture == "Krea 2" else (lambda stem: stem)
    if name.startswith("diffusion_model."):
        stem = name[len("diffusion_model."):]
        return None if re.match(r"(?:lora|lycoris)_", stem) else "diffusion_model." + native(stem)
    if architecture == "Krea 2":
        stem = native(name.removeprefix("transformer."))
        return "diffusion_model." + stem if stem != name.removeprefix("transformer.") else None
    bare = architecture in {"LTX-2.3", "LTX-2.5", "MiniMax H3", "MOSS Image"}
    return "diffusion_model." + name if bare and not re.match(r"(?:base_model|model|transformer|lora_|lycoris_)", name) else None


def _krea_diffusers_stems(stem: str) -> List[str]:
    names = [name for name, native in _KREA_BASIC.items() if native == stem]
    for source, target in _KREA_BLOCKS:
        match = re.fullmatch(re.escape(target) + r"(\d+)\.(.+)", stem)
        if match:
            names += [f"{source}{match.group(1)}.{leaf}" for leaf, native in _KREA_LEAVES.items()
                      if native == match.group(2)]
    return names


def unet_prefix(base_keys) -> str:
    return next((p for p in UNET_PREFIXES if any(k.startswith(p) for k in base_keys)), "")


def _pdd_steps(metadata: Dict[str, str] | None) -> int:
    try:
        return int(json.loads((metadata or {}).get("config") or "{}").get("transformer", {}).get("pdd_steps", 1))
    except (ValueError, TypeError, AttributeError):
        return 1


def build_key_map(base_manifest: Dict[str, Any], architecture: str,
                  metadata: Dict[str, str] | None = None) -> Dict[str, Target]:
    """LoRA module name -> (checkpoint key, row span), as ComfyUI builds it."""
    prefix = unet_prefix(base_manifest)
    keys = [k for k in base_manifest if k.startswith(prefix)]
    names: Dict[str, Target] = {}
    weights = []
    for key in keys:
        rest = key[len(prefix):]
        if rest.endswith(".weight"):
            stem = rest[:-len(".weight")]
            weights.append((stem, key))
            names["lora_unet_" + stem.replace(".", "_")] = (key, None)
            names["diffusion_model." + stem] = (key, None)
        else:
            names["diffusion_model." + rest] = (key, None)
    for stem, key in weights:
        if architecture in {"LTX-2.3", "LTX-2.5", "MiniMax H3", "MOSS Image"}:
            names[stem] = (key, None)
        if architecture == "MOSS Image" and stem.endswith(".proj.qkv"):
            third = base_manifest[key].shape[0] // 3
            for index, leaf in enumerate("qkv"):
                split = stem[:-len("qkv")] + leaf
                target = (key, (index * third, (index + 1) * third))
                for name in ("diffusion_model." + split, split, "lora_unet_" + split.replace(".", "_")):
                    names[name] = target
        if architecture == "Krea 2":
            for alias in _krea_diffusers_stems(stem):
                for name in ("diffusion_model." + alias, "transformer." + alias,
                             "lycoris_" + alias.replace(".", "_"), alias):
                    names[name] = (key, None)
    steps = _pdd_steps(metadata) if architecture == "MiniMax H3" else 1
    if steps > 1:  # single-head LoRAs patch head 0 of a baked PDD bank
        heads = {prefix + "final_layer.video_out.weight", prefix + "final_layer.audio_out.weight"}
        for name, (key, _) in list(names.items()):
            if key in heads:
                names[name] = (key, (0, base_manifest[key].shape[0] // steps))
    return names


def layer_filter(architecture: str, strategy: str, key: str, classify, multiplier) -> float:
    """1.0 for every layer unless the user picked an explicit part of the model."""
    if strategy in ALL_LAYER_FILTERS:
        return 1.0
    if architecture in {"LTX-2.3", "LTX-2.5"}:  # same split as the live audio/video loader
        return float(("audio" in key) == (strategy == "Audio"))
    category = classify(key)
    return 0.0 if category in {"preserve", "structural"} else multiplier(strategy, category)


def _rename(manifest: Dict[str, Any]) -> Dict[str, str]:
    """ComfyUI's convert_lora: looked-up name -> name in the file."""
    if "lora_unet__blocks_0_cross_attn_k.lora_down.weight" in manifest:
        return {("lora_unet_" + k[len("lora_unet__"):] if k.startswith("lora_unet__") else k): k for k in manifest}
    if "video_embedder.weight" in manifest and "layers.0.proj.q.lora_A.weight" in manifest:
        raise ValueError("MOSS control adapters replace the input layer and cannot be baked")
    return {k: k for k in manifest}


def _numel(shape) -> int:
    return math.prod(shape)


def plan_lora(manifest: Dict[str, Any], key_map: Dict[str, Target], base_manifest: Dict[str, Any]):
    """Return (patches, mismatched, text-encoder stems, unused stems, config tensors)."""
    lookup = _rename(manifest)
    used = set()
    patches: Dict[Target, Dict[str, Any]] = {}

    def take(name):
        if name not in lookup:
            return None
        used.add(name)
        return lookup[name]

    def need(name):
        found = take(name)
        if found is None:
            raise ValueError(f"incomplete adapter, missing tensor: {name}")
        return found

    for x, target in key_map.items():
        for suffix, label in _UNSUPPORTED.items():
            if x + suffix in lookup:
                raise ValueError(f"{label} cannot be baked in ComfyUI mode: {x}")
        common = {"name": x, "alpha": take(x + ".alpha"), "dora": take(x + ".dora_scale")}
        for up, down in _LORA_SUFFIXES:
            if x + up in lookup:
                patches[target] = dict(common, type="lora", up=take(x + up), down=need(x + down))
                break
        if x + ".hada_w1_a" in lookup:
            patches[target] = dict(common, type="loha", **{
                part: need(f"{x}.hada_{part}") for part in ("w1_a", "w1_b", "w2_a", "w2_b")})
        lokr = {part: take(f"{x}.lokr_{part}") for part in ("w1", "w2", "w1_a", "w1_b", "w2_a", "w2_b")}
        if any(lokr[part] for part in ("w1", "w2", "w1_a", "w2_a")):
            for part in ("w1", "w2"):
                if not lokr[part] and not (lokr[part + "_a"] and lokr[part + "_b"]):
                    raise ValueError(f"incomplete LoKr adapter: {x}")
            patches[target] = dict(common, type="lokr", **lokr)
        bias = (target[0][:-len(".weight")] + ".bias", target[1]) if target[0].endswith(".weight") else None
        for weight_suffix, bias_suffix in ((".w_norm", ".b_norm"), (".diff", ".diff_b")):
            if x + weight_suffix in lookup:
                patches[target] = {"name": x, "type": "diff", "diff": take(x + weight_suffix)}
            # ComfyUI only reads b_norm beside w_norm; diff_b stands alone.
            if bias and x + bias_suffix in lookup and (bias_suffix == ".diff_b" or x + ".w_norm" in lookup):
                patches[bias] = {"name": x, "type": "diff", "diff": take(x + bias_suffix)}
        if x + ".set_weight" in lookup:
            patches[target] = {"name": x, "type": "set", "diff": take(x + ".set_weight")}

    accepted, mismatched = [], []
    for (key, span), patch in patches.items():
        if key not in base_manifest:
            mismatched.append((patch["name"], key, "checkpoint has no such tensor"))
            continue
        shape = tuple(base_manifest[key].shape)
        if span:
            shape = (span[1] - span[0],) + shape[1:]
        sizes = {k: tuple(manifest[v].shape) for k, v in patch.items()
                 if isinstance(v, str) and k not in {"name", "type"}}
        if not _fits(patch["type"], sizes, shape):
            mismatched.append((patch["name"], key, f"adapter {sizes} does not fit {shape}"))
            continue
        accepted.append(dict(patch, target_key=key, span=span))

    configs = {name: lookup[name] for name in lookup
               if name.startswith("diffusion_model.") and name.endswith(".comfy_attention.config")}
    unused = {re.sub(r"\.(?:lora|lokr|hada|alpha|dora_scale|diff|set_weight|[wb]_norm).*$", "", k)
              for k in set(lookup) - used - set(configs)}
    text = sorted(s for s in unused if _TEXT_ENCODER.match(s))
    return accepted, mismatched, text, sorted(unused - set(text)), configs


def _fits(kind: str, sizes: Dict[str, Tuple[int, ...]], shape: Tuple[int, ...]) -> bool:
    if kind in {"diff", "set"}:
        return sizes["diff"] == shape
    if kind == "lora":
        up, down = sizes["up"], sizes["down"]
        return (len(up) >= 2 and len(down) >= 2 and _numel(up[1:]) == down[0]
                and up[0] * _numel(down[1:]) == _numel(shape))
    if kind == "loha":
        a, b, c, d = (sizes[k] for k in ("w1_a", "w1_b", "w2_a", "w2_b"))
        return (all(len(s) == 2 for s in (a, b, c, d)) and a[1] == b[0] and c[1] == d[0]
                and (a[0], b[1]) == (c[0], d[1]) and a[0] * b[1] == _numel(shape))
    factors = []
    for part in ("w1", "w2"):
        size = sizes.get(part) or (sizes[part + "_a"][0], sizes[part + "_b"][1])
        if len(size) != 2:
            return False
        factors.append(size)
    return _numel(factors[0]) * _numel(factors[1]) == _numel(shape)


def _delta(op: Dict[str, Any], handle: Any, device: str) -> Tuple[torch.Tensor, float]:
    """Unscaled delta and its alpha/rank factor."""
    def load(part):
        return handle.get_tensor(op[part]).to(device=device, dtype=torch.float32)

    rank = None
    if op["type"] == "lora":
        down = load("down").flatten(1)
        rank = down.shape[0]
        delta = load("up").flatten(1) @ down
    elif op["type"] == "loha":
        w1b = load("w1_b")
        rank = w1b.shape[0]
        delta = (load("w1_a") @ w1b) * (load("w2_a") @ load("w2_b"))
    else:
        factors = []
        for part in ("w1", "w2"):
            if op[part]:
                factors.append(load(part))
            else:  # alpha only counts for factorized LoKr, with the last factorized rank
                second = load(part + "_b")
                rank = second.shape[0]
                factors.append(load(part + "_a") @ second)
        delta = torch.kron(*factors)
    if op["alpha"] is None or rank is None:
        return delta, 1.0
    return delta, float(handle.get_tensor(op["alpha"]).reshape(-1)[0].item()) / rank


def _apply_dora(weight: torch.Tensor, delta: torch.Tensor, dora: torch.Tensor, strength: float) -> None:
    """comfy.weight_adapter.base.weight_decompose, including its asymmetric norms."""
    target = weight + delta
    if dora.shape[0] == weight.shape[0]:
        norm = weight.flatten(1).norm(dim=1).reshape(-1, *[1] * (weight.ndim - 1))
    else:
        norm = target.transpose(0, 1).flatten(1).norm(dim=1)
        norm = norm.reshape(-1, *[1] * (weight.ndim - 1)).transpose(0, 1)
    target *= dora / (norm + torch.finfo(torch.float32).eps)
    weight += strength * (target - weight)


def apply_stack(base: torch.Tensor, ops: List[Dict[str, Any]], handles: Dict[str, Any], device: str) -> torch.Tensor:
    with torch.no_grad():
        # Move and convert separately: a combined .to() converts on the CPU.
        full = base.to(device).to(torch.float32, copy=True)
        for op in ops:
            if op.get("is_builtin_unchain"):
                full[0, 8:11] *= 1 + op["scale"]
                continue
            handle, strength = handles[op["lora_path"]], op["scale"]
            span = op.get("row_span")
            weight = full[span[0]:span[1]] if span else full
            if op["type"] in {"diff", "set"}:
                value = handle.get_tensor(op["diff"]).to(device=device, dtype=torch.float32)
                if op["type"] == "set":  # ComfyUI ignores strength here
                    weight.copy_(value)
                else:
                    weight += strength * value
                continue
            delta, alpha = _delta(op, handle, device)
            delta = delta.reshape(weight.shape)
            if op["dora"]:
                dora = handle.get_tensor(op["dora"]).to(device=device, dtype=torch.float32)
                _apply_dora(weight, delta * alpha, dora, strength)
            else:
                weight += (strength * alpha) * delta
        return full.to(base.dtype).cpu()
