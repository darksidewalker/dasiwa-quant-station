import re

from core.layer_config_builder import BAKED_VAE_PATTERNS, PRESERVE_PATTERNS


# MOSS Image (openmoss/MOSS-Image, Comfy-Org/MOSS-Image) is a single-stream
# image DiT: layers.N.proj.{qkv,o,ffn_up_gate,ffn_down} with FUSED qkv
# (out_features = 3 * hidden), plus embedder/modulation/norm conditioning
# modules. Verified against mossImage_sft_bf16.safetensors (379 tensors).
_PRESERVE_RX = [re.compile(pattern) for pattern in PRESERVE_PATTERNS["MOSS Image"] + BAKED_VAE_PATTERNS]


def is_moss_preserved_key(key: str) -> bool:
    return any(pattern.search(key) for pattern in _PRESERVE_RX)


def is_moss_turbo_update_key(key: str) -> bool:
    """Narrow exception: timestep conditioning that distilled adapters retrain."""
    return bool(re.fullmatch(
        r"(?:.*\.)?(?:time_embedding\.\d+|shared_block_modulation|video_head_modulation)\.(?:weight|bias)", key))


def classify_moss_key(key: str) -> str:
    if is_moss_preserved_key(key):
        return "preserve"
    if re.search(r"\.proj\.qkv\.weight$", key):
        return "attn_qkv"
    if re.search(r"\.proj\.o\.weight$", key):
        return "attn_out"
    if re.search(r"\.proj\.ffn_up_gate\.weight$", key):
        return "ff_in"
    if re.search(r"\.proj\.ffn_down\.weight$", key):
        return "ff_out"
    if re.search(r"^(?:video_embedder|text_embedder|time_embedding)(?:\.|$)", key):
        return "embed"
    if re.search(r"^(?:final_linear_video|final_norm_video)(?:\.|$)", key):
        return "output"
    return "other"


# Filter-based strategy multipliers (selection only, no boosting), mirroring
# the per-architecture preset style of the other profiles. MOSS is an image
# model, so the presets split by subnet instead of motion/visuals.
_STRATEGIES = {
    "Balanced": {
        "attn_qkv": 1.0,
        "attn_out": 1.0,
        "ff_in": 1.0,
        "ff_out": 1.0,
        "embed": 1.0,
        "output": 1.0,
        "other": 1.0,
    },
    # Attention-only: merge only the attention projections.
    "Attention": {
        "attn_qkv": 1.0,
        "attn_out": 1.0,
    },
    # Feed-forward only: merge only the MLP projections.
    "Feed-forward": {
        "ff_in": 1.0,
        "ff_out": 1.0,
    },
}


def strategy_multiplier(strategy: str, category: str) -> float:
    table = _STRATEGIES.get(strategy) or _STRATEGIES["Balanced"]
    return table.get(category, 0.0 if strategy in {"Attention", "Feed-forward"} else 1.0)
