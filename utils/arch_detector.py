# utils/arch_detector.py
"""
Detects the architecture of a safetensors file by examining its layer keys.

Used as a safety check before quantization: if the user-selected architecture
doesn't match the source file's actual architecture, abort with a clear error.
This prevents the failure mode where a user accidentally leaves "WAN 2.2"
selected while loading an LTX-2.3 file, causing convert_to_quant to apply
the wrong preset and produce a damaged output (every layer FP8'd, including
LTX-specific structural layers that should have been preserved).

The detector reads the safetensors header only (no weight loading) and
matches against marker patterns characteristic of each architecture.
"""
import os
import re


# Marker patterns: substrings or regex fragments that uniquely identify
# the architecture. Source: real layer keys from uploaded WAN 2.2 i2v 14B
# and LTX-2.3 22B templates.
#
# Each architecture has multiple markers; we require at least one to match
# to claim a confident detection. If multiple architectures match, that's
# treated as ambiguous (shouldn't happen in practice given how distinct
# the naming conventions are).
ARCH_MARKERS = {
    "LTX-2.3": [
        # LTX-2.3 keys are prefixed with model.diffusion_model.
        re.compile(r"^model\.diffusion_model\.transformer_blocks\."),
        # LTX-2 specific: audio-video cross-attention (the AV variant)
        re.compile(r"\.adaln_single\."),
        re.compile(r"_embeddings_connector\."),
        # Diffusers attention naming
        re.compile(r"transformer_blocks\.\d+\.attn\d+\.to_v"),
    ],
    "LTX-2.5": [
        # LTX-2.5 ships bare keys (no model.diffusion_model. prefix) and
        # adds keyframes_abs_pos_embedding (use_keyframes_abs_pos_embedding).
        # Verified against ltx25_v1.1-fp8_scaled.safetensors. The generic
        # LTX patterns (adaln_single, connectors, attn.to_v) are shared
        # with 2.3, so _detect_architecture_from_keys disambiguates the
        # LTX family by the keyframes marker / prefix (see below).
        re.compile(r"^keyframes_abs_pos_embedding$"),
        re.compile(r"^transformer_blocks\."),
    ],
    "WAN 2.2": [
        # WAN keys are naked (no model.diffusion_model. prefix).
        # Split q/k/v/o (never fused) is the giveaway.
        re.compile(r"^blocks\.\d+\.self_attn\.[qkvo]$"),
        re.compile(r"^blocks\.\d+\.cross_attn\.[qkvo]$"),
        re.compile(r"^text_embedding\.\d+\."),
        re.compile(r"^time_projection\.\d+\."),
        re.compile(r"^head\.head\."),
    ],
    "Krea 2": [
        # Observed in krea/Krea-2-Raw raw.safetensors / local krea2_raw.
        re.compile(r"^blocks\.\d+\.attn\.wq\.weight$"),
        re.compile(r"^blocks\.\d+\.attn\.qknorm\.qnorm\.scale$"),
        re.compile(r"^blocks\.\d+\.mlp\.gate\.weight$"),
        re.compile(r"^txtfusion\.layerwise_blocks\.\d+\.attn\.wq\.weight$"),
        re.compile(r"^last\.modulation\.lin$"),
    ],
    "MiniMax H3": [
        # 50-block omni-modal joint video+audio DiT (Hailuo 3.0). Keys do NOT
        # start with "transformer" (vllm-omni). Block-level markers are present
        # in BOTH pruned (932 keys) and full (1035 keys) variants; the two
        # variant-specific markers (adaln_t_table = pruned, time_embedder =
        # full) only add signal. Detection is key-based and variant-agnostic,
        # which is what lets a cross-partition merged file that carries no
        # arch hint in its filename still be identified.
        re.compile(r"^blocks\.\d+\.attn\.q_norm\.weight$"),
        re.compile(r"^blocks\.\d+\.adaln_proj\.linear\.weight$"),
        re.compile(r"^blocks\.\d+\.mlp\.fc1\.weight$"),
        re.compile(r"^token_refiner\.blocks\.\d+\.attn\.qkv_proj\.weight$"),
        re.compile(r"^adaln_t_table$"),            # pruned variant
        re.compile(r"^time_embedder\.proj_in\.weight$"),  # full (non-pruned) variant
    ],
    "MOSS Image": [
        # openmoss/MOSS-Image (Comfy-Org/MOSS-Image, Civitai "MOSS Image").
        # Single-stream image DiT with fused QKV and gate-fused MLP. Verified
        # against mossImage_sft_bf16.safetensors: layers.N.proj.* plus
        # video/text embedders and the final video head.
        re.compile(r"^layers\.\d+\.proj\.qkv\.weight$"),
        re.compile(r"^layers\.\d+\.proj\.ffn_up_gate\.weight$"),
        re.compile(r"^video_embedder\."),
        re.compile(r"^final_linear_video$"),
        re.compile(r"^shared_block_modulation\."),
    ],
}

FULL_CHECKPOINT_MARKERS = {
    "vae": [
        re.compile(r"^vae\."),
        re.compile(r"^encoder\."),
        re.compile(r"^decoder\."),
    ],
    "audio_vae": [
        re.compile(r"^audio_vae\."),
    ],
    "vocoder": [
        re.compile(r"^vocoder\."),
    ],
    "text_encoder": [
        re.compile(r"^text_encoder($|\.)"),
        re.compile(r"^text_encoder_\d+\."),
        re.compile(r"^text_encoders\."),
        re.compile(r"^t5\."),
        re.compile(r"^clip($|\.)"),
        re.compile(r"^clip_text($|\.)"),
        re.compile(r"^clip_vision($|\.)"),
        re.compile(r"^gemma($|\.)"),
        re.compile(r"^llm($|\.)"),
        re.compile(r"^language_model\."),
    ],
    "audio_encoder": [
        re.compile(r"^audio_encoder\."),
        re.compile(r"^audio_text_encoder\."),
    ],
    "projection": [
        re.compile(r"^text_embedding_projection\."),
    ],
}


def _read_keys_only(safetensors_path, max_keys=None):
    """Read just the layer key list from a safetensors header. No weights."""
    from safetensors import safe_open
    with safe_open(safetensors_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
    if max_keys is not None:
        keys = keys[:max_keys]
    return keys


def _detect_full_checkpoint_from_keys(keys, basename):
    if not keys:
        return False, [f"No keys found in {basename}"]

    family_hits = {}
    for family, patterns in FULL_CHECKPOINT_MARKERS.items():
        count = 0
        for key in keys:
            if any(rx.search(key) for rx in patterns):
                count += 1
        if count:
            family_hits[family] = count

    log = [f"Inspected {len(keys)} layer keys"]
    if not family_hits:
        log.append("No VAE/text/audio companion-module markers matched")
        return False, log

    hit_text = ", ".join(f"{name}: {count}" for name, count in family_hits.items())
    log.append(f"Detected companion modules: {hit_text}")
    return True, log



def inspect_checkpoint(safetensors_path):
    """
    Read the header once and return both architecture and full-checkpoint info.

    Returns:
        (arch_name, is_full_checkpoint, confidence_log)
    """
    keys = _read_keys_only(safetensors_path)
    basename = os.path.basename(safetensors_path)
    arch, arch_log = _detect_architecture_from_keys(keys, basename)
    is_full, full_log = _detect_full_checkpoint_from_keys(keys, basename)

    log = ["Architecture:"]
    log.extend(f"  {line}" for line in arch_log)
    log.append("Full checkpoint:")
    log.extend(f"  {line}" for line in full_log)
    return arch, is_full, log


def detect_architecture(safetensors_path):
    """
    Inspect the safetensors header and return the detected architecture name.
    
    Returns:
        (arch_name, confidence_log) where:
          - arch_name is "LTX-2.3", "WAN 2.2", "UNKNOWN", or "AMBIGUOUS"
          - confidence_log is a list of strings explaining the detection
    
    Errors raised by file I/O are propagated to the caller.
    """
    # Metadata is the authoritative LTX version signal when present
    # (e.g. model_version: "2.5.0" on ltx25_v1.1-fp8_scaled).
    try:
        from safetensors import safe_open
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            version = str(f.metadata().get("model_version", ""))
    except Exception:
        version = ""
    if version.startswith("2.5"):
        return "LTX-2.5", [f"Detected LTX-2.5: model_version={version}"]
    if version.startswith("2.3"):
        return "LTX-2.3", [f"Detected LTX-2.3: model_version={version}"]
    keys = _read_keys_only(safetensors_path)
    return _detect_architecture_from_keys(keys, os.path.basename(safetensors_path))


def _detect_architecture_from_keys(keys, basename):
    if not keys:
        return "UNKNOWN", [f"No keys found in {basename}"]
    
    matches = {}  # arch -> [(marker_index, hit_count), ...]
    for arch, patterns in ARCH_MARKERS.items():
        hits = []
        for i, rx in enumerate(patterns):
            n = sum(1 for k in keys if rx.search(k))
            if n > 0:
                hits.append((i, n))
        if hits:
            matches[arch] = hits
    
    log = [f"Inspected {len(keys)} layer keys"]
    
    if not matches:
        log.append("No known architecture markers matched")
        return "UNKNOWN", log
    
    # LTX family disambiguation: 2.3 and 2.5 share the generic patterns
    # (adaln_single / connectors / attn.to_v). The keyframes embedding is
    # 2.5-only; a model.diffusion_model. prefix is 2.3. A bare-key file
    # with neither stays AMBIGUOUS (allowed with a warning, user picks).
    if matches and set(matches) <= {"LTX-2.3", "LTX-2.5"} and len(matches) > 1:
        if any(k == "keyframes_abs_pos_embedding" for k in keys):
            log.append("Detected LTX-2.5: keyframes_abs_pos_embedding present")
            return "LTX-2.5", log
        if any(k.startswith("model.diffusion_model.transformer_blocks.") for k in keys):
            log.append("Detected LTX-2.3: model.diffusion_model. prefix present")
            return "LTX-2.3", log
        # fall through to the ambiguous report below

    if len(matches) == 1:
        arch = next(iter(matches))
        n_markers = len(matches[arch])
        total_hits = sum(n for _, n in matches[arch])
        log.append(f"Detected {arch}: {n_markers} marker pattern(s) hit, "
                   f"{total_hits} layer(s) matched")
        return arch, log
    
    # Multiple architectures matched - report which won and by how much
    log.append("⚠️  Multiple architectures matched (ambiguous):")
    for arch, hits in matches.items():
        total = sum(n for _, n in hits)
        log.append(f"  - {arch}: {len(hits)} pattern(s), {total} layer hits")
    return "AMBIGUOUS", log


def verify_architecture_match(safetensors_path, declared_arch):
    """
    Verify the user's declared architecture matches what's actually in the file.
    
    Returns:
        (ok: bool, message: str)
    
    ok=True means safe to proceed (match, or unknown which we allow).
    ok=False means abort the batch.
    """
    try:
        detected, log = detect_architecture(safetensors_path)
    except Exception as e:
        return False, f"Failed to read source file header: {e}"
    
    log_text = " | ".join(log)
    
    if detected == "UNKNOWN":
        # Unknown architecture - allow with a notice. Could be a future model
        # variant that doesn't match our markers. The user takes responsibility.
        return True, (
            f"⚠️  Could not auto-detect architecture from layer keys. "
            f"Proceeding with user-selected '{declared_arch}'. "
            f"({log_text})"
        )
    
    if detected == "AMBIGUOUS":
        # Markers from multiple architectures matched - this is suspicious.
        # Don't abort, but warn loudly.
        return True, (
            f"⚠️  Source file matched markers from multiple architectures. "
            f"Proceeding with user-selected '{declared_arch}', but verify the file. "
            f"({log_text})"
        )
    
    if detected == declared_arch:
        return True, f"✅ Architecture verified: {detected}"
    
    # Mismatch: hard abort
    return False, (
        f"❌ ARCHITECTURE MISMATCH\n"
        f"   You selected: {declared_arch}\n"
        f"   File appears to be: {detected}\n"
        f"   ({log_text})\n"
        f"   Change the Architecture Selection radio button to '{detected}'\n"
        f"   and click START again. Aborting to prevent damaged output."
    )
