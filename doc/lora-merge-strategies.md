# LoRA Merge Strategies

Back to [README](../README.md)

Quant Station has two distinct adapter workflows:

- **LoRA Merge** bakes adapters into a selected base checkpoint.
- **Merge LoRAs** needs no base checkpoint. It combines two or more adapters into one reusable adapter file.

## Which merge method?

| Method | What it does | Use it for |
|---|---|---|
| **Same as ComfyUI** (`comfyui`, UI default) | Applies every layer of every LoRA, in list order, at the strength you set | Everything, unless you need one of the rows below |
| **Additive** (`additive`) | Same sum, but skips protected layers (timestep/AdaLN, input/output, norms). In Merge LoRAs: sum, then compression to a rank | Keeping the base model's conditioning untouched; smaller LoRA files |
| **Consensus** (`consensus`) | Weighted average per row instead of a sum | Several versions of the same LoRA. Not for combining different styles |

Measured on random block layers of real Krea 2 and MiniMax H3 LoRAs, all at strength 1. "Strength left" is the least-squares share of each input LoRA in the result:

| Method | Strength left, 2 LoRAs | 3 LoRAs | 4 LoRAs |
|---|---|---|---|
| ComfyUI / Additive | 1.00 each | 1.00 each | 1.00 each |
| Consensus | 0.55-0.76 | 0.40-0.45 | 0.33-0.36 |

**GRAVITON** was removed from LoRA merging and stays in Model Merge. Baking a LoRA stack is its end point (`B = base + sum`, `t = 1`), where the sign and geodesic steps return `B`, and a low-rank delta leaves the noise filter nothing to remove. On a real Krea 2 base with three LoRAs the result matched plain addition to four decimals on all 14 tested layers.

### Same as ComfyUI

- **Reference:** `comfy/lora.py` and `comfy/weight_adapter`. Key names, alpha handling, patch order and duplicate handling follow ComfyUI. Names ComfyUI does not load are not baked either and are listed in the log; if half or more of a file is affected, the run stops. Use **Normalize LoRA** to fix such files.
- **Supported:** LoRA, DoRA, LoHa, direct and factorized LoKr, `.diff`, `.diff_b`, `w_norm`/`b_norm`, `set_weight`, split q/k/v on fused QKV (MOSS) and attention settings (`comfy_attention.config`, stored in the checkpoint). LoCon mid weights, Tucker LoHa/LoKr, GLoRA, OFT/BOFT and `reshape_weight` stop the run with an error.
- **Checked** tensor by tensor against ComfyUI's own code on full BF16 checkpoints: MOSS Image bit-identical (379/379); Krea 2 and pruned H3 identical except for BF16 rounding on about one value per million or fewer. This compares weights, not rendered images. LTX and WAN are covered by synthetic tensors only. Repeat the synthetic check with `DASIWA_COMFYUI_PATH=<ComfyUI> PYTHONPATH=. <ComfyUI python> tests/test_comfy_stack.py`.
- **Not the same any more** when a LoRA is limited to some layers, Protect Token Refiner or Unchain is on; the UI says so. Text-encoder patches are not part of a diffusion checkpoint: keep loading that LoRA on the CLIP model.
- **Quantizing afterwards:** baking into BF16 and then quantizing is not bit-identical to loading LoRAs live on an already quantized model. Compare against the live stack on the same BF16 base.
- The turbo switches are not needed: timestep layers are always included.
- **Merge LoRAs** in this mode joins the factors without SVD, so ranks add up (32 + 64 = 96). Load the file at strength 1. LoKr that overlaps another adapter, DoRA and LoHa cannot be joined without loss and are refused; bake those instead.

API and CLI requests without `merge_algorithm` keep their old defaults (`additive` for baking, `consensus` for composing), and old recipes reload with the method they were made with.

## Consensus-Weighted Blending

For every row, CWB computes the median direction and each contributor's cosine similarity `s` to it, and weights contributors by `s² · (1.5 − s)⁴`. Contributors pointing away from the median get weight 0. The weighted average is rescaled to the contributors' mean row norm. If every weight is 0, it falls back to equal weights. A layer supplied by one adapter is kept as it is; missing layers are not treated as zero contributors.

This is the former **Balanced** preset. Conservative and Neutral were removed: on real LoRAs they spread the strength less evenly (one LoRA kept 0.92 and the other 0.16 in the worst case). Requests that still name them are refused.

Useful starting defaults, not universal quality claims:

| Architecture | Layer strategy | Adapter strength | Global | Strict | Dry-run |
|---|---|---:|---:|:---:|:---:|
| MiniMax H3 | Balanced | 1.0 | 1.0 | yes | yes |
| LTX-2.3 | All | 1.0 | 1.0 | yes | yes |
| LTX-2.5 | All | 1.0 | 1.0 | yes | yes |

Alpha normalization, per-adapter strength, global strength, and architecture strategy are applied before consensus. Effective strength is limited to ±3. Adaptive scaling and Krea 2 unchain are intentionally unavailable with checkpoint consensus because they alter the same delta semantics.

## Architecture Strategies (layer filters)

The UI shows these as "All layers", "Attention only" and so on; the names below are the API and recipe values. `Balanced` and `All` both mean all layers.

**MiniMax H3 strategies** (Balanced, Motion, Visuals): classify `attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`, token-refiner, structural/preserved, and other keys. Structural AdaLN/modulation/norm/rope and baked companion tensors remain untouched.

**LTX-2.3 / LTX-2.5 types** (All, Video, Audio): classify video, audio, cross-modal bridge, caption, patchify/output, norm, and other tensors. All follows normal live-LoRA behavior; Video excludes audio keys; Audio includes audio and A/V bridge keys.

**WAN 2.2 strategies** (Balanced, Motion, Visuals): preserve modulation, patch embedding, norms, and baked companions. WAN has no Audio strategy.

**Krea 2 strategies** (Balanced, Style, Content): Style merges attention only; Content merges feed-forward only. Structural and normalization tensors remain preserved.

**MOSS Image strategies** (Balanced, Attention, Feed-forward): classify `layers.N.proj.qkv` (fused attention), `proj.o`, `proj.ffn_up_gate`, `proj.ffn_down`, embedder/output, norm/modulation, and other keys. Rope, per-block and QK norms, time/text/video embedders, modulation and the final norm stay preserved. MOSS is an image DiT, so the presets split by subnet rather than motion/visuals.

## Adapter Input and Output

Inputs may be standard safetensors LoRA (`lora_A/B` or `lora_down/up`), PEFT/Diffusers named adapters (`lora_A.<adapter>.weight`), direct LoKr (`lokr_w1/w2`), or ComfyUI `.diff`. Direct LoKr uses `delta = kron(w1, w2)` and ignores stored alpha for ComfyUI parity. Factorized LoKr (`lokr_w1_a/b`, `lokr_w2_a/b`, optional `lokr_t2`) is reported but unsupported.

**Fused-QKV fan-in**: a split `q`/`k`/`v` adapter whose base only carries a fused `*.qkv` weight (MOSS Image and similar uniform-MHA layouts) is mapped onto the corresponding third of the fused rows (q|k|v order) instead of being dropped. The guard requires `out_features = 3 × adapter rows` and matching column counts; GQA-shaped fusion is refused and the pair stays reported as unmatched. If the same LoRA also ships a direct `.qkv` pair (musubi/kohya exports do), the split fan-in pairs are skipped as duplicates (`duplicate_fanin_skipped`) so the attention update is never double-baked. MOSS kohya exports (`lora_unet_layers_N_proj_qkv…`) map through the standard underscore naming table.

**Partial-match safety gate**: when a LoRA has at least one adapter pair and half or more of its pairs (including `.diff` patches) miss the base checkpoint, the run aborts with a per-file report instead of silently baking a partial LoRA; dry runs abort the same way. Smaller unmatched fractions always log an explicit WARNING. Enable **Allow partial LoRA matches** to override.

## LoRA Normalize (standardizing recipes and types)

`lora-normalize` (WAN 2.2 / LTX-2.3 / LTX-2.5 / Krea 2 / MiniMax H3; MOSS uses the dedicated `moss-lora-convert`) rewrites any adapter into the target checkpoint's canonical key convention **without a base checkpoint**: kohya `lora_unet_*`, PEFT named adapters, `base_model.model.`/`diffusion_model.` prefixes and mixed combos are canonicalized; per-tensor alpha is folded into the B factor (the output has no alpha keys, so mixing is unambiguous). Factorized LoKr is materialized into direct LoKr (`w = B@A`, the same orientation the ComfyUI-parity kron merge assumes; t2-remixed LoKr is refused rather than guessed). Optional energy-driven SVD rewrites `.diff → LoRA` and `LoKr → LoRA` (lossy and reported). Everything else is lossless renaming/scaling — bake-equivalence is unit-tested. Auto-detection scores architecture-specific leaves. Files that are not adapters (e.g. standalone conditioning bridges) are rejected with a clear error by design.

Standard LoRA output writes canonical `.lora_A.weight` and `.lora_B.weight` tensors. Scale is absorbed into the factors, so no alpha is written. SVD chooses the smallest rank meeting the requested Frobenius-energy target, bounded by Max Rank when nonzero; the cap can prevent reaching the target.

Direct LoKr output writes `.lokr_w1` and `.lokr_w2` with no alpha. A general consensus delta is not necessarily one Kronecker product, so Quant Station computes the nearest single Kronecker product for an explicit factor layout and reports relative reconstruction error. The layout comes from a compatible direct-LoKr input. Forced LoKr fails rather than guessing when no anchor exists. Auto uses direct LoKr for anchored layers and standard LoRA otherwise; verify mixed-layout loading in the target ComfyUI version before distribution.

All composition output is written atomically. Dry-run writes no output and reports layer counts, selected output kinds, skipped mismatches, retained energy, and reconstruction error. Detailed local paths and settings are stored in the adjacent recipe, not embedded in model metadata.

## Recipe Reload

Every quantization, checkpoint merge, and adapter composition writes a human-readable `.txt` recipe alongside its output, with the same file name. Use **Load Recipe** to restore a previous run. Composition recipes start with `DaSiWa LoRA Compose Recipe` and record all source adapters, strengths, consensus settings, output policy, and per-layer factorization report.

## References

The consensus design is based on silveroxides' Consensus-Weighted Blending implementation and informed by TIES-Merging and DARE. Musubi and Kohya are conventional additive-merge parity references. Quant Station reconstructs fixed-coordinate deltas before consensus so standard LoRA, direct LoKr, and `.diff` inputs can interoperate; its output is therefore not byte-equivalent to silveroxides' latent-factor LoRA output.
