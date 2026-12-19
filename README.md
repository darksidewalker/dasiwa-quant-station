# DaSiWa Quant Station

DaSiWa Quant Station is a local quantization and LoRA merge workbench for video and image diffusion models. It combines a modern Go-powered web UI with proven Python quantization engines for GGUF and safetensors workflows, plus architecture-aware LoRA merging with per-LoRA strategy control.

Built around the practical pain points of WAN 2.2, LTX-2.3, Krea 2, and MiniMax H3 diffusion checkpoints: preserving 5D/video-critical tensors, keeping full-checkpoint companion modules safe, injecting modelspec metadata, avoiding INT8 paths that produce corrupted video, and merging LoRAs with architecture-specific tensor classification. Quant outputs carry an EC-based, only-you-can-decode `modelspec.watermark` provenance token.

![Quant Station Preview](assets/DaSiWa-QuantStation.webp)

---

## Table of Contents

- [At a Glance](#at-a-glance)
- [Quick Start](#quick-start)
- [Choosing Formats](#choosing-formats) (incl. [Support Matrix](#support-matrix))
- [Quantization Workflow](#quantization-workflow)
- [MiniMax H3 NVFP4 HQ mixed profile](#minimax-h3-nvfp4-hq-mixed-profile)
- [LoRA Merge Workflow](#lora-merge-workflow)
- [Diffusers → H3 LoRA conversion](#diffusers--h3-lora-conversion)
- [Model Merge (model-level)](#model-merge-model-level)
- [Architecture And Preservation](#architecture-and-preservation)
- [Diagnostic Tools](#diagnostic-tools)
- [UI Features](#ui-features)
- [Update & Restart](#update--restart)
- [Provenance Watermark](#provenance-watermark)
- [Project Layout](#project-layout)
- [API Endpoints](#api-endpoints)
- [Credits](#credits)

Detailed reference material lives in the [doc/](doc/) folder — linked from each section below.

---

## At a Glance

| Area | What it does |
|------|-------------|
| Safetensors quantization | FP8, NVFP4, **NVFP4 HQ** (H3 per-block mixed profile), MXFP8, Hybrid MXFP8, INT8 Tensor-wise, INT8 Row-wise ConvRot Runtime, **INT4 ConvRot**, **W4A8 (asym_w4a8_int8)** and **W6A8 (w6a8_int8)** via `silveroxides/convert_to_quant` and `comfy-kitchen` |
| GGUF conversion | F32/BF16/F16/Q8_0/Q6_K/Q5_K/Q4_K/Q3_K/Q2_K via `ggufy` with sensitivity maps for video tensor preservation |
| H3 LoRA conversion | **Diffusers → H3**: converts Diffusers-format MiniMax H3 LoRAs (`transformer_blocks.N.attn.to_q`…) to ComfyUI-native H3 keys, exactly or SVD re-ranked |
| LoRA merge | Architecture-aware additive, consensus, or opt-in GRAVITON checkpoint baking plus base-free LoRA-to-LoRA composition with standard LoRA or direct LoKr output; MiniMax H3, LTX-2.3, WAN 2.2, Krea 2 and MOSS Image profiles, split q/k/v fan-in onto fused-QKV bases, per-adapter strength, dry-run, strict matching, and a partial-match safety gate |
| Layer safety | Verified preserve/rescue tables for WAN 2.2, LTX-2.3, LTX-2.5, Krea 2, MiniMax H3, and MOSS Image. Baked VAE/text/audio companion preservation for full checkpoints |
| Metadata tools | Preview, read, inject modelspec metadata. In-place header rewrite (avoids GB-scale full rewrites). EC-based `modelspec.watermark` provenance (only-you-can-decode). Stale source hashes (`civitai.hash.*`, `modelspec.hash_sha256`) are dropped from generated outputs — they describe the source checkpoint, not the quant/merge result. **Loader metadata preservation** — per-run checkbox (on by default) that keeps loader-critical `__metadata__` (config, architecture, implementation, runtime quant layout) from the source checkpoint through quantization, LoRA merge, and model merge; the generated layout always wins over stale source layout, and unsupported quantized merge sources fail closed |
| Diagnostics | 5D tensor scanner, pattern audit, LoRA shape-mismatch detection with ratio analysis |
| Hardware monitor | Real-time CPU%, RAM, GPU%, VRAM bars with 5-second polling |
| Memory cleanup | One-button RAM/VRAM cache release (Go GC, Python GC, malloc_trim, PyTorch/CuPy cache) |
| Convenience | User-selectable output folder, file browser search (sortable by name/date/size), settings + per-selector folder persistence, recipe reload, backend status indicator, Quit button |

---

## Quick Start

```bash
chmod +x start-linux.sh
./start-linux.sh
```

Then open:

```text
http://127.0.0.1:7878
```

The startup script handles setup and upgrades through one `uv` resolution: `pyproject.toml` declares the environment, a local `uv.lock` records the resolved compatible package set, and `uv sync --upgrade` updates direct and transitive dependencies together. The local lock is intentionally ignored by Git so dependency refreshes from the Update button do not dirty the source checkout or block the next `git pull`. The same update run self-updates standalone `uv` installations and refreshes `ggufy` when GitHub publishes a newer release. Published `comfy-kitchen` CUDA wheels provide INT4 ConvRot and W4A8, so normal setup no longer compiles it locally or installs a separate cuBLAS version. Torch supplies the compatible CUDA 13.0 runtime libraries. The script then builds and starts the Go UI.

### Launch Modes

```bash
./start-linux.sh              # Full setup/update, build, launch
./start-linux.sh --setup-only # Setup only, no launch
./quantstation                # Run already-built binary directly
./build.sh                    # Rebuild Go binary without setup
```

Starting `./quantstation` directly skips dependency updates and rebuilds — use when you just want to launch fast.

Models are loaded from `$DASIWA_MODELS_DIR` (if set), `~/models`, or `<project-root>/models`.

---

## Choosing Formats

| Format | Best Use |
|--------|----------|
| FP8 | RTX 40/50-series quality baseline |
| NVFP4 | Blackwell VRAM savings |
| NVFP4 HQ | MiniMax H3 VRAM + quality balance (mixed NVFP4 profile) |
| MXFP8 | Blackwell microscaling (SM >= 10.0 required) |
| Hybrid MXFP8 | Ada + Blackwell compatibility |
| INT4 ConvRot | Maximum compression (LTX-2.3, LTX-2.5, WAN 2.2, Krea 2, MiniMax H3) |
| W4A8 | MiniMax H3 reference low-bit (asym_w4a8_int8) |
| W6A8 | MiniMax H3 uniform 6-bit weights / INT8 activations, group 32, ConvRot 256 |
| INT8 Tensor-wise | Safer INT8 path for broad ComfyUI compatibility |
| INT8 Row-wise ConvRot Runtime | Runtime-specific INT8 (requires matching activation rotation) |
| GGUF Q formats | llama.cpp-style deployment |

Full per-format details (notes, strategy/source requirements) are in [doc/choosing-formats.md](doc/choosing-formats.md).

### Support Matrix

An architecture marked with 🔒 has locally verified preserve/rescue tables. Others rely on upstream `convert_to_quant` preset skip rules. GGUF sensitivity maps are generated for every architecture (local preserve/rescue tables for 🔒 architectures, baked-companion patterns otherwise); Q1_0 is disabled.

Diffusion architectures only. The text-encoder presets (T5-XXL, Qwen 3.5, Mistral, Visual, Generic Text) and `Not set` also quantize via upstream `convert_to_quant` presets only — no local layer tables — and are not listed here.

| Architecture | FP8 | NVFP4 | NVFP4 HQ | MXFP8 | Hybrid MXFP8 | INT4 ConvRot | W4A8 | W6A8 | INT8 Tensor-wise | INT8 ConvRot RT | GGUF |
|-------------|:---:|:-----:|:--------:|:-----:|:------------:|:------------:|:----:|:----:|:----------------:|:---------------:|:----:|
| WAN 2.2 🔒 | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| LTX-2.3 🔒 | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| LTX-2.5 🔒² | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| Krea 2 🔒 | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| MiniMax H3 🔒 | &#x2705; | &#x2705; | &#x2705; | &#x2705; | &#x2705; | &#x2705; | &#x2705; | &#x2705; | &#x2705; | &#x2705; | &#x2705; |
| MOSS Image 🔒¹ | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x26A0; |
| Flux.2 | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| Hunyuan Video | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| Qwen Image | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| Z-Image | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| Z-Image Refiner | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| Anima | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| Radiance | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| Distillation Large | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| Distillation Small | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| NeRF Large | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |
| NeRF Small | &#x2705; | &#x2705; | &#x274C; | &#x2705; | &#x2705; | &#x274C; | &#x274C; | &#x274C; | &#x2705; | &#x2705; | &#x2705; |

² LTX-2.5: preserve table verified against the `ltx25_v1.1-fp8_scaled` header (bare keys, 48 blocks, incl. `keyframes_abs_pos_embedding`). convert-to-quant 1.4.1 has no `--ltxv25` flag, so `--ltxv2` is reused with the stricter local layer config; not yet loader-verified end-to-end.

¹ MOSS Image is layer-config-only (no upstream preset). INT8 Row-wise ConvRot Runtime is verified end-to-end (ComfyUI load + forward vs BF16); the other ✅ formats use the same layer config but are not yet loader-verified. ⚠️ GGUF uses the MOSS preserve patterns for its sensitivity map but has not been loader-verified end-to-end yet.

### Workflow modes

| Mode | Input → output | Architectures |
|------|----------------|---------------|
| Quantize | checkpoint → quantized checkpoint (formats above) | per Support Matrix |
| LoRA Merge | checkpoint + adapters → baked checkpoint | GRAVITON: all listed architecture presets; dedicated preservation/strategy profiles: WAN 2.2, LTX-2.3, LTX-2.5, Krea 2, MiniMax H3 |
| Merge LoRAs | adapters → one reusable LoRA/LoKr | any |
| LoRA Extract | two checkpoints → LoRA | any; H3 adds full/pruned recipes |
| H3 Prune | full H3 checkpoint → pruned H3 checkpoint | MiniMax H3 only |
| Convert Adapter | full-width H3 adapter → pruned-gauge adapter | MiniMax H3 only |
| Diffusers → H3 | Diffusers-format H3 LoRA → ComfyUI-native H3 LoRA (exact or SVD re-rank) | MiniMax H3 only |
| Normalize LoRA | any adapter → canonical adapter (checkpoint-native keys, alpha folded, factorized LoKr materialized; MOSS split q/k/v → exact fused QKV) | WAN 2.2, LTX-2.3, LTX-2.5, Krea 2, MiniMax H3, MOSS Image |
| Queue | any of the above, added with **+ Queue**, run one after another with a per-item report | all modes |
| Model Merge | two checkpoints → merged checkpoint | MiniMax H3 (three recipes); LTX-2.3 × LTX-2.5 (`ltx_blend`) |

If an INT8 model produces pixel clutter, first try **INT8 Tensor-wise**. W4A8, W6A8 and NVFP4 HQ are MiniMax H3 only.

W6A8 requires `comfy-kitchen>=0.2.37` and a W6-capable ComfyUI runtime. It uses upstream symmetric uniform INT6 with scale search, FP8 group scales (32), FP32 channel scales and ConvRot 256. Only block qkv/out/fc1/fc2 weights are packed; AdaLN, norms, conditioning, token refiner, final layers and baked VAE/text/audio companions stay unchanged. Sources must be unquantized BF16/FP16 (FP32 is accepted); packed/FP8 sources are rejected. Outputs contain native `.comfy_quant` tensors and a companion recipe; existing outputs are never overwritten. This conservative final-layer policy differs from Kijai’s reference, which also packs `final_layer.video_out`. W6 inference quality is not implied by weight reconstruction tests.

### Optimizer vs Simple by format

This table describes the **Quantize** tab (not the separate LoRA/Model Merge strategies). The server validates format, architecture, and strategy before starting a job. “Accepted, ignored” means the selection is allowed but does not change the GGUF conversion.

| Target format | Optimizer-driven | Simple | Architecture restriction |
|---------------|:----------------:|:------:|--------------------------|
| FP8 | Yes | Yes | Any architecture (incl. text-encoder presets) |
| NVFP4 | Yes | Yes | Any architecture (incl. text-encoder presets) |
| NVFP4 HQ | Yes | Yes | MiniMax H3 only |
| MXFP8 | Yes | Yes | Any architecture (incl. text-encoder presets) |
| Hybrid MXFP8 | Yes | Yes | Any architecture (incl. text-encoder presets) |
| INT8 Tensor-wise | Yes | Yes | Any architecture (incl. text-encoder presets) |
| INT8 Row-wise ConvRot Runtime | Yes | Yes | Any architecture (incl. text-encoder presets) |
| INT4 ConvRot Runtime | No | Yes | WAN 2.2, LTX-2.3, LTX-2.5, Krea 2, MiniMax H3 |
| W4A8 | No | Yes | MiniMax H3 only |
| W6A8 | No | Yes | MiniMax H3 only |
| GGUF F32/BF16/F16 and Q8_0/Q6_K/Q5_K/Q4_K/Q3_K/Q2_K | Accepted, ignored | Accepted, ignored | Any architecture (incl. text-encoder presets) |

For safetensors formats using `convert_to_quant`, **Optimizer-driven** enables its optimizer-based rounding; **Simple** uses its deterministic `--simple` path. INT4 ConvRot, W4A8 and W6A8 have separate deterministic backends and require **Simple**. GGUF uses `ggufy --datatype`, not either strategy; its output is the same regardless of the mode selection. In a batch with several formats, the selected strategy must be accepted by **every** format (so adding INT4 ConvRot, W4A8 or W6A8 requires Simple). These are request/implementation capabilities, not a guarantee that every checkpoint or inference runtime is compatible; see [format requirements](doc/choosing-formats.md).

---

## Quantization Workflow

1. Pick a model folder or file with the file browser buttons
2. Select a safetensors checkpoint or GGUF source
3. The app inspects the source automatically; adjust architecture/full-checkpoint if needed
4. Choose formats from the grouped safetensors/GGUF chips (hover for explanations)
5. Pick **Optimizer-driven** for per-layer learned-rounding defaults, or **Simple** for uniform quantization
6. Toggle **Low VRAM** if GPU memory is constrained
7. Start the batch and watch the streamed log
8. Use Metadata tools to read/inject modelspec metadata when needed

---

### MiniMax H3 NVFP4 HQ mixed profile

NVFP4 HQ is a quality-boosted NVFP4 variant, available for MiniMax H3 only. It runs the same dedicated command (`--nvfp4 --comfy_quant`); the entire quality difference comes from the layer config, which keeps a verified per-block subset of the heavy linears at source precision instead of packing all 200 main-matrix layers:

- 27× `attn.out_proj` kept BF16 at blocks 0-15, 17, 19, 20, 27, 38, 43-47, 49
- 3× `mlp.fc2` kept BF16 at blocks 39, 45, 49

The 30-layer plan is a single source of truth in `core/layer_config_builder.py` (`H3_NVFP4_HQ_LAYER_PLAN` and related exports). It was derived from a deep analysis of working community NVFP4 quants of MiniMax H3 — see the upstream analysis repos listed under [Credits](#credits).

The pattern audit detects which profile an H3 NVFP4 file actually uses — `nvfp4_pure`, `nvfp4_hq_mixed`, `nvfp4_fp8_adaln_mixed`, or `nvfp4_mixed_unknown` — and reports mixed retention in a dedicated **MIXED-KEPT** section as a recognized variant, not a pattern miss. H3's heavy linears (incl. `fc2`) are excluded from the suspicious check, so intentionally-BF16 layers are never falsely flagged.

---

## Task Queue

Any mode's current settings can be captured with **+ Queue** next to the Start button instead of running immediately — the same validation runs, and the exact payload is stored server-side. Open **Queue (n)** in the top bar to:

- **Run Queue**: pending items run one at a time in list order; a failing item does not stop the rest
- **Stop Queue / delete single items / Clear Finished**
- **Click any item** for its report: status, error, and the full retained job log (`/api/jobs/{id}/log`)

The queue keeps running on the server while the page is closed; reopening the app restores the count and re-attaches the live console of the running item.

**Normalize LoRA** additionally accepts multiple adapters in one run: pick several files with checkboxes/Select All, and one batch normalizes them all. Outputs keep the adapter's own name plus a short suffix naming what was done (`…_norm.safetensors`, `…_fused.safetensors` for MOSS) next to each input, and the panel shows a per-item ✓/✗ report (click a row to replay that item's log).

## LoRA Merge Workflow

### GRAVITON adapter release 2026.11.13-graviton.1

Select **GRAVITON** in either existing algorithm selector; additive/consensus defaults are unchanged. See [CHANGELOG.md](CHANGELOG.md). Runtime versioning remains the SHA-256 prefix of the rebuilt executable (rebuild before running the new API).

- **Checkpoint baking, all listed architectures:** reconstruct each adapter's logical delta (`B @ A × alpha/rank`, direct `kron(w1,w2)`, or `.diff`/`.diff_b`), apply signed global/per-adapter/strategy scales, and sum in stable order. Set `B = base + sum(delta)` and invoke the existing GRAVITON kernel at `t=1`, automatic Gavish–Donoho spectral rank. This does **not** separately transform LoRA factors or reinterpret negative strengths as interpolation fractions. Trunk matrices use spectral/polar geometry and original-target row norms; conditioning-like matrices (AdaLN, modulation, norm, time/embed, caption/condition, rope, gate, refiner, text fusion) use spectral-linear treatment, never SLERP. Non-2D patches are ordinary additive updates; no flattening into invented matrix geometry.
- **Reusable adapter composition, no base:** choose **GRAVITON (base-free spectral)** in **Merge LoRAs**. Sum signed effective deltas first, then run the kernel's spectral-linear branch against zero (`polar=False`, `t=1`, GD-auto). A zero tensor is **not** used as a fictitious checkpoint for polar geometry. This is a base-free adaptation, not full-checkpoint geodesic merging. Bias patches remain additive. Existing LoRA/LoKr/Auto output serialization, energy and rank controls apply; choose **LoRA** for standard reusable A/B output. `output_rank=0` still means largest-input-rank auto cap, not unlimited. Reported relative error includes spectral filtering plus BF16 storage/rank compression; retained energy describes factorization of the filtered delta.
- **Safety:** native FP16/BF16/FP32/FP64 safetensors weights only; packed/quantized checkpoint baking remains rejected. Existing supported adapter representations/key mappings apply; this does not add new convolutional or factorized-LoKr support. Incompatible/unmatched/ambiguous targets, unsupported tensors and non-finite results fail closed in GRAVITON, even with skip/lenient matching selected. Explicit preservation/strategy exclusions remain reported. Zero strength is a no-op, and input order does not select an anchor adapter. Adaptive scaling, Krea unchain and complete-Turbo baking cannot be combined with GRAVITON.
- **Architecture policy:** the four dedicated bake profiles retain their existing preservation/strategy rules. Other listed presets use shared companion preservation and existing generic strategy classification; there are no newly validated architecture-specific preservation tables or inference-quality claims for those presets.
- **Execution:** existing per-target CUDA/headroom checks, CPU/OOM fallback, streaming atomic publication, cancellation and no-overwrite policy are retained. GRAVITON needs a dense logical delta plus spectral workspace **per touched layer**, not an entire checkpoint; large matrices can be substantially more expensive than additive merging. GD spectra above 8192 use the kernel's existing rank-64 fallback. Dry runs validate and report the plan without materializing/factorizing tensors or writing artifacts. Settings and recipe reload retain the algorithm; composition metadata/recipes state its base-free semantics.

This is an experimental community-derived method, not an inference-validated quality improvement. Compare matching prompt/seed renders before using or distributing an output.

1. Switch to **LoRA Merge** mode in the topbar mode switch (Quantize | LoRA Merge | Model Merge)
2. Select a base checkpoint in the Source panel
3. Add one or more LoRAs (multi-select, drag-and-drop supported). Each LoRA gets its own strategy type and independent strength multiplier
4. Set global strength scaling, toggle adaptive mode or strict matching
5. For Krea 2: toggle **Unchain** to negate `txtfusion.projector.weight` positions 8-10
6. Use **Dry run** to preview the merge recipe without writing output
7. Shape-mismatch diagnostics automatically detect LoRAs trained on different hidden dimensions and warn before merge
8. The **Display & Output Name** field in the Source panel sets the merged output filename (shared across all merge modes). Start the merge from the sidebar **Start Merge** button

Per-architecture strategy presets (LTX-2.3/LTX-2.5 All/Video/Audio, WAN 2.2 Balanced/Motion/Visuals, Krea 2 Balanced/Style/Content/Detail, MiniMax H3 Balanced/Motion/Visuals, MOSS Image Balanced/Attention/Feed-forward), supported LoRA formats, fused-QKV fan-in, the partial-match safety gate, consensus presets, and recipe reload are documented in [doc/lora-merge-strategies.md](doc/lora-merge-strategies.md).

### H3 pruning and coordinate-bound adapters

Pruning is not quantization, and EMA600 is a trained Turbo adapter checkpoint rather than a merge algorithm. Full-trained H3 AdaLN updates need both a factor projection and a constant bias update when converted to a pruned coordinate system. A matching input width does not establish compatibility with a target's `adaln_t_table`; independently generated SVD tables can use different signs and rotations.

The [H3 pruning and adapter reference](doc/h3-pruning-and-adapters.md) explains reference-compatible versus independent folding, affine offsets, the supplied full/pruned INT8 ConvRot commands, and numerical/runtime validation requirements. Bake into floating weights before quantization, and retain the runtime sampler and audio/video schedules when using Turbo updates.

### Extract a LoRA from two checkpoints

Switch to **LoRA Extract**, select the original checkpoint as Source and the compatible fine-tuned or modified checkpoint as the second checkpoint. The default **Any architecture — checkpoint difference** recipe subtracts matching 2-D weights and SVD-factorizes each nonzero delta into a standard LoRA. The selected architecture is verified against both headers. Both checkpoints must have identical tensor keys and shapes; biases and other non-matrix tensors cannot be represented by standard LoRA and are reported as unsupported. Frobenius energy controls retained signal, while Min/Max Rank bound each matrix factorization. MiniMax H3 retains its additional full and curve-pruned recipes; the pruned recipe requires a third target checkpoint for its AdaLN coordinate gauge.

### Merge LoRAs into a reusable adapter

Switch to **Merge LoRAs**, add at least two LoRA, direct-LoKr, or `.diff` adapters, and set each adapter's strength and architecture strategy. No base checkpoint is needed: this creates a reusable adapter rather than baking a checkpoint. Select a consensus preset, output representation, and factorization settings; leave **Dry run** on for a compatibility preview, then turn it off to write the adapter and adjacent `.txt` recipe. A dry run checks planning, not the numerical factorization or inference quality. Compare renders in ComfyUI using the same prompt and seed before distributing the result.

| Control | Effect |
|---|---|
| Consensus preset | **Balanced** (diversity weighting and comfort bandpass), **Conservative** (rejects weakly aligned rows), or **Neutral** (similarity weighting without diversity). H3 defaults to Balanced; other architectures default to Conservative when architecture selection changes. |
| Output adapter | **Auto** chooses direct LoKr only for layers with compatible direct-LoKr input anchors, otherwise standard LoRA. **LoRA** writes SVD factors. **Direct LoKr** requires a compatible anchor for every output layer and can approximate the merged delta lossily. |
| Max rank (0 = auto) | Caps standard LoRA SVD rank when positive. **0** removes the explicit cap but still defaults to the largest input rank per layer; larger ranks cost more memory, compute, and disk. |
| Frobenius energy | Requested fraction of squared singular-value energy retained by LoRA SVD (default 0.99); a rank limit can prevent reaching it. This target does not apply to LoKr layers or guarantee visual quality. |
| Mismatch | **Error** aborts on incompatible layers; **Skip incompatible layers** omits and reports them. Review skipped counts before using the output. |

**Protect Token Refiner** is optional and **off by default**, for checkpoint LoRA baking only. It leaves MiniMax H3 `token_refiner.*` (including wrapped keys) or Krea 2 `txtfusion.refiner_blocks.*` unchanged for both LoRA pairs and direct `.diff` patches, in Additive and Consensus modes. Dry runs show the skipped counts; checkpoint recipes and saved UI settings restore the option. This is a neural **Token Refiner**, not a tokenizer; adapter composition is unaffected.

Adapter composition rejects any input with no recognized LoRA/LoKr pairs or `.diff` patches before writing output, including standalone conditioning bridges with `fc1/fc2/fc3` weights and biases. Load those modules separately with a compatible runtime loader; full weights cannot safely be treated as LoRA deltas. Mixed adapters explicitly report every unsupported/unhandled tensor in logs, dry-run output, and the companion recipe; those tensors are not composed.

For **LoRA Merge** (checkpoint baking), choose **Additive** to sum scaled deltas or **Consensus** to blend contributors targeting the same tensor before adding the result to the base. The consensus preset is used only with Consensus. Per-adapter strength, global strength, and architecture strategy apply before consensus; effective strength is limited to ±3. Adaptive scaling and Krea 2 Unchain are unavailable in checkpoint consensus mode. Preset thresholds and detailed input/output limitations: [LoRA merge strategies](doc/lora-merge-strategies.md).

### Diffusers → H3 LoRA conversion

ComfyUI loads MiniMax H3 LoRAs only under its native module names, and has no slice targets for them. **Diffusers → H3** rewrites a Diffusers-format H3 LoRA (`transformer.`/`base_model.model.` prefixes, `lora_A/B` or `lora_down/up`, optional `.alpha`) as `diffusion_model.*` keys:

| Diffusers module | Native H3 module | Transform |
|---|---|---|
| `transformer_blocks.N.attn.to_q/to_k/to_v` | `blocks.N.attn.qkv_proj` | fused: A = [A_q; A_k; A_v], B = block-diagonal (rank r_q+r_k+r_v) |
| `attn.to_out.0` | `attn.out_proj` | copied |
| `ff.net.0.proj` | `mlp.fc1` | B row halves swapped (Diffusers `[value, gate]` → native `[gate, value]`) |
| `ff.net.2` | `mlp.fc2` | copied |
| `token_refiner.refiner_blocks.N.*` | `token_refiner.blocks.N.*` | same rules |
| curve file `adaln_proj.linear.curve_A/curve_B` | `blocks.N.adaln_proj.linear` | only when the target checkpoint is curve-form (`adaln_t_table`), otherwise skipped with a reason |

Pick the **Diffusers LoRA**, optionally the native **Target checkpoint** (verifies every output name/shape and decides curve applicability; reads the small AdaLN table to bind emitted curve updates to its canonical F32 SHA-256) and **Curve branches** (requires the checkpoint). `alpha/rank` is folded into B, so the output has no `.alpha`; strength 1.0 applies the mapped source update subject to BF16 factor-storage rounding. Unknown keys, orphan factors, missing q/k/v siblings and already-native input are errors listed in the dry-run report; nothing is silently dropped. **Exact** fuses without rank truncation but still rounds the stored factors to BF16 (the block-diagonal qkv B is about two thirds zeros); **SVD re-rank** factorizes each converted delta (Energy, Max rank; CPU) and reports per-module retained energy, median/worst relative error and modules above 5 % error in the console and `.txt` recipe. Outputs are never overwritten. Converted files remain MiniMax H3 derivatives under the MiniMax H3 Community License (and any adapter licence); compare renders with the same seed before relying on an SVD variant.

---

## Model Merge (model-level)

A model-level merge — not LoRA math. Four recipes: **LTX Blend** (LTX-2.3 × LTX-2.5: order-dependent, base layout/dtypes, structural keys and base-only companions copied from base, shared keys blended `W = A + s·(B − A)` in fp32, FP8-scaled inputs dequantized), plus **Hybrid MiniMax H3** (fl2va base + ref2va overlay, roles auto-detected), **Delta-fused MiniMax H3** (full ref2va − fl2va delta fused, rank-cappable), and **GRAVITON MiniMax H3** (geodesic rank-adaptive vector interpolation: spectral denoise incl. Gavish-Donoho auto rank + pre-geodesic sign mediation + polar per-row rows, order-dependent A×B, unquantized sources — or QuantStation W6A8 packs dequantized in-engine via comfy_kitchen behind an opt-in flag). Community overlays wrapped in the standard `model.diffusion_model.` prefix (and F16/BF16/F32 dtype mixes between the two files) are accepted automatically; the base dtype wins in the output. **Structural-layer preserve (on by default for delta + GRAVITON)** copies the conditioning-critical keys (adaln timestep table and projections, norms, rope, final output head, token refiner, patch/conditioning projections) from the base instead of blending them, so community overlays using foreign fold-mode parameterizations cannot poison merged conditioning. Full details: [doc/model-merge.md](doc/model-merge.md).

---

## Architecture And Preservation

The architecture selection controls the `convert_to_quant` preset and, for verified models, DaSiWa's local preservation table (WAN 2.2, LTX-2.3, LTX-2.5, Krea 2, MiniMax H3, MOSS Image). Unverified architectures fall back to upstream preset skip rules. The layer preservation model — **PRESERVE_PATTERNS** (skip), **RESCUE_PATTERNS** (FP8 bump on lower-bit bases), **BAKED_VAE_PATTERNS** (unconditional companion-module skip) — is explained in [doc/architecture-and-preservation.md](doc/architecture-and-preservation.md).

---

## Diagnostic Tools

- **5D Scanner:** Validate 5D tensor shapes in safetensors files. Detects video structural tensors and reports dimension anomalies
- **Pattern Audit:** Compare preserve/rescue pattern coverage against a checkpoint's tensor manifest. Shows matched/missed categories. For MiniMax H3 NVFP4 files it also detects the quant profile (`nvfp4_pure`, `nvfp4_hq_mixed`, `nvfp4_fp8_adaln_mixed`, `nvfp4_mixed_unknown`) and reports intentional mixed retention in a MIXED-KEPT section without false-flagging the kept heavy linears
- **Memory Cleanup:** One-button release of Go runtime memory, Python GC, libc malloc_trim, PyTorch CUDA cache, and CuPy cache
- **LoRA Shape Diagnostics:** Automatic detection of systematic shape mismatches (e.g., LoRA trained on different hidden dimensions) with ratio analysis and actionable warnings

---

## UI Features

- Dark theme, responsive layout, no heavy frameworks
- Backend status indicator showing service health
- File browser with recursive search, sortable by name / date / size (each row shows its modification date and file size)
- Hover tooltips on format chips explaining each quantization type
- Capability-aware controls: formats and strategies that don't apply to the selected architecture are disabled in the UI and rejected by the server (`quant_capabilities` matrix), with a live compatibility note under the format list
- Settings persistence via `localStorage` (survives app rebuilds; no cookie expiry)
- Every file selector independently remembers its last folder across sessions
- Multi-select LoRA browser with drag-and-drop
- "Preserve loader metadata" checkbox (on by default) in Quantize, LoRA Merge, and Model Merge — keeps the loader-critical metadata structure (config, architecture, runtime quant layout) from the source checkpoint in every output; unchecking restores a clean metadata set with only the loader-critical keys
- Custom output directory selector
- Quit button for clean server shutdown
- Tab-aware keepalive (server stays alive while browser tab is open)

---

## Update & Restart

In-app **Update & Restart**: pulls latest source from origin/main, refreshes dependencies, rebuilds the Go binary, and cleanly restarts the server. If your system needs `sudo` for missing packages, run from a terminal — the browser cannot securely answer password prompts.

---

## Provenance Watermark

Every quantized and LoRA-merged output carries an EC-based provenance token in the `modelspec.watermark` field: ephemeral X25519 (ECIES) wrapping AES-256-GCM, derived from your local passphrase — unique per output, decodable only by you. Without a configured secret the field is simply not written.

- Scheme, payload, decode semantics: [doc/watermark.md](doc/watermark.md)
- Secret resolution: `DASIWA_WATERMARK_PASSPHRASE` → `DASIWA_WATERMARK_KEY` → `~/.dasiwa/watermark.key` (0600, outside the repo)
- UI: **Watermark outputs** checkbox (on by default) with live key-status hint; per-job kill switch when unchecked
- Status endpoint: `GET /api/watermark` (never returns the secret value)

```bash
python scripts/go_bridge.py watermark-key --passphrase "your-passphrase"  # persist key (0600)
python scripts/go_bridge.py watermark path/to/output.safetensors         # decode token
python scripts/go_bridge.py watermark-status                             # key available?
```

---

## Project Layout

The full annotated file tree is in [doc/project-layout.md](doc/project-layout.md). Short version: `cmd/quantstation` (Go entry point), `internal/app` (HTTP server + SSE jobs), `web/` (frontend), `scripts/go_bridge.py` (Go→Python bridge), `core/` (quantization, LoRA/model merge, metadata, watermark engines), `utils/` (detection, audit, scanning, monitoring).

---

## API Endpoints

The full endpoint table (config, system, browse/search, metadata, quantize, merges, update, jobs/SSE, tools, watermark) is in [doc/api-endpoints.md](doc/api-endpoints.md).

---

## Credits

- [silveroxides/convert_to_quant](https://github.com/silveroxides/convert_to_quant) — safetensors quantization engine
- [qskousen/ggufy](https://github.com/qskousen/ggufy) — GGUF conversion
- [Starnodes2024/comfyui-starnodes-modelconverter](https://github.com/Starnodes2024/comfyui-starnodes-modelconverter) — INT4 quantization code basis
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — GGUF format reference
- [City96 ComfyUI-GGUF tools](https://github.com/city96/ComfyUI-GGUF/tree/main/tools) — GGUF tooling
- [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) — TensorCore ConvRot W4A4 layout for INT4 ConvRot, and the AsymW4A8Int8 layout for W4A8 (MiniMax H3)

---

## License

- **Code** (Go web backend/UI, Python quantization and merge engines, incl. GRAVITON `core/model_merge_engine.py`): [GPL-3.0-or-later](https://www.gnu.org/licenses/gpl-3.0.html) — see `LICENSE` and `NOTICE`.
- **Docs & mathematical specifications** (`doc/`, incl. the [GRAVITON whitepaper](doc/graviton-whitepaper.md)): [CC-BY-SA-4.0](https://creativecommons.org/licenses/by-sa/4.0/).

- Upstream MiniMax H3 NVFP4 analysis (deep structural + mixed-profile analysis, incl. the NVFP4 HQ layer plan): [lilcheaty/MiniMax-H3-NVFP4](https://huggingface.co/lilcheaty/MiniMax-H3-NVFP4), [coolthor/MiniMax-H3-pruned-NVFP4](https://huggingface.co/coolthor/MiniMax-H3-pruned-NVFP4), [Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot](https://huggingface.co/Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot), [DmitryDB/MiniMax-H3-ComfyUI-Quants](https://huggingface.co/DmitryDB/MiniMax-H3-ComfyUI-Quants)
