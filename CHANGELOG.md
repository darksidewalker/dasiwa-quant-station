# Changelog

## 2027.01.xx-comfyui-merge (unreleased, uncommitted)

- **Faster quantizing, model merging and LoRA extraction:** W4A8, W6A8, INT4 ConvRot, GRAVITON and H3 delta now calculate on the GPU, layer by layer, and use the CPU when the graphics memory does not suffice or there is no CUDA card. Calculation alone for a pruned MiniMax H3 (40 GB, RTX 5090): W4A8 16 min → 5 s, W6A8 19 min → 31 s, INT4 66 s → 5 s, GRAVITON auto rank 24.5 min → 1.5 min (one layer of each large shape measured, multiplied by the layer count). Complete runs take longer, because the drive sets the pace. The result is equally accurate but not identical byte for byte to one from the CPU; the log and the quantization recipes name the device.
- **LoRA extraction** uses the eigenvectors of the smaller Gram matrix instead of a dense SVD, with the kept energy measured on the result. Same rank (±1) and error as the dense SVD on real H3 layers.
- **Less disk work:** large layers are read ahead while the GPU calculates, and on Btrfs/XFS the finished data is no longer written twice.
- **New merge method "Same as ComfyUI"** (`merge_algorithm: comfyui`), now the UI default in LoRA Merge and Merge LoRAs. Baking gives the result of loading the same LoRAs live: no protected layers, ComfyUI's key names, DoRA, LoHa, factorized LoKr, norm and `set_weight` patches, and attention settings. Merge LoRAs joins factors without loss (ranks add up). API defaults are unchanged.
- **Clearer merge options:** each method has a plain explanation, options a method does not use are hidden, and a note appears when a setting breaks ComfyUI parity. New LoRAs start at strength 1.0 (was 0.65), as in ComfyUI. Saved settings on the old defaults (Additive / Consensus) move to the new one once.
- **Removed GRAVITON from LoRA Merge and Merge LoRAs**; it gave the same result as Additive on real LoRAs, only slower. Model Merge keeps it. Old recipes and saved settings switch to Additive; API requests get an error.
- **Removed the Consensus presets** Conservative and Neutral. Consensus always uses the former Balanced weighting; API requests naming another preset get an error, and loading an old recipe that used one shows a note. API consensus requests without a preset now use Balanced for every architecture (was Conservative outside H3).
- Removed the Krea 2 "Detail" and H3 "Audio" layer presets: both silently did the same as Balanced.
- **Fixes:** CPU additive merging rounded to the checkpoint dtype after every LoRA and now rounds once. Merge LoRAs layer filters (Motion, Style, ...) dropped every layer on H3, MOSS Image and Krea 2. WAN attention filters skipped the output projection (`self_attn.o`, `cross_attn.o`). Additive and Consensus now warn when they ignore DoRA/LoHa/norm tensors.
- Tests: `tests/test_comfy_stack.py` (compares with ComfyUI's own code when `DASIWA_COMFYUI_PATH` is set), `tests/web_merge_methods.test.js`.

## 2027.01.xx-output-naming (unreleased, uncommitted)

- **Clean, consistent output names.** Quant outputs are `<name>-<format>`: `fp8`, `nvfp4`, `nvfp4-hq`, `mxfp8`, `hybrid-mxfp8`, `int8` (tensor-wise), `int8-convrot`, `int4-convrot`, `w4a8`, `w6a8`, GGUF `Q8_0` etc. `row-wise`, `runtime` and `mixed` are gone; `exact` stays for reference-derived configs. Example: `X-SFT-BF16` → `X-SFT-int8-convrot` (was `X-SFT-BF16_int8_row-wise_convrot_runtime_mixed`).
- A trailing source precision (`BF16`, `FP16`, `FP32`) is replaced by the format tag. Tags use the separator the name already uses (`-` or `_`), also for `norm`, `fused`, `fused-text`, `extract`, `pruned`, `gauge` and `h3`.
- **Recipes always share the output's name**: `X.safetensors` + `X.txt` for every mode (LoRA bake/compose/extract, H3 tools and W6A8 wrote `X.safetensors.txt`). A BF16 GGUF beside the safetensors of the same name writes `X.gguf.txt` instead of replacing that file's recipe.
- API defaults without a name: LoRA bake `<base>-merged` (was `ltx23_lora_merged`), extract `<modified>-extract` (was `minimax_h3_extracted_lora` / `checkpoint_delta_lora`).
- Quantizing refuses to write over its own source and logs when it replaces an existing output. Queue labels show the entered output name for every mode.
- Names live in `core/output_naming.py`, mirrored in `internal/app/output_naming.go`; both are tested against `tests/fixtures/output_naming.json`.

## 2027.01.xx-moss-turbo-complete (unreleased, uncommitted)

- **LoRA Merge, MOSS Image: optional "Complete MOSS Turbo"** (`moss_turbo_complete`), off by default. Bakes the timestep-conditioning layers (`time_embedding`, `shared_block_modulation`, `video_head_modulation`) that turbo LoRAs carry and the preserve rules skip. Works with additive and consensus, applies to every adapter in the list that carries them, and is stored in the recipe.

## 2027.01.xx-moss-text-part (unreleased, uncommitted)

- **Normalize LoRA, MOSS Image: optional "Keep text part (text_embedder)"**, off by default. Off keeps the previous output (picture layers only) and now logs how many text pairs were left out. On also converts `text_embedder.proj` and `text_embedder.blocks.N.{qkv|q/k/v,proj,ffn_up,ffn_gate,ffn_down}` (split q/k/v stacked exactly) and names the file `..._fused_text`. API: `keep_text_part` on `POST /api/moss/convert-lora`.
- **Fix: Normalize LoRA works from the Start button again.** The page sends `input_paths`, but `/api/lora/normalize` and `/api/moss/convert-lora` only accepted `input_path` and answered 400; only + Queue worked. Both accept either now. Without an output folder every file is written next to its own input.

## 2026.12.xx-moss-quant (unreleased, uncommitted)

- **MOSS Image quantization now runs** (previously aborted with `Unknown architecture 'MOSS Image'`, and the layer-config builder failed on the missing `RESCUE_PATTERNS` entry). `ARCH_REGISTRY` gains MOSS as a layer-config-only arch (no upstream flag; convert_to_quant 1.3.4 has no MOSS preset), `RESCUE_PATTERNS["MOSS Image"] = []`, and a `MOSS Image` modelspec template (was falling back to WAN 2.2 metadata).
- **MOSS preserve policy**: existing structural patterns rewritten fullmatch-safe/prefix-tolerant (the old `^shared_block_modulation(\.|$)`-style forms failed `re.fullmatch` on `.weight/.bias` keys). New `QUANT_PRESERVE_PATTERNS` (quantization-only, applied by the layer config, GGUF sensitivity map and pattern audit; LoRA merge/GRAVITON unchanged) keeps `video_embedder` (input patchify), `final_linear_video` (output head) and `text_embedder` (2-block text refiner + proj) at BF16.
- Verified on `mossImage_sft_bf16.safetensors`: audit 211 preserve / 168 default; real INT8 Row-wise ConvRot run via `POST /api/quantize` → 5.41 GB, exactly the 168 block linears INT8 (`convrot_groupsize 256, per_row`), all else BF16; loads in ComfyUI as `MOSSImage` with 168 quantized modules; forward vs BF16 on fixed random inputs cos 0.994-0.997 at t = 0.9/0.5/0.1.
- Tests: MOSS cases in `tests/test_layer_config_builder.py` (real key families, raw/stem/prefixed, search + fullmatch) and `tests/test_safetensors_engine_commands.py` (command carries layer config, zero arch flags, row-wise `_default`).

## 2026.12.xx-queue (unreleased, uncommitted)

- **Task Queue (all modes)**: new **+ Queue** button captures the current mode's exact settings (same validation as Start) and enqueues them on the server (`POST /api/queue`). The topbar **Queue (n)** opens a dialog with Run Queue / Stop / Clear, live status dots and a per-item report: click any item to see its full retained log and outputs (`GET /api/jobs/{id}/log`; jobs now keep a 4000-event log). Items run one at a time in list order; a failed item does not stop the rest; pending items can be deleted; the queue keeps running server-side across page reloads and the UI re-attaches its live console.
- **Normalize LoRA multi-select**: the picker now supports checkboxes/Select All and the panel lists every queued adapter as removable chips. One run processes all of them (`input_paths`). Outputs keep the adapter's own file name plus a short suffix naming the operation (`…_norm.safetensors`, `…_fused.safetensors` for MOSS) next to each input — Normalize no longer uses the Display & Output Name field at all. `core/batch_runner.py` wraps both normalize engines: structured `item_start/item_done/item_error/batch_done` events, per-item failure isolation, exactly one final done event.
- The Normalize panel shows a **batch result report** (✓/✗ per adapter, click to replay that item's log).
- **Input-derived output names across converters, prune and extract**: unless an explicit Display & Output Name is entered, outputs keep the *input file's own name* plus a short suffix naming the operation — Normalize `…_norm`, MOSS convert `…_fused`, LoRA Extract `…_extract` (from the modified checkpoint), H3 Prune `…_pruned` (from the full base), Convert Adapter `…_gauge` (from the adapter), Diffusers → H3 `…_h3` (from the Diffusers LoRA) — written next to the input. Shared helper `safetensors_stream.name_suffix()`; Extract and the H3 modes no longer require a Display & Output Name (the field stays as an optional override), and queue labels show the derived name. `tests/test_safetensors_stream.py` covers the default and the override.
- Tests: `internal/app/queue_api_test.go` (real end-to-end queue run incl. failure isolation + retained report log), `tests/web_queue.test.js` (5: capture routing, labels, route parity with the Go server), `tests/test_batch_runner.py` (4); web suite 55, Python 384, go test ok.

## 2026.12.xx-lora-normalize (unreleased, uncommitted)

- **LoRA Normalize (all architectures)**: new generic standardizer `core/lora_normalize_engine.py` (bridge `lora-normalize`, API `POST /api/lora/normalize`, topbar **Normalize LoRA** mode) for WAN 2.2 / LTX-2.3 / Krea 2 / MiniMax H3; the **Normalize LoRA** mode routes MOSS Image to the dedicated fused-QKV converter (`POST /api/moss/convert-lora`, `moss-lora-convert`). Canonicalizes kohya `lora_unet_*`, PEFT `lora_A.<adapter>.weight`, `base_model.model.` / `diffusion_model.` prefixes and mixed prefix combos into the checkpoint's own key convention; folds per-tensor alpha into the B factor (output carries no alpha keys); maps more kohya leaves (WAN self/cross_attn + ffn.0/2, Krea `first/tmlp.N/tproj.N/txtmlp.N`, H3 `audio_patch_proj/final_layer.*`).
- **Type materialization**: factorized LoKr (`lokr_w1_a/b`, `lokr_w2_a/b`) is now materialized into direct LoKr (`w = B@A`, same orientation the ComfyUI-parity kron merge uses) — previously reported-but-unsupported. Optional energy-driven SVD conversions `diff_to_lora_energy` and `lokr_to_lora_energy` (lossy, reported). t2-remixed LoKr stays explicitly unsupported (refused, not silently renamed).
- Library sweep: 69 real LoRAs across the Krea2/WAN22/MiniMaxH3/LTX2 folders dry-run normalize; 67 fully clean, 1 drops 4 conditioning-bridge tensors with an explicit warning, 1 standalone conditioning module rejected as designed.
- Tests: `tests/test_lora_normalize_engine.py` (6) incl. bake-equivalence (kohya-original vs normalized = identical checkpoint delta) and LoKr factorization; 380 passed, go test ok.
- **UI**: topbar **Normalize LoRA** mode with adapter picker, lossless-by-default options (SVD energy 0 = exact, optional diff→LoRA / LoKr→LoRA re-rank, MOSS note), MOSS Image auto-routes to the fused converter, output derived from Display & Output Name or `<adapter>_normalized.safetensors`; settings persist; empty `output_path` now resolves via `output_dir`/`output_name` in both engines. `tests/web_normalize.test.js` (6); 50 web tests pass.

## 2026.12.xx-moss-merge (unreleased, uncommitted)

- **MOSS Image is now a first-class LoRA merge architecture.** Auto-detection markers (`layers.N.proj.qkv/ffn_up_gate`, `video_embedder`, `final_linear_video`, `shared_block_modulation`), preserve table, Balanced/Attention/Feed-forward strategy presets, architecture dropdown entry, and verified against `mossImage_sft_bf16.safetensors` (379 tensors).
- **Fused-QKV fan-in**: split `q`/`k`/`v` adapter pairs bake into the correct third of a fused `*.qkv` base tensor (uniform MHA: rows verified `out = 3 × adapter rows`, matching columns; anything else stays unmatched). Works on CPU, CUDA, consensus and GRAVITON bake paths via zero-padded up factors. If the same LoRA also carries a direct `.qkv` pair (musubi/kohya exports ship both), the fan-in pairs are skipped as duplicates and counted (`duplicate_fanin_skipped`) — no double-baking.
- **More LoRA input formats discovered/mapped**: PEFT/Diffusers named adapters (`layers.0.proj.o.lora_A.default.weight`) and MOSS kohya naming (`lora_unet_layers_N_proj_{qkv,q,k,v,o,ffn_up_gate,ffn_down}`, with per-tensor alpha). Previously these yielded zero or half matches.
- **Partial-match safety gate**: a LoRA where ≥50 % of adapter pairs (incl. `.diff`) miss the base aborts the run (dry runs included) with a per-file report instead of silently writing a half-broken checkpoint; smaller gaps log an explicit WARNING. UI checkbox **Allow partial LoRA matches** (`allow_partial_unmatched`) overrides; recorded in recipes.
- Verified end-to-end on the local MOSS library: all 11 LoRAs (ai-toolkit fused, ai-toolkit split, kohya, diffusers-named) now match 100 %; real fan-in merge of `Moss-Afterlight-V1` (246 ops, 123 fan-in) reproduces hand-computed `q|k|v` row deltas within BF16 rounding (~1e-3).
- Tests: `tests/test_moss_merge.py` (10): detection, profile, naming, fan-in math, duplicate suppression, alpha scaling, named adapters, consensus fan-in, safety gate + override. Full suite 366 passed; `go test ./internal/app` ok.

## 2026.11.15-hyperflow-meta (unreleased, uncommitted)

- **HyperFlow H3 Flash checkpoints survive quantization.** The H3 layer-config preserves now keep the loader-contract tensors at source precision: `endpoint_time_embedder.*` (the step-endpoint embedder of the two-time `(t, r)` recipe) and every `.down`/`.up` low-rank factor, which `HyperFlowLoader` installs as plain bf16 ops. Dense `qkv_proj/out_proj/fc1/fc2` still quantize as before. `hyperflow_gate`/`hyperflow_sigmas` always passed through as non-`.weight` tensors; patterns now also cover them in audits.
- **`hyperflow` metadata is preserved and re-authored.** The loader-contract JSON entry from the source already survived the source-metadata merge; quantization now honestly rewrites its `weights` field to the output layout and stamps `requantized_by` so the contract matches the file.
- Tests: `tests/test_hyperflow_preservation.py` (3): keeps across all H3 base formats, metadata rewrite, absent-stays-absent.

## 2026.11.13-diffusers-lora (unreleased, uncommitted)

- New **Diffusers → H3** mode: converts a Diffusers-layout MiniMax H3 LoRA (any `transformer.`/PEFT prefix, `lora_A/B` or `lora_down/up`, with or without `.alpha`) into a ComfyUI-native H3 LoRA. Fuses q/k/v onto `qkv_proj` (`[q;k;v]`), swaps the `mlp.fc1` row halves, maps `token_refiner`, and applies curve branches only on `adaln_t_table` checkpoints. Unknown/unpaired keys and shape mismatches are reported in the dry run and abort without writing; already-native input is rejected.
- Optional **SVD re-rank** output (energy target, max rank) with per-module rank/energy/relative error plus median/worst recap in console and recipe; exact output is bit-identical to the DEAS converter. BF16, streamed module-by-module, no overwrite.
- Real runs on `Open-H3-Regenerate-2K` (258 modules, fused rank 1728/576): exact estimate 8.77 GiB; energy 0.999 → 2.35 GiB, median 3.15 % / worst 3.16 % relative error (94 s CPU); energy 0.999 + rank cap 512 → 2.24 GiB, worst 5.92 %, 2 modules over 5 %, 20 at the cap. Both SVD files load in ComfyUI (meta model from the graviton header) with 258/258 targets patched and 0 unloaded keys. Inference/render quality not verified.
- Fix: `core/adapter_factorization.py` clamped no longer; `energy=1.0` could pick one rank past the spectrum and crash.
- Cross-stack: engine `core/h3_diffusers_lora_engine.py`, bridge command, Go route `POST /api/h3/diffusers-lora` (H3Request gains `checkpoint_path`, `curve_path`, `representation`, `energy`, `max_rank`; `validateH3Request` now takes the command name), UI mode with persisted controls and recipe reload, README + `doc/api-endpoints.md`.
- Tests: `tests/test_h3_diffusers_lora_engine.py` (12), `tests/web_h3_diffusers.test.js` (6), `tests/test_h3_bridge_ui.py`, `internal/app/h3_api_test.go`; plus a headless Playwright check of the mode, Start payload and reload persistence.
- Not committed: the tree also contains a concurrent GRAVITON workstream; split or land the two separately.

## 2026.11.13-graviton.1

- Add opt-in GRAVITON to the existing checkpoint-bake and reusable-adapter composition workflows, API and persisted algorithm selectors.
- Bake reconstructed signed delta sums into floating checkpoints across all existing architecture presets; retain dedicated preservation profiles and non-matrix additive updates.
- Compose adapters with explicitly labelled base-free spectral GRAVITON, followed by the existing LoRA/LoKr factorization and numerical error reporting. No checkpoint polar geometry is claimed without a base.
- Record semantics and reloadable settings in recipes; fail closed on unsupported/unmatched tensors, non-finite arithmetic and incompatible baking controls.
- Bind converted H3 curve adapters to the checkpoint AdaLN table using canonical F32 SHA-256; reject unequal q/k/v output rows even when their fused shape matches.
- Allow nonwriting H3 dry runs from restored recipes with existing output/sidecar, retaining write-time no-overwrite and input validation. Clarify all-preset GRAVITON support versus four dedicated profiles, and exact fusion versus BF16 storage rounding.
- Keep existing additive/consensus defaults, per-layer CPU/CUDA fallback, streamed SSE progress, staged atomic artifacts and cancellation ownership.
- Add CPU numerical/architecture/atomicity regressions, isolated real HTTP→bridge→compose→bake tests, and UI/settings/recipe tests. No inference-quality guarantee.

The application uses the rebuilt executable's SHA-256 prefix as its runtime version; this release marker tracks the feature contract without replacing that binary identity scheme.
