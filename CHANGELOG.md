# Changelog

## 2026.12.xx-queue (unreleased, uncommitted)

- **Task Queue (all modes)**: new **+ Queue** button captures the current mode's exact settings (same validation as Start) and enqueues them on the server (`POST /api/queue`). The topbar **Queue (n)** opens a dialog with Run Queue / Stop / Clear, live status dots and a per-item report: click any item to see its full retained log and outputs (`GET /api/jobs/{id}/log`; jobs now keep a 4000-event log). Items run one at a time in list order; a failed item does not stop the rest; pending items can be deleted; the queue keeps running server-side across page reloads and the UI re-attaches its live console.
- **Normalize LoRA multi-select**: the picker now supports checkboxes/Select All and the panel lists every queued adapter as removable chips. One run processes all of them (`input_paths`); each output is named `<adapter>_normalized.safetensors` next to its input (single-adapter runs keep the Display & Output Name). `core/batch_runner.py` wraps both normalize engines: structured `item_start/item_done/item_error/batch_done` events, per-item failure isolation, exactly one final done event.
- The Normalize panel shows a **batch result report** (✓/✗ per adapter, click to replay that item's log).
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
