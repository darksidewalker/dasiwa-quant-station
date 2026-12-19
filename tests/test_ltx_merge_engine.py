"""Tests for the LTX Blend model-merge recipe (LTX-2.3 x LTX-2.5).

Covers: prefixed base vs bare overlay, FP8-scaled (F8_E4M3 + scalar
weight_scale) dequantization, structural preserve, base-only copy,
overlay-only drop, dry-run, and shape-mismatch failure.
"""

import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from core.model_merge_engine import run_model_merge


def _base_tensors(prefix="model.diffusion_model."):
    """Tiny LTX-2.3-style base (full-checkpoint flavoured)."""
    p = prefix
    return {
        f"{p}transformer_blocks.0.attn1.to_q.weight": torch.full((4, 4), 1.0, dtype=torch.bfloat16),
        f"{p}transformer_blocks.0.attn1.to_q.bias": torch.full((4,), 1.0, dtype=torch.bfloat16),
        f"{p}transformer_blocks.0.ff.net.0.proj.bias": torch.full((4,), 7.0, dtype=torch.bfloat16),
        f"{p}adaln_single.linear.weight": torch.full((4, 4), 2.0, dtype=torch.bfloat16),
        f"{p}patchify_proj.weight": torch.full((4, 2), 3.0, dtype=torch.bfloat16),
        "vae.decoder.weight": torch.full((2, 2), 9.0, dtype=torch.bfloat16),
    }


def _overlay_tensors():
    """Tiny LTX-2.5-style overlay: bare keys, one FP8-scaled linear."""
    return {
        "transformer_blocks.0.attn1.to_q.weight": torch.full((4, 4), 2.0, dtype=torch.float8_e4m3fn),
        "transformer_blocks.0.attn1.to_q.weight_scale": torch.tensor([1.5], dtype=torch.float32),
        "transformer_blocks.0.attn1.to_q.bias": torch.full((4,), 5.0, dtype=torch.bfloat16),
        "adaln_single.linear.weight": torch.full((4, 4), 100.0, dtype=torch.bfloat16),
        "patchify_proj.weight": torch.full((4, 2), 100.0, dtype=torch.bfloat16),
        "keyframes_abs_pos_embedding": torch.full((1, 4), 42.0, dtype=torch.bfloat16),
    }


def _run(tmp: Path, base, overlay, **kw):
    base_path = tmp / "base.safetensors"
    overlay_path = tmp / "overlay.safetensors"
    save_file(base, str(base_path), metadata={
        "modelspec.title": "base", "config": '{"transformer":{}}',
        "quantization.bits": "FP8", "_quantization_metadata": '{"stale":true}',
    })
    save_file(overlay, str(overlay_path), metadata={"modelspec.title": "overlay"})
    payload = {
        "base_path": str(base_path),
        "overlay_path": str(overlay_path),
        "output_path": str(tmp / "out.safetensors"),
        "architecture": "LTX-2.3 / LTX-2.5",
        "recipe": "ltx_blend",
        "strength": 0.5,
        "watermark": False,
    }
    payload.update(kw)
    events = list(run_model_merge(payload))
    done = [e for e in events if e.get("type") == "done"]
    return events, done[-1] if done else {}, payload["output_path"]


class LtxBlendTests(unittest.TestCase):
    def test_blend_dequantizes_fp8_and_preserves_structure(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            _, done, out = _run(tmp, _base_tensors(), _overlay_tensors())
            self.assertEqual(done.get("status"), "finished")
            out_tensors = load_file(str(out))
            # Output keeps the base (prefixed) layout.
            self.assertIn("model.diffusion_model.transformer_blocks.0.attn1.to_q.weight", out_tensors)
            self.assertNotIn("keyframes_abs_pos_embedding", out_tensors)
            self.assertNotIn("model.diffusion_model.transformer_blocks.0.attn1.to_q.weight_scale", out_tensors)
            # FP8 dequant: overlay = 2.0 * 1.5 = 3.0; blend 1.0 + 0.5*(3.0-1.0) = 2.0
            q = out_tensors["model.diffusion_model.transformer_blocks.0.attn1.to_q.weight"]
            self.assertTrue(torch.allclose(q.float(), torch.full((4, 4), 2.0)))
            self.assertEqual(q.dtype, torch.bfloat16)
            # Bias blends too: 1.0 + 0.5*(5.0-1.0) = 3.0
            self.assertTrue(torch.allclose(
                out_tensors["model.diffusion_model.transformer_blocks.0.attn1.to_q.bias"].float(),
                torch.full((4,), 3.0)))
            # Structural keys copy from base, never blended.
            self.assertTrue(torch.allclose(
                out_tensors["model.diffusion_model.adaln_single.linear.weight"].float(),
                torch.full((4, 4), 2.0)))
            self.assertTrue(torch.allclose(
                out_tensors["model.diffusion_model.patchify_proj.weight"].float(),
                torch.full((4, 2), 3.0)))
            # Base-only keys copy verbatim.
            self.assertTrue(torch.allclose(out_tensors["vae.decoder.weight"].float(), torch.full((2, 2), 9.0)))
            self.assertTrue(torch.allclose(
                out_tensors["model.diffusion_model.transformer_blocks.0.ff.net.0.proj.bias"].float(),
                torch.full((4,), 7.0)))

    def test_strength_one_takes_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            _, done, out = _run(tmp, _base_tensors(), _overlay_tensors(), strength=1.0)
            self.assertEqual(done.get("status"), "finished")
            q = load_file(str(out))["model.diffusion_model.transformer_blocks.0.attn1.to_q.weight"]
            self.assertTrue(torch.allclose(q.float(), torch.full((4, 4), 3.0)))

    def test_bare_base_prefixed_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            overlay = {f"model.diffusion_model.{k}": v for k, v in _overlay_tensors().items()}
            _, done, out = _run(tmp, _base_tensors(prefix=""), overlay)
            self.assertEqual(done.get("status"), "finished")
            q = load_file(str(out))["transformer_blocks.0.attn1.to_q.weight"]
            self.assertTrue(torch.allclose(q.float(), torch.full((4, 4), 2.0)))

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            events, done, out = _run(tmp, _base_tensors(), _overlay_tensors(), dry_run=True)
            self.assertEqual(done.get("status"), "dry-run complete")
            self.assertFalse(Path(out).exists())
            self.assertTrue(any("shared 4" in (e.get("text", "") + e.get("status", "")) for e in events))

    def test_shape_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            overlay = _overlay_tensors()
            overlay["transformer_blocks.0.attn1.to_q.bias"] = torch.full((3,), 5.0, dtype=torch.bfloat16)
            _, done, out = _run(tmp, _base_tensors(), overlay)
            self.assertEqual(done.get("status"), "failed")
            self.assertFalse(Path(out).exists())

    def test_fp8_without_scale_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            overlay = _overlay_tensors()
            del overlay["transformer_blocks.0.attn1.to_q.weight_scale"]
            _, done, _ = _run(tmp, _base_tensors(), overlay)
            self.assertEqual(done.get("status"), "failed")

    def test_metadata_keeps_loader_config_drops_stale_quantization(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            _, done, out = _run(tmp, _base_tensors(), _overlay_tensors())
            self.assertEqual(done.get("status"), "finished")
            from safetensors import safe_open
            with safe_open(str(out), framework="pt", device="cpu") as f:
                meta = f.metadata()
            self.assertEqual(meta.get("config"), '{"transformer":{}}')
            self.assertEqual(meta.get("ltx_merge"), "baked")
            self.assertNotIn("quantization.bits", meta)
            self.assertNotIn("_quantization_metadata", meta)

    def test_preserve_structural_off_blends_adaln(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            _, done, out = _run(tmp, _base_tensors(), _overlay_tensors(), preserve_structural=False)
            self.assertEqual(done.get("status"), "finished")
            w = load_file(str(out))["model.diffusion_model.adaln_single.linear.weight"]
            self.assertTrue(torch.allclose(w.float(), torch.full((4, 4), 51.0)))


if __name__ == "__main__":
    unittest.main()
