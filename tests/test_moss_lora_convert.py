import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from core.lora_merge_engine import run_lora_merge
from core.moss_lora_convert_engine import run_moss_lora_convert


H = 6          # hidden
QKV = 3 * H    # fused rows


def _base(tmp: Path) -> Path:
    path = tmp / "moss_base.safetensors"
    g = torch.Generator().manual_seed(1)
    save_file({
        "layers.0.proj.qkv.weight": torch.randn(QKV, H, generator=g),
        "layers.0.proj.o.weight": torch.randn(H, H, generator=g),
        "layers.0.proj.ffn_up_gate.weight": torch.randn(2 * H, H, generator=g),
        "layers.0.proj.ffn_down.weight": torch.randn(H, 2 * H, generator=g),
    }, str(path))
    return path


def _convert(inp: Path, out: Path, **kw):
    payload = {"input_path": str(inp), "output_path": str(out), "dry_run": False, **kw}
    return list(run_moss_lora_convert(payload))


def _bake(base: Path, lora: Path, out: Path):
    return list(run_lora_merge({
        "base_path": str(base), "loras": [{"path": str(lora), "strength": 1.0}],
        "architecture": "MOSS Image", "strategy": "Balanced", "global_strength": 1.0,
        "output_path": str(out), "dry_run": False, "merge_device": "cpu",
    }))


def _split_lora(tmp: Path, name="split.safetensors", only=None):
    path = tmp / name
    g = torch.Generator().manual_seed(2)
    tensors = {}
    for leaf in (only or ("q", "k", "v")):
        tensors[f"diffusion_model.layers.0.proj.{leaf}.lora_A.weight"] = torch.randn(2, H, generator=g)
        tensors[f"diffusion_model.layers.0.proj.{leaf}.lora_B.weight"] = torch.randn(H, 2, generator=g)
    save_file(tensors, str(path))
    return path


class MossLoraConvertTests(unittest.TestCase):
    def _events_text(self, events):
        return "".join(e.get("text", "") for e in events if e.get("type") == "log")

    def test_split_lora_converts_to_exact_fused_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            lora = _split_lora(tmp)
            fused = tmp / "fused.safetensors"
            self._events_text(_convert(lora, fused))
            out = load_file(str(fused))
            self.assertEqual(list(out), [
                "diffusion_model.layers.0.proj.qkv.lora_A.weight",
                "diffusion_model.layers.0.proj.qkv.lora_B.weight",
            ])
            self.assertEqual(tuple(out["diffusion_model.layers.0.proj.qkv.lora_A.weight"].shape), (6, H))
            self.assertEqual(tuple(out["diffusion_model.layers.0.proj.qkv.lora_B.weight"].shape), (QKV, 6))
            src = load_file(str(lora))
            merged = (out["diffusion_model.layers.0.proj.qkv.lora_B.weight"].float()
                      @ out["diffusion_model.layers.0.proj.qkv.lora_A.weight"].float())
            expected = torch.zeros(QKV, H)
            for slot, leaf in enumerate(("q", "k", "v")):
                a = src[f"diffusion_model.layers.0.proj.{leaf}.lora_A.weight"].float()
                b = src[f"diffusion_model.layers.0.proj.{leaf}.lora_B.weight"].float()
                expected[slot * H:(slot + 1) * H] = b @ a
            # Factors are stored BF16 in the converted file; compare with BF16 tolerance.
            torch.testing.assert_close(merged, expected, rtol=2e-2, atol=2e-2)

    def test_text_part_is_left_out_by_default_and_exact_when_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tensors = load_file(str(_split_lora(tmp)))
            g = torch.Generator().manual_seed(3)
            prefix = "diffusion_model.text_embedder."
            for leaf in ("blocks.0.q", "blocks.0.k", "blocks.0.v", "blocks.1.ffn_gate", "proj"):
                tensors[f"{prefix}{leaf}.lora_A.weight"] = torch.randn(2, H, generator=g)
                tensors[f"{prefix}{leaf}.lora_B.weight"] = torch.randn(H, 2, generator=g)
            # Not a text module: still reported as unknown with the option on.
            tensors["diffusion_model.video_embedder.lora_A.weight"] = torch.randn(2, H, generator=g)
            tensors["diffusion_model.video_embedder.lora_B.weight"] = torch.randn(H, 2, generator=g)
            lora = tmp / "with_text.safetensors"
            save_file(tensors, str(lora))

            log = self._events_text(_convert(lora, tmp / "off.safetensors"))
            self.assertIn("Text part left out: 5", log)
            self.assertFalse([k for k in load_file(str(tmp / "off.safetensors")) if "text_embedder" in k])

            log = self._events_text(_convert(lora, tmp / "on.safetensors", keep_text_part=True))
            self.assertIn("video_embedder", log)
            out = load_file(str(tmp / "on.safetensors"))
            self.assertEqual({k.rsplit(".lora_", 1)[0] for k in out}, {
                "diffusion_model.layers.0.proj.qkv", prefix + "blocks.0.qkv",
                prefix + "blocks.1.ffn_gate", prefix + "proj"})
            merged = out[prefix + "blocks.0.qkv.lora_B.weight"].float() @ out[prefix + "blocks.0.qkv.lora_A.weight"].float()
            expected = torch.cat([tensors[f"{prefix}blocks.0.{leaf}.lora_B.weight"]
                                  @ tensors[f"{prefix}blocks.0.{leaf}.lora_A.weight"] for leaf in "qkv"])
            torch.testing.assert_close(merged, expected, rtol=2e-2, atol=2e-2)

    def test_bake_of_converted_matches_bake_of_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base = _base(tmp)
            lora = _split_lora(tmp)
            fused = tmp / "fused.safetensors"
            _convert(lora, fused)
            out_a = tmp / "bake_original.safetensors"
            out_b = tmp / "bake_converted.safetensors"
            _bake(base, lora, out_a)
            _bake(base, fused, out_b)
            a = load_file(str(out_a))["layers.0.proj.qkv.weight"]
            b = load_file(str(out_b))["layers.0.proj.qkv.weight"]
            # BF16 checkpoint storage + BF16 converted factors.
            torch.testing.assert_close(a, b, rtol=2e-2, atol=2e-2)

    def test_duplicate_direct_and_split_keeps_direct_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            g = torch.Generator().manual_seed(3)
            kohya = tmp / "kohya_both.safetensors"
            tensors = {
                "lora_unet_layers_0_proj_qkv.lora_down.weight": torch.randn(3, H, generator=g),
                "lora_unet_layers_0_proj_qkv.lora_up.weight": torch.randn(QKV, 3, generator=g),
            }
            for leaf in ("q", "k", "v"):
                tensors[f"lora_unet_layers_0_proj_{leaf}.lora_down.weight"] = torch.randn(2, H, generator=g)
                tensors[f"lora_unet_layers_0_proj_{leaf}.lora_up.weight"] = torch.randn(H, 2, generator=g)
            save_file(tensors, str(kohya))
            fused = tmp / "fused.safetensors"
            text = self._events_text(_convert(kohya, fused))
            self.assertIn("duplicates dropped: 1", text)
            out = load_file(str(fused))
            a = out["diffusion_model.layers.0.proj.qkv.lora_A.weight"].float()
            b = out["diffusion_model.layers.0.proj.qkv.lora_B.weight"].float()
            src = load_file(str(kohya))
            expected = src["lora_unet_layers_0_proj_qkv.lora_up.weight"].float() @ src["lora_unet_layers_0_proj_qkv.lora_down.weight"].float()
            torch.testing.assert_close(b @ a, expected, rtol=2e-2, atol=2e-2)

    def test_partial_split_embeds_zero_bands(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            lora = _split_lora(tmp, only=("q",))
            fused = tmp / "fused.safetensors"
            _convert(lora, fused)
            out = load_file(str(fused))
            b = out["diffusion_model.layers.0.proj.qkv.lora_B.weight"].float()
            self.assertFalse(b[H:].abs().sum().item())  # k/v bands stay zero

    def test_kohya_alpha_folded_into_factors(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            kohya = tmp / "kohya_o.safetensors"
            down = torch.full((3, H), 0.1)
            up = torch.full((H, 3), 0.2)
            save_file({
                "lora_unet_layers_0_proj_o.lora_down.weight": down,
                "lora_unet_layers_0_proj_o.lora_up.weight": up,
                "lora_unet_layers_0_proj_o.alpha": torch.tensor(6.0),
            }, str(kohya))
            fused = tmp / "fused.safetensors"
            _convert(kohya, fused)
            out = load_file(str(fused))
            self.assertNotIn("diffusion_model.layers.0.proj_o.alpha", out)
            b = out["diffusion_model.layers.0.proj.o.lora_B.weight"].float()
            a = out["diffusion_model.layers.0.proj.o.lora_A.weight"].float()
            expected = 2.0 * (up.to(torch.bfloat16).float() @ down.to(torch.bfloat16).float())
            torch.testing.assert_close(b @ a, expected, rtol=2e-2, atol=2e-2)

    def test_named_diffusers_adapter_normalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            g = torch.Generator().manual_seed(4)
            lora = tmp / "named.safetensors"
            save_file({
                "layers.0.proj.k.lora_A.default.weight": torch.randn(2, H, generator=g),
                "layers.0.proj.k.lora_B.default.weight": torch.randn(H, 2, generator=g),
            }, str(lora))
            fused = tmp / "fused.safetensors"
            _convert(lora, fused)
            self.assertIn("diffusion_model.layers.0.proj.qkv.lora_B.weight", load_file(str(fused)))

    def test_svd_option_reduces_rank(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            lora = _split_lora(tmp)
            fused = tmp / "fused.safetensors"
            _convert(lora, fused, svd_energy=0.95, svd_max_rank=3)
            out = load_file(str(fused))
            self.assertLessEqual(out["diffusion_model.layers.0.proj.qkv.lora_A.weight"].shape[0], 3)


if __name__ == "__main__":
    unittest.main()
