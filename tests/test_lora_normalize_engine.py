import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from core.lora_normalize_engine import run_lora_normalize
from core.lora_merge_engine import run_lora_merge


def _normalize(inp: Path, out: Path, **kw):
    payload = {"input_path": str(inp), "output_path": str(out), "dry_run": False, **kw}
    return list(run_lora_normalize(payload))


def _events_text(events):
    return "".join(e.get("text", "") for e in events if e.get("type") == "log")


class LoraNormalizeTests(unittest.TestCase):
    def test_kohya_krea_names_canonicalized_and_alpha_folded(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "kohya_krea.safetensors"
            down = torch.full((4, 8), 0.1)
            up = torch.full((8, 4), 0.2)
            save_file({
                "lora_unet_blocks_3_attn_wq.lora_down.weight": down,
                "lora_unet_blocks_3_attn_wq.lora_up.weight": up,
                "lora_unet_blocks_3_attn_wq.alpha": torch.tensor(8.0),
            }, str(src))
            out = tmp / "norm.safetensors"
            _normalize(src, out, architecture="Krea 2")
            data = load_file(str(out))
            self.assertEqual(set(data), {
                "blocks.3.attn.wq.lora_A.weight",
                "blocks.3.attn.wq.lora_B.weight",
            })
            merged = data["blocks.3.attn.wq.lora_B.weight"].float() @ data["blocks.3.attn.wq.lora_A.weight"].float()
            expected = (8.0 / 4) * (up.to(torch.bfloat16).float() @ down.to(torch.bfloat16).float())
            torch.testing.assert_close(merged, expected, rtol=2e-2, atol=2e-2)

    def test_auto_detect_prefers_specific_architecture(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "h3_peft.safetensors"
            save_file({
                "base_model.model.blocks.2.attn.qkv_proj.lora_A.default.weight": torch.randn(4, 12),
                "base_model.model.blocks.2.attn.qkv_proj.lora_B.default.weight": torch.randn(12, 4),
            }, str(src))
            out = tmp / "norm.safetensors"
            text = _events_text(_normalize(src, out))
            self.assertIn("MiniMax H3", text)
            self.assertIn("blocks.2.attn.qkv_proj.lora_A.weight", load_file(str(out)))

    def test_factorized_lokr_materialized_to_direct_lokr(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "fact_lokr.safetensors"
            # Factor orientation follows the LoRA-style convention used by
            # this repo's merge engine: A [r, in], B [out, r], w = B @ A
            # (direct w1/w2 then kron(w1, w2) against the target matrix).
            w1_a = torch.randn(2, 6); w1_b = torch.randn(4, 2)
            w2_a = torch.randn(2, 3); w2_b = torch.randn(2, 2)
            save_file({
                "blocks.1.mlp.gate.lokr_w1_a": w1_a,
                "blocks.1.mlp.gate.lokr_w1_b": w1_b,
                "blocks.1.mlp.gate.lokr_w2_a": w2_a,
                "blocks.1.mlp.gate.lokr_w2_b": w2_b,
            }, str(src))
            out = tmp / "norm.safetensors"
            _normalize(src, out, architecture="Krea 2")
            data = load_file(str(out))
            self.assertEqual(set(data), {"blocks.1.mlp.gate.lokr_w1", "blocks.1.mlp.gate.lokr_w2"})
            torch.testing.assert_close(data["blocks.1.mlp.gate.lokr_w1"].float(),
                                       (w1_b @ w1_a).to(torch.bfloat16).float(), rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(data["blocks.1.mlp.gate.lokr_w2"].float(),
                                       (w2_b @ w2_a).to(torch.bfloat16).float(), rtol=2e-2, atol=2e-2)

    def test_diff_patch_renamed_and_optionally_factored(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "diffs.safetensors"
            g = torch.Generator().manual_seed(5)
            d = torch.randn(8, 8, generator=g)
            save_file({"diffusion_model.blocks.0.attn.wq.diff": d}, str(src))
            out = tmp / "norm.safetensors"
            _normalize(src, out, architecture="Krea 2")
            self.assertIn("blocks.0.attn.wq.diff", load_file(str(out)))
            out2 = tmp / "norm2.safetensors"
            _normalize(src, out2, architecture="Krea 2", diff_to_lora_energy=0.999)
            data = load_file(str(out2))
            self.assertIn("blocks.0.attn.wq.lora_B.weight", data)
            merged = (data["blocks.0.attn.wq.lora_B.weight"].float()
                      @ data["blocks.0.attn.wq.lora_A.weight"].float())
            torch.testing.assert_close(merged, d.to(torch.bfloat16).float(), rtol=5e-2, atol=5e-2)

    def test_wan_kohya_names_map_to_checkpoint_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "kohya_wan.safetensors"
            save_file({
                "lora_unet_blocks_5_self_attn_k.lora_down.weight": torch.randn(4, 8),
                "lora_unet_blocks_5_self_attn_k.lora_up.weight": torch.randn(8, 4),
                "lora_unet_blocks_5_ffn_0.lora_down.weight": torch.randn(4, 8),
                "lora_unet_blocks_5_ffn_0.lora_up.weight": torch.randn(8, 4),
            }, str(src))
            out = tmp / "norm.safetensors"
            _normalize(src, out, architecture="WAN 2.2")
            self.assertEqual({
                "blocks.5.self_attn.k.lora_A.weight", "blocks.5.self_attn.k.lora_B.weight",
                "blocks.5.ffn.0.lora_A.weight", "blocks.5.ffn.0.lora_B.weight",
            }, set(load_file(str(out))))

    def test_normalized_lora_bakes_identically_to_original(self):
        """Lossless guarantee end-to-end: bake(original kohya) == bake(normalized)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base = tmp / "krea_base.safetensors"
            g = torch.Generator().manual_seed(9)
            save_file({
                "blocks.0.attn.wq.weight": torch.randn(8, 8, generator=g),
                "blocks.0.mlp.gate.weight": torch.randn(8, 8, generator=g),
            }, str(base))
            src = tmp / "kohya.safetensors"
            down = torch.randn(4, 8, generator=g); up = torch.randn(8, 4, generator=g)
            save_file({
                "lora_unet_blocks_0_attn_wq.lora_down.weight": down,
                "lora_unet_blocks_0_attn_wq.lora_up.weight": up,
                "lora_unet_blocks_0_attn_wq.alpha": torch.tensor(2.0),
            }, str(src))
            norm = tmp / "norm.safetensors"
            _normalize(src, norm, architecture="Krea 2")

            def bake(lora, out):
                return list(run_lora_merge({
                    "base_path": str(base), "loras": [{"path": str(lora), "strength": 1.0}],
                    "architecture": "Krea 2", "strategy": "Balanced", "global_strength": 1.0,
                    "output_path": str(out), "dry_run": False, "merge_device": "cpu",
                }))[0] and None
            bake(src, tmp / "bake_a.safetensors")
            bake(norm, tmp / "bake_b.safetensors")
            a = load_file(str(tmp / "bake_a.safetensors"))["blocks.0.attn.wq.weight"]
            b = load_file(str(tmp / "bake_b.safetensors"))["blocks.0.attn.wq.weight"]
            torch.testing.assert_close(a, b, rtol=2e-2, atol=2e-2)


    def test_ltx23_lora_normalized_to_bare_ltx25_convention(self):
        # 2.3-style LoRAs (diffusion_model. / model.diffusion_model.) must
        # canonicalize to bare LTX-2.5 keys for every leaf family, not
        # just transformer_blocks.*.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / "ltx23_lora.safetensors"
            save_file({
                "diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": torch.randn(4, 8),
                "diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": torch.randn(8, 4),
                "model.diffusion_model.transformer_blocks.1.attn1.to_q.lora_A.weight": torch.randn(4, 8),
                "model.diffusion_model.transformer_blocks.1.attn1.to_q.lora_B.weight": torch.randn(8, 4),
                "diffusion_model.adaln_single.linear.lora_A.weight": torch.randn(4, 8),
                "diffusion_model.adaln_single.linear.lora_B.weight": torch.randn(8, 4),
                "diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.lora_A.weight": torch.randn(4, 8),
                "diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.lora_B.weight": torch.randn(8, 4),
            }, str(src))
            out = tmp / "norm25.safetensors"
            events = _normalize(src, out, architecture="LTX-2.5")
            self.assertEqual(events[-1].get("status"), "finished")
            self.assertEqual(set(load_file(str(out))), {
                "transformer_blocks.0.attn1.to_q.lora_A.weight",
                "transformer_blocks.0.attn1.to_q.lora_B.weight",
                "transformer_blocks.1.attn1.to_q.lora_A.weight",
                "transformer_blocks.1.attn1.to_q.lora_B.weight",
                "adaln_single.linear.lora_A.weight",
                "adaln_single.linear.lora_B.weight",
                "audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.lora_A.weight",
                "audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.lora_B.weight",
            })


if __name__ == "__main__":
    unittest.main()
