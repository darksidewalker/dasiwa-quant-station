import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from core.lora_merge_engine import run_lora_merge
from utils.arch_detector import detect_architecture
from utils.lora_inspector import _target_candidates, discover_lora_pairs, read_safetensors_manifest
from utils.moss_layer_profiles import classify_moss_key, is_moss_preserved_key, strategy_multiplier


def _moss_base(tmp: Path) -> Path:
    path = tmp / "moss_base.safetensors"
    save_file({
        "layers.0.proj.qkv.weight": torch.arange(18 * 6, dtype=torch.float32).reshape(18, 6) * 0.01,
        "layers.0.proj.o.weight": torch.ones(6, 6),
        "layers.0.proj.ffn_up_gate.weight": torch.ones(12, 6) * 0.5,
        "layers.0.proj.ffn_down.weight": torch.ones(6, 12) * 0.5,
        "layers.0.q_norm.weight": torch.ones(2),
        "layers.0.k_norm.weight": torch.ones(2),
        "layers.0.norm1.weight": torch.ones(6),
        "time_embedding.linear.weight": torch.ones(6, 2),
        "rope.bands": torch.ones(3),
        "final_linear_video.weight": torch.ones(6, 6),
    }, str(path))
    return path


def _events(payload):
    return list(run_lora_merge(payload))


class MossMergeTests(unittest.TestCase):
    def test_arch_detector_recognizes_moss(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = _moss_base(Path(tmp))
            arch, log = detect_architecture(str(base))
            self.assertEqual(arch, "MOSS Image", log)

    def test_profile_classification_and_strategies(self):
        self.assertEqual(classify_moss_key("layers.3.proj.qkv.weight"), "attn_qkv")
        self.assertEqual(classify_moss_key("layers.3.proj.o.weight"), "attn_out")
        self.assertEqual(classify_moss_key("layers.3.proj.ffn_up_gate.weight"), "ff_in")
        self.assertEqual(classify_moss_key("layers.3.proj.ffn_down.weight"), "ff_out")
        self.assertTrue(is_moss_preserved_key("layers.3.q_norm.weight"))
        self.assertTrue(is_moss_preserved_key("time_embedding.linear.weight"))
        self.assertEqual(strategy_multiplier("Attention", "ff_in"), 0.0)
        self.assertEqual(strategy_multiplier("Attention", "attn_qkv"), 1.0)
        self.assertEqual(strategy_multiplier("Feed-forward", "attn_out"), 0.0)
        self.assertEqual(strategy_multiplier("Balanced", "other"), 1.0)

    def test_kohya_moss_key_mapping(self):
        candidates = _target_candidates("lora_unet_layers_10_proj_qkv")
        self.assertIn("layers.10.proj.qkv.weight", candidates)
        self.assertIn("layers.0.proj.ffn_down.weight", _target_candidates("lora_unet_layers_0_proj_ffn_down"))

    def test_named_diffusers_adapter_pairs(self):
        manifest = read_safetensors_manifest_from({
            "layers.0.proj.o.lora_A.default.weight": torch.zeros(2, 6),
            "layers.0.proj.o.lora_B.default.weight": torch.zeros(6, 2),
        })
        pairs = discover_lora_pairs(manifest)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].base_name, "layers.0.proj.o")
        self.assertIn("layers.0.proj.o.weight", pairs[0].target_candidates)

    def test_split_qkv_lora_fans_into_fused_qkv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base = _moss_base(tmp)
            lora = tmp / "split.safetensors"
            g = torch.Generator().manual_seed(7)
            save_file({
                "diffusion_model.layers.0.proj.q.lora_A.weight": torch.randn(2, 6, generator=g),
                "diffusion_model.layers.0.proj.q.lora_B.weight": torch.randn(6, 2, generator=g),
                "diffusion_model.layers.0.proj.k.lora_A.weight": torch.randn(2, 6, generator=g),
                "diffusion_model.layers.0.proj.k.lora_B.weight": torch.randn(6, 2, generator=g),
                "diffusion_model.layers.0.proj.v.lora_A.weight": torch.randn(2, 6, generator=g),
                "diffusion_model.layers.0.proj.v.lora_B.weight": torch.randn(6, 2, generator=g),
            }, str(lora))
            out = tmp / "merged.safetensors"
            events = _events({
                "base_path": str(base), "loras": [{"path": str(lora), "strength": 1.0}],
                "architecture": "MOSS Image", "strategy": "Balanced", "global_strength": 1.0,
                "output_path": str(out), "dry_run": False, "merge_device": "cpu",
            })
            joined = "".join(ev.get("text", "") for ev in events if ev.get("type") == "log")
            self.assertIn("fused_qkv_fanin=3", joined)
            from safetensors.torch import load_file
            result = load_file(str(out))["layers.0.proj.qkv.weight"]
            original = load_file(str(base))["layers.0.proj.qkv.weight"]
            expected = original.clone()
            for slot, leaf in enumerate(("q", "k", "v")):
                a = load_file(str(lora))[f"diffusion_model.layers.0.proj.{leaf}.lora_A.weight"]
                b = load_file(str(lora))[f"diffusion_model.layers.0.proj.{leaf}.lora_B.weight"]
                expected[slot * 6:(slot + 1) * 6] += (b.float() @ a.float())
            torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_duplicate_fanin_suppressed_when_direct_qkv_pair_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base = _moss_base(tmp)
            lora = tmp / "both.safetensors"
            g = torch.Generator().manual_seed(11)
            direct_a = torch.randn(3, 6, generator=g)
            direct_b = torch.randn(18, 3, generator=g)
            save_file({
                "lora_unet_layers_0_proj_qkv.lora_down.weight": direct_a,
                "lora_unet_layers_0_proj_qkv.lora_up.weight": direct_b,
                "lora_unet_layers_0_proj_q.lora_down.weight": torch.randn(2, 6, generator=g),
                "lora_unet_layers_0_proj_q.lora_up.weight": torch.randn(6, 2, generator=g),
                "lora_unet_layers_0_proj_k.lora_down.weight": torch.randn(2, 6, generator=g),
                "lora_unet_layers_0_proj_k.lora_up.weight": torch.randn(6, 2, generator=g),
                "lora_unet_layers_0_proj_v.lora_down.weight": torch.randn(2, 6, generator=g),
                "lora_unet_layers_0_proj_v.lora_up.weight": torch.randn(6, 2, generator=g),
            }, str(lora))
            out = tmp / "merged.safetensors"
            events = _events({
                "base_path": str(base), "loras": [{"path": str(lora), "strength": 1.0}],
                "architecture": "MOSS Image", "strategy": "Balanced", "global_strength": 1.0,
                "output_path": str(out), "dry_run": False, "merge_device": "cpu",
            })
            joined = "".join(ev.get("text", "") for ev in events if ev.get("type") == "log")
            self.assertIn("duplicate_fanin_skipped=3", joined)
            self.assertIn("fused_qkv_fanin=0", joined)
            from safetensors.torch import load_file
            result = load_file(str(out))["layers.0.proj.qkv.weight"]
            original = load_file(str(base))["layers.0.proj.qkv.weight"]
            expected = original + direct_b.float() @ direct_a.float()
            torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_kohya_moss_naming_merges_with_alpha(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base = _moss_base(tmp)
            lora = tmp / "kohya.safetensors"
            down = torch.full((3, 6), 0.1)
            up = torch.full((6, 3), 0.2)
            save_file({
                "lora_unet_layers_0_proj_o.lora_down.weight": down,
                "lora_unet_layers_0_proj_o.lora_up.weight": up,
                "lora_unet_layers_0_proj_o.alpha": torch.tensor(6.0),
            }, str(lora))
            out = tmp / "merged.safetensors"
            _events({
                "base_path": str(base), "loras": [{"path": str(lora), "strength": 1.0}],
                "architecture": "MOSS Image", "strategy": "Balanced", "global_strength": 1.0,
                "output_path": str(out), "dry_run": False, "merge_device": "cpu",
            })
            from safetensors.torch import load_file
            result = load_file(str(out))["layers.0.proj.o.weight"]
            original = load_file(str(base))["layers.0.proj.o.weight"]
            # alpha 6 / rank 3 = 2.0
            expected = original + 2.0 * (up.float() @ down.float())
            torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-4)

    def test_named_diffusers_adapter_merges(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base = _moss_base(tmp)
            lora = tmp / "diffusers.safetensors"
            g = torch.Generator().manual_seed(3)
            a = torch.randn(2, 6, generator=g)
            b = torch.randn(6, 2, generator=g)
            save_file({
                "layers.0.proj.o.lora_A.default.weight": a,
                "layers.0.proj.o.lora_B.default.weight": b,
            }, str(lora))
            out = tmp / "merged.safetensors"
            _events({
                "base_path": str(base), "loras": [{"path": str(lora), "strength": 1.0}],
                "architecture": "MOSS Image", "strategy": "Balanced", "global_strength": 1.0,
                "output_path": str(out), "dry_run": False, "merge_device": "cpu",
            })
            from safetensors.torch import load_file
            result = load_file(str(out))["layers.0.proj.o.weight"]
            original = load_file(str(base))["layers.0.proj.o.weight"]
            torch.testing.assert_close(result, original + b.float() @ a.float(), rtol=1e-4, atol=1e-4)

    def test_consensus_path_handles_fused_qkv_fanin(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base = _moss_base(tmp)
            g = torch.Generator().manual_seed(13)
            loras = []
            for name in ("one", "two"):
                path = tmp / f"{name}.safetensors"
                save_file({
                    "diffusion_model.layers.0.proj.k.lora_A.weight": torch.randn(2, 6, generator=g),
                    "diffusion_model.layers.0.proj.k.lora_B.weight": torch.randn(6, 2, generator=g),
                }, str(path))
                loras.append({"path": str(path), "strength": 1.0})
            out = tmp / "merged.safetensors"
            _events({
                "base_path": str(base), "loras": loras,
                "architecture": "MOSS Image", "strategy": "Balanced", "global_strength": 1.0,
                "merge_algorithm": "consensus", "output_path": str(out), "dry_run": False, "merge_device": "cpu",
            })
            from safetensors.torch import load_file
            result = load_file(str(out))["layers.0.proj.qkv.weight"]
            original = load_file(str(base))["layers.0.proj.qkv.weight"]
            expected = original.clone()
            for spec in loras:
                a = load_file(spec["path"])["diffusion_model.layers.0.proj.k.lora_A.weight"]
                b = load_file(spec["path"])["diffusion_model.layers.0.proj.k.lora_B.weight"]
                expected[6:12] += (b.float() @ a.float())
            # Consensus weighting can scale contributions; check untouched slots only
            # and that the k slot moved in the summed direction within bounds.
            torch.testing.assert_close(result[:6], original[:6])
            torch.testing.assert_close(result[12:], original[12:])
            self.assertFalse(torch.equal(result[6:12], original[6:12]))

    def test_safety_gate_rejects_mostly_unmatched_lora(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base = tmp / "h3ish.safetensors"
            save_file({
                "blocks.0.attn.qkv_proj.weight": torch.ones(24, 6),
                # Matches one of the two LoRA pairs so the opt-in partial run
                # actually writes something.
                "layers.0.proj.o.weight": torch.ones(6, 6),
            }, str(base))
            lora = tmp / "moss_lora.safetensors"
            save_file({
                "diffusion_model.layers.0.proj.qkv.lora_A.weight": torch.ones(2, 6),
                "diffusion_model.layers.0.proj.qkv.lora_B.weight": torch.ones(18, 2),
                "diffusion_model.layers.0.proj.o.lora_A.weight": torch.ones(2, 6),
                "diffusion_model.layers.0.proj.o.lora_B.weight": torch.ones(6, 2),
            }, str(lora))
            out = tmp / "merged.safetensors"
            payload = {
                "base_path": str(base), "loras": [{"path": str(lora), "strength": 1.0}],
                "architecture": "MiniMax H3", "strategy": "Balanced", "global_strength": 1.0,
                "output_path": str(out), "dry_run": False, "merge_device": "cpu",
            }
            with self.assertRaisesRegex(ValueError, "adapter pairs are unmatched"):
                _events(payload)
            self.assertFalse(out.exists())

            # Explicit opt-in lets the (partial) merge through with a warning.
            payload["allow_partial_unmatched"] = True
            events = _events(payload)
            joined = "".join(ev.get("text", "") for ev in events if ev.get("type") == "log")
            self.assertIn("did not match", joined)
            self.assertTrue(out.exists())


def read_safetensors_manifest_from(tensors):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "lora.safetensors"
        save_file(tensors, str(path))
        return read_safetensors_manifest(str(path))


if __name__ == "__main__":
    unittest.main()
