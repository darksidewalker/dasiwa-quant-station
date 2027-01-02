"""ComfyUI-mode baking. The parity tests call ComfyUI's own loader and math when
DASIWA_COMFYUI_PATH points at a checkout whose dependencies are importable."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from core.lora_compose_engine import run_lora_compose
from core.lora_merge_engine import run_lora_merge


def comfy_expected(base, loras, architecture, unet_config=None):
    """Patch *base* with ComfyUI's code; loras = [(state dict, strength)]."""
    sys.path.insert(0, os.environ["DASIWA_COMFYUI_PATH"])
    argv, sys.argv = sys.argv, sys.argv[:1] + ["--cpu"]
    try:
        import comfy.lora, comfy.lora_convert, comfy.model_base as mb
    finally:
        sys.argv = argv
    cls = {"Krea 2": mb.Krea2, "MOSS Image": mb.MOSSImage, "MiniMax H3": mb.MiniMaxH3,
           "LTX-2.3": mb.LTXAV, "WAN 2.2": mb.WAN21}[architecture]
    prefix = next((p for p in ("model.diffusion_model.", "diffusion_model.") if any(k.startswith(p) for k in base)), "")
    live = {"diffusion_model." + k[len(prefix):]: v for k, v in base.items() if k.startswith(prefix)}

    class Stub(cls):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.model_config = type("C", (), {"unet_config": unet_config or {}})()

        def state_dict(self):
            return live

    key_map = comfy.lora.model_lora_keys_unet(Stub(), {})
    patches, configs = {}, {}
    for state, strength in loras:
        if not strength:
            continue
        for target, patch in comfy.lora.load_lora(comfy.lora_convert.convert_lora(dict(state)), key_map, log_missing=False).items():
            if isinstance(patch, tuple) and patch[0] == "config":
                configs[target] = patch[1][0]
                continue
            key, offset = target if isinstance(target, tuple) else (target, None)
            if key in live:
                patches.setdefault(key, []).append((strength, patch, 1.0, offset, None))
    out = dict(base)
    for key, items in patches.items():
        source = live[key]
        value = comfy.lora.calculate_weight(items, source.to(torch.float32, copy=True), key)
        out[prefix + key[len("diffusion_model."):]] = value.to(source.dtype)
    out.update({prefix + k[len("diffusion_model."):]: v for k, v in configs.items()})
    return out


class ComfyStackTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.g = torch.Generator().manual_seed(7)

    def rand(self, *shape, scale=0.3, dtype=torch.float32):
        return (torch.randn(*shape, generator=self.g) * scale).to(dtype)

    def bake(self, base, loras, architecture, **extra):
        paths = []
        save_file(base, str(self.dir / "base.safetensors"))
        for index, item in enumerate(loras):
            path = self.dir / f"lora{index}.safetensors"
            save_file(item[0], str(path))
            paths.append(dict(path=str(path), strength=item[1], **(item[2] if len(item) > 2 else {})))
        out = self.dir / "out.safetensors"
        for stale in (out, out.with_suffix(".txt")):
            stale.unlink(missing_ok=True)
        payload = dict(base_path=str(self.dir / "base.safetensors"), output_path=str(out), architecture=architecture,
                       loras=paths, merge_algorithm="comfyui", merge_device="cpu", **extra)
        self.log = "".join(e.get("text", "") for e in run_lora_merge(payload))
        return load_file(str(out)) if out.exists() else None

    def every_type(self):
        """One LTX-like base and adapters covering every supported patch type."""
        names = ("plain", "dora_out", "dora_in", "loha", "lokr", "lokr_factored", "diff", "norm", "set", "twice")
        base = {f"model.diffusion_model.transformer_blocks.0.{n}.weight": self.rand(8, 6, dtype=torch.bfloat16) for n in names}
        base.update({f"model.diffusion_model.transformer_blocks.0.{n}.bias": self.rand(8) for n in ("diff", "norm")})
        base["model.diffusion_model.adaln_single.linear.weight"] = self.rand(8, 6)
        base["model.diffusion_model.scale_shift_table"] = self.rand(2, 6)
        base["vae.decoder.conv.weight"] = self.rand(4, 4)
        d = "diffusion_model.transformer_blocks.0."
        pair = lambda: {"lora_down.weight": self.rand(2, 6), "lora_up.weight": self.rand(8, 2)}
        a = {f"{d}plain.{k}": v for k, v in pair().items()} | {d + "plain.alpha": torch.tensor(1.0)}
        for name, scale in (("dora_out", (8, 1)), ("dora_in", (1, 6))):
            a |= {f"{d}{name}.{k}": v for k, v in pair().items()}
            a |= {f"{d}{name}.dora_scale": self.rand(*scale).abs() + 1, f"{d}{name}.alpha": torch.tensor(4.0)}
        a |= {f"{d}loha.hada_w{i}_{s}": self.rand(*((8, 2) if s == "a" else (2, 6))) for i in (1, 2) for s in "ab"}
        a[d + "loha.alpha"] = torch.tensor(1.0)
        a |= {d + "lokr.lokr_w1": self.rand(2, 2), d + "lokr.lokr_w2": self.rand(4, 3), d + "lokr.alpha": torch.tensor(99.0)}
        a |= {d + "lokr_factored.lokr_w1": self.rand(2, 2), d + "lokr_factored.lokr_w2_a": self.rand(4, 2),
              d + "lokr_factored.lokr_w2_b": self.rand(2, 3), d + "lokr_factored.alpha": torch.tensor(1.0)}
        a |= {d + "diff.diff": self.rand(8, 6), d + "diff.diff_b": self.rand(8), d + "norm.w_norm": self.rand(8, 6),
              d + "norm.b_norm": self.rand(8), d + "set.set_weight": self.rand(8, 6)}
        a |= {f"diffusion_model.adaln_single.linear.{k}": v for k, v in pair().items()}
        a["diffusion_model.scale_shift_table.diff"] = self.rand(2, 6)
        # Two names for one layer in one file: ComfyUI keeps the last name only.
        a |= {f"lora_unet_transformer_blocks_0_twice.{k}": v for k, v in pair().items()}
        a |= {f"transformer_blocks.0.twice.{k}": v for k, v in pair().items()}
        b = {f"{d}{n}.{k}": v for n in ("plain", "dora_out", "loha", "set") for k, v in pair().items()}
        return base, a, b

    def test_hand_computed_sum_includes_protected_layers_and_alpha(self):
        base, a, b = self.every_type()
        out = self.bake(base, [(a, 0.7), (b, -0.4)], "LTX-2.3")
        d, m = "diffusion_model.transformer_blocks.0.plain.", "model.diffusion_model."
        want = (base[m + "transformer_blocks.0.plain.weight"].float()
                + 0.7 * 0.5 * a[d + "lora_up.weight"] @ a[d + "lora_down.weight"]
                - 0.4 * b[d + "lora_up.weight"] @ b[d + "lora_down.weight"])
        self.assertTrue(torch.allclose(out[m + "transformer_blocks.0.plain.weight"].float(), want, atol=4e-3))
        adaln = base[m + "adaln_single.linear.weight"] + 0.7 * (
            a["diffusion_model.adaln_single.linear.lora_up.weight"] @ a["diffusion_model.adaln_single.linear.lora_down.weight"])
        torch.testing.assert_close(out[m + "adaln_single.linear.weight"], adaln)
        self.assertTrue(torch.equal(out["vae.decoder.conv.weight"], base["vae.decoder.conv.weight"]))
        self.assertIn("unmatched=0", self.log)

    def test_layer_filter_keeps_only_the_audio_branch(self):
        m, d = "model.diffusion_model.transformer_blocks.0.", "diffusion_model.transformer_blocks.0."
        names = ("attn1.to_q", "audio_attn1.to_q")
        base = {f"{m}{n}.weight": self.rand(4, 4) for n in names}
        lora = {f"{d}{n}.{k}": self.rand(*s) for n in names for k, s in (("lora_A.weight", (1, 4)), ("lora_B.weight", (4, 1)))}
        for strategy, changed in (("All", set(names)), ("Audio", {names[1]}), ("Video", {names[0]})):
            out = self.bake(base, [(lora, 1.0, {"strategy": strategy})], "LTX-2.3")
            self.assertEqual({n for n in names if not torch.equal(out[f"{m}{n}.weight"], base[f"{m}{n}.weight"])}, changed)

    def test_attention_config_is_stored_and_last_lora_wins(self):
        base = {"blocks.0.attn.qkv_proj.weight": self.rand(4, 4)}
        config = lambda text: torch.tensor(list(json.dumps({"attention": text}).encode()), dtype=torch.uint8)
        loras = [({"diffusion_model.blocks.0.attn.comfy_attention.config": config(t),
                   "diffusion_model.blocks.0.attn.qkv_proj.diff": self.rand(4, 4)}, s) for t, s in (("a", 1.0), ("b", 1.0), ("c", 0.0))]
        out = self.bake(base, loras, "MiniMax H3")
        self.assertEqual(bytes(out["blocks.0.attn.comfy_attention.config"].tolist()), b'{"attention": "b"}')

    def test_refuses_what_it_cannot_reproduce(self):
        base = {"blocks.0.attn.wq.weight": self.rand(4, 4)}
        pair = {"diffusion_model.blocks.0.attn.wq.lora_up.weight": self.rand(4, 1),
                "diffusion_model.blocks.0.attn.wq.lora_down.weight": self.rand(1, 4)}
        with self.assertRaisesRegex(ValueError, "LoCon mid"):
            self.bake(base, [(pair | {"diffusion_model.blocks.0.attn.wq.lora_mid.weight": self.rand(1, 1)}, 1.0)], "Krea 2")
        with self.assertRaisesRegex(ValueError, "missing tensor"):
            self.bake(base, [({k: v for k, v in pair.items() if "up" in k}, 1.0)], "Krea 2")
        with self.assertRaisesRegex(ValueError, "adaptive"):
            self.bake(base, [(pair, 1.0)], "Krea 2", adaptive=True)
        with self.assertRaisesRegex(ValueError, "would not load 1 of 1"):
            self.bake(base, [({"other." + k: v for k, v in pair.items()}, 1.0)], "Krea 2")

    def test_zero_strength_and_text_encoder_keys(self):
        base = {"blocks.0.attn.wq.weight": self.rand(4, 4)}
        lora = {"diffusion_model.blocks.0.attn.wq.diff": self.rand(4, 4), "lora_te1_x.lora_up.weight": self.rand(4, 1),
                "lora_te1_x.lora_down.weight": self.rand(1, 4)}
        self.assertIsNone(self.bake(base, [(lora, 0.0)], "Krea 2"))
        self.assertIsNotNone(self.bake(base, [(lora, 1.0)], "Krea 2"))
        self.assertIn("1 text-encoder patches", self.log)

    def compose(self, loras, architecture, **extra):
        paths = []
        for index, item in enumerate(loras):
            path = self.dir / f"c{index}.safetensors"
            save_file(item[0], str(path))
            paths.append(dict(path=str(path), strength=item[1], **(item[2] if len(item) > 2 else {})))
        out = self.dir / "stack.safetensors"
        for stale in (out, out.with_suffix(".txt")):
            stale.unlink(missing_ok=True)
        self.log = "".join(e.get("text", "") for e in run_lora_compose(dict(
            {"loras": paths, "architecture": architecture, "output_path": str(out), "merge_algorithm": "comfyui",
             "merge_device": "cpu"}, **extra)))
        return load_file(str(out))

    def stack_case(self):
        base = {"blocks.0.attn.wq.weight": self.rand(8, 6), "blocks.0.attn.wo.weight": self.rand(8, 6),
                "first.weight": self.rand(8, 6), "first.bias": self.rand(8), "blocks.0.mlp.up.weight": self.rand(8, 6)}
        pair = lambda n, r: {f"{n}.lora_A.weight": self.rand(r, 6, dtype=torch.bfloat16),
                             f"{n}.lora_B.weight": self.rand(8, r, dtype=torch.bfloat16)}
        d = "diffusion_model."
        return base, [
            (pair("transformer.transformer_blocks.0.attn.to_q", 2) | pair(d + "first", 1) | {d + "first.diff_b": self.rand(8)}, 0.7),
            (pair(d + "blocks.0.attn.wq", 3) | {d + "blocks.0.attn.wq.alpha": torch.tensor(1.0)}
             | {d + "blocks.0.mlp.up.lokr_w1": self.rand(2, 2), d + "blocks.0.mlp.up.lokr_w2": self.rand(4, 3)}, -1.1),
            (pair("blocks.0.attn.wo", 1) | {d + "first.diff_b": self.rand(8)}, 1.0)]  # bare native name: not loaded

    def test_one_stacked_lora_equals_loading_all_of_them(self):
        base, loras = self.stack_case()
        separate = self.bake(base, loras, "Krea 2", allow_partial_unmatched=True)
        stacked = self.compose(loras, "Krea 2")
        self.assertEqual(stacked["diffusion_model.blocks.0.attn.wq.lora_A.weight"].shape[0], 5)
        self.assertIn("1 layers have names ComfyUI does not load", self.log)
        together = self.bake(base, [(stacked, 1.0)], "Krea 2")
        for key in base:
            torch.testing.assert_close(together[key], separate[key])
        self.assertTrue(torch.equal(separate["blocks.0.attn.wo.weight"], base["blocks.0.attn.wo.weight"]))

    def test_stacking_refuses_lossy_or_ambiguous_input(self):
        d = "diffusion_model.blocks.0.attn.wq."
        lora = {d + "lora_A.weight": self.rand(1, 6), d + "lora_B.weight": self.rand(8, 1)}
        lokr = {d + "lokr_w1": self.rand(2, 2), d + "lokr_w2": self.rand(4, 3)}
        with self.assertRaisesRegex(ValueError, "without loss"):
            self.compose([(lora, 1.0), (lokr, 1.0)], "Krea 2")
        with self.assertRaisesRegex(ValueError, "cannot be joined exactly"):
            self.compose([(lora | {d + "dora_scale": self.rand(8, 1)}, 1.0), (lora, 1.0)], "Krea 2")
        with self.assertRaisesRegex(ValueError, "twice"):
            self.compose([(lora | {d + "diff": self.rand(8, 6)}, 1.0), (lora, 1.0)], "Krea 2")

    def test_layer_filters_work_without_a_base(self):
        names = ("blocks.0.attn.qkv_proj", "blocks.0.mlp.fc1")
        lora = {f"diffusion_model.{n}.{k}": self.rand(*s) for n in names
                for k, s in (("lora_A.weight", (1, 4)), ("lora_B.weight", (4, 1)))}
        for algorithm in ("comfyui", "additive"):
            out = self.compose([(lora, 1.0, {"strategy": "Motion"})] * 2, "MiniMax H3", merge_algorithm=algorithm)
            size = lambda n: out.get(f"diffusion_model.{n}.lora_B.weight", torch.zeros(1)).float().norm()
            self.assertGreater(size(names[0]), 0)
            self.assertEqual(size(names[1]), 0)

    def test_wan_attention_filter_includes_the_output_projection(self):
        names = ("blocks.0.self_attn.o", "blocks.0.cross_attn.o", "blocks.0.ffn.0")
        base = {f"{n}.weight": self.rand(4, 4) for n in names}
        lora = {f"diffusion_model.{n}.diff": self.rand(4, 4) for n in names}
        out = self.bake(base, [(lora, 1.0, {"strategy": "Motion"})], "WAN 2.2")
        self.assertEqual([torch.equal(out[f"{n}.weight"], base[f"{n}.weight"]) for n in names], [False, False, True])

    @unittest.skipUnless(os.environ.get("DASIWA_COMFYUI_PATH"), "DASIWA_COMFYUI_PATH not set")
    def test_matches_comfyui_code(self):
        def split(names, shape, down_up=("lora_A.weight", "lora_B.weight")):
            return {f"{n}.{k}": self.rand(*s) for n in names
                    for k, s in ((down_up[0], (2, shape[1])), (down_up[1], (shape[0], 2)))}
        b, a, c = self.every_type()
        cases = {"LTX-2.3": (b, [(a, 0.7), (c, -0.4)], {})}
        cases["LTX-2.3 dora full strength"] = (b, [(a, 1.0), (a, 1.0)], {})
        krea = {f"{n}.weight": self.rand(8, 6) for n in ("blocks.0.attn.wq", "blocks.0.attn.wo", "blocks.1.mlp.gate", "first",
                                                        "txtfusion.refiner_blocks.1.attn.wk", "txtfusion.projector")}
        cases["Krea 2"] = (krea, [
            (split(["transformer.transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.to_out.0", "lycoris_img_in"], (8, 6)), 0.8),
            (split(["lora_unet_blocks_1_mlp_gate", "lora_unet_first", "lora_unet_txtfusion_projector"], (8, 6), ("lora_down.weight", "lora_up.weight")), 1.2),
            (split(["diffusion_model.text_fusion.refiner_blocks.1.attn.to_k", "base_model.model.blocks.0.attn.wq"], (8, 6)), 1.0)],
            {"layers": 2})
        moss = {"layers.0.proj.qkv.weight": self.rand(12, 6), "layers.0.proj.o.weight": self.rand(4, 6), "time_embedding.0.weight": self.rand(4, 6)}
        cases["MOSS Image"] = (moss, [
            (split(["layers.0.proj.q", "diffusion_model.layers.0.proj.v", "lora_unet_layers_0_proj_k", "time_embedding.0"], (4, 6)), 0.9),
            (split(["layers.0.proj.qkv"], (12, 6)) | split(["layers.0.proj.q"], (4, 6)), 0.5)], {})
        h3 = {"blocks.0.attn.qkv_proj.weight": self.rand(8, 6), "blocks.0.adaln_proj.linear.weight": self.rand(8, 6),
              "blocks.0.adaln_proj.linear.bias": self.rand(8)}
        cases["MiniMax H3"] = (h3, [(split(["blocks.0.attn.qkv_proj", "diffusion_model.blocks.0.adaln_proj.linear"], (8, 6))
                                    | {"diffusion_model.blocks.0.adaln_proj.linear.diff_b": self.rand(8)}, 1.5)], {})
        wan = {"blocks.0.self_attn.q.weight": self.rand(8, 6), "blocks.0.cross_attn.k.weight": self.rand(8, 6), "text_embedding.0.weight": self.rand(8, 6)}
        cases["WAN 2.2"] = (wan, [(split(["lora_unet__blocks_0_self_attn_q", "lora_unet__blocks_0_cross_attn_k", "lora_unet__text_embedding_0"],
                                        (8, 6), ("lora_down.weight", "lora_up.weight")), 1.0)], {})
        stack_base, stack_loras = self.stack_case()
        cases["Krea 2 dora-free stack"] = (stack_base, stack_loras, {"layers": 1})
        cases["Krea 2 dora-free stacked file"] = (stack_base, [(self.compose(stack_loras, "Krea 2"), 1.0)], {"layers": 1})
        for name, (base, loras, config) in cases.items():
            with self.subTest(name):
                architecture = name.split(" dora")[0]
                want = comfy_expected(base, loras, architecture, config)
                got = self.bake(base, loras, architecture, allow_partial_unmatched=True)
                self.assertEqual(set(got), set(want))
                for key in want:
                    torch.testing.assert_close(got[key], want[key], msg=lambda m: f"{key}: {m}")


if __name__ == "__main__":
    unittest.main()
