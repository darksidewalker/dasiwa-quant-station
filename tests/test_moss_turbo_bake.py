import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from core.lora_merge_engine import run_lora_merge
from utils.moss_layer_profiles import is_moss_turbo_update_key

CONDITIONING = ["time_embedding.0", "time_embedding.2", "shared_block_modulation", "video_head_modulation"]
TRUNK = "layers.0.proj.o"


class MossTurboBakeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base, self.turbo, self.out = [Path(tmp.name) / f"{n}.safetensors" for n in ("base", "turbo", "out")]
        g = torch.Generator().manual_seed(3)
        modules = CONDITIONING + [TRUNK]
        save_file({f"{m}.weight": torch.randn(8, 6, generator=g) for m in modules}
                  | {"layers.0.q_norm.weight": torch.ones(8, 6)}, str(self.base))
        self.deltas, adapter = {}, {}
        for m in modules:
            down, up = torch.randn(1, 6, generator=g) * 0.1, torch.randn(8, 1, generator=g) * 0.1
            adapter[f"diffusion_model.{m}.lora_down.weight"] = down
            adapter[f"diffusion_model.{m}.lora_up.weight"] = up
            self.deltas[m] = up @ down
        save_file(adapter, str(self.turbo))

    def bake(self, **extra):
        payload = dict(base_path=str(self.base), output_path=str(self.out), architecture="MOSS Image",
                       loras=[dict(path=str(self.turbo), strength=1.0)], merge_device="cpu", **extra)
        return "".join(e.get("text", "") for e in run_lora_merge(payload))

    def changed(self):
        before, after = load_file(str(self.base)), load_file(str(self.out))
        for m, delta in self.deltas.items():
            if not torch.equal(before[f"{m}.weight"], after[f"{m}.weight"]):
                torch.testing.assert_close(after[f"{m}.weight"], before[f"{m}.weight"] + delta, atol=1e-4, rtol=1e-4)
                yield m

    def test_default_still_preserves_conditioning(self):
        self.assertIn("skipped_preserve=4", self.bake(merge_algorithm="additive", dry_run=True))
        self.bake(merge_algorithm="additive")
        self.assertEqual(list(self.changed()), [TRUNK])

    def test_complete_bakes_conditioning(self):
        log = self.bake(merge_algorithm="additive", moss_turbo_complete=True)
        self.assertIn("4 timestep-conditioning updates from turbo.safetensors", log)
        self.assertEqual(set(self.changed()), set(CONDITIONING + [TRUNK]))
        self.assertIn("MOSS Turbo complete: yes", Path(self.out).with_suffix('.txt').read_text())

    def test_exception_is_narrow(self):
        for key in ("layers.0.q_norm.weight", "layers.0.norm1.weight", "rope.bands", "final_norm_video.weight"):
            self.assertFalse(is_moss_turbo_update_key(key))

    def test_other_architecture_rejected(self):
        with self.assertRaisesRegex(ValueError, "MOSS Image"):
            list(run_lora_merge(dict(base_path="absent", architecture="Krea 2", moss_turbo_complete=True)))


if __name__ == "__main__":
    unittest.main()
