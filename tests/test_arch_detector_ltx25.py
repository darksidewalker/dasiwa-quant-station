import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from utils.arch_detector import detect_architecture, verify_architecture_match
from utils.ltx23_layer_profiles import is_ltx23_preserved_key, is_ltx25_preserved_key


def _write(tmp: Path, name: str, keys, metadata=None):
    path = tmp / name
    save_file(
        {k: torch.zeros(2, dtype=torch.float32) for k in keys},
        str(path),
        metadata=metadata,
    )
    return path


# Bare-key LTX-2.5 shape (ltx25_v1.1 header): transformer_blocks.*,
# adaln_single, embeddings_connector, keyframes_abs_pos_embedding.
LTX25_KEYS = [
    "transformer_blocks.0.attn1.to_q.weight",
    "transformer_blocks.0.attn1.to_v.weight",
    "transformer_blocks.47.ff.net.0.proj.weight",
    "adaln_single.linear.weight",
    "audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight",
    "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight",
    "keyframes_abs_pos_embedding",
    "patchify_proj.weight",
]

# Prefixed LTX-2.3 full-checkpoint shape.
LTX23_KEYS = [
    "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight",
    "model.diffusion_model.transformer_blocks.0.attn1.to_v.weight",
    "model.diffusion_model.adaln_single.linear.weight",
    "model.diffusion_model.audio_embeddings_connector.0.weight",
    "model.diffusion_model.patchify_proj.weight",
]


class ArchDetectorLtx25Tests(unittest.TestCase):
    def test_metadata_model_version_wins(self):
        with tempfile.TemporaryDirectory() as d:
            path = _write(Path(d), "ltx25.safetensors", LTX25_KEYS,
                          metadata={"model_version": "2.5.0"})
            arch, log = detect_architecture(str(path))
            self.assertEqual(arch, "LTX-2.5")
            self.assertTrue(any("2.5.0" in line for line in log))

    def test_keyframes_marker_disambiguates_bare_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path = _write(Path(d), "ltx25.safetensors", LTX25_KEYS)
            arch, _ = detect_architecture(str(path))
            self.assertEqual(arch, "LTX-2.5")

    def test_prefixed_keys_detect_as_ltx23(self):
        with tempfile.TemporaryDirectory() as d:
            path = _write(Path(d), "ltx23.safetensors", LTX23_KEYS)
            arch, _ = detect_architecture(str(path))
            self.assertEqual(arch, "LTX-2.3")

    def test_bare_keys_without_keyframes_are_ambiguous(self):
        with tempfile.TemporaryDirectory() as d:
            path = _write(Path(d), "bare.safetensors",
                          [k for k in LTX25_KEYS if k != "keyframes_abs_pos_embedding"])
            arch, _ = detect_architecture(str(path))
            self.assertEqual(arch, "AMBIGUOUS")

    def test_verify_aborts_on_ltx_version_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            path = _write(Path(d), "ltx25.safetensors", LTX25_KEYS,
                          metadata={"model_version": "2.5.0"})
            ok, _ = verify_architecture_match(str(path), "LTX-2.5")
            self.assertTrue(ok)
            ok, msg = verify_architecture_match(str(path), "LTX-2.3")
            self.assertFalse(ok)
            self.assertIn("MISMATCH", msg)


class Ltx25ProfileTests(unittest.TestCase):
    def test_keyframes_preserved_for_25_not_23(self):
        self.assertTrue(is_ltx25_preserved_key("keyframes_abs_pos_embedding"))
        self.assertFalse(is_ltx23_preserved_key("keyframes_abs_pos_embedding"))

    def test_shared_leaves_preserved_in_both(self):
        for key in ("transformer_blocks.0.attn1.to_gate_logits.weight",
                    "patchify_proj.weight", "adaln_single.linear.weight"):
            self.assertTrue(is_ltx23_preserved_key(key), key)
            self.assertTrue(is_ltx25_preserved_key(key), key)
        self.assertFalse(is_ltx25_preserved_key("transformer_blocks.0.attn1.to_q.weight"))


if __name__ == "__main__":
    unittest.main()
