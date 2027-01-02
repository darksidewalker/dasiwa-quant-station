import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.output_naming import FORMAT_TAGS, derived_name, quant_stem, recipe_path
from core.safetensors_engine import run_safe_conversion, write_quant_recipe

CASES = json.loads((Path(__file__).parent / "fixtures" / "output_naming.json").read_text())


class OutputNamingTests(unittest.TestCase):
    def test_shared_cases(self):
        for name, tag, want in CASES["quant"]:
            self.assertEqual(quant_stem(name, tag), want)
        for source, tag, want in CASES["derived"]:
            self.assertEqual(derived_name(source, tag), want)
        for output, want in CASES["recipe"]:
            self.assertEqual(recipe_path(output), want)

    def test_tags_carry_no_internal_jargon(self):
        for tag in FORMAT_TAGS.values():
            for word in ("row-wise", "runtime", "mixed", "_"):
                self.assertNotIn(word, tag)

    def _quantize(self, root, source, model_name, fmt):
        """Run the real engine with only the converter subprocess faked."""
        def popen(cmd, *_args, **_kwargs):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"quant")
            proc = mock.Mock(returncode=0)
            proc.stdout.read.return_value = ""
            proc.poll.return_value = 0
            return proc

        engine = "core.safetensors_engine."
        with mock.patch(engine + "verify_architecture_match", return_value=(True, "ok")), \
             mock.patch(engine + "subprocess.Popen", side_effect=popen) as run, \
             mock.patch(engine + "inject_metadata", return_value=(True, "ok")), \
             mock.patch(engine + "save_log"):
            events = list(run_safe_conversion(
                str(root), str(source), [fmt], model_name, "MOSS Image", "prodigy", "Simple", ""))
        return events, run

    def test_quantize_writes_clean_model_and_matching_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "My-Model-SFT-BF16.safetensors"
            source.write_bytes(b"source")
            self._quantize(tmp, source, source.stem, "INT8 Row-wise ConvRot Runtime")
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), [
                "My-Model-SFT-BF16.safetensors",
                "My-Model-SFT-int8-convrot.safetensors",
                "My-Model-SFT-int8-convrot.txt"])

    def test_quantize_never_overwrites_its_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "Model-fp8.safetensors"
            source.write_bytes(b"source")
            events, run = self._quantize(tmp, source, "Model", "FP8")
            self.assertEqual(events[-1][1], "Aborted: output aliases source")
            run.assert_not_called()
            self.assertEqual(source.read_bytes(), b"source")

    def test_bf16_gguf_keeps_the_safetensors_recipe(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "M-BF16.safetensors").touch()
            (Path(tmp) / "M-BF16.txt").write_text("merge recipe")
            path = write_quant_recipe(
                str(Path(tmp) / "M-BF16.gguf"), "src", "M", "WAN 2.2", "GGUF_BF16", "ggufy",
                "n/a", False, False, False, None, [], True, "")
            self.assertEqual(Path(path).name, "M-BF16.gguf.txt")
            self.assertEqual((Path(tmp) / "M-BF16.txt").read_text(), "merge recipe")


if __name__ == "__main__":
    unittest.main()
