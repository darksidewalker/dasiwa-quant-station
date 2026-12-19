import os
import tempfile
import unittest
from unittest import mock

from core.safetensors_engine import run_safe_conversion


class _FakeStdout:
    def read(self, _size=1):
        return ""


class _FakeProcess:
    def __init__(self, cmd, *args, **kwargs):
        self.cmd = cmd
        self.stdout = _FakeStdout()
        self.returncode = 0
        output_path = cmd[cmd.index("-o") + 1]
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(b"fake")

    def poll(self):
        return 0

    def wait(self):
        return 0


class SafetensorsEngineCommandTests(unittest.TestCase):
    def _capture_commands(self, architecture, formats=("NVFP4",), strategy="Simple"):
        commands = []

        def fake_popen(cmd, *args, **kwargs):
            commands.append(cmd)
            return _FakeProcess(cmd, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            source = os.path.join(tmpdir, "source.safetensors")
            with open(source, "wb") as f:
                f.write(b"source")

            with mock.patch("core.safetensors_engine.verify_architecture_match", return_value=(True, "ok")), \
                 mock.patch("core.safetensors_engine.subprocess.Popen", side_effect=fake_popen), \
                 mock.patch("core.safetensors_engine.inject_metadata", return_value=(True, "ok")), \
                 mock.patch("core.safetensors_engine.save_log"):
                list(run_safe_conversion(
                    tmpdir,
                    source,
                    list(formats),
                    "CommandTest",
                    architecture,
                    "prodigy",
                    strategy,
                    "",
                ))

        return commands

    def test_krea2_nvfp4_uses_dedicated_nvfp4_path_not_custom_type(self):
        commands = self._capture_commands("Krea 2")

        self.assertEqual(len(commands), 1)
        cmd = commands[0]
        self.assertIn("--nvfp4", cmd)
        self.assertIn("--krea2", cmd)
        self.assertIn("--layer-config", cmd)
        self.assertNotIn("--custom-type", cmd)
        self.assertNotIn("nvfp4", cmd[cmd.index("--nvfp4") + 1:cmd.index("--krea2")])

    def test_all_nvfp4_architectures_use_dedicated_nvfp4_path(self):
        expected_flags = {
            "Not set": None,
            "WAN 2.2": "--wan",
            "LTX-2.3": "--ltxv2",
            "LTX-2.5": "--ltxv2",
            "Krea 2": "--krea2",
            "Flux.2": "--flux2",
            "Hunyuan Video": "--hunyuan",
            "Qwen Image": "--qwen",
            "Z-Image": "--zimage",
            "Z-Image Refiner": "--zimage_refiner",
            "Anima": "--anima",
            "Radiance": "--radiance",
            "Distillation Large": "--distillation_large",
            "Distillation Small": "--distillation_small",
            "NeRF Large": "--nerf_large",
            "NeRF Small": "--nerf_small",
            "T5-XXL": "--t5xxl",
            "Qwen 3.5": "--qwen35",
            "Mistral": "--mistral",
            "Visual": "--visual",
            "Generic Text": "--generic_text",
        }

        for architecture, expected_flag in expected_flags.items():
            with self.subTest(architecture=architecture):
                commands = self._capture_commands(architecture)
                self.assertEqual(len(commands), 1)
                cmd = commands[0]
                self.assertIn("--nvfp4", cmd)
                self.assertIn("--comfy_quant", cmd)
                self.assertNotIn("--custom-type", cmd)
                if expected_flag is None:
                    self.assertNotIn("--layer-config", cmd)
                else:
                    self.assertIn(expected_flag, cmd)

    def test_optimizer_driven_nvfp4_also_uses_dedicated_path(self):
        for architecture in ("WAN 2.2", "LTX-2.3", "Krea 2", "Flux.2"):
            with self.subTest(architecture=architecture):
                commands = self._capture_commands(architecture, strategy="Optimizer-driven")
                self.assertEqual(len(commands), 1)
                cmd = commands[0]
                self.assertIn("--nvfp4", cmd)
                self.assertIn("--comfy_quant", cmd)
                self.assertNotIn("--custom-type", cmd)
                self.assertIn("--optimizer", cmd)
                self.assertNotIn("--simple", cmd)

    def test_h3_preset_is_present_exactly_once_with_local_policy(self):
        commands = self._capture_commands("MiniMax H3")
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0].count("--minimaxh3"), 1)
        self.assertIn("--layer-config", commands[0])

    def test_layer_config_only_arch_h3_passes_guard_with_zero_arch_flags(self):
        # "MiniMax H3" has flag=None: it is a layer-config-only arch. The
        # command carries a --layer-config (DaSiWa's H3 preserve/rescue
        # patterns carry all quality) and NO upstream architecture flag.
        # The safety guard must not reject it with "missing architecture flag".
        all_arch_flags = [
            "--wan", "--ltxv2", "--krea2", "--flux2", "--hunyuan", "--qwen",
            "--zimage", "--zimage_refiner", "--anima", "--radiance",
            "--distillation_large", "--distillation_small", "--nerf_large",
            "--nerf_small", "--t5xxl", "--qwen35", "--mistral", "--visual",
            "--generic_text",
        ]
        commands = self._capture_commands("MiniMax H3")
        self.assertEqual(len(commands), 1, "guard must not abort the H3 conversion")
        cmd = commands[0]
        # A layer config was attached (quality carrier), despite flag=None.
        self.assertIn("--layer-config", cmd)
        # Zero upstream architecture flags in the assembled command.
        present_arch = [f for f in all_arch_flags if f in cmd]
        self.assertEqual(present_arch, [])
        # NVFP4 dedicated path (not the unified FP8-mislabeled path).
        self.assertIn("--nvfp4", cmd)
        self.assertNotIn("--custom-type", cmd)

    def test_minimax_h3_nvfp4_hq_command_carries_hq_layer_config(self):
        # NVFP4 HQ is the mixed-profile variant: same dedicated --nvfp4 path,
        # but the attached layer config additionally skips the 30-layer HQ
        # plan (27 out_proj + 3 fc2) at source precision.
        import json
        commands = self._capture_commands("MiniMax H3", formats=("NVFP4 HQ",))
        self.assertEqual(len(commands), 1, "NVFP4 HQ must pass the H3 guard")
        cmd = commands[0]
        self.assertIn("--nvfp4", cmd)
        self.assertIn("--comfy_quant", cmd)
        self.assertNotIn("--custom-type", cmd)
        self.assertIn("--layer-config", cmd)
        layer_config_path = cmd[cmd.index("--layer-config") + 1]
        with open(layer_config_path) as f:
            config = json.load(f)
        # The HQ plan patterns are present as skip entries (single source of
        # truth from layer_config_builder.H3_NVFP4_HQ_PRESERVE_PATTERNS).
        from core.layer_config_builder import H3_NVFP4_HQ_PRESERVE_PATTERNS
        for pattern in H3_NVFP4_HQ_PRESERVE_PATTERNS:
            self.assertEqual(config.get(pattern), {"skip": True}, pattern)
        # _default is the dedicated nvfp4 base format.
        self.assertEqual(config["_default"]["format"], "nvfp4")

    def test_moss_int8_convrot_is_layer_config_only_with_io_skips(self):
        import json
        commands = self._capture_commands("MOSS Image", formats=("INT8 Row-wise ConvRot Runtime",))
        self.assertEqual(len(commands), 1, "MOSS INT8 ConvRot must not abort")
        cmd = commands[0]
        self.assertIn("--layer-config", cmd)
        for flag in ("--wan", "--ltxv2", "--krea2", "--minimaxh3", "--flux2", "--qwen", "--zimage"):
            self.assertNotIn(flag, cmd)
        with open(cmd[cmd.index("--layer-config") + 1]) as f:
            config = json.load(f)
        from core.layer_config_builder import QUANT_PRESERVE_PATTERNS
        for pattern in QUANT_PRESERVE_PATTERNS["MOSS Image"]:
            self.assertEqual(config.get(pattern), {"skip": True}, pattern)
        self.assertEqual(config["_default"], {"format": "int8_tensorwise", "scaling_mode": "row"})


if __name__ == "__main__":
    unittest.main()
