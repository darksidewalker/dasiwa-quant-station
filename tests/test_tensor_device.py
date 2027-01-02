import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from core import safetensors_stream as stream
from core.lora_extract_engine import _svd_factors
from core.model_merge_engine import _graviton_merge_matrix, _randomized_svd_cap
from core.tensor_device import MIN_GPU_ELEMENTS, TensorDevice


class DevicePolicyTests(unittest.TestCase):
    def policy(self, free, **payload):
        policy = TensorDevice(payload)
        policy._free_bytes = lambda: free
        return policy

    def test_uses_gpu_only_when_the_tensor_and_reserve_fit(self):
        need = MIN_GPU_ELEMENTS * 10
        fits = self.policy(1024**2 + need, vram_headroom_mb=1)
        self.assertEqual(fits.run(str, MIN_GPU_ELEMENTS, 10), "cuda:0")
        short = self.policy(1024**2 + need - 1, vram_headroom_mb=1)
        self.assertEqual(short.run(str, MIN_GPU_ELEMENTS, 10), "cpu")
        self.assertEqual(short.counts["insufficient_vram"], 1)

    def test_cpu_request_missing_gpu_and_small_tensors_stay_on_cpu(self):
        self.assertEqual(self.policy(2**60, merge_device="cpu").run(str, MIN_GPU_ELEMENTS, 1), "cpu")
        self.assertEqual(self.policy(2**60).run(str, MIN_GPU_ELEMENTS - 1, 1), "cpu")
        missing = self.policy(None)
        self.assertEqual(missing.run(str, MIN_GPU_ELEMENTS, 1), "cpu")
        self.assertEqual(missing.counts["cuda_unavailable"], 1)
        with self.assertRaises(ValueError):
            TensorDevice({"merge_device": "tpu"})

    def test_gpu_failure_is_retried_on_cpu_but_bad_input_is_not(self):
        seen = []

        def out_of_memory(device):
            seen.append(device)
            if device != "cpu":
                raise torch.cuda.OutOfMemoryError("full")
            return "done"

        policy = self.policy(2**60)
        self.assertEqual(policy.run(out_of_memory, MIN_GPU_ELEMENTS, 1), "done")
        self.assertEqual(seen, ["cuda:0", "cpu"])
        self.assertEqual((policy.counts["cuda_error"], policy.counts["cpu"]), (1, 1))

        def bad(device):
            raise ValueError("nonfinite")

        with self.assertRaises(ValueError):
            policy.run(bad, MIN_GPU_ELEMENTS, 1)


class PayloadTests(unittest.TestCase):
    def test_append_matches_with_and_without_block_sharing(self):
        for refuse in (False, True):
            with self.subTest(refuse=refuse), tempfile.TemporaryDirectory(dir=os.getcwd()) as root:
                data = os.urandom(3 * 4096 + 17)
                header = stream.padded_header(b"{}")
                self.assertEqual((8 + len(header)) % 4096, 0)
                with open(os.path.join(root, "in"), "w+b") as source, open(os.path.join(root, "out"), "w+b") as out:
                    source.write(data)
                    out.write(b"12345678" + header)
                    if refuse:
                        with patch("fcntl.ioctl", side_effect=OSError("unsupported")):
                            stream.append_payload(source, out)
                    else:
                        stream.append_payload(source, out)
                    self.assertEqual(out.tell(), 8 + len(header) + len(data))
                    out.seek(0)
                    self.assertEqual(out.read(), b"12345678" + header + data)


class TensorReaderTests(unittest.TestCase):
    def test_matches_safe_open_in_any_reading_order(self):
        from safetensors.torch import safe_open, save_file
        tensors = {
            "b": torch.randn(300, 70, dtype=torch.float32), "a": torch.randn(64, 64).to(torch.bfloat16),
            "c": torch.randint(-128, 127, (33, 5), dtype=torch.int8), "scalar": torch.tensor(3.5),
            "empty": torch.empty(0, 4), "f8": torch.randn(16, 16).to(torch.float8_e4m3fn),
        }
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as root:
            path = os.path.join(root, "x.safetensors")
            save_file(tensors, path)
            with stream.TensorReader(path) as reader, safe_open(path, "pt") as mapped, \
                    patch.multiple(stream.TensorReader, CHUNK=8192, DIRECT_MIN=1):
                self.assertEqual(set(reader.keys()), set(mapped.keys()))
                reader.plan(reader.keys())
                # in order, skipping one, repeating one, and asking for an unplanned order
                for key in [*reader.keys(), "a", "a", "c", "b", "scalar", "f8", "empty"]:
                    got, want = reader.get_tensor(key), mapped.get_tensor(key)
                    self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape))
                    self.assertTrue(torch.equal(got.reshape(-1).view(torch.uint8), want.reshape(-1).view(torch.uint8)))

    def test_refused_direct_reads_fall_back(self):
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as root:
            path = os.path.join(root, "x.safetensors")
            save_file({"a": torch.arange(4096.)}, path)
            with patch.object(stream.TensorReader, "DIRECT_MIN", 1), stream.TensorReader(path) as reader:
                with patch("os.preadv", side_effect=OSError(22, "Invalid argument")):
                    self.assertTrue(torch.equal(reader.get_tensor("a"), torch.arange(4096.)))


class FactorTests(unittest.TestCase):
    def test_factors_match_a_dense_svd(self):
        gen = torch.Generator().manual_seed(3)
        for shape in ((96, 40), (40, 96)):
            spectrum = torch.logspace(0, -3, 40)
            u, _ = torch.linalg.qr(torch.randn(shape[0], 40, generator=gen))
            v, _ = torch.linalg.qr(torch.randn(shape[1], 40, generator=gen))
            delta = (u * spectrum) @ v.T
            singular = torch.linalg.svdvals(delta)
            kept = singular.square().cumsum(0) / singular.square().sum()
            for energy in (0.5, 0.9, 0.99, 0.9999):
                down, up, rank, actual = _svd_factors(delta, energy, 1, 0)
                self.assertEqual(rank, int((kept < energy).sum()) + 1)
                self.assertAlmostEqual(actual, float(kept[rank - 1]), places=5)
                best = torch.linalg.vector_norm(singular[rank:])
                error = torch.linalg.vector_norm(up.double() @ down.double() - delta.double())
                self.assertLess(float(error), float(best) + 0.006 * float(singular[0]))

    def test_full_energy_of_a_low_rank_delta_stays_finite(self):
        gen = torch.Generator().manual_seed(4)
        delta = torch.randn(64, 2, generator=gen) @ torch.randn(2, 48, generator=gen)
        down, up, rank, _ = _svd_factors(delta, 1.0, 1, 0)
        self.assertTrue(torch.isfinite(down).all() and torch.isfinite(up).all())
        self.assertLess(float((up.float() @ down.float() - delta).norm() / delta.norm()), 0.01)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class GpuParityTests(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(5)
        self.a = torch.randn(512, 256, generator=gen)
        self.b = self.a + 0.1 * torch.randn(512, 8, generator=gen) @ torch.randn(8, 256, generator=gen)

    def close(self, cpu, gpu, limit=1e-4):
        self.assertLess(float((cpu - gpu.cpu()).norm() / cpu.norm()), limit)

    def test_low_rank_and_graviton(self):
        self.close(_randomized_svd_cap(self.b - self.a, 8)[0], _randomized_svd_cap((self.b - self.a).cuda(), 8)[0])
        for rank in (-1, 8):
            self.close(_graviton_merge_matrix(self.a, self.b, .5, rank)[0],
                       _graviton_merge_matrix(self.a.cuda(), self.b.cuda(), .5, rank)[0])

    def test_quantizers_have_the_same_error(self):
        from comfy_kitchen.tensor import AsymW4A8Int8Layout
        from core import w4a8_engine
        weight = self.a.to(torch.bfloat16)
        errors = []
        for device in ("cpu", "cuda"):
            qdata, params = AsymW4A8Int8Layout.quantize(
                weight.to(device), group_size=w4a8_engine.W4A8_QUANT_GROUP_SIZE,
                convrot_groupsize=w4a8_engine.W4A8_CONVROT_GROUP_SIZE, symmetric=True,
                scale_dtype=torch.float8_e4m3fn, codebook=True)
            errors.append(float((AsymW4A8Int8Layout.dequantize(qdata, params).float().cpu() - weight.float()).norm()))
        self.assertAlmostEqual(errors[0], errors[1], delta=errors[0] * 1e-3)


if __name__ == "__main__":
    unittest.main()
