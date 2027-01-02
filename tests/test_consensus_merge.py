import unittest
from unittest.mock import patch

import torch


class ConsensusMergeTests(unittest.TestCase):
    def test_balanced_consensus_is_permutation_invariant(self):
        from core.consensus_merge import merge_consensus_rows

        rows = torch.tensor([
            [[1.0, 0.0, 0.0]],
            [[0.8, 0.2, 0.0]],
            [[0.9, 0.1, 0.0]],
        ])
        expected = merge_consensus_rows(rows)
        actual = merge_consensus_rows(rows[[2, 0, 1]])
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_ignores_anti_consensus_contributor(self):
        from core.consensus_merge import merge_consensus_rows

        rows = torch.tensor([[[1.0, 0.0]], [[0.9, 0.1]], [[-3.0, 0.0]]])
        result, stats = merge_consensus_rows(
            rows, return_stats=True
        )
        self.assertGreaterEqual(stats.rejected_contributors, 1)
        self.assertGreater(result[0, 0], 0)

    def test_zero_rows_remain_finite(self):
        from core.consensus_merge import merge_consensus_rows

        result, stats = merge_consensus_rows(
            torch.zeros((2, 3, 4)), return_stats=True
        )
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(stats.equal_weight_fallbacks, 3)


    def test_removed_presets_are_refused_by_both_engines(self):
        from core.lora_compose_engine import run_lora_compose
        from core.lora_merge_engine import run_lora_merge

        payload = {"base_path": "x", "loras": [{"path": "a"}, {"path": "b"}], "merge_algorithm": "consensus",
                   "consensus_preset": "neutral"}
        for run in (run_lora_merge, run_lora_compose):
            with self.assertRaisesRegex(ValueError, "was removed"):
                list(run(payload))
            with self.assertRaisesRegex(ValueError, "GRAVITON was removed"):
                list(run(dict(payload, merge_algorithm="graviton")))

    def test_bake_retries_on_cpu_after_cuda_oom(self):
        from core import lora_merge_engine as engine

        for algorithm, target in (("consensus", "core.lora_merge_engine._merge_target_consensus"),
                                  ("comfyui", "core.comfy_stack.apply_stack")):
            with patch.object(engine, "_cuda_available", return_value=True), \
                 patch.object(engine, "_has_cuda_headroom", return_value=True), \
                 patch(target, side_effect=[torch.cuda.OutOfMemoryError(), torch.eye(2)]) as merge:
                _, used, reason = engine._merge_target_with_policy(
                    torch.eye(2), [], {}, False, "auto", "cuda:0", 1024, algorithm)
            self.assertEqual((used, reason), ("cpu", "cuda_oom"))
            self.assertEqual([call.args[-1] for call in merge.call_args_list], ["cuda:0", "cpu"])


class AdapterFactorizationTests(unittest.TestCase):
    def test_standard_lora_exact_round_trip(self):
        from core.adapter_factorization import factorize_lora, reconstruct_lora

        delta = torch.tensor([[3.0, 0.0], [0.0, 2.0]])
        down, up, report = factorize_lora(delta, max_rank=2, energy=1.0)
        torch.testing.assert_close(reconstruct_lora(down, up), delta, rtol=1e-6, atol=1e-6)
        self.assertEqual(report.rank, 2)
        self.assertLessEqual(report.relative_error, 1e-6)

    def test_svd_nonconvergence_uses_qr_lapack_fallback(self):
        from core.adapter_factorization import factorize_lora, reconstruct_lora

        delta = torch.tensor([[3.0, 0.0], [0.0, 2.0]])
        with patch("core.adapter_factorization.torch.linalg.svd", side_effect=RuntimeError(
            "linalg.svd: The algorithm failed to converge (error code: 1)"
        )), patch("core.adapter_factorization.linalg.svd", wraps=__import__("scipy").linalg.svd) as fallback:
            down, up, report = factorize_lora(delta, max_rank=2, energy=1.0)
        fallback.assert_called_once()
        self.assertEqual(fallback.call_args.kwargs["lapack_driver"], "gesvd")
        torch.testing.assert_close(reconstruct_lora(down, up), delta, rtol=1e-6, atol=1e-6)
        self.assertLess(report.relative_error, 1e-6)

    def test_nonfinite_delta_is_rejected_before_svd(self):
        from core.adapter_factorization import factorize_lora

        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            factorize_lora(torch.tensor([[float("nan"), 1.0]]))

    def test_direct_lokr_exact_round_trip_with_anchor_shapes(self):
        from core.adapter_factorization import factorize_lokr, reconstruct_lokr

        w1 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        w2 = torch.tensor([[0.5, -1.0], [2.0, 0.0]])
        delta = torch.kron(w1, w2)
        out_w1, out_w2, report = factorize_lokr(delta, w1.shape, w2.shape)
        torch.testing.assert_close(reconstruct_lokr(out_w1, out_w2), delta, rtol=1e-5, atol=1e-5)
        self.assertLessEqual(report.relative_error, 1e-5)

    def test_direct_lokr_rejects_incompatible_anchor(self):
        from core.adapter_factorization import factorize_lokr

        with self.assertRaisesRegex(ValueError, "anchor shapes"):
            factorize_lokr(torch.zeros(5, 5), (2, 2), (2, 2))


if __name__ == "__main__":
    unittest.main()
def test_row_batched_consensus_matches_unchunked_stats():
    from core.consensus_merge import merge_consensus_rows
    rows = torch.randn(3, 17, 11, generator=torch.Generator().manual_seed(42))
    expected, stats = merge_consensus_rows(rows, return_stats=True)
    actual, chunk_stats = merge_consensus_rows(rows, return_stats=True, row_batch_size=3)
    torch.testing.assert_close(actual, expected)
    assert chunk_stats == stats
def test_additive_factor_space_svd_matches_signed_stack_and_uses_small_core():
    from core import adapter_factorization as af
    pairs = [(torch.randn(2, 19), torch.randn(23, 2), -0.7),
             (torch.randn(1, 19), torch.randn(23, 1), 0.)]
    expected = sum(up @ down * scale for down, up, scale in pairs)
    assert hasattr(af, 'factorize_additive_lora')
    with patch.object(af, 'factorize_lora', wraps=af.factorize_lora) as svd:
        down, up, report = af.factorize_additive_lora(pairs, max_rank=3, energy=1.)
    assert max(svd.call_args.args[0].shape) <= 3
    torch.testing.assert_close(up @ down, expected, atol=2e-5, rtol=2e-5)
    assert report.relative_error < 1e-5
