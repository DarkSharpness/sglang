"""Batched MoE weight prep for the TRT-LLM kernels must produce the same bytes as
applying each row reorder, then the shuffle, then the block-scale interleave to
one expert at a time."""

import importlib.util
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_HAS_FLASHINFER = importlib.util.find_spec("flashinfer") is not None


def _ref_interleave(sf: torch.Tensor) -> torch.Tensor:
    """128x4 block-scale swizzle of [M, K] or [E, M, K], experts concatenated."""
    sf3 = sf if sf.dim() == 3 else sf.unsqueeze(0)
    e, m, k = sf3.shape
    mp, kp = (m + 127) // 128 * 128, (k + 3) // 4 * 4
    padded = torch.zeros((e, mp, kp), dtype=sf.dtype)
    padded[:, :m, :k] = sf3
    tiles = padded.view(e, mp // 128, 4, 32, kp // 4, 4).permute(0, 1, 4, 3, 2, 5)
    return tiles.contiguous().reshape(-1)


def _rand_u8(*shape, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen)


def _swap_row_pairs(rows: int) -> torch.Tensor:
    return torch.arange(rows) ^ 1


def _halves_to_pairs(rows: int) -> torch.Tensor:
    # [g0..g(n-1), u0..u(n-1)] -> [u0, g0, u1, g1, ...]
    half = rows // 2
    return torch.stack([torch.arange(half) + half, torch.arange(half)], 1).reshape(-1)


class TestGatherExpertRows(CustomTestCase):
    def test_matches_indexing_for_every_word_width(self):
        from sglang.srt.layers.quantization.utils import gather_expert_rows

        index = torch.randperm(10, generator=torch.Generator().manual_seed(0))
        for k in (1, 2, 3, 4, 6, 8, 12, 16):
            t = _rand_u8(4, 10, k, seed=k)
            self.assertTrue(torch.equal(gather_expert_rows(t, index), t[:, index]))

    def test_unaligned_view_falls_back_to_bytes(self):
        from sglang.srt.layers.quantization.utils import gather_expert_rows

        index = torch.tensor([2, 0, 1])
        t = _rand_u8(2, 3, 17, seed=1)[:, :, 1:]  # storage offset 1, row of 16
        self.assertTrue(torch.equal(gather_expert_rows(t, index), t[:, index]))


@unittest.skipUnless(_HAS_FLASHINFER, "flashinfer not installed")
class TestBatchedPrep(CustomTestCase):
    def setUp(self):
        patcher = mock.patch("flashinfer.block_scale_interleave", _ref_interleave)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_interleave_chunks_stay_below_int32_index_limit(self):
        from sglang.srt.layers.quantization import utils

        scales = _rand_u8(5, 128, 8, seed=2)
        calls = []

        def recording(sf):
            calls.append(sf.numel())
            return _ref_interleave(sf)

        with (
            mock.patch("flashinfer.block_scale_interleave", recording),
            mock.patch.object(utils, "_BLOCK_SCALE_INTERLEAVE_MAX_NUMEL", 2 * 128 * 8),
        ):
            out = utils.block_scale_interleave_experts(scales)
        self.assertEqual(calls, [2 * 128 * 8, 2 * 128 * 8, 128 * 8])
        self.assertTrue(torch.equal(out, _ref_interleave(scales)))

    def test_nvfp4_prep_matches_per_expert(self):
        from flashinfer import reorder_rows_for_gated_act_gemm, shuffle_matrix_a
        from flashinfer.fused_moe.core import get_shuffle_matrix_sf_a_row_indices

        from sglang.srt.layers.quantization.utils import (
            prepare_static_weights_for_trtllm_fp4_moe,
        )

        e, h, inter = 3, 256, 128
        for is_gated in (True, False):
            rows = (2 if is_gated else 1) * inter
            w1, w2 = (
                _rand_u8(e, rows, h // 2, seed=3),
                _rand_u8(e, h, inter // 2, seed=4),
            )
            s1, s2 = (
                _rand_u8(e, rows, h // 16, seed=5),
                _rand_u8(e, h, inter // 16, seed=6),
            )
            out = prepare_static_weights_for_trtllm_fp4_moe(
                w1, w2, s1, s2, h, inter, e, is_gated=is_gated
            )

            def gated(x):
                return reorder_rows_for_gated_act_gemm(x) if is_gated else x

            def sf(x):
                x = gated(x)
                rows = get_shuffle_matrix_sf_a_row_indices(x, 128, num_elts_per_sf=16)
                return _ref_interleave(x[rows].contiguous())

            ref = (
                torch.stack([shuffle_matrix_a(gated(w1[i]), 128) for i in range(e)]),
                torch.stack([sf(s1[i]) for i in range(e)]).reshape(s1.shape),
                torch.stack([shuffle_matrix_a(w2[i], 128) for i in range(e)]),
                torch.stack([_w2_sf(s2[i]) for i in range(e)]).reshape(s2.shape),
            )
            for got, want in zip(out, ref):
                self.assertTrue(torch.equal(got.view(torch.uint8), want))

    def test_mxfp4_shuffle_folds_gate_up_order(self):
        from flashinfer import shuffle_matrix_a
        from flashinfer.fused_moe import core as fi_core

        from sglang.srt.layers.quantization import mxfp4

        e, h, inter = 2, 256, 128
        w13, w2 = (
            _rand_u8(e, 2 * inter, h // 2, seed=7),
            _rand_u8(e, h, inter // 2, seed=8),
        )
        s13, s2 = (
            _rand_u8(e, 2 * inter, h // 32, seed=9),
            _rand_u8(e, h, inter // 32, seed=10),
        )
        gen = torch.Generator().manual_seed(11)
        b13, b2 = (
            torch.randn(e, 2 * inter, generator=gen),
            torch.randn(e, h, generator=gen),
        )
        with mock.patch.object(
            mxfp4,
            "get_w2_permute_indices_with_cache",
            fi_core.get_w2_permute_indices_with_cache,
            create=True,
        ):
            for interleaved, order in (
                (True, _swap_row_pairs(2 * inter)),
                (False, _halves_to_pairs(2 * inter)),
            ):
                out = mxfp4._shuffle_mxfp4_experts_for_trtllm(
                    w13_weight=w13,
                    w13_weight_scale=s13,
                    w13_bias=b13,
                    w2_weight=w2,
                    w2_weight_scale=s2,
                    w2_bias=b2,
                    gate_up_interleaved=interleaved,
                )
                ref = (
                    torch.stack(
                        [shuffle_matrix_a(w13[i][order], 128) for i in range(e)]
                    ),
                    torch.stack([_w2_sf(s13[i][order]) for i in range(e)]).reshape(
                        s13.shape
                    ),
                    torch.stack([shuffle_matrix_a(w2[i], 128) for i in range(e)]),
                    torch.stack([_w2_sf(s2[i]) for i in range(e)]).reshape(s2.shape),
                    torch.stack(
                        [
                            shuffle_matrix_a(b13[i][order].reshape(-1, 1), 128).reshape(
                                -1
                            )
                            for i in range(e)
                        ]
                    ),
                    torch.stack(
                        [
                            shuffle_matrix_a(b2[i].reshape(-1, 1), 128).reshape(-1)
                            for i in range(e)
                        ]
                    ),
                )
                for got, want in zip(out, ref):
                    self.assertTrue(torch.equal(got, want))

    def test_dsv4_mxfp4_shuffle_folds_w3_w1_swap(self):
        from flashinfer import reorder_rows_for_gated_act_gemm, shuffle_matrix_a
        from flashinfer.fused_moe import core as fi_core
        from flashinfer.fused_moe.core import get_shuffle_matrix_sf_a_row_indices

        from sglang.srt.layers.quantization import mxfp4_flashinfer_trtllm_moe as m

        e, h, inter = 2, 256, 128
        w13, w2 = (
            _rand_u8(e, 2 * inter, h // 2, seed=12),
            _rand_u8(e, h, inter // 2, seed=13),
        )
        s13, s2 = (
            _rand_u8(e, 2 * inter, h // 32, seed=14),
            _rand_u8(e, h, inter // 32, seed=15),
        )
        with mock.patch.multiple(
            m,
            create=True,
            _maybe_get_cached_w3_w1_permute_indices=fi_core._maybe_get_cached_w3_w1_permute_indices,
            get_w2_permute_indices_with_cache=fi_core.get_w2_permute_indices_with_cache,
        ):
            out = m._shuffle_experts_official(
                w13=w13, w13_scale=s13, w2=w2, w2_scale=s2, epilogue_tile_m=128
            )
        w3_w1 = torch.cat([torch.arange(inter, 2 * inter), torch.arange(inter)])

        def w13_sf(x):
            x = reorder_rows_for_gated_act_gemm(x[w3_w1])
            rows = get_shuffle_matrix_sf_a_row_indices(x, 128, num_elts_per_sf=16)
            return _ref_interleave(x[rows].contiguous())

        ref = (
            torch.stack(
                [
                    shuffle_matrix_a(
                        reorder_rows_for_gated_act_gemm(w13[i][w3_w1]), 128
                    )
                    for i in range(e)
                ]
            ),
            torch.cat([w13_sf(s13[i]) for i in range(e)]),
            torch.stack([shuffle_matrix_a(w2[i], 128) for i in range(e)]),
            torch.cat([_w2_sf(s2[i]) for i in range(e)]),
        )
        for got, want in zip(out, ref):
            self.assertTrue(torch.equal(got, want))


def _w2_sf(x: torch.Tensor) -> torch.Tensor:
    from flashinfer.fused_moe.core import get_shuffle_matrix_sf_a_row_indices

    rows = get_shuffle_matrix_sf_a_row_indices(x, 128, num_elts_per_sf=16)
    return _ref_interleave(x[rows].contiguous())


if __name__ == "__main__":
    unittest.main()
