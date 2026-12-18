"""Kimi K3.1 single-GPU (TP=1, EP=1) prefill routed MoE operator for SM103 (GB300).

MXFP4 weights (flashinfer_mxfp4 MajorK shuffled layout) x MXFP8 activations with fused
SiTU activation and MXFP8 requantization, using 2-CTA TCGen05<2> (M=256) with per-expert
dynamic tile_N in {64, 128, 192}, per-TaskDesc 128x4 scale atoms (UTCCP), and adaptive
dual-pool LPT persistent scheduling.

Kernel source: ``kernels/jit/csrc/moe/mxfp4_prefill/k31_prefill_moe.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.moe.moe_finalize_fuse_shared import moe_finalize_fuse_shared

if TYPE_CHECKING:
    from tvm_ffi.module import Module

NUM_EXPERTS = 896
TOP_K = 16
HIDDEN = 3584
INTER = 3072
MAX_TOKENS = 65536


@cache_once
def _jit_moe_module(enable_pdl: bool = True) -> Module:
    args = make_cpp_args(enable_pdl)
    cls = f"K31PrefillMoe<{args}>"
    return load_jit(
        "k31_prefill_moe",
        *args,
        cuda_files=["moe/mxfp4_prefill/k31_prefill_moe.cuh"],
        cuda_wrappers=[
            ("workspace_bytes", f"{cls}::workspace_bytes"),
            ("run_gemms", f"{cls}::run_gemms"),
        ],
    )


def _block32_shuffle_indices(num_rows: int, device: torch.device) -> torch.Tensor:
    """Return dst->src index map for 32-row block shuffle: dst[s] = src[4 * (s % 8) + s // 8]."""
    assert num_rows % 32 == 0
    blocks = torch.arange(num_rows // 32, device=device, dtype=torch.long) * 32
    s = torch.arange(32, device=device, dtype=torch.long)
    local = 4 * (s % 8) + (s // 8)
    return (blocks[:, None] + local[None, :]).reshape(-1)


def _interleave_scale_atoms_128x4(scales: torch.Tensor) -> torch.Tensor:
    """Convert contiguous [E, M, K_sf] UE8M0 scales into 128x4 (512 B) atoms row-major over (M/128, K_sf/4)."""
    e, m, k_sf = scales.shape
    assert m % 128 == 0 and k_sf % 4 == 0
    return (
        scales.reshape(e, m // 128, 4, 32, k_sf // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(e, m, k_sf)
    )


def pack_weights(
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One-time load-time pack of logical K3.1 MXFP4 weights/scales into flashinfer_mxfp4 MajorK layout.

    Logical inputs:
      w13: [896, 6144, 1792] uint8 (gate [0..3071] then up [3072..6143])
      s13: [896, 6144, 112]  uint8 / float8_e4m3fn
      w2:  [896, 3584, 1536] uint8
      s2:  [896, 3584, 96]   uint8 / float8_e4m3fn
    """
    device = w13.device
    shuf_w13 = _block32_shuffle_indices(2 * INTER, device)
    # inter[2*i] = up_i (INTER + i), inter[2*i + 1] = gate_i (i)
    w13_perm = torch.where(
        (shuf_w13 & 1) == 0,
        INTER + (shuf_w13 >> 1),
        shuf_w13 >> 1,
    )
    w13_p = w13.view(torch.uint8).index_select(1, w13_perm).contiguous()
    s13_p = _interleave_scale_atoms_128x4(
        s13.view(torch.uint8).index_select(1, w13_perm)
    )

    w2_perm = _block32_shuffle_indices(HIDDEN, device)
    w2_p = w2.view(torch.uint8).index_select(1, w2_perm).contiguous()
    s2_p = _interleave_scale_atoms_128x4(s2.view(torch.uint8).index_select(1, w2_perm))
    return w13_p, s13_p, w2_p, s2_p


def k31_prefill_moe(
    x: torch.Tensor,
    x_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    enable_pdl: bool = True,
) -> torch.Tensor:
    """Execute K3.1 TP=1 prefill routed MoE with pre-packed weights (zero host sync).

    Scale tensors ``x_sf``, ``w13_sf``, and ``w2_sf`` may be ``torch.uint8`` or
    ``torch.float8_e4m3fn``. Scratch buffers hold no state across calls and are
    allocated on demand via PyTorch's caching allocator.
    """
    num_tokens = x.shape[0]
    if num_tokens == 0:
        if out is not None:
            return out
        return x.new_empty((0, HIDDEN), dtype=torch.bfloat16)

    module = _jit_moe_module(enable_pdl)
    ws_bytes = int(module.workspace_bytes(num_tokens))
    max_padded_rows = num_tokens * TOP_K + NUM_EXPERTS * 64
    scratch = x.new_empty(ws_bytes, dtype=torch.uint8)
    gemm2_out = x.new_empty((max_padded_rows, HIDDEN), dtype=torch.bfloat16)
    expanded_idx = x.new_empty(num_tokens * TOP_K, dtype=torch.int32)
    module.run_gemms(
        x.view(torch.uint8),
        x_sf.view(torch.uint8),
        topk_ids.contiguous(),
        w13.view(torch.uint8),
        w13_sf.view(torch.uint8),
        w2.view(torch.uint8),
        w2_sf.view(torch.uint8),
        scratch,
        gemm2_out,
        expanded_idx,
    )
    del scratch
    return moe_finalize_fuse_shared(
        gemm2_out,
        expanded_idx,
        topk_weights.contiguous(),
        shared_output=None,
        top_k=TOP_K,
        enable_pdl=enable_pdl,
        out=out,
        routing_ready=True,
    )
