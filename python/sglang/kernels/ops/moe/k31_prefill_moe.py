"""Kimi K3.1 single-GPU (TP=1, EP=1) prefill routed MoE operator for SM103 (GB300).

MXFP4 weights x MXFP8 activations with fused SiTU activation and MXFP8 requantization,
using 2-CTA TCGen05<2> (M=256) with per-expert dynamic tile_N in {64, 128, 192},
per-TaskDesc 128x4 scale atoms (UTCCP), and LPT + ALONG_M persistent scheduling.

Kernel source: ``kernels/jit/csrc/moe/mxfp4_prefill/k31_prefill_moe.cuh``.
"""

from __future__ import annotations

from pathlib import Path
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


def _resolve_cuda_source() -> str:
    """Resolve in-tree csrc path, with fallback to a sibling .cuh for standalone testing."""
    import sglang.kernels.jit as jit_pkg

    rel = "moe/mxfp4_prefill/k31_prefill_moe.cuh"
    in_tree = Path(jit_pkg.__file__).resolve().parent / "csrc" / rel
    if in_tree.exists():
        return rel
    sibling = Path(__file__).resolve().parent / "k31_prefill_moe.cuh"
    if sibling.exists():
        return str(sibling)
    return rel


@cache_once
def _jit_module(enable_pdl: bool = True) -> Module:
    args = make_cpp_args(enable_pdl)
    cls = f"K31PrefillMoe<{args}>"
    return load_jit(
        "k31_prefill_moe",
        *args,
        cuda_files=[_resolve_cuda_source()],
        cuda_wrappers=[
            ("workspace_bytes", f"{cls}::workspace_bytes"),
            ("route", f"{cls}::route"),
            ("fc1", f"{cls}::fc1"),
            ("fc2", f"{cls}::fc2"),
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
    """Convert contiguous [E, M, K_sf] UE8M0 scales into 128x4 (512 B) atoms row-major over (M/128, K_sf/4).

    Inside each atom: byte offset = (m % 32) * 16 + ((m % 128) // 32) * 4 + (k % 4).
    """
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
    """Pack logical K3.1 MXFP4 weights and UE8M0 scales into physical SM100/SM103 layout.

    Executes asynchronously on the caller's current CUDA stream with zero host sync and
    zero pointer-keyed caching.

    Logical inputs:
      w13: [896, 6144, 1792] uint8 (gate [0..3071] then up [3072..6143])
      s13: [896, 6144, 112]  uint8
      w2:  [896, 3584, 1536] uint8
      s2:  [896, 3584, 96]   uint8
    """
    device = w13.device

    # Fused (up_i, gate_i) pair interleaving + 32-row block shuffle for W13 and S13.
    shuf_w13 = _block32_shuffle_indices(2 * INTER, device)
    # inter[2*i] = up_i (INTER + i), inter[2*i + 1] = gate_i (i)
    w13_perm = torch.where(
        (shuf_w13 & 1) == 0,
        INTER + (shuf_w13 >> 1),
        shuf_w13 >> 1,
    )
    w13_p = w13.view(torch.uint8).index_select(1, w13_perm).contiguous()
    s13_p = _interleave_scale_atoms_128x4(s13.view(torch.uint8).index_select(1, w13_perm))

    # 32-row block shuffle for W2 and S2.
    w2_perm = _block32_shuffle_indices(HIDDEN, device)
    w2_p = w2.view(torch.uint8).index_select(1, w2_perm).contiguous()
    s2_p = _interleave_scale_atoms_128x4(s2.view(torch.uint8).index_select(1, w2_perm))

    return w13_p, s13_p, w2_p, s2_p


class K31PrefillMoeWorkspace:
    """Reusable workspace buffers for K3.1 TP=1 prefill routed MoE."""

    def __init__(
        self,
        max_tokens: int,
        device: torch.device | str = "cuda",
        enable_pdl: bool = True,
    ) -> None:
        if not (1 <= max_tokens <= MAX_TOKENS):
            raise ValueError(f"max_tokens must be in [1, {MAX_TOKENS}], got {max_tokens}")
        module = _jit_module(enable_pdl)
        ws_bytes = int(module.workspace_bytes(max_tokens))
        max_padded_rows = max_tokens * TOP_K + NUM_EXPERTS * 64
        self.max_tokens = int(max_tokens)
        self.max_padded_rows = int(max_padded_rows)
        self.device = torch.device(device)
        self.scratch = torch.empty(ws_bytes, dtype=torch.uint8, device=self.device)
        self.gemm2_out = torch.empty(
            (max_padded_rows, HIDDEN), dtype=torch.bfloat16, device=self.device
        )
        self.expanded_idx = torch.empty(
            max_tokens * TOP_K, dtype=torch.int32, device=self.device
        )

    @property
    def total_bytes(self) -> int:
        return (
            self.scratch.numel() * self.scratch.element_size()
            + self.gemm2_out.numel() * self.gemm2_out.element_size()
            + self.expanded_idx.numel() * self.expanded_idx.element_size()
        )


def run_packed(
    x: torch.Tensor,
    xs: torch.Tensor,
    ids: torch.Tensor,
    scores: torch.Tensor,
    w13_p: torch.Tensor,
    s13_p: torch.Tensor,
    w2_p: torch.Tensor,
    s2_p: torch.Tensor,
    workspace: Optional[K31PrefillMoeWorkspace] = None,
    out: Optional[torch.Tensor] = None,
    enable_pdl: bool = True,
) -> torch.Tensor:
    """Execute routed MoE with pre-packed weights (zero per-call packing, zero host sync).

    Scale tensors ``xs``, ``s13_p``, and ``s2_p`` may be either ``torch.uint8`` or
    ``torch.float8_e4m3fn`` (reinterpreted zero-copy via ``.view(torch.uint8)``).
    """
    num_tokens = x.shape[0]
    if num_tokens == 0:
        if out is not None:
            return out
        return torch.empty((0, HIDDEN), dtype=torch.bfloat16, device=x.device)

    module = _jit_module(enable_pdl)
    if workspace is None or workspace.max_tokens < num_tokens:
        ws = K31PrefillMoeWorkspace(num_tokens, device=x.device, enable_pdl=enable_pdl)
    else:
        ws = workspace

    expanded_idx = ws.expanded_idx[: num_tokens * TOP_K]
    module.run_gemms(
        x.contiguous().view(torch.uint8),
        xs.contiguous().view(torch.uint8),
        ids.contiguous(),
        w13_p.contiguous().view(torch.uint8),
        s13_p.contiguous().view(torch.uint8),
        w2_p.contiguous().view(torch.uint8),
        s2_p.contiguous().view(torch.uint8),
        ws.scratch,
        ws.max_tokens,
        ws.gemm2_out,
        expanded_idx,
    )

    cur_max_padded = num_tokens * TOP_K + NUM_EXPERTS * 64
    gemm2_view = ws.gemm2_out[:cur_max_padded]
    return moe_finalize_fuse_shared(
        gemm2_view,
        expanded_idx,
        scores.contiguous(),
        shared_output=None,
        top_k=TOP_K,
        enable_pdl=enable_pdl,
        out=out,
        routing_ready=True,
    )


def run(
    x: torch.Tensor,
    xs: torch.Tensor,
    ids: torch.Tensor,
    scores: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """PR #674 logical ABI entry point (no pointer-keyed cache, transient packed weights freed)."""
    if x.shape[0] == 0:
        if out is not None:
            return out
        return torch.empty((0, HIDDEN), dtype=torch.bfloat16, device=x.device)
    w13_p, s13_p, w2_p, s2_p = pack_weights(w13, s13, w2, s2)
    y = run_packed(x, xs, ids, scores, w13_p, s13_p, w2_p, s2_p, workspace=None, out=out)
    del w13_p, s13_p, w2_p, s2_p
    return y
