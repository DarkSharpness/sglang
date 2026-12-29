from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_M = 8
_THREADS = 256
_ROWS = 4  # measured best on H20


def _max_m_bucket(m: int) -> int:
    return 4 if m <= 4 else 8


@cache_once
def _jit_router_gate_matvec_module(
    w_dtype: torch.dtype, max_m: int, rows: int
) -> Module:
    if not current_arch().is_sm_at_least(8):
        raise RuntimeError("router_gate_matvec_cuda requires CUDA SM80+")
    args = make_cpp_args(w_dtype, max_m, rows)
    return load_jit(
        "router_gate_matvec",
        *args,
        cuda_files=["gemm/router_gate_matvec.cuh"],
        cuda_wrappers=[("run", f"sglang::RouterGateMatvecKernel<{args}>::run")],
    )


def use_router_gate_matvec_cuda(
    x: torch.Tensor, weight: torch.Tensor, rows: int = _ROWS
) -> bool:
    if not (
        x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous()
    ):
        return False
    if weight.dtype not in (torch.float32, torch.bfloat16):
        return False
    if not weight.is_contiguous():
        return False
    m, k = x.shape
    e = weight.shape[0]
    vec = 8 if weight.dtype == torch.bfloat16 else 4
    chunk = _THREADS * vec
    return (
        1 <= m <= _MAX_M
        and k >= chunk
        and k % chunk == 0
        and e >= rows
        and e % rows == 0
        and x.data_ptr() % (vec * 2) == 0
        and weight.data_ptr() % 16 == 0
        and current_arch().is_sm_at_least(8)
    )


def router_gate_matvec_cuda(
    x: torch.Tensor, weight: torch.Tensor, rows: int = _ROWS
) -> torch.Tensor:
    """out[M, E] fp32 = x[M, K] (bf16) @ weight[E, K]^T (fp32 or bf16)."""
    m = x.shape[0]
    e = weight.shape[0]
    module = _jit_router_gate_matvec_module(weight.dtype, _max_m_bucket(m), rows)
    out = torch.empty((m, e), dtype=torch.float32, device=x.device)
    module.run(x, weight, out)
    return out
