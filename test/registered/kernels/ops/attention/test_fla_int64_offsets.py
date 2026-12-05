"""FLA Triton kernels whose flattened element offsets pass 2**31.

Each case puts the rows it checks past element 2**31 of a tensor and compares them
with the same rows run alone, where their offsets are small. An int32 offset product
wraps there and the kernel either faults or reads and writes the wrong rows.
Every case skips when the device lacks the memory it needs.
"""

import gc
import sys

import pytest
import torch

from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_fwd,
)
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8,
    reason="BF16 Triton kernels require CUDA compute capability >= 8.0",
)

INT32_LIMIT = 2**31
TAIL = 512


@pytest.fixture(autouse=True)
def _release_device_memory():
    yield
    gc.collect()
    torch.cuda.empty_cache()


def _require_free_gib(gib: int) -> None:
    free, _ = torch.cuda.mem_get_info()
    if free < gib * 2**30:
        pytest.skip(f"needs {gib} GiB of free device memory")


@pytest.mark.parametrize("z_is_3d", [False, True])
@pytest.mark.parametrize("norm_before_gate", [False, True])
@torch.inference_mode()
def test_gated_rms_norm_rows_past_int32_offsets(z_is_3d: bool, norm_before_gate: bool):
    """Rows of [M, 128] past element 2**31, as in a long packed GDN prefill where
    the output norm runs over tokens * value heads rows."""
    _require_free_gib(14)
    N, heads = 128, 48
    tail = 10 * heads
    M = -(-INT32_LIMIT // (N * heads)) * heads + tail
    assert (M - tail) * N >= INT32_LIMIT
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.zeros(M, N, device="cuda", dtype=torch.bfloat16)
    z = torch.zeros(M, N, device="cuda", dtype=torch.bfloat16)
    x[-tail:] = torch.randn(tail, N, device="cuda", generator=gen).bfloat16()
    z[-tail:] = torch.randn(tail, N, device="cuda", generator=gen).bfloat16()
    weight = torch.randn(N, device="cuda", generator=gen).bfloat16()

    def run(x, z):
        if z_is_3d:
            z = z.view(-1, heads, N)
        out, _, _ = _layer_norm_fwd(
            x,
            weight,
            None,
            1e-6,
            z=z,
            norm_before_gate=norm_before_gate,
            is_rms_norm=True,
        )
        return out

    out = run(x, z)[-tail:]
    ref = run(x[-tail:].clone(), z[-tail:].clone())
    # The tile height follows M, so only the wrapped rows may differ by more than
    # rounding.
    torch.testing.assert_close(out, ref)


@torch.inference_mode()
def test_l2norm_wide_rows_past_int32_offsets():
    """Rows wider than 512 go through the one-row-per-program kernel."""
    _require_free_gib(10)
    D = 1024
    T = INT32_LIMIT // D + TAIL
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.zeros(T, D, device="cuda", dtype=torch.bfloat16)
    x[-TAIL:] = torch.randn(TAIL, D, device="cuda", generator=gen).bfloat16()
    out = l2norm_fwd(x)[-TAIL:]
    ref = l2norm_fwd(x[-TAIL:].clone())
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@torch.inference_mode()
def test_fused_recurrent_dense_batch_past_int32_offsets():
    """Without cu_seqlens the second batch element starts at token T, whose value
    rows pass element 2**31 once T * HV * V does."""
    _require_free_gib(36)
    H, HV, D = 16, 64, 128
    T = INT32_LIMIT // (HV * D) + 64
    gen = torch.Generator(device="cuda").manual_seed(0)

    def unit(*shape):
        t = torch.randn(*shape, device="cuda", generator=gen, dtype=torch.bfloat16)
        return t / t.norm(dim=-1, keepdim=True)

    q, k = unit(2, T, H, D), unit(2, T, H, D)
    v = torch.randn(2, T, HV, D, device="cuda", generator=gen, dtype=torch.bfloat16)
    g = -torch.nn.functional.softplus(
        torch.randn(2, T, HV, device="cuda", generator=gen) - 3
    )
    beta = torch.randn(2, T, HV, device="cuda", generator=gen).sigmoid()
    h0 = torch.randn(2, HV, D, D, device="cuda", generator=gen) * 0.01

    def run(q, k, v, g, beta, h0):
        return fused_recurrent_gated_delta_rule_fwd(
            q, k, v, g, beta, D**-0.5, h0, output_final_state=True
        )

    o, ht = run(q, k, v, g, beta, h0)
    o, ht = o[1], ht[1]
    o_ref, ht_ref = run(
        *(t[1:].contiguous() for t in (q, k, v, g, beta, h0)),
    )
    torch.testing.assert_close(o, o_ref[0], rtol=0, atol=0)
    torch.testing.assert_close(ht, ht_ref[0], rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
