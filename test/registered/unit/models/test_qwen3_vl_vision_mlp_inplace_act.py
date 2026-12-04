"""Qwen3-VL vision MLP activates FC1's output in place on CUDA inference."""

import unittest

import torch
import torch.nn as nn
from transformers.activations import ACT2FN

from sglang.srt.models.qwen3_vl import Qwen3_VisionMLP, _inplace_vision_act
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")

_ACTS = ("gelu", "gelu_pytorch_tanh", "silu")


class _TupleLinear(nn.Linear):
    """nn.Linear returning ``(output, bias)`` like SGLang's parallel linears."""

    def forward(self, x):
        return super().forward(x), None


def _mlp(hidden_act, in_features, hidden_features, dtype, device="cuda"):
    mlp = Qwen3_VisionMLP.__new__(Qwen3_VisionMLP)
    nn.Module.__init__(mlp)
    mlp.linear_fc1 = _TupleLinear(in_features, hidden_features).to(device, dtype)
    mlp.linear_fc2 = _TupleLinear(hidden_features, in_features).to(device, dtype)
    mlp.act = ACT2FN[hidden_act]
    mlp._inplace_act = _inplace_vision_act(hidden_act)
    return mlp


def _reference(mlp, x):
    # The pre-change forward: x_fc1 stays live while the activation output and
    # FC2's output are allocated.
    x_fc1, _ = mlp.linear_fc1(x)
    mlp_output, _ = mlp.linear_fc2(mlp.act(x_fc1))
    return mlp_output


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestQwen3VisionMLPInplaceAct(CustomTestCase):
    def test_matches_act2fn_bitwise_and_keeps_input(self):
        torch.manual_seed(0)
        for act in _ACTS:
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                with self.subTest(act=act, dtype=dtype):
                    mlp = _mlp(act, 1152, 4304, dtype)
                    self.assertIsNotNone(mlp._inplace_act)
                    x = torch.randn(1000, 1152, device="cuda", dtype=dtype)
                    x_copy = x.clone()
                    h = mlp.linear_fc1(x)[0]
                    self.assertTrue(
                        torch.equal(mlp._inplace_act(h.clone()), mlp.act(h))
                    )
                    with torch.inference_mode():
                        out = mlp(x)
                        ref = _reference(mlp, x)
                    self.assertTrue(torch.equal(out, ref))
                    self.assertTrue(torch.equal(x, x_copy))

    def test_inplace_path_drops_second_fc1_sized_buffer(self):
        n, d, h = 16384, 1152, 4304
        mlp = _mlp("gelu_pytorch_tanh", d, h, torch.bfloat16)
        x = torch.randn(n, d, device="cuda", dtype=torch.bfloat16)
        fc1_bytes = n * h * 2

        def peak(fn):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            with torch.inference_mode():
                out = fn(x)
            torch.cuda.synchronize()
            del out
            return torch.cuda.max_memory_allocated() - base

        peak(mlp)  # warm up cuBLAS workspace
        new_peak = peak(mlp)
        old_peak = peak(lambda t: _reference(mlp, t))
        # Old path keeps FC1 output, GELU output and FC2 output live together.
        self.assertGreaterEqual(old_peak - new_peak, fc1_bytes)
        self.assertLess(new_peak, fc1_bytes + n * d * 2 * 2)

    def test_grad_enabled_falls_back_out_of_place(self):
        mlp = _mlp("gelu_pytorch_tanh", 64, 256, torch.float32)
        x = torch.randn(8, 64, device="cuda", requires_grad=True)
        out = mlp(x)
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.equal(out.detach(), _reference(mlp, x).detach()))

    def test_unknown_activation_uses_act2fn(self):
        self.assertIsNone(_inplace_vision_act("gelu_new"))
        self.assertIsNone(_inplace_vision_act("quick_gelu"))
        mlp = _mlp("gelu_new", 64, 256, torch.bfloat16)
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            self.assertTrue(torch.equal(mlp(x), _reference(mlp, x)))

    def test_cuda_graph_replay_after_input_change(self):
        mlp = _mlp("gelu_pytorch_tanh", 1152, 4304, torch.bfloat16)
        static_x = torch.randn(512, 1152, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                mlp(static_x)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = mlp(static_x)
            for _ in range(3):
                static_x.copy_(torch.randn_like(static_x))
                x_copy = static_x.clone()
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(static_out, _reference(mlp, static_x)))
                self.assertTrue(torch.equal(static_x, x_copy))


if __name__ == "__main__":
    unittest.main()
