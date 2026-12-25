"""`zoo.kernels.mps.attention` against SDPA on the CPU in fp32: outputs and the gradients of q, k and v."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from zoo.kernels.mps import APPLE_SILICON, sdpa


@unittest.skipUnless(torch.backends.mps.is_available() and APPLE_SILICON, "requires Apple Silicon")
class MetalAttentionTests(unittest.TestCase):
    def check_attention(self, n, m, dtype):
        # Packed projections leave holes in the strides and nonzero storage offsets.
        if n == m:
            q, k, v = torch.randn(2, n, 3, 2, 64, device="mps", dtype=dtype).permute(2, 0, 3, 1, 4)
        else:
            q = torch.randn(2, n, 2, 64, device="mps", dtype=dtype).transpose(1, 2)
            k, v = torch.randn(2, m, 2, 2, 64, device="mps", dtype=dtype).permute(2, 0, 3, 1, 4)
            # The rotated side of cross-attention is contiguous.
            if n < m:
                k = k.contiguous()
            else:
                q = q.contiguous()
        inputs = [t.requires_grad_() for t in (q, k, v)]
        reference = [t.detach().float().cpu().requires_grad_() for t in inputs]
        grad = torch.randn_like(q)
        with patch.object(F, "scaled_dot_product_attention", side_effect=AssertionError("unexpected fallback")):
            output = sdpa.attention(*inputs)
            actual = (output, *torch.autograd.grad(output, inputs, grad))
        target = F.scaled_dot_product_attention(*reference)
        expected = (target, *torch.autograd.grad(target, reference, grad.cpu().float()))
        for result, want in zip(actual, expected):
            self.assertEqual(result.dtype, dtype)
            torch.testing.assert_close(result.cpu().float(), want, atol=3e-6, rtol=max(1e-5, torch.finfo(dtype).eps))

    def test_forward_and_backward(self):
        torch.manual_seed(19)
        for n, m, dtype in (
            (128, 128, torch.bfloat16), (128, 256, torch.bfloat16), (256, 128, torch.bfloat16),
            (256, 256, torch.bfloat16), (384, 384, torch.float32), (72, 64, torch.float16),
        ):
            with self.subTest(n=n, m=m, dtype=dtype):
                self.check_attention(n, m, dtype)

    def test_registers_fall_back(self):
        q = torch.randn(1, 2, 132, 64, device="mps")
        kv = torch.randn(1, 2, 128, 64, device="mps")
        with patch.object(sdpa, "_shader", side_effect=AssertionError("incomplete query tile")):
            torch.testing.assert_close(sdpa.attention(q, kv, kv), F.scaled_dot_product_attention(q, kv, kv))
