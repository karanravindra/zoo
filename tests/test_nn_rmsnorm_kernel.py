import unittest

import pytest
import torch

from zoo.nn.norm import RMSNorm

pytest.importorskip("triton")
from zoo.kernels.rmsnorm import enable_training_norms  # noqa: E402


class TrainingNormTest(unittest.TestCase):
    def check_parity(self, device, shape, compile=False):
        torch.manual_seed(42)
        eager = RMSNorm(shape[-1], 1e-5).to(device)
        fused = RMSNorm(shape[-1], 1e-5).to(device)
        with torch.no_grad():
            eager.weight.copy_(torch.randn_like(eager.weight))
            fused.weight.copy_(eager.weight)
        keys = list(fused.state_dict())
        enable_training_norms(fused)
        enable_training_norms(fused)
        self.assertEqual(keys, list(fused.state_dict()))
        run = torch.compile(fused, fullgraph=True) if compile else fused
        x = torch.randn(shape, device=device, requires_grad=True)
        x2 = x.detach().clone().requires_grad_()
        y = eager(x)
        y2 = run(x2)
        grad = torch.randn_like(y)
        y.backward(grad)
        y2.backward(grad)
        torch.testing.assert_close(y2, y, rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(x2.grad, x.grad, rtol=3e-5, atol=3e-6)
        torch.testing.assert_close(fused.weight.grad, eager.weight.grad, rtol=3e-5, atol=3e-6)

    def test_cpu_fallback(self):
        self.check_parity("cpu", (2, 3, 48))
        norm = RMSNorm(8, 1e-5)
        enable_training_norms(norm)
        x = torch.randn(3, 8, dtype=torch.float64)
        torch.testing.assert_close(norm(x), RMSNorm.forward(norm, x))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda(self):
        for shape in [(2, 3, 48), (19, 127), (2, 4, 640)]:
            with self.subTest(shape=shape):
                self.check_parity("cuda", shape)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_compile(self):
        self.check_parity("cuda", (2, 3, 48), compile=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_fallback(self):
        norm = RMSNorm(8, 1e-5).cuda()
        enable_training_norms(norm)
        for x in (torch.randn(4, 16, device="cuda")[:, ::2],
                  torch.randn(4, 8, device="cuda", dtype=torch.bfloat16)):
            torch.testing.assert_close(norm(x), RMSNorm.forward(norm, x))


if __name__ == "__main__":
    unittest.main()
