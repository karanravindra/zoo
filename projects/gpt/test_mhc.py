import unittest
from types import SimpleNamespace

import torch

from mhc import HyperConnection, param_count
from model import Llama


def config(**kwargs):
    return SimpleNamespace(**(dict(mhc_streams=3, mhc_iters=30, dim=8, norm_eps=1e-5) | kwargs))


class HyperConnectionTest(unittest.TestCase):
    def test_shapes_parameters_and_initial_residual(self):
        cfg = config()
        hc = HyperConnection(cfg)
        streams = torch.randn(2, 4, cfg.mhc_streams, cfg.dim)
        branch, routing = hc.read(streams)
        post, residual = routing
        self.assertEqual(branch.shape, (2, 4, cfg.dim))
        self.assertEqual(hc.write(streams, branch, routing).shape, streams.shape)
        self.assertEqual(param_count(cfg), sum(p.numel() for p in hc.parameters()))
        torch.testing.assert_close(branch, streams.mean(dim=-2))
        torch.testing.assert_close(post.mean(-1), torch.ones_like(post[..., 0]))
        self.assertGreater(residual.diagonal(dim1=-2, dim2=-1).min().item(), 0.9)
        torch.testing.assert_close(residual.sum(-1), torch.ones_like(post))
        torch.testing.assert_close(residual.sum(-2), torch.ones_like(post))

    def test_dynamic_routing_and_gradients(self):
        torch.manual_seed(3)
        cfg = config(mhc_iters=150)
        hc = HyperConnection(cfg)
        # Exercise nonconstant, non-symmetric routing rather than only initialization.
        with torch.no_grad():
            hc.weight.normal_(std=0.05)
        streams = torch.randn(2, 4, cfg.mhc_streams, cfg.dim, requires_grad=True)
        branch, routing = hc.read(streams)
        post, residual = routing
        torch.testing.assert_close(residual.sum(-1), torch.ones_like(post), atol=2e-4, rtol=0)
        torch.testing.assert_close(residual.sum(-2), torch.ones_like(post), atol=2e-4, rtol=0)
        self.assertFalse(torch.allclose(post[:, 0], post[:, 1]))
        hc.write(streams, branch.square(), routing).square().mean().backward()
        for grad in (streams.grad, hc.weight.grad, hc.bias.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)

    def test_future_tokens_do_not_affect_past(self):
        torch.manual_seed(4)
        cfg = config()
        hc = HyperConnection(cfg)
        with torch.no_grad():
            hc.weight.normal_(std=0.1)
        x = torch.randn(2, 5, cfg.mhc_streams, cfg.dim)
        changed = x.clone()
        changed[:, 3:] += 10
        a, ra = hc.read(x)
        b, rb = hc.read(changed)
        torch.testing.assert_close(a[:, :3], b[:, :3])
        torch.testing.assert_close(hc.write(x, a, ra)[:, :3], hc.write(changed, b, rb)[:, :3])

    def test_duplicated_streams_separate_after_llama_initialization(self):
        hc = HyperConnection(config())
        weight, bias = hc.weight.detach().clone(), hc.bias.detach().clone()
        hc.apply(Llama._init)
        torch.testing.assert_close(hc.weight, weight)
        torch.testing.assert_close(hc.bias, bias)
        x = torch.randn(2, 4, 1, hc.dim).expand(-1, -1, hc.streams, -1)
        branch, routing = hc.read(x)
        result = hc.write(x, branch, routing)
        self.assertGreater((result[..., 0, :] - result[..., -1, :]).abs().max().item(), 0.001)
        torch.testing.assert_close(routing[0].mean(-1), torch.ones_like(routing[0][..., 0]))

    def test_autocast_keeps_float32_residual_streams(self):
        hc = HyperConnection(config())
        x = torch.randn(2, 4, hc.streams, hc.dim)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            branch, routing = hc.read(x)
            result = hc.write(x, branch.to(torch.bfloat16), routing)
        self.assertEqual(routing[1].dtype, torch.float32)
        self.assertEqual(result.dtype, torch.float32)
        with torch.autocast("cpu", enabled=False):
            expected = routing[1] @ x + routing[0].unsqueeze(-1) * branch.to(torch.bfloat16).float().unsqueeze(-2)
        torch.testing.assert_close(result, expected)


if __name__ == "__main__":
    unittest.main()
