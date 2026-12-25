import unittest

import torch

from zoo.nn.mhc import HyperConnection, param_count


def build(iters=30):
    return HyperConnection(8, 3, iters=iters)


class HyperConnectionTest(unittest.TestCase):
    def test_shapes_parameters_and_initial_residual(self):
        hc = build()
        streams = torch.randn(2, 4, hc.streams, hc.dim)
        branch, routing = hc.read(streams)
        post, residual = routing
        self.assertEqual(branch.shape, (2, 4, hc.dim))
        self.assertEqual(hc.write(streams, branch, routing).shape, streams.shape)
        self.assertEqual(param_count(hc.dim, hc.streams), sum(p.numel() for p in hc.parameters()))
        torch.testing.assert_close(branch, streams.mean(dim=-2))
        torch.testing.assert_close(post.mean(-1), torch.ones_like(post[..., 0]))
        self.assertGreater(residual.diagonal(dim1=-2, dim2=-1).min().item(), 0.9)
        torch.testing.assert_close(residual.sum(-1), torch.ones_like(post))
        torch.testing.assert_close(residual.sum(-2), torch.ones_like(post))

    def test_dynamic_routing_and_gradients(self):
        torch.manual_seed(3)
        hc = build(iters=150)
        # Exercise nonconstant, non-symmetric routing rather than only initialization.
        with torch.no_grad():
            hc.weight.normal_(std=0.05)
        streams = torch.randn(2, 4, hc.streams, hc.dim, requires_grad=True)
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
        hc = build()
        with torch.no_grad():
            hc.weight.normal_(std=0.1)
        x = torch.randn(2, 5, hc.streams, hc.dim)
        changed = x.clone()
        changed[:, 3:] += 10
        a, ra = hc.read(x)
        b, rb = hc.read(changed)
        torch.testing.assert_close(a[:, :3], b[:, :3])
        torch.testing.assert_close(hc.write(x, a, ra)[:, :3], hc.write(changed, b, rb)[:, :3])

    def test_duplicated_streams_separate_at_initialization(self):
        hc = build()
        x = torch.randn(2, 4, 1, hc.dim).expand(-1, -1, hc.streams, -1)
        branch, routing = hc.read(x)
        result = hc.write(x, branch, routing)
        self.assertGreater((result[..., 0, :] - result[..., -1, :]).abs().max().item(), 0.001)
        torch.testing.assert_close(routing[0].mean(-1), torch.ones_like(routing[0][..., 0]))

    def test_autocast_keeps_float32_residual_streams(self):
        hc = build()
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
