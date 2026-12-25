"""The MLA layer against a written-out reference."""

import math
import unittest

import torch

from zoo.nn.mla import MLA, rotate
from zoo.nn.norm import normalize
from zoo.nn.rope import rope_tables


def check_mla_reference_and_gradients(norm, gate):
    torch.manual_seed(4)
    eps = 1e-5
    attn = MLA(16, 2, 5, 4, eps=eps, qk_norm=norm, attn_gate=gate).double()
    x = torch.randn(2, 4, 16, dtype=torch.double, requires_grad=True)
    cos, sin = rope_tables(4, 4, 10000)
    mask = torch.ones(4, 4, dtype=torch.bool).tril()
    actual = attn(x, cos, sin, mask=mask)
    q = attn.wq(x).reshape(2, 4, 2, 8).transpose(1, 2)
    latent, kr = attn.wkv(x).split((5, 4), -1)
    up = attn.wup(latent).reshape(2, 4, 2, 12).transpose(1, 2)
    kc, v = up.split((4, 8), -1)
    q = torch.cat((q[..., :4], rotate(q[..., 4:], cos, sin)), -1)
    k = torch.cat((kc, rotate(kr[:, None], cos, sin).expand(-1, 2, -1, -1)), -1)
    if norm:
        q, k = normalize(q, eps), normalize(k, eps)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(8)
    y = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v
    if gate:
        y = y * attn.gate(x).sigmoid().transpose(1, 2).unsqueeze(-1)
    expected = attn.wo(y.transpose(1, 2).reshape(2, 4, 16))
    torch.testing.assert_close(actual, expected)
    params = (x, *attn.parameters())
    grad = torch.autograd.grad(actual.square().sum(), params, retain_graph=True)
    ref_grad = torch.autograd.grad(expected.square().sum(), params)
    for a, b in zip(grad, ref_grad):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-5)


class MLALayerTest(unittest.TestCase):
    def test_reference_and_gradients(self):
        for norm in (False, True):
            for gate in (False, True):
                with self.subTest(norm=norm, gate=gate):
                    check_mla_reference_and_gradients(norm, gate)


if __name__ == "__main__":
    unittest.main()
