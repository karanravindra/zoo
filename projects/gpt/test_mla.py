"""Small CPU checks for MLA, including document boundaries in the cache."""

import math
import unittest
from types import SimpleNamespace

import torch

from config import Config
from mla import MLA, normalize, rotate
from model import Llama, rope_tables


def check_mla_reference_and_gradients(norm, gate):
    torch.manual_seed(4)
    cfg = SimpleNamespace(dim=16, n_heads=2, kv_rank=5, rope_dim=4, norm_eps=1e-5, qk_norm=norm, attn_gate=gate)
    attn = MLA(cfg).double()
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
        q, k = normalize(q, cfg.norm_eps), normalize(k, cfg.norm_eps)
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


def check_incremental_cache_eot(attention, docs, local):
    torch.manual_seed(2)
    cfg = Config(dim=16, head_dim=8, n_layers=2, block_size=8, vocab_size=32, eot_id=3,
                 doc_mask=docs, global_layers="1" if local else "", window=3)
    cfg.attention, cfg.kv_rank, cfg.rope_dim = attention, 5, 4
    cfg.qk_norm, cfg.attn_gate = True, True
    net = Llama(cfg).eval()
    idx = torch.tensor([[1, 3, 4, 5, 3, 7], [3, 4, 5, 3, 8, 9]])
    with torch.no_grad():
        expected = net(idx)
        cache = [{}, {}]
        pieces = [net(idx[:, :2], cache)]
        pieces.extend(net(idx[:, i:i + 1], cache) for i in range(2, idx.size(1)))
        torch.testing.assert_close(torch.cat(pieces, 1), expected, atol=2e-6, rtol=2e-5)
    if attention == "mla":
        assert cache[0]["latent"].shape == (2, 6, 5)
        assert cache[0]["kr"].shape == (2, 1, 6, 4)
        assert "k" not in cache[0] and "v" not in cache[0]


class MLATest(unittest.TestCase):
    def test_reference_and_gradients(self):
        for norm in (False, True):
            for gate in (False, True):
                with self.subTest(norm=norm, gate=gate):
                    check_mla_reference_and_gradients(norm, gate)

    def test_cache(self):
        for attention in ("mha", "mla"):
            for docs in (False, True):
                for local in (False, True):
                    with self.subTest(attention=attention, docs=docs, local=local):
                        check_incremental_cache_eot(attention, docs, local)

    def test_autocast_qkv(self):
        from unittest.mock import patch
        import torch.nn.functional as F

        for attention in ("mha", "mla"):
            cfg = Config(dim=16, head_dim=8, n_layers=2, block_size=8, vocab_size=32)
            cfg.attention, cfg.kv_rank, cfg.rope_dim = attention, 5, 4
            cfg.qk_norm, cfg.attn_gate = True, True
            net = Llama(cfg).eval()
            idx = torch.tensor([[1, 2, 3, 4]])
            original = F.scaled_dot_product_attention
            seen = []

            def check(q, k, v, *args, **kwargs):
                seen.append((q.dtype, k.dtype, v.dtype))
                self.assertEqual(q.dtype, torch.bfloat16)
                self.assertEqual(q.dtype, k.dtype)
                self.assertEqual(k.dtype, v.dtype)
                return original(q, k, v, *args, **kwargs)

            with self.subTest(attention=attention), torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                with patch.object(F, "scaled_dot_product_attention", side_effect=check):
                    full = net(idx)
                    cache = [{}, {}]
                    parts = [net(idx[:, :2], cache), net(idx[:, 2:3], cache), net(idx[:, 3:], cache)]
                self.assertTrue(seen)
                self.assertEqual(full.shape, (1, 4, 16))
                torch.testing.assert_close(torch.cat(parts, 1), full, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
