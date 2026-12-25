"""MLA and MHA inside gpt's Llama: the KV cache across document boundaries, and the dtypes under autocast."""

import unittest

import torch

from config import Config
from model import Llama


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
