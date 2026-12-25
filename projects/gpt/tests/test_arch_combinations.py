import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from config import Config
from model import Llama


class ArchitectureCombinations(unittest.TestCase):
    def test_cached_matches_full(self):
        cases = (
            {},
            {"attention": "mla", "rope_dim": 4, "kv_rank": 8},
            {"delta_net_layers": "2", "mhc_streams": 2, "ngram_order": 3, "smear": True},
            {"register_count": 2, "register_every": 2, "ngram_order": 2, "mhc_streams": 2},
            {"value_residual": True, "ngram_order": 2},
            {"value_embeddings": True, "value_residual": True},
        )
        idx = torch.tensor([[1, 2, 0, 3, 4, 5], [0, 4, 5, 6, 0, 7]])
        for options in cases:
            for docs in (False, True):
                with self.subTest(options=options, docs=docs):
                    cfg = Config(vocab_size=16, eot_id=0, dim=16, head_dim=4, n_layers=2,
                                 block_size=8, multiple_of=8, doc_mask=docs,
                                 global_layers="1", window=3, **options)
                    net = Llama(cfg).eval()
                    with torch.no_grad():
                        expected = net(idx)
                        cache = [{} for _ in net.blocks]
                        parts = [net(idx[:, :2], cache), net(idx[:, 2:4], cache),
                                 net(idx[:, 4:5], cache), net(idx[:, 5:], cache)]
                    torch.testing.assert_close(torch.cat(parts, dim=1), expected, atol=2e-5, rtol=2e-5)

    def test_variant_initializers(self):
        cfg = Config(vocab_size=16, dim=16, head_dim=4, n_layers=2, block_size=8,
                     mhc_streams=2, value_embeddings=True)
        net = Llama(cfg)
        self.assertEqual(net.blocks[0].attn_mhc.weight.count_nonzero(), 0)
        for gate in net.value_embeddings.gates.values():
            self.assertEqual(gate.weight.count_nonzero(), 0)

    def test_value_paths_keep_attention_dtype_under_autocast(self):
        cfg = Config(vocab_size=16, dim=16, head_dim=4, n_layers=2, block_size=8,
                     value_residual=True, value_embeddings=True)
        net = Llama(cfg).eval()
        idx = torch.tensor([[1, 2, 3]])
        sdpa = F.scaled_dot_product_attention
        seen = []

        def check(q, k, v, *args, **kwargs):
            seen.append((q.dtype, k.dtype, v.dtype))
            return sdpa(q, k, v, *args, **kwargs)

        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16), patch.object(F, "scaled_dot_product_attention", side_effect=check):
            net(idx)
        self.assertEqual(seen, [(torch.bfloat16,) * 3] * cfg.n_layers)

    def test_llama_initialization_leaves_hyperconnections_alone(self):
        cfg = Config(vocab_size=16, dim=16, head_dim=4, n_layers=2, block_size=8, mhc_streams=3)
        hc = Llama(cfg).blocks[0].attn_mhc
        weight, bias = hc.weight.detach().clone(), hc.bias.detach().clone()
        hc.apply(Llama._init)
        torch.testing.assert_close(hc.weight, weight)
        torch.testing.assert_close(hc.bias, bias)


if __name__ == "__main__":
    unittest.main()
