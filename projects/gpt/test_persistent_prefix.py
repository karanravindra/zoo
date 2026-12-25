import unittest

import torch

from attention_mask import build_masks
from config import Config
from model import Llama


def config(**kwargs):
    args = dict(vocab_size=32, eot_id=0, dim=16, head_dim=8, n_layers=2,
                block_size=12, global_layers="1", window=2, register_count=2,
                persistent_prefix=True, multiple_of=8, rope_dim=4, kv_rank=8)
    args.update(kwargs)
    return Config(**args)


class PersistentPrefixTests(unittest.TestCase):
    def test_validation(self):
        self.assertFalse(Config().persistent_prefix)
        for args in (dict(register_count=0), dict(register_every=2)):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "prefix-only"):
                config(**args)

    def test_masks_and_fast_path(self):
        idx = torch.tensor([[-1, -1, 1, 2, 3, 4, 0, 5, 6, 7],
                            [-1, -1, 0, 1, 2, 3, 4, 5, 6, 7]])
        for docs in (False, True):
            m = Llama(config(doc_mask=docs))
            mask = m.causal_mask(idx, 2, docs, 2)
            for b in range(2):
                for q in range(idx.shape[1]):
                    for k in range(idx.shape[1]):
                        doc = (idx[b] == 0).cumsum(0)
                        same = doc[q] == doc[k]
                        expected = k <= q and (q - k < 2 or (k < 2 and same)) and (not docs or same)
                        self.assertEqual(mask[b, 0, q, k].item(), bool(expected))
            if docs:
                global_mask, fast = build_masks(idx, 0, 2, prefix=2)
                torch.testing.assert_close(fast, mask)
                torch.testing.assert_close(global_mask, m.causal_mask(idx, docs=True))
            # The legacy local window still excludes an old prefix.
            self.assertFalse(m.causal_mask(idx, 2, docs)[0, 0, 4, 0])

    def test_forward_backward_cache_and_compile(self):
        idx = torch.tensor([[1, 2, 3, 4, 5, 0, 6, 7],
                            [1, 2, 0, 3, 4, 5, 6, 7]])
        for attention in ("mha", "mla"):
            for docs in (False, True):
                with self.subTest(attention=attention, docs=docs):
                    torch.manual_seed(1)
                    model = Llama(config(attention=attention, attn_gate=True, doc_mask=docs))
                    out = model(idx)
                    out.square().mean().backward()
                    self.assertTrue(torch.isfinite(model.registers.weight.grad).all())
                    self.assertGreater(model.registers.weight.grad.abs().sum().item(), 0)
                    cache = [{} for _ in model.blocks]
                    cached = [model(idx[:, :3], cache)]
                    for i in range(3, idx.shape[1]):
                        cached.append(model(idx[:, i:i + 1], cache))
                    torch.testing.assert_close(torch.cat(cached, 1), out, atol=2e-6, rtol=2e-5)
                    compiled = torch.compile(model, backend="eager", fullgraph=True)
                    torch.testing.assert_close(compiled(idx), out)

    def test_document_and_causal_isolation(self):
        model = Llama(config(doc_mask=True, attention="mla", attn_gate=True))
        a = torch.tensor([[1, 2, 3, 4, 0, 5, 6, 7]])
        b = torch.tensor([[8, 9, 10, 11, 0, 5, 6, 12]])
        out_a, out_b = model(a), model(b)
        torch.testing.assert_close(out_a[:, 4:7], out_b[:, 4:7])


if __name__ == "__main__":
    unittest.main()
