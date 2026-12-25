import unittest
from types import SimpleNamespace

import torch

from ngram import NgramEmbedding, param_count


def cfg(order=4, smear=True, doc_mask=True):
    return SimpleNamespace(ngram_order=order, ngram_buckets=127, dim=8, smear=smear, doc_mask=doc_mask, eot_id=0)


class NgramTests(unittest.TestCase):
    def test_count_and_disabled(self):
        for order in (0, 2, 3, 4):
            for smear in (False, True):
                c = cfg(order, smear)
                net = NgramEmbedding(c)
                self.assertEqual(param_count(c), sum(p.numel() for p in net.parameters()))
                if not order and not smear:
                    x = torch.randn(2, 3, c.dim)
                    self.assertIs(net(x, torch.ones(2, 3, dtype=torch.long)), x)

    def test_cached_matches_full(self):
        ids = torch.tensor([[1, 2, 0, 3, 4, 5, 0, 6], [0, 7, 8, 9, 0, 0, 2, 3]])
        x = torch.randn(2, 8, 8)
        for order in (0, 2, 3, 4):
            for smear in (False, True):
                for mask in (False, True):
                    net = NgramEmbedding(cfg(order, smear, mask))
                    full = net(x, ids)
                    cache = {}
                    pieces = [net(x[:, :2], ids[:, :2], cache)]
                    for a, b in ((2, 3), (3, 6), (6, 7), (7, 8)):
                        pieces.append(net(x[:, a:b], ids[:, a:b], cache))
                    torch.testing.assert_close(torch.cat(pieces, dim=1), full)

    def test_causality_and_document_reset(self):
        torch.manual_seed(10)
        net = NgramEmbedding(cfg())
        ids = torch.tensor([[1, 2, 0, 3, 4, 5]])
        x = torch.randn(1, 6, 8)
        full = net(x, ids)
        changed_ids = ids.clone()
        changed_ids[:, :2] = torch.tensor([6, 7])
        changed_x = x.clone()
        changed_x[:, :2] = torch.randn(1, 2, 8)
        torch.testing.assert_close(net(changed_x, changed_ids)[:, 2:], full[:, 2:])
        changed_ids = ids.clone()
        changed_ids[:, 4:] = 8
        changed_x = x.clone()
        changed_x[:, 4:] = torch.randn(1, 2, 8)
        torch.testing.assert_close(net(changed_x, changed_ids)[:, :4], full[:, :4])
        torch.testing.assert_close(full[:, :1], x[:, :1])

    def test_gradients(self):
        net = NgramEmbedding(cfg(doc_mask=False))
        x = torch.randn(2, 6, 8, requires_grad=True)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6], [2, 3, 4, 5, 6, 7]])
        net(x, ids).square().sum().backward()
        self.assertGreater(x.grad.abs().sum().item(), 0)
        for p in net.parameters():
            self.assertIsNotNone(p.grad)
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_initialization_and_dynamic_doc_mask(self):
        torch.manual_seed(4)
        c = cfg(doc_mask=False)
        net = NgramEmbedding(c)
        for table in net.tables:
            self.assertLess(abs(table.weight.mean().item()), 0.003)
            self.assertAlmostEqual(table.weight.std().item(), 0.02, delta=0.003)
        ids = torch.tensor([[1, 2, 0, 3, 4]])
        x = torch.randn(1, 5, 8)
        changed = x.clone()
        changed[:, :2] += 10
        self.assertFalse(torch.allclose(net(x, ids)[:, 2], net(changed, ids)[:, 2]))
        c.doc_mask = True
        torch.testing.assert_close(net(x, ids)[:, 2:], net(changed, ids)[:, 2:])
        c.doc_mask = False
        self.assertFalse(torch.allclose(net(x, ids)[:, 2], net(changed, ids)[:, 2]))


if __name__ == "__main__":
    unittest.main()
