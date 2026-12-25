import unittest
from types import SimpleNamespace

import torch

from registers import Registers, expanded_length
from attention_mask import build_masks


def cfg(count=2, every=2):
    return SimpleNamespace(register_count=count, register_every=every, dim=4, eot_id=0, doc_mask=True)


class RegistersTest(unittest.TestCase):
    def test_layout_and_gradients(self):
        c = cfg()
        m = Registers(c)
        x = torch.randn(2, 5, 4, requires_grad=True)
        idx = torch.tensor([[1, 2, 0, 3, 4], [0, 1, 2, 3, 4]])
        y, ids, readout = m(x, idx)
        self.assertEqual(y.shape, (2, expanded_length(c, 5), 4))
        self.assertEqual(readout.tolist(), [2, 5, 6, 9, 10])
        self.assertEqual(ids[0].tolist(), [-1, -1, 1, 2, -1, -1, 0, 3, -1, -1, 4])
        y.sum().backward()
        self.assertTrue(torch.equal(m.weight.grad, torch.full_like(m.weight, 6)))
        self.assertTrue(torch.equal(x.grad, torch.ones_like(x)))

    def test_cache_chunk_parity(self):
        for count, every in [(0, 0), (2, 0), (2, 2), (1, 3)]:
            with self.subTest(count=count, every=every):
                c = cfg(count, every)
                m = Registers(c)
                x = torch.randn(2, 7, 4)
                idx = torch.tensor([[1, 0, 2, 3, 0, 4, 5], [0, 1, 2, 0, 3, 4, 5]])
                full, full_ids, reads = m(x, idx)
                cache, chunks, ids, all_reads = {}, [], [], []
                offset = 0
                for lo, hi in [(0, 1), (1, 4), (4, 5), (5, 7)]:
                    y, token_ids, r = m(x[:, lo:hi], idx[:, lo:hi], cache)
                    chunks.append(y)
                    ids.append(token_ids)
                    all_reads.append(r + offset)
                    offset += y.shape[1]
                torch.testing.assert_close(torch.cat(chunks, 1), full)
                self.assertTrue(torch.equal(torch.cat(ids, 1), full_ids))
                self.assertTrue(torch.equal(torch.cat(all_reads), reads))
                self.assertEqual(cache["register_text_count"], 7)

    def test_document_boundaries(self):
        m = Registers(cfg(2, 1))
        idx = torch.tensor([[1, 0, 2]])
        _, ids, _ = m(torch.randn(1, 3, 4), idx)
        doc = (ids == 0).cumsum(1)
        self.assertEqual(doc.tolist(), [[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]])
        mask, _ = build_masks(ids, 0, None)
        self.assertFalse(mask[0, 0, -1, 0].item())
        self.assertTrue(mask[0, 0, -1, 5].item())

    def test_prefix_and_disabled(self):
        x, idx = torch.randn(1, 3, 4), torch.tensor([[1, 2, 3]])
        for count in (0, 2):
            c = cfg(count, 0)
            y, ids, read = Registers(c)(x, idx)
            self.assertEqual(y.shape[1], 3 + count)
            self.assertEqual(read.tolist(), list(range(count, count + 3)))
            self.assertTrue(torch.equal(ids[:, count:], idx))

    def test_empty_cached_chunk_does_not_repeat_prefix(self):
        m = Registers(cfg())
        cache = {}
        x = torch.randn(1, 1, 4)
        idx = torch.tensor([[1]])
        prefix, _, _ = m(x[:, :0], idx[:, :0], cache)
        rest, _, read = m(x, idx, cache)
        full, _, full_read = m(x, idx)
        torch.testing.assert_close(torch.cat([prefix, rest], 1), full)
        self.assertTrue(torch.equal(read + prefix.shape[1], full_read))

    def test_compile_fullgraph(self):
        m = Registers(cfg(2, 3))
        compiled = torch.compile(m, backend="eager", fullgraph=True)
        x = torch.randn(2, 11, 4)
        idx = torch.randint(0, 5, (2, 11))
        for actual, expected in zip(compiled(x, idx), m(x, idx)):
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
