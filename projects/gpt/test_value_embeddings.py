import unittest
from types import SimpleNamespace

import torch

from value_embeddings import ValueEmbeddings, param_count


def config(**kwargs):
    fields = dict(value_embeddings=True, n_layers=4, vocab_size=13, dim=16, head_dim=4, n_heads=4)
    fields.update(kwargs)
    return SimpleNamespace(**fields)


class ValueEmbeddingsTest(unittest.TestCase):
    def test_selection_shapes_and_count(self):
        for n_layers in (1, 2, 3, 4, 5):
            cfg = config(n_layers=n_layers)
            module = ValueEmbeddings(cfg)
            self.assertEqual(param_count(cfg), sum(p.numel() for p in module.parameters()))
            idx = torch.tensor([[1, 2, 3], [4, 5, 6]])
            x = torch.randn(2, 3, cfg.dim)
            for layer in range(n_layers):
                result = module(idx, x, layer)
                if (n_layers - 1 - layer) % 2:
                    self.assertIsNone(result)
                else:
                    self.assertEqual(result.shape, (2, cfg.n_heads, 3, cfg.head_dim))
                    expected = module.embeddings[str(layer)](idx).view(2, 3, cfg.n_heads, cfg.head_dim).transpose(1, 2)
                    torch.testing.assert_close(result, expected)

    def test_disabled(self):
        cfg = config(value_embeddings=False)
        module = ValueEmbeddings(cfg)
        self.assertEqual(param_count(cfg), 0)
        self.assertEqual(sum(p.numel() for p in module.parameters()), 0)
        self.assertIsNone(module(torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1, cfg.dim), 3))

    def test_autocast_and_gradients(self):
        cfg = config()
        module = ValueEmbeddings(cfg)
        idx = torch.tensor([[1, 2, 1]])
        x = torch.randn(1, 3, cfg.dim, requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            result = module(idx, x, 3)
            self.assertEqual(result.dtype, torch.bfloat16)
            loss = result.float().square().sum()
        loss.backward()
        self.assertGreater(module.embeddings["3"].weight.grad.abs().sum().item(), 0)
        self.assertGreater(module.gates["3"].weight.grad.abs().sum().item(), 0)
        self.assertIsNotNone(x.grad)
        self.assertIsNone(module.embeddings["1"].weight.grad)

    def test_gate_depends_on_input_per_head(self):
        cfg = config()
        module = ValueEmbeddings(cfg)
        with torch.no_grad():
            module.embeddings["3"].weight.fill_(1)
            module.gates["3"].weight.zero_()
            module.gates["3"].weight[0, 0] = 1
        idx = torch.tensor([[1, 1]])
        x = torch.zeros(1, 2, cfg.dim)
        x[0, 1, 0] = 2
        result = module(idx, x, 3)
        self.assertGreater(result[0, 0, 1, 0], result[0, 0, 0, 0])
        torch.testing.assert_close(result[0, 1, 0], result[0, 1, 1])


if __name__ == "__main__":
    unittest.main()
