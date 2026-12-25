import unittest

import torch

from zoo.nn.value_embeddings import ValueEmbeddings, param_count


DIM, HEADS, HEAD_DIM, VOCAB = 16, 4, 4, 13


def build(n_layers=4):
    return ValueEmbeddings(DIM, n_layers, HEADS, VOCAB)


class ValueEmbeddingsTest(unittest.TestCase):
    def test_selection_shapes_and_count(self):
        for n_layers in (1, 2, 3, 4, 5):
            module = build(n_layers)
            self.assertEqual(param_count(DIM, n_layers, HEADS, VOCAB), sum(p.numel() for p in module.parameters()))
            idx = torch.tensor([[1, 2, 3], [4, 5, 6]])
            x = torch.randn(2, 3, DIM)
            for layer in range(n_layers):
                result = module(idx, x, layer)
                if (n_layers - 1 - layer) % 2:
                    self.assertIsNone(result)
                else:
                    self.assertEqual(result.shape, (2, HEADS, 3, HEAD_DIM))
                    expected = module.embeddings[str(layer)](idx).view(2, 3, HEADS, HEAD_DIM).transpose(1, 2)
                    torch.testing.assert_close(result, expected)

    def test_autocast_and_gradients(self):
        module = build()
        idx = torch.tensor([[1, 2, 1]])
        x = torch.randn(1, 3, DIM, requires_grad=True)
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
        module = build()
        with torch.no_grad():
            module.embeddings["3"].weight.fill_(1)
            module.gates["3"].weight.zero_()
            module.gates["3"].weight[0, 0] = 1
        idx = torch.tensor([[1, 1]])
        x = torch.zeros(1, 2, DIM)
        x[0, 1, 0] = 2
        result = module(idx, x, 3)
        self.assertGreater(result[0, 0, 1, 0], result[0, 0, 0, 0])
        torch.testing.assert_close(result[0, 1, 0], result[0, 1, 1])


if __name__ == "__main__":
    unittest.main()
