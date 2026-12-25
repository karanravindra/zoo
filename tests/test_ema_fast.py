import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from zoo.training.callbacks import EMA


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        self.b = torch.nn.Parameter(torch.tensor([3.0], dtype=torch.float64))
        self.register_buffer("count", torch.tensor(0))


class FastEMATests(unittest.TestCase):
    def test_opt_in_matches_reference_and_rebuilds_after_replacements(self):
        model = Model()
        trainer = SimpleNamespace(global_step=0)
        ref, fast = EMA(0.9), EMA(0.9, fast=True)
        for ema in (ref, fast):
            ema.on_fit_start(trainer, model)
            ema.on_train_start(trainer, model)

        # Exercise the CUDA branch's list management on CPU without requiring a GPU.
        with patch.object(fast, "_fast_eligible", return_value=True):
            for step in range(1, 6):
                with torch.no_grad():
                    model.a.add_(step)
                    model.b.sub_(step)
                    model.count.add_(1)
                if step == 3:
                    model.a = torch.nn.Parameter(model.a.detach().clone())
                if step == 4:
                    fast.load_state_dict(copy.deepcopy(fast.state_dict()))
                trainer.global_step = step
                for ema in (ref, fast):
                    ema.on_train_batch_end(trainer, model, None, None, 0)
                    ema.on_train_batch_end(trainer, model, None, None, 0)
                self.assertEqual(fast.updates, step)
                for a, b in zip(ref.shadow, fast.shadow):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                    self.assertEqual(a.dtype, b.dtype)

        self.assertEqual(set(fast.state_dict()), {"shadow", "updates"})
        restored = EMA(fast=True)
        restored.load_state_dict(copy.deepcopy(ref.state_dict()))
        restored.load_into(model)
        for actual, expected in zip(list(model.parameters()) + list(model.buffers()), ref.shadow):
            torch.testing.assert_close(actual, expected)

    def test_non_cuda_falls_back(self):
        model = Model()
        trainer = SimpleNamespace(global_step=0)
        ema = EMA(fast=True)
        ema.on_fit_start(trainer, model)
        ema.on_train_start(trainer, model)
        trainer.global_step = 1
        ema.on_train_batch_end(trainer, model, None, None, 0)
        self.assertIsNone(ema._fast_lists)
        self.assertEqual(ema.updates, 1)


if __name__ == "__main__":
    unittest.main()
