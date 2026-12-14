import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from zoo.data.text import Shards, TokenDataset, write_token_corpus
from zoo.training.callbacks import ThroughputMonitor
from zoo.training.config import RunConfig
from zoo.training.schedule import make_scheduler
from zoo.training.trainer import channels_last_, make_trainer


class ShardTests(unittest.TestCase):
    def test_interrupted_and_successful_rewrites_preserve_reader_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            split = write_token_corpus([[1, 0], [2, 0]], tmp, "train", 4, shard_tokens=2)
            old = Shards(split)
            dataset = TokenDataset(tmp, "train", block_size=1)
            np.testing.assert_array_equal(dataset.delimiters(0), [1, 3])

            def fail():
                yield [0, 3]
                raise RuntimeError("interrupted")

            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                write_token_corpus(fail(), tmp, "train", 4, shard_tokens=2)
            np.testing.assert_array_equal(Shards(split)[:], [1, 0, 2, 0])

            write_token_corpus([[0, 3]], tmp, "train", 4, shard_tokens=2)
            np.testing.assert_array_equal(Shards(split)[:], [0, 3])
            np.testing.assert_array_equal(pickle.loads(pickle.dumps(old))[:], [1, 0, 2, 0])
            np.testing.assert_array_equal(TokenDataset(tmp, "train", 1).delimiters(0), [0])
            self.assertEqual(len(list((Path(split) / ".builds").iterdir())), 2)


class TrainingTests(unittest.TestCase):
    def test_throughput_uses_optimizer_steps_including_after_resume(self):
        monitor = ThroughputMonitor(every=2)
        monitor.tp = Mock()
        trainer = SimpleNamespace(global_step=8)
        module = Mock()
        monitor.on_train_start(trainer, module)
        for step in (8, 8, 9, 9, 10, 10, 10, 11, 12):
            trainer.global_step = step
            monitor.on_train_batch_end(trainer, module, None, None, 0)
        monitor.tp.restart.assert_called_once_with(8)
        self.assertEqual([call.args[0] for call in monitor.tp.tick.call_args_list], [10, 12])

    def test_decay_floor_is_used_on_the_final_optimizer_update(self):
        for shape in ("linear", "cosine"):
            with self.subTest(shape=shape):
                parameter = torch.nn.Parameter(torch.tensor(0.0))
                optimizer = torch.optim.SGD([parameter], lr=1)
                scheduler = make_scheduler(optimizer, RunConfig(lr_schedule=shape, warmup=2, min_lr_ratio=0.1), 10)["scheduler"]
                used = []
                for _ in range(10):
                    used.append(optimizer.param_groups[0]["lr"])
                    optimizer.step()
                    scheduler.step()
                self.assertEqual(used[:3], [0.5, 1.0, 1.0])
                self.assertGreater(used[-2], 0.1)
                self.assertAlmostEqual(used[-1], 0.1)


class PerformanceSettingsTests(unittest.TestCase):
    def _restore_globals(self):
        matmul, benchmark = torch.get_float32_matmul_precision(), torch.backends.cudnn.benchmark
        deterministic, warn_only = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()

        def restore():
            torch.set_float32_matmul_precision(matmul)
            torch.backends.cudnn.benchmark = benchmark
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

        self.addCleanup(restore)

    def test_trainer_sets_matmul_precision_and_the_cudnn_autotuner_from_the_config(self):
        self._restore_globals()
        make_trainer(RunConfig(dev=True, matmul_precision="medium", benchmark=True), "zoo-test", accelerator="cpu")
        self.assertEqual(torch.get_float32_matmul_precision(), "medium")
        self.assertTrue(torch.backends.cudnn.benchmark)
        make_trainer(RunConfig(dev=True, benchmark=False), "zoo-test", accelerator="cpu")
        self.assertEqual(torch.get_float32_matmul_precision(), "high")  # the default
        self.assertFalse(torch.backends.cudnn.benchmark)

    def test_deterministic_overrides_the_autotuner_and_an_explicit_trainer_argument_wins(self):
        self._restore_globals()
        make_trainer(RunConfig(dev=True, deterministic=True, benchmark=True), "zoo-test", accelerator="cpu")
        self.assertFalse(torch.backends.cudnn.benchmark)
        make_trainer(RunConfig(dev=True, benchmark=False), "zoo-test", accelerator="cpu", benchmark=True)
        self.assertTrue(torch.backends.cudnn.benchmark)

    def test_channels_last_changes_the_layout_only_on_cuda_and_keeps_the_values(self):
        torch.manual_seed(0)
        make = lambda: torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1), torch.nn.GroupNorm(2, 8), torch.nn.Conv2d(8, 4, 1), torch.nn.Flatten(), torch.nn.Linear(4 * 5 * 5, 2))
        x = torch.randn(2, 3, 5, 5)
        plain = make()
        reference, keys = plain(x), list(plain.state_dict())
        for device, converted in (("cpu", False), ("mps", False), (torch.device("cuda"), True)):  # no CUDA needed: only the device type is read
            with self.subTest(device=str(device)):
                net = make()
                net.load_state_dict(plain.state_dict())
                self.assertIs(channels_last_(net, device), net)
                self.assertEqual(net[0].weight.is_contiguous(memory_format=torch.channels_last), converted)
                self.assertEqual(net[4].weight.dim(), 2)  # only the 4D weights move
                self.assertEqual(list(net.state_dict()), keys)
                torch.testing.assert_close(net(x), reference)
                other = make()
                other.load_state_dict(net.state_dict())  # a checkpoint loads into a module with the other layout
                torch.testing.assert_close(other(x), reference)
