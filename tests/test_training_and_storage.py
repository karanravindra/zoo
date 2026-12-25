import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from zoo.data.text import Shards, TokenDataset, write_token_corpus
from zoo.training.callbacks import ThroughputMonitor
from zoo.training.config import RunConfig, val_steps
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


class ValidationScheduleTests(unittest.TestCase):
    """`RunConfig.val_every` through `make_trainer`: the optimizer steps a fit validates after, on a tiny CPU module."""

    def fit(self, batches: int = 5, accumulate: int = 1, **cfg) -> tuple[list[int], object]:
        import lightning as L
        from torch.utils.data import DataLoader, TensorDataset

        seen: list[int] = []

        class Tiny(L.LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Linear(2, 1)

            def training_step(self, batch, i):
                return self.w(batch[0]).pow(2).mean()

            def validation_step(self, batch, i):
                self.log("val/loss", self.w(batch[0]).pow(2).mean())

            def test_step(self, batch, i):
                self.log("test/loss", self.w(batch[0]).pow(2).mean())

            def on_validation_epoch_end(self) -> None:
                if not self.trainer.sanity_checking:
                    seen.append(self.trainer.global_step)

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=0.01)

        train = DataLoader(TensorDataset(torch.randn(batches, 2)), batch_size=1)
        val = DataLoader(TensorDataset(torch.randn(4, 2)), batch_size=2)
        settings = {"dev": True, "compile": False, "precision": "32-true", "num_workers": 0} | cfg
        trainer = make_trainer(RunConfig(**settings), "zoo-test", monitor="val/loss", accelerator="cpu", accumulate_grad_batches=accumulate,
                               enable_progress_bar=False, enable_model_summary=False)
        module = Tiny()
        trainer.fit(module, train, val)
        return seen, trainer

    def test_the_default_validates_once_per_epoch(self):
        self.assertEqual(self.fit(epochs=3)[0], [5, 10, 15])

    def test_val_every_counts_steps_across_epochs_and_always_validates_the_last(self):
        self.assertEqual(self.fit(epochs=3, val_every=4)[0], [4, 8, 15])  # 12 is within 4 steps of the last, so dropped
        self.assertEqual(self.fit(epochs=3, val_every=5)[0], [5, 10, 15])  # the last step once, not twice
        self.assertEqual(self.fit(epochs=1, val_every=7)[0], [5])  # longer than the run: just the end
        self.assertEqual(self.fit(epochs=2, max_steps=7, val_every=3)[0], [3, 7])  # max_steps ends it mid-epoch

    def test_val_every_is_in_optimizer_steps_under_gradient_accumulation(self):
        self.assertEqual(self.fit(batches=10, accumulate=2, epochs=2, val_every=3)[0], [3, 6, 10])
        self.assertEqual(self.fit(batches=5, accumulate=2, epochs=3, val_every=2)[0], [2, 4, 6, 9])  # an odd epoch: steps realign at each epoch

    def test_val_growth_spreads_validations_out(self):
        seen, _ = self.fit(batches=50, epochs=2, val_every=5, val_growth=0.5)
        self.assertEqual(seen, val_steps(5, 100, 0.5))
        self.assertEqual(seen[:2], [5, 10])
        self.assertLess(len(seen), 20)

    def test_a_real_run_keeps_the_best_and_last_checkpoints_and_test_still_runs(self):
        with tempfile.TemporaryDirectory() as d, patch("zoo.training.trainer.runs_root", lambda project: Path(d) / project):
            seen, trainer = self.fit(epochs=3, val_every=4, dev=False, wandb="disabled", csv=False)
            self.assertEqual(seen, [4, 8, 15])
            ckpts = {p.name for p in Path(trainer.checkpoint_callback.dirpath).iterdir()}
            self.assertIn("last.ckpt", ckpts)
            self.assertEqual(len(ckpts), 2)  # the best by val/loss, and last
            self.assertEqual(trainer.limit_val_batches, 1.0)  # put back after the fit
            trainer.test(trainer.lightning_module, trainer.val_dataloaders, ckpt_path="best")

    def test_explicit_validation_arguments_conflict_with_the_schedule(self):
        with self.assertRaises(ValueError):
            make_trainer(RunConfig(dev=True, val_every=10), "zoo-test", accelerator="cpu", val_check_interval=5)
        with self.assertRaises(ValueError):
            RunConfig(val_every=-1)

    def test_val_steps(self):
        self.assertEqual(val_steps(10, 100), list(range(10, 101, 10)))
        self.assertEqual(val_steps(10, 103), list(range(10, 91, 10)) + [103])
        self.assertEqual(val_steps(10, 7), [7])
        short = val_steps(10, 100, 0.5)
        self.assertEqual(val_steps(10, 1000, 0.5)[: len(short) - 1], short[:-1])  # a longer run validates at the same early steps
