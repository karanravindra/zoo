"""Small CPU checks for reader SFT; no data preparation or training."""

from dataclasses import asdict
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F
import tyro

from cli import Command
from config import Config, GRPOConfig, ReaderEvalConfig, ReaderSFTConfig, SFTConfig
from posttrain.sft import AssistantTurns, LitSFT, ReaderSnapshots, ReaderValidation, is_reader_data
from posttrain.sft_data import IGNORE


def test_reader_mask_and_gradients():
    cfg = Config(dim=8, head_dim=4, n_layers=1, vocab_size=16, block_size=4)
    module = LitSFT(asdict(cfg), {**asdict(SFTConfig(base_ckpt="x")), "reader": True, "end_id": 2})
    h = torch.randn(2, 3, 8, requires_grad=True)
    weight = torch.randn(16, 8, requires_grad=True)
    labels = torch.tensor([[IGNORE, 1, 2], [3, IGNORE, IGNORE]])
    loss, selected, ends = module.reader_losses(h, weight, labels)
    expected = F.cross_entropy(F.linear(h[0, 1:], weight), labels[0, 1:]) / 2
    expected += F.cross_entropy(F.linear(h[1, :1], weight), labels[1, :1]) / 2
    torch.testing.assert_close(loss, expected)
    assert ends.tolist() == [False, True, False]
    loss.backward()
    assert h.grad[0, 0].abs().sum() == 0
    assert h.grad[1, 1:].abs().sum() == 0
    assert selected.shape == (3,)


def test_padding_and_legacy_loss():
    x, labels = AssistantTurns([([1, 3, 2], [IGNORE, 3, 2])], 4, 0)[0]
    assert x.tolist() == [1, 3, 0, 0]
    assert labels.tolist() == [3, 2, IGNORE, IGNORE]
    cfg = Config(dim=8, head_dim=4, n_layers=1, vocab_size=16, block_size=4)
    module = LitSFT(asdict(cfg), asdict(SFTConfig(base_ckpt="x")))
    h = module.net(x[None])
    expected = F.cross_entropy(F.linear(h, module.net.classifier_weight).float().flatten(0, 1), labels, ignore_index=IGNORE)
    torch.testing.assert_close(module.loss((x[None], labels[None])), expected)


def test_snapshots(tmp_path):
    saved = []
    trainer = SimpleNamespace(estimated_stepping_batches=4000, default_root_dir=tmp_path,
                              global_step=0, save_checkpoint=lambda path: saved.append(Path(path)))
    callback = ReaderSnapshots()
    callback.on_fit_start(trainer, None)
    assert callback.steps == {400, 1000, 2000, 3000, 4000}
    trainer.global_step = 400
    callback.on_train_batch_end(trainer, None, None, None, 0)
    callback.on_train_batch_end(trainer, None, None, None, 1)
    assert saved == [tmp_path / "checkpoints" / "reader-step=400.ckpt"]


def test_cli():
    cfg = tyro.cli(Command, args=["reader-sft"])
    assert isinstance(cfg, ReaderSFTConfig)
    assert (cfg.batch_size, cfg.lr, cfg.warmup, cfg.epochs, cfg.ema) == (16, 5e-5, 100, 1, 0)
    assert isinstance(tyro.cli(Command, args=["reader-eval", "x.ckpt"]), ReaderEvalConfig)
    assert tyro.cli(Command, args=["chat-eval", "x.ckpt", "--suite", "squad32"]).suite == "squad32"
    assert tyro.cli(Command, args=["prepare-sft", "--mix", "reader-v1"]).mix == "reader-v1"
    regular = tyro.cli(Command, args=["sft", "--data", "data/gpt/sft/reader-v1.json", "--base-ckpt",
                                      "runs/gpt/b81a9c21/checkpoints/last.ckpt", "--batch-size", "16",
                                      "--lr", "5e-5", "--warmup", "100", "--epochs", "1",
                                      "--name", "sft-l12-t30-reader-v1"])
    assert type(regular) is SFTConfig
    assert Path(regular.data).name == "reader-v1.json"


class ReaderSFTTests(unittest.TestCase):
    def test_mask_and_gradients(self):
        test_reader_mask_and_gradients()

    def test_legacy(self):
        test_padding_and_legacy_loss()

    def test_snapshots_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            test_snapshots(Path(directory))
        trainer = SimpleNamespace(estimated_stepping_batches=4000, limit_val_batches=1.0, global_step=399)
        callback = ReaderValidation()
        callback.on_fit_start(trainer, None)
        callback.on_train_start(trainer, None)
        trainer.global_step = 400  # the batch's optimizer step lands on the schedule
        callback.on_train_batch_end(trainer, None, None, None, 0)
        self.assertEqual(trainer.limit_val_batches, 1.0)
        trainer.global_step = 401
        callback.on_train_batch_end(trainer, None, None, None, 0)
        self.assertEqual(trainer.limit_val_batches, 0)

    def test_cli_and_mix(self):
        test_cli()
        self.assertTrue(is_reader_data(SFTConfig(base_ckpt="x", data="custom.json"), {"mix": "reader-v1"}))
        self.assertTrue(is_reader_data(ReaderSFTConfig(), {"mix": "reader-v2"}))
        self.assertEqual(tyro.cli(Command, args=["prepare-sft", "--mix", "reader-v2"]).mix, "reader-v2")
        self.assertFalse(is_reader_data(SFTConfig(base_ckpt="x", data="reader-v1.json"), {"mix": "other"}))
        with self.assertRaises(ValueError):
            is_reader_data(ReaderSFTConfig(), {"mix": "other"})
        cfg = tyro.cli(Command, args=["grpo", "--sft-ckpt", "chosen.ckpt"])
        self.assertIsInstance(cfg, GRPOConfig)
        self.assertEqual((cfg.max_steps, cfg.lr, cfg.group_size, cfg.compile), (50, 1e-6, 8, False))
