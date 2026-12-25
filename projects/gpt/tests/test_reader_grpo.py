"""Synthetic CPU checks; no trainer, data preparation or optimizer steps."""

import copy
import io
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
from config import Config
from posttrain.grpo import GRPOSnapshots, LitGRPO, advantages, check_data_digest, check_reader_data, collect_mixed, objective, response_mask, token_logps


class ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(8, 8)
        self.proj = nn.Linear(8, 8)

    @property
    def classifier_weight(self):
        return self.tok_emb.weight

    def forward(self, x):
        return self.proj(self.tok_emb(x))


class GRPOTests(unittest.TestCase):
    def test_stop_mask(self):
        tokens = torch.tensor([[2, 7, 7, 7], [2, 3, 4, 5], [7, 7, 7, 7]])
        self.assertEqual(response_mask(tokens, 7).tolist(),
                         [[True, True, False, False], [True] * 4, [True, False, False, False]])

    def test_causal_positions_and_grad_mask(self):
        net = ToyNet()
        seq = torch.tensor([[1, 2, 3, 7, 7]])
        lp = token_logps(net, seq, 2, 1)
        self.assertEqual(tuple(lp.shape), (1, 3))
        logits = net.proj(net.tok_emb.weight[2]) @ net.tok_emb.weight.T
        self.assertTrue(torch.allclose(lp[0, 0], logits.log_softmax(-1)[3]))
        lp.retain_grad()
        mask = response_mask(seq[:, 2:], 7)
        loss, _ = objective(lp, lp.detach(), lp.detach(), mask, torch.ones(1), .2, .02)
        loss.backward()
        self.assertEqual(lp.grad[0, -1].item(), 0)
        self.assertNotEqual(lp.grad[0, 0].item(), 0)

    def test_clipping_and_reference(self):
        logp = torch.tensor([[1.0], [-1.0]], requires_grad=True)
        old = torch.zeros_like(logp)
        ref = torch.zeros_like(logp)
        loss, kl = objective(logp, old, ref, torch.ones_like(logp), torch.tensor([1., -1.]), .2, 0)
        self.assertAlmostEqual(loss.item(), -.2, places=5)
        loss.backward()
        self.assertTrue(torch.equal(logp.grad, torch.zeros_like(logp)))
        self.assertGreater(kl.item(), 0)
        _, same_kl = objective(old, old, old, torch.ones_like(old), torch.ones(2), .2, 1)
        self.assertEqual(same_kl.item(), 0)

    def test_mixed_search_and_cap(self):
        draws = iter([{"rewards": [0, 0]}, {"rewards": [0, 1]}, {"rewards": [1, 1]}, {"rewards": [1, 0]}])
        groups, tried = collect_mixed(lambda: next(draws), 2, 4)
        self.assertEqual((len(groups), tried), (2, 4))
        with self.assertRaisesRegex(RuntimeError, "no update performed"):
            collect_mixed(lambda: {"rewards": [0, 0]}, 1, 3)
        self.assertTrue(torch.allclose(advantages([0, 1]), torch.tensor([-1., 1.])))

    def test_autocast_no_grad_does_not_poison_policy(self):
        net = ToyNet()
        seq = torch.tensor([[1, 2, 3, 7], [1, 2, 4, 7]])
        with torch.autocast("cpu", dtype=torch.bfloat16):
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
                old = token_logps(net, seq, 2, 1)
                ref = token_logps(net, seq, 2, 1)
            lp = token_logps(net, seq, 2, 1)
            loss, _ = objective(lp, old, ref, response_mask(seq[:, 2:], 7),
                                advantages([0, 1]), .2, .02)
            loss.backward()
        for p in net.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_digest_and_snapshot_deduplication(self):
        digest = check_data_digest({}, b"reader")
        self.assertEqual(check_data_digest({"data_sha256": digest}, b"reader"), digest)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            check_data_digest({"data_sha256": digest}, b"other")
        check_reader_data({"mix": "reader-v1", "rl_cases": [{}], "provenance": {}})
        check_reader_data({"mix": "reader-v2", "rl_cases": [{}], "provenance": {}})
        with self.assertRaisesRegex(ValueError, "reader-v1"):
            check_reader_data({"mix": "other", "rl_cases": [{}], "provenance": {}})
        class Trainer:
            global_step = 10
            default_root_dir = "runs/gpt/test"
            saved = []
            def save_checkpoint(self, path):
                self.saved.append(path)
        trainer = Trainer()
        callback = GRPOSnapshots()
        with patch("pathlib.Path.mkdir"):
            callback.on_train_batch_end(trainer, None, None, None, 0)
            callback.on_train_batch_end(trainer, None, None, None, 1)
        self.assertEqual(len(trainer.saved), 1)
        self.assertTrue(trainer.saved[0].endswith("grpo-step=10.ckpt"))

    def test_mocked_multigroup_step_and_checkpoint_metadata(self):
        settings = dict(seed=3, compile=False, group_size=2, groups_per_step=2,
                        max_groups_per_step=3, temperature=1., clip_eps=.2, kl_beta=.02,
                        grad_clip=1.)
        net = ToyNet()
        ref = copy.deepcopy(net)
        module = LitGRPO(asdict(Config()), settings, net, ref, [], None, 7)
        module.on_train_start()
        seq = torch.tensor([[1, 2, 3, 7], [1, 2, 4, 7]])
        mask = response_mask(seq[:, 2:], 7)
        def group(rewards):
            return dict(seq=seq, prompt_len=2, mask=mask, rewards=rewards)
        draws = iter([group([1, 1]), group([0, 1]), group([1, 0])])
        optimizer, scheduler = MagicMock(), MagicMock()
        module._trainer = SimpleNamespace(global_step=1)
        with (patch.object(module, "draw", side_effect=lambda: next(draws)),
              patch.object(module, "optimizers", return_value=optimizer),
              patch.object(module, "lr_schedulers", return_value=scheduler),
              patch.object(module, "manual_backward", side_effect=lambda loss: loss.backward()) as backward,
              patch.object(module, "clip_gradients") as clip,
              patch.object(module, "log_dict") as log):
            module.training_step(None, 0)
        self.assertEqual(backward.call_count, 2)
        clip.assert_called_once()
        optimizer.zero_grad.assert_called_once()
        optimizer.step.assert_called_once()
        scheduler.step.assert_called_once()
        metrics = log.call_args.args[0]
        self.assertEqual(metrics["train/reward"], .5)
        self.assertAlmostEqual(metrics["train/reward_all"], 4 / 6)
        self.assertEqual(metrics["train/search_groups"], 3)
        self.assertTrue(all(p.grad is not None for p in net.parameters()))
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in ref.parameters()))
        self.assertFalse(ref.training)
        buffer = io.BytesIO()
        torch.save({"hyper_parameters": dict(module.hparams), "state_dict": module.state_dict(),
                    "callbacks": {}}, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, weights_only=False)
        self.assertEqual(loaded["hyper_parameters"]["cfg"], asdict(Config()))
        self.assertEqual(loaded["hyper_parameters"]["grpo"], settings)
        self.assertTrue(all(k.startswith("net.") for k in loaded["state_dict"]))
        self.assertEqual(set(loaded["state_dict"]), set(module.state_dict()))


if __name__ == "__main__":
    unittest.main()
