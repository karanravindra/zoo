"""Cheap CPU checks for training-stage initialization and FP8 selection."""

import sys
import tempfile
import types
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from config import Config
from loading import load_scoring_model
from model import Llama
from pretrain import LitGPT, init_midtrain, to_float8
from zoo.training import EMA


class TrainingStagesTest(unittest.TestCase):
    def config(self, **kwargs):
        return Config(dim=32, head_dim=16, n_layers=1, vocab_size=64, block_size=8, **kwargs)

    def test_midtrain_loads_live_weights_only_and_checks_behavior(self):
        cfg = self.config()
        parent, child = LitGPT(asdict(cfg)), LitGPT(asdict(cfg))
        with torch.no_grad():
            parent.net.tok_emb.weight.fill_(0.123)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp) / "parent.ckpt"
            torch.save({"hyper_parameters": {"cfg": asdict(cfg)}, "state_dict": parent.state_dict(),
                        "tokens_seen": 999, "global_step": 7, "callbacks": {"EMA": {"shadow": []}}}, path)
            init_midtrain(child, path)
            self.assertTrue(torch.equal(child.net.tok_emb.weight, parent.net.tok_emb.weight))
            self.assertEqual(child.tokens_seen, 0)
            self.assertEqual(child.prev_stages, [])
            incompatible = LitGPT(asdict(self.config(qk_norm=True)))
            with self.assertRaisesRegex(ValueError, "qk_norm"):
                init_midtrain(incompatible, path)

    def test_float8_filter_skips_gates_and_unaligned_mla(self):
        cfg = Config(dim=256, head_dim=16, n_layers=1, vocab_size=64, block_size=8,
                     attention="mla", kv_rank=17, rope_dim=8, attn_gate=True)
        net = Llama(cfg)
        selected = {}

        def convert(blocks, config, module_filter_fn):
            selected.update((name, module_filter_fn(mod, name)) for name, mod in blocks.named_modules())

        fake = types.ModuleType("torchao.float8")
        fake.Float8LinearConfig = types.SimpleNamespace(from_recipe_name=lambda recipe: recipe)
        fake.convert_to_float8_training = convert
        with patch.dict(sys.modules, {"torchao": types.ModuleType("torchao"), "torchao.float8": fake}):
            to_float8(net, "tensorwise")
        self.assertTrue(selected["0.attn.wq"])
        self.assertFalse(selected["0.attn.gate"])  # 16 outputs: aligned, but must still be skipped
        self.assertFalse(selected["0.attn.wkv"])  # 17 + 8 outputs
        self.assertFalse(selected["0.attn.wup"])  # 17 inputs

    def test_split_boundary_and_ema(self):
        cfg = self.config(untie_step=2)
        module = LitGPT(asdict(cfg))
        ema = EMA()
        params, buffers = list(module.parameters()), list(module.buffers())
        ema.shadow = [p.detach().clone() for p in params + buffers]
        indices = {id(p): i for i, p in enumerate(params)}
        emb, head = module.net.tok_emb.weight, module.net.lm_head.weight
        ema.shadow[indices[id(emb)]].fill_(0.75)
        optimizer = torch.optim.AdamW(module.parameters())
        optimizer.state[head]["step"] = torch.tensor(9.)
        trainer = types.SimpleNamespace(global_step=1, optimizers=[optimizer], callbacks=[ema])
        module._trainer = trainer
        module.on_train_batch_start(None, 0)
        self.assertFalse(module.net.classifier_untied)
        trainer.global_step = 2
        module.on_train_batch_start(None, 1)
        self.assertTrue(module.net.classifier_untied)
        self.assertTrue(torch.equal(emb, head))
        self.assertTrue(torch.equal(ema.shadow[indices[id(head)]], ema.shadow[indices[id(emb)]]))
        self.assertNotIn(head, optimizer.state)
        with torch.no_grad():
            head.add_(1)
        module.on_train_batch_start(None, 2)
        self.assertFalse(torch.equal(emb, head))

    def test_scoring_pre_and_post_split_with_live_and_ema(self):
        cfg = self.config(untie_step=2)
        module = LitGPT(asdict(cfg))
        with torch.no_grad():
            module.net.tok_emb.weight.fill_(1)
            module.net.lm_head.weight.fill_(2)
        params, buffers = list(module.parameters()), list(module.buffers())
        shadow = [p.detach().clone() for p in params + buffers]
        indices = {id(p): i for i, p in enumerate(params)}
        shadow[indices[id(module.net.tok_emb.weight)]].fill_(3)
        shadow[indices[id(module.net.lm_head.weight)]].fill_(4)
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp) / "model.ckpt"
            for phase in (False, True):
                for use_ema in (False, True):
                    ckpt = {"hyper_parameters": {"cfg": asdict(cfg)}, "state_dict": module.state_dict(),
                            "classifier_untied": phase,
                            "callbacks": {"EMA": {"shadow": shadow}} if use_ema else {}}
                    torch.save(ckpt, path)
                    scoring = load_scoring_model(path, "cpu")
                    expected = (4 if phase else 3) if use_ema else (2 if phase else 1)
                    self.assertTrue(torch.all(scoring.net.classifier_weight == expected))
                    self.assertEqual(scoring.cfg.tie_embeddings, not phase)
                    self.assertEqual(scoring.cfg.untie_step, 0)
                    rebuilt = Llama(scoring.cfg)
                    rebuilt.load_state_dict(scoring.net.state_dict())
                    self.assertTrue(torch.equal(rebuilt.classifier_weight, scoring.net.classifier_weight))
                    restored = LitGPT(asdict(cfg))
                    restored.on_load_checkpoint(ckpt)
                    self.assertEqual(restored.net.classifier_untied, phase)

    def test_midtrain_scheduled_parent_requires_explicit_phase(self):
        cfg = self.config(untie_step=2)
        parent = LitGPT(asdict(cfg))
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            path = Path(tmp) / "parent.ckpt"
            ckpt = {"hyper_parameters": {"cfg": asdict(cfg)}, "state_dict": parent.state_dict()}
            torch.save(ckpt, path)
            with self.assertRaisesRegex(ValueError, "split phase"):
                init_midtrain(LitGPT(asdict(cfg)), path)
            ckpt["classifier_untied"] = True
            torch.save(ckpt, path)
            child = LitGPT(asdict(cfg))
            init_midtrain(child, path)
            self.assertTrue(child.net.classifier_untied)

    def test_ordinary_scoring_live_and_ema(self):
        for tied in (False, True):
            cfg = self.config(tie_embeddings=tied)
            module = LitGPT(asdict(cfg))
            shadow = [t.detach().clone() for t in list(module.parameters()) + list(module.buffers())]
            with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
                path = Path(tmp) / "ordinary.ckpt"
                for callbacks in ({}, {"EMA": {"shadow": shadow}}):
                    torch.save({"hyper_parameters": {"cfg": asdict(cfg)}, "state_dict": module.state_dict(),
                                "callbacks": callbacks}, path)
                    loaded = load_scoring_model(path, "cpu")
                    self.assertTrue(torch.equal(loaded.net.classifier_weight, module.net.classifier_weight))
                    self.assertEqual(loaded.cfg.tie_embeddings, tied)


if __name__ == "__main__":
    unittest.main()
