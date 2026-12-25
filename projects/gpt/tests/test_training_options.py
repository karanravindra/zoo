"""Configuration and resume checks for GPT training options."""

import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

from prep.backfill_pretrain import LEGACY, PRIOR_LEGACY, additions
from cli import resume_mismatches
from config import Config
from pretrain import LitGPT, MIDTRAIN_MUST_MATCH


class TrainingOptionsTest(unittest.TestCase):
    def test_attention_parameter_counts_and_flops(self):
        base = Config(dim=128, head_dim=32, n_layers=2)
        mla = Config(dim=128, head_dim=32, n_layers=2, attention="mla", kv_rank=16, rope_dim=8, attn_gate=True)
        expected = 2 * 128**2 + 128 * (16 + 8) + 16 * 4 * (2 * 32 - 8) + 128 * 4
        self.assertEqual(mla.attn_params, expected)
        self.assertEqual(mla.n_params - base.n_params, 2 * (expected - 4 * 128**2))
        self.assertEqual(mla.train_flops_per_token - base.train_flops_per_token, 12 * (expected - 4 * 128**2))

    def test_invalid_options(self):
        for kwargs in (
            {"attention": "mla", "rope_dim": 3},
            {"attention": "mla", "rope_dim": 66},
            {"kv_rank": 0},
            {"untie_step": -1},
            {"untie_step": 1, "tie_embeddings": False},
            {"midtrain": "parent.ckpt"},
            {"corpus_sha256": "abc"},
            {"delta_net_layers": "0"},
            {"delta_net_layers": "1,,2"},
            {"mhc_streams": -1},
            {"mhc_iters": 0},
            {"register_count": -1},
            {"register_every": -1},
            {"ngram_order":  1},
            {"ngram_buckets": 0},
            {"value_residual": True, "attention": "mla"},
            {"value_residual": True, "delta_net_layers": "1"},
            {"value_embeddings": True, "attention": "mla"},
            {"value_embeddings": True, "delta_net_layers": "1"},
            {"value_embeddings": True, "register_count": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs)

    def test_legacy_resume_defaults_and_changed_options(self):
        self.assertEqual(resume_mismatches({}, Config()), [])
        for flag, cfg in (
            ("--attention", Config(attention="mla")),
            ("--untie-step", Config(untie_step=5)),
            ("--midtrain", Config(midtrain="parent", corpus_manifest="manifest")),
            ("--corpus-sha256", Config(corpus_manifest="manifest", corpus_sha256="abc")),
            ("--delta-net-layers", Config(delta_net_layers="1")),
            ("--mhc-streams", Config(mhc_streams=2)),
            ("--register-count", Config(register_count=1)),
            ("--ngram-order", Config(ngram_order=2)),
            ("--smear", Config(smear=True)),
            ("--value-residual", Config(value_residual=True)),
            ("--value-embeddings", Config(value_embeddings=True)),
        ):
            with self.subTest(flag=flag):
                self.assertTrue(any(flag in s for s in resume_mismatches({}, cfg)))

    def test_variant_counts_and_expanded_flops(self):
        modules = {
            "zoo.nn.deltanet": SimpleNamespace(param_count=lambda *args: 111),
            "zoo.nn.mhc": SimpleNamespace(param_count=lambda *args: 7),
            "zoo.nn.ngram": SimpleNamespace(param_count=lambda *args: 13),
            "zoo.nn.value_embeddings": SimpleNamespace(param_count=lambda *args: 19),
            "zoo.nn.registers": SimpleNamespace(expanded_length=lambda length, count, every: length + 4),
        }
        with patch.dict("sys.modules", modules):
            base = Config(dim=64, head_dim=32, n_layers=2, block_size=16)
            variant = Config(dim=64, head_dim=32, n_layers=2, block_size=16,
                             delta_net_layers="2", mhc_streams=2, register_count=2, ngram_order=2)
            self.assertEqual(variant.delta_layers, frozenset({1}))
            self.assertEqual(variant.n_params - base.n_params, 111 - base.attn_params + 4 * 7 + 13 + 2 * 64)
            self.assertNotEqual(variant.train_flops_per_token, base.train_flops_per_token)
            self.assertEqual(Config(dim=64, head_dim=32, n_layers=2, value_embeddings=True).n_params - base.n_params, 19)
            self.assertEqual(Config(dim=64, head_dim=32, n_layers=2, value_residual=True).n_params - base.n_params, 2)

    def test_new_fields_checked_and_backfilled(self):
        fields = set(LEGACY) - set(PRIOR_LEGACY)
        self.assertTrue(fields <= set(MIDTRAIN_MUST_MATCH))
        config = dict(tokenizer="base", mix="wiki", vocab_size=4096, dim=256,
                      n_layers=6, block_size=256, global_batch=16384, **PRIOR_LEGACY)
        result = additions({"project": "gpt", "stage": "pretrain", "config": config})
        self.assertEqual(set(result), fields)

    def test_scheduled_untie_counts_extra_head(self):
        tied = Config(dim=64, head_dim=32, n_layers=1, vocab_size=128)
        split = Config(dim=64, head_dim=32, n_layers=1, vocab_size=128, untie_step=10)
        self.assertEqual(split.n_params - tied.n_params, tied.vocab_size * tied.dim)
        for cfg in (tied, split):
            with self.subTest(untie_step=cfg.untie_step):
                net = LitGPT(asdict(cfg)).net
                self.assertEqual(sum(p.numel() for p in net.parameters()), cfg.n_params)


if __name__ == "__main__":
    unittest.main()
