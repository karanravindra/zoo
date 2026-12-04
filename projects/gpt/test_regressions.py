import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import cli
import data
import pretrain
from config import Config, EvalConfig, PrepareConfig
from evals import Scorer, eval_identity, run_eval, save_task
from model import Llama
from prepare import prepare_corpus
from scaling import Run, tuned_runs

from zoo.data.text import write_token_corpus


class GPTTests(unittest.TestCase):
    def test_rolling_scores_match_a_reference_for_each_target(self):
        sc = Scorer.__new__(Scorer)
        sc.bs, sc.eot, sc.batch_tokens, sc.device = 4, 0, 9, torch.device("cpu")
        sc.hidden = lambda ids: ids.cumsum(1).unsqueeze(-1)

        def token_result(prefix, targets):
            return (prefix[:, 0] + targets).float(), prefix[:, 0].remainder(2) == targets.remainder(2)

        sc.nll_hits = token_result
        contexts = [[5], [4, 3, 2, 1, 0], [0], []]
        continuations = [[1, 1, 1, 2], [4, 5, 6, 7, 8, 9], [], [3]]
        expected_lp, expected_ok = [], []
        for context, continuation in zip(contexts, continuations):
            context = context or [sc.eot]
            seq = context + continuation
            sums = [sum(seq[max(0, i - sc.bs) : i]) for i in range(len(context), len(seq))]
            expected_lp.append(-sum(s + t for s, t in zip(sums, continuation)))
            expected_ok.append(all(s % 2 == t % 2 for s, t in zip(sums, continuation)))
        lp, ok = sc.score(contexts, continuations, "fixture")
        np.testing.assert_array_equal(lp, expected_lp)
        np.testing.assert_array_equal(ok, expected_ok)

    def test_padding_passes_to_a_few_shapes_leaves_the_scores_unchanged(self):
        cfg = Config(vocab_size=32, dim=16, head_dim=8, n_layers=2, block_size=16, eot_id=1, doc_mask=True, window=4, global_layers="1")
        torch.manual_seed(0)
        net = Llama(cfg).eval()
        sc = Scorer.__new__(Scorer)
        sc.net, sc.bs, sc.eot, sc.batch_tokens, sc.device, sc.bf16, sc.rows = net, cfg.block_size, cfg.eot_id, 40, torch.device("cpu"), False, 256
        gen = np.random.default_rng(0)
        contexts = [gen.integers(2, 32, n).tolist() for n in (3, 9, 1, 14, 5, 12)]
        continuations = [gen.integers(2, 32, n).tolist() for n in (4, 2, 20, 1, 6, 3)]  # one runs past the window of 16
        lp, ok = sc.score(contexts, continuations, "eager")
        sc.compiled = True  # no compile here: only the padding
        seen = []
        net.register_forward_hook(lambda m, args, out: seen.append(tuple(args[0].shape)))
        lp2, ok2 = sc.score(contexts, continuations, "padded")
        np.testing.assert_allclose(lp2, lp, atol=1e-4)
        np.testing.assert_array_equal(ok2, ok)
        self.assertLessEqual(len(set(seen)), 2)  # the widths are 16 (block_size: no shape of SHAPES fits below it) and its full row count
        self.assertTrue(all(w == 16 and r == max(1, 40 // 16) for r, w in seen))
        tokens = gen.integers(2, 32, 16 * 5 + 1)  # five windows with a batch of two: the last holds one, padded to two rows
        sc.compiled = False
        nll, hit = sc.stream(tokens, "eager")
        sc.compiled = True
        nll2, hit2 = sc.stream(tokens, "padded")
        np.testing.assert_allclose(nll2, nll, atol=1e-4)
        np.testing.assert_array_equal(hit2, hit)

    def test_ngram_overlap_finds_copied_text_whatever_its_formatting(self):
        import prepare

        ref = "The Valkyria Chronicles III game was released in Japan in 2011 , and sold 1 @,@ 000 copies in the first week after launch ."
        copy = "Released in Japan in 2011, the game sold 1,000 copies. Note: the Valkyria Chronicles III game was released in Japan in 2011 , and sold 1,000 copies in the first week after launch!"
        other = "A completely different paragraph about rivers, mountains and the weather in the northern part of the country, written without any shared run of words."
        refs = np.unique(prepare.ngram_hashes(prepare.words(ref), 13))
        self.assertGreater(len(refs), 0)
        self.assertGreaterEqual(int(np.isin(prepare.ngram_hashes(prepare.words(copy), 13), refs).sum()), 3)
        self.assertEqual(int(np.isin(prepare.ngram_hashes(prepare.words(other), 13), refs).sum()), 0)
        self.assertEqual(len(prepare.ngram_hashes(["a", "b"], 13)), 0)  # shorter than one n-gram

    def test_eval_keeps_completed_tasks_and_separates_models_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "first.ckpt"
            path.write_bytes(b"first checkpoint")
            cfg = EvalConfig(ckpts=(path,), tasks=("val", "piqa"), wandb=False)
            key, _ = eval_identity(path, cfg)
            model = SimpleNamespace(cfg=Config(), tokens_seen=100)
            model.to = lambda _: model
            with patch("evals.get_device", return_value=torch.device("cpu")), patch("evals.load_module", return_value=model), \
                    patch("evals.Scorer"), patch("evals.run_task", side_effect=[{"acc": 0.7}, RuntimeError("failed task")]):
                with self.assertRaisesRegex(RuntimeError, "failed task"):
                    run_eval(cfg)
            latest = root / "eval.json"
            self.assertEqual(json.loads(latest.read_text())["tasks"], {"val": {"acc": 0.7}})

            cfg.limit = 5
            limited, info = eval_identity(path, cfg)
            save_task(root, limited, info, "val", {"n": 5}, latest=False)
            self.assertEqual(json.loads(latest.read_text())["tasks"], {"val": {"acc": 0.7}})
            self.assertNotEqual(key, limited)

            path.write_bytes(b"updated checkpoint")
            cfg.limit = 0
            other, info = eval_identity(path, cfg)
            self.assertNotEqual(key, other)
            save_task(root, other, info, "piqa", {"acc": 0.4}, latest=True)
            self.assertEqual(json.loads(latest.read_text())["tasks"], {"piqa": {"acc": 0.4}})
            self.assertTrue((root / "eval" / f"{key}.json").is_file())

    def test_failed_corpus_build_leaves_no_current_pointer_and_can_be_retried(self):
        def build(_train, _val, out, **_settings):
            (out / "tokenizer.json").write_text("{}")
            for split in ("train", "validation"):
                directory = out / split
                directory.mkdir()
                (directory / "tokens.npy").touch()
                (directory / "meta.json").write_text('{"length": 8}')

        with tempfile.TemporaryDirectory() as tmp, patch.object(data, "DATA_ROOT", Path(tmp)):
            cfg = PrepareConfig()
            root = data.corpus_root(cfg.dataset)
            root.mkdir(parents=True)
            (root / "tokenizer.json").write_text("{}")  # an incomplete legacy build
            with patch("prepare.build_corpus", side_effect=RuntimeError("failed build")):
                with self.assertRaisesRegex(RuntimeError, "failed build"):
                    prepare_corpus(cfg)
            self.assertEqual(data.corpus_dir(cfg.dataset), root)
            with patch("prepare.build_corpus", side_effect=build):
                prepare_corpus(cfg)
            snapshot = data.corpus_dir(cfg.dataset)
            self.assertNotEqual(snapshot, root)
            cfg.force = True
            with patch("prepare.build_corpus", side_effect=RuntimeError("failed rebuild")):
                with self.assertRaisesRegex(RuntimeError, "failed rebuild"):
                    prepare_corpus(cfg)
            self.assertEqual(data.corpus_dir(cfg.dataset), snapshot)
            pinned = Config(corpus_build=str(snapshot.relative_to(root)))
            self.assertEqual(data.checkpoint_corpus(pinned), snapshot)

    def test_cache_and_full_forward_agree_across_document_boundaries(self):
        torch.manual_seed(17)
        idx = torch.tensor([[1, 2, 0, 3, 4, 0, 5], [2, 0, 3, 4, 0, 5, 6]])
        for masked in (True, False):
            with self.subTest(masked=masked), torch.inference_mode():
                model = Llama(Config(vocab_size=8, dim=16, head_dim=8, n_layers=2, block_size=8, eot_id=0, doc_mask=masked)).eval()
                cache = [{} for _ in model.blocks]
                prime = model(idx[:, :3], cache)
                torch.testing.assert_close(prime, model(idx[:, :3]))
                for stop in range(4, idx.shape[1] + 1):
                    step = model(idx[:, stop - 1 : stop], cache)
                    torch.testing.assert_close(step[:, 0], model(idx[:, :stop])[:, -1])

    def test_window_layers_see_only_the_last_window_tokens_and_the_cache_agrees(self):
        torch.manual_seed(5)
        idx = torch.tensor([[1, 2, 0, 3, 4, 0, 5, 6], [2, 0, 3, 4, 0, 5, 6, 7]])
        cfg = dict(vocab_size=8, dim=16, head_dim=8, n_layers=3, block_size=8, eot_id=0, global_layers="1", window=3)
        for masked in (True, False):
            with self.subTest(masked=masked), torch.inference_mode():
                model = Llama(Config(**cfg, doc_mask=masked)).eval()
                self.assertEqual(model.cfg.window_layers, {1, 2})
                cache = [{} for _ in model.blocks]
                torch.testing.assert_close(model(idx[:, :3], cache), model(idx[:, :3]))
                for stop in range(4, idx.shape[1] + 1):
                    torch.testing.assert_close(model(idx[:, stop - 1 : stop], cache)[:, 0], model(idx[:, :stop])[:, -1])
        model = Llama(Config(**cfg))
        dense = model.causal_mask(idx, window=3)[0, 0]
        self.assertTrue(torch.equal(dense, torch.tril(torch.ones(8, 8, dtype=torch.bool)) & ~torch.tril(torch.ones(8, 8, dtype=torch.bool), -3)))
        self.assertEqual(Config(**{**cfg, "global_layers": "1,2,3"}).window_layers, frozenset())  # all global
        self.assertEqual(Config(**{**cfg, "window": 8}).window_layers, frozenset())  # a window of block_size is full attention
        with self.assertRaises(ValueError):
            Config(**{**cfg, "global_layers": "4"})

    def test_untied_embeddings_have_their_own_output_matrix_and_count_in_n_params(self):
        tied, untied = (Config(vocab_size=8, dim=16, head_dim=8, n_layers=2, block_size=8, tie_embeddings=t) for t in (True, False))
        self.assertEqual(untied.n_params - tied.n_params, 8 * 16)
        for cfg in (tied, untied):
            model = Llama(cfg)
            self.assertEqual(sum(p.numel() for p in model.parameters()), cfg.n_params)
            self.assertIs(model.classifier_weight is model.tok_emb.weight, cfg.tie_embeddings)
            idx = torch.randint(0, 8, (2, 8))
            model.logits(model(idx)).sum().backward()
            self.assertIsNotNone(model.classifier_weight.grad)

    def test_input_projection_adds_dim_squared_parameters(self):
        base = dict(vocab_size=8, dim=16, head_dim=8, n_layers=2, block_size=8)
        plain, proj = Config(**base), Config(**base, input_proj=True)
        self.assertEqual(proj.n_params - plain.n_params, 16 * 16)
        model = Llama(proj)
        self.assertEqual(sum(p.numel() for p in model.parameters()), proj.n_params)
        self.assertIs(model.classifier_weight, model.tok_emb.weight)

    def test_tuning_for_token_holdout_ignores_future_losses(self):
        steps = np.array([1, 2, 3, 4])
        base = Run("early", Config(lr=0.001), steps, steps * 100, steps * 200, np.array([1.6, 1.4, 1.2, 1.1]))
        other = Run("late", Config(lr=0.002), steps, steps * 100, steps * 200, np.array([1.7, 1.5, 1.0, 0.9]))
        self.assertEqual(tuned_runs([base, other])[0].id, "late")
        self.assertEqual(tuned_runs([base, other], cutoff=200)[0].id, "early")
        other.loss[-2:] = [100, 100]
        self.assertEqual(tuned_runs([base, other], cutoff=200)[0].id, "early")

    def test_data_order_of_an_extended_run_never_repeats_a_window(self):
        n_old, n_new = 100, 250
        old_order = torch.randperm(n_old, generator=torch.Generator().manual_seed(0)).numpy()
        first = [{"n": n_old, "seed": 0, "count": 40}]
        np.testing.assert_array_equal(data.stage_order(n_old, 0, np.empty(0, dtype=np.int64)), old_order)  # the order every run had before extension
        np.testing.assert_array_equal(data.consumed(first), np.sort(old_order[:40]))
        seen = data.consumed(first)
        order = list(data.PermSampler(n_new, 0, seen))
        self.assertEqual(len(order), n_new - 40)
        self.assertFalse(set(order) & set(seen.tolist()))
        self.assertEqual(sorted(order + seen.tolist()), list(range(n_new)))  # every window once
        second = first + [{"n": n_new, "seed": 0, "count": 70}]
        both = data.consumed(second)
        self.assertEqual(len(both), 110)
        np.testing.assert_array_equal(np.intersect1d(seen, both), seen)
        third = data.PermSampler(n_new, 0, both)
        self.assertEqual(len(third), n_new)  # the epoch Lightning counts is the whole corpus
        self.assertEqual(len(list(third)), n_new - 110)
        self.assertEqual(len(list(third)), n_new)  # the next epoch covers everything again

    def test_resume_accepts_only_an_extension_of_the_checkpoints_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tokens = np.arange(1000) % 50
            for name, train in (("old", tokens[:600]), ("longer", tokens), ("changed", np.r_[tokens[:300], tokens[300:] + 1])):
                root = tmp / name
                root.mkdir()
                (root / "tokenizer.json").write_text("{}")
                write_token_corpus([train], root, "train", 64)
                write_token_corpus([tokens[:100]], root, "validation", 64)
            cli.check_prefix(tmp / "old", tmp / "longer")
            cli.check_prefix(tmp / "old", tmp / "old")
            with self.assertRaises(SystemExit):
                cli.check_prefix(tmp / "old", tmp / "changed")
            with self.assertRaises(SystemExit):
                cli.check_prefix(tmp / "longer", tmp / "old")

    def test_cooldown_continues_a_constant_run_and_decays_linearly_to_the_floor(self):
        cfg = Config(vocab_size=8, dim=16, head_dim=8, n_layers=2, block_size=8, eot_id=0, lr=0.01, warmup=10, cooldown=40, min_lr_ratio=0.1)
        opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=cfg.lr)
        sched = pretrain.cooldown_scheduler(opt, cfg, total_steps=100)["scheduler"]
        lrs = []
        for _ in range(100):
            lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        const = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=cfg.lr)
        csched = pretrain.make_scheduler(const, Config(**{**cfg.__dict__, "cooldown": 0}), 100)["scheduler"]
        for step in range(60):  # up to the decay's start (step 60) it is the constant run's schedule
            self.assertAlmostEqual(lrs[step], const.param_groups[0]["lr"])
            const.step()
            csched.step()
        self.assertAlmostEqual(lrs[60], 0.01)
        self.assertAlmostEqual(lrs[99], 0.001)  # the floor, at the last update
        self.assertTrue(all(a > b for a, b in zip(lrs[60:], lrs[61:])))

    def test_muon_splits_the_parameters_and_resumes(self):
        cfg = Config(vocab_size=8, dim=16, head_dim=8, n_layers=2, block_size=8, eot_id=0, optimizer="muon", lr=0.002, muon_lr=0.004, input_proj=True)
        lit = pretrain.LitGPT(cfg.__dict__ | {})
        lit.trainer = SimpleNamespace(estimated_stepping_batches=100)
        opt = lit.configure_optimizers()["optimizer"]
        muon, adamw = opt.optimizers
        in_muon = {id(p) for g in muon.param_groups for p in g["params"]}
        self.assertEqual(len(in_muon), 14)  # q, k, v, o and the three SwiGLU matrices of 2 blocks
        self.assertFalse({id(lit.net.tok_emb.weight), id(lit.net.in_proj.weight)} & in_muon)  # the embedding and input projection stay on AdamW
        self.assertEqual(sum(p.numel() for g in muon.param_groups for p in g["params"]) + sum(p.numel() for g in adamw.param_groups for p in g["params"]), sum(p.numel() for p in lit.net.parameters()))
        self.assertAlmostEqual(muon.param_groups[0]["lr"] / adamw.param_groups[0]["lr"], 2.0)  # 0.004 vs 0.002, both scaled by the first warmup step
        loss = sum((p**2).sum() for p in lit.net.parameters())
        loss.backward()
        before = [p.detach().clone() for p in lit.net.parameters()]
        opt.step()
        self.assertTrue(all(not torch.equal(a, p) for a, p in zip(before, lit.net.parameters())))
        state = opt.state_dict()
        lit2 = pretrain.LitGPT(cfg.__dict__ | {})
        lit2.trainer = lit.trainer
        opt2 = lit2.configure_optimizers()["optimizer"]
        opt2.load_state_dict(state)
        self.assertEqual(len(opt2.param_groups), len(opt.param_groups))
