import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lightning as L
import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

import cli
import data
import pretrain
from config import Config, EvalConfig
from evaluation import evals
from evaluation import synth
from evaluation.evals import Scorer, cbt_clean, cbt_items, copa_items, eval_identity, lama_items, run_eval, save_task, story_cloze_items, task_mc, winogrande_items
from model import Llama, MoE, mlp_layer
from prep import prepare

from zoo.data.text import write_token_corpus
from zoo.training import ValSchedule


def moe_cfg(**kw) -> Config:
    """A tiny DeepSeekMoE model: 3 layers (the first dense), 8 routed experts of hidden size 24 (top 2) and 1 shared."""
    base = {"vocab_size": 32, "dim": 16, "head_dim": 8, "n_layers": 3, "block_size": 16, "eot_id": 1, "multiple_of": 8, "moe_experts": 8, "moe_top_k": 2, "moe_shared": 1, "moe_expert_mult": 0.5, "moe_impl": "loop"}
    return Config(**(base | kw))


def moe_reference(m: MoE, x: torch.Tensor) -> torch.Tensor:
    """What a MoE layer computes, one token and one expert at a time."""
    flat = x.reshape(-1, x.shape[-1])
    weight, picked = (flat @ m.gate.weight.T).softmax(-1).topk(m.top_k, dim=-1)
    rows = []
    for t in range(len(flat)):
        y = m.shared(flat[t]) if m.shared is not None else torch.zeros_like(flat[t])
        for w, e in zip(weight[t], picked[t]):
            y = y + w * (m.experts.w2[e] @ (F.silu(m.experts.w1[e] @ flat[t]) * (m.experts.w3[e] @ flat[t])))
        rows.append(y)
    return torch.stack(rows).view_as(x)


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

    def test_a_shared_plan_gives_the_scores_of_a_fresh_one_and_is_built_once(self):
        cfg = Config(vocab_size=32, dim=16, head_dim=8, n_layers=2, block_size=16, eot_id=1)
        torch.manual_seed(0)
        gen = np.random.default_rng(1)
        contexts = [gen.integers(2, 32, n).tolist() for n in (3, 9, 1, 14, 5)]
        continuations = [gen.integers(2, 32, n).tolist() for n in (4, 2, 20, 1, 6)]
        built = []
        original = Scorer.plan

        def counting(self, ctxs, conts):
            built.append(1)
            return original(self, ctxs, conts)

        scorers = []
        for _ in range(2):  # two models of one tokenizer: the weights differ, the texts do not
            sc = Scorer.__new__(Scorer)
            sc.net, sc.bs, sc.eot, sc.batch_tokens, sc.device, sc.bf16, sc.rows = Llama(cfg).eval(), 16, 1, 40, torch.device("cpu"), False, 256
            scorers.append(sc)
        with patch.dict(evals._CACHE, clear=True), patch.object(Scorer, "plan", counting):
            fresh = [sc.score(contexts, continuations, "fresh") for sc in scorers]  # no key: planned every time
            self.assertEqual(len(built), 2)
            shared = [sc.score(contexts, continuations, "shared", ("texts", 1)) for sc in scorers]
            self.assertEqual(len(built), 3)  # once for both
            other = scorers[0].score(contexts, continuations, "other", ("texts", 2))  # another key, another plan
            self.assertEqual(len(built), 4)
        for (lp, ok), (lp2, ok2) in zip(fresh, shared):
            np.testing.assert_array_equal(lp, lp2)
            np.testing.assert_array_equal(ok, ok2)
        np.testing.assert_array_equal(other[0], fresh[0][0])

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
        from prep import prepare

        ref = "The Valkyria Chronicles III game was released in Japan in 2011 , and sold 1 @,@ 000 copies in the first week after launch ."
        copy = "Released in Japan in 2011, the game sold 1,000 copies. Note: the Valkyria Chronicles III game was released in Japan in 2011 , and sold 1,000 copies in the first week after launch!"
        other = "A completely different paragraph about rivers, mountains and the weather in the northern part of the country, written without any shared run of words."
        refs = np.unique(prepare.ngram_hashes(prepare.words(ref), 13))
        self.assertGreater(len(refs), 0)
        drop = prepare.Decontaminator.__new__(prepare.Decontaminator)
        drop.n, drop.ref = 13, refs
        self.assertGreaterEqual(drop.overlap(copy), 3)
        self.assertEqual(drop.overlap(other), 0)
        self.assertEqual(drop.overlap("a b"), 0)  # shorter than one n-gram
        self.assertEqual(drop.overlap(ref), len(refs))  # a reference's own n-grams, at the edge of the sorted array too

    def test_eval_keeps_completed_tasks_and_separates_models_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "first.ckpt"
            path.write_bytes(b"first checkpoint")
            cfg = EvalConfig(ckpts=(path,), tasks=("val", "piqa"), wandb=False)
            key, _ = eval_identity(path, cfg)
            model = SimpleNamespace(cfg=Config(), tokens_seen=100)
            with patch("evaluation.evals.get_device", return_value=torch.device("cpu")), patch("evaluation.evals.load_scoring_model", return_value=model), \
                    patch("evaluation.evals.Scorer"), patch("evaluation.evals.run_task", side_effect=[{"acc": 0.7}, RuntimeError("failed task")]):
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

    def test_skip_saved_scores_only_the_tasks_without_a_saved_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "first.ckpt"
            path.write_bytes(b"first checkpoint")
            cfg = EvalConfig(ckpts=(path,), tasks=("val", "piqa"), wandb=False)
            key, info = eval_identity(path, cfg)
            save_task(root, key, info, "val", {"acc": 0.7}, latest=True)
            model = SimpleNamespace(cfg=Config(), tokens_seen=100)
            for skip, expected in ((True, ["piqa"]), (False, ["val", "piqa"])):
                cfg.skip_saved = skip
                scored = []
                with patch("evaluation.evals.get_device", return_value=torch.device("cpu")), patch("evaluation.evals.load_scoring_model", return_value=model), patch("evaluation.evals.Scorer"), \
                        patch("evaluation.evals.run_task", side_effect=lambda sc, task, cfg: scored.append(task) or {"acc": 0.5}):
                    run_eval(cfg)
                self.assertEqual(scored, expected)
            self.assertEqual(json.loads((root / "eval" / f"{key}.json").read_text())["tasks"], {"val": {"acc": 0.5}, "piqa": {"acc": 0.5}})  # the second run re-scored val

    def test_truncated_bpe_is_the_tokenizer_that_training_at_that_size_makes(self):
        text = "\n".join(f"the quick brown fox {i % 7} jumps over {i % 13} lazy dogs while a cat watches the {i % 5} birds" for i in range(400))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.txt"
            path.write_text(text)
            big = prepare.train_bpe([path], 420)
            small = prepare.train_bpe([path], 300)
            vocab, merges = prepare.truncate_bpe(*big, 300)
            self.assertEqual(vocab, small[0])
            self.assertEqual(merges, small[1])
            with self.assertRaises(ValueError):
                prepare.truncate_bpe(*big, 258)

    def test_mix_plan_has_the_weights_never_repeats_a_window_and_is_a_pure_function_of_the_seed(self):
        plan = data.mix_plan([1000, 300], [0.5, 0.5], seed=3)
        self.assertEqual(len(plan), 600)  # the 300-window source limits the epoch: 300 / 0.5
        self.assertEqual(len(np.unique(plan)), len(plan))
        self.assertEqual(int((plan < 1000).sum()), 300)
        np.testing.assert_array_equal(plan, data.mix_plan([1000, 300], [0.5, 0.5], seed=3))
        self.assertFalse(np.array_equal(plan, data.mix_plan([1000, 300], [0.5, 0.5], seed=4)))
        one = data.mix_plan([50], [1.0], seed=0)
        self.assertEqual(sorted(one.tolist()), list(range(50)))

    def test_mix_windows_read_each_source_by_its_plan_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = {}
            for name, offset in (("a", 0), ("b", 1000)):
                root = Path(tmp) / name
                write_token_corpus([np.arange(offset, offset + 41)], root, "train", 2000)
                roots[name] = root
            ds = data.MixWindows(roots, {"a": 0.5, "b": 0.5}, 8, seed=0)  # 5 windows each
            self.assertEqual(len(ds), 10)
            firsts = sorted(int(ds[i][0]) for i in range(len(ds)))
            self.assertEqual(firsts, [0, 8, 16, 24, 32, 1000, 1008, 1016, 1024, 1032])
            self.assertEqual(ds.shares(), {"a": 0.5, "b": 0.5})

    def test_tokenizer_comes_from_the_set_and_falls_back_to_the_corpus_copy(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(data, "DATA_ROOT", Path(tmp)):
            cfg = Config(tokenizer="t", vocab_size=512, mix="a")
            corpus = data.corpus_root(cfg)
            corpus.mkdir(parents=True)
            (corpus / "tokenizer.json").write_text("{}")
            seen = []
            with patch.object(data.gt, "Tokenizer", side_effect=seen.append):
                data.load_tokenizer(cfg)  # the set is not on this machine
                (data.tokenizer_dir("t")).mkdir(parents=True)
                (data.tokenizer_dir("t") / "tokenizer-512.json").write_text("{}")
                data.load_tokenizer(cfg)
            self.assertEqual(seen, [corpus / "tokenizer.json", data.tokenizer_dir("t") / "tokenizer-512.json"])

    def test_mix_weights_normalise_and_validation_sources_default_to_the_mix(self):
        cfg = Config(mix="a=3,b=1")
        self.assertEqual(cfg.mix_weights, {"a": 0.75, "b": 0.25})
        self.assertEqual(cfg.val_names, ["a", "b"])
        self.assertEqual(Config(mix="a", val_sources="a,c").val_names, ["a", "c"])
        with self.assertRaises(ValueError):
            Config(mix="a=0").mix_weights

    def test_repetition_penalty_divides_positive_and_multiplies_negative_logits_of_seen_tokens(self):
        model = Llama(Config(vocab_size=6, dim=16, head_dim=8, n_layers=1, block_size=8, eot_id=5)).eval()
        fixed = torch.tensor([[3.0, 2.0, -1.0, -2.0, 0.5, -9.0]])
        model.logits = lambda h: fixed.clone()  # token 0 leads; tokens 0 (positive) and 2 (negative) are in the prompt
        prompt = torch.tensor([[0, 2]])
        self.assertEqual(model.generate(prompt, 1, temperature=0)[0, -1].item(), 0)
        self.assertEqual(model.generate(prompt, 1, temperature=0, repetition_penalty=1.0)[0, -1].item(), 0)
        self.assertEqual(model.generate(prompt, 1, temperature=0, repetition_penalty=2.0)[0, -1].item(), 1)  # 0 -> 1.5 < 2
        self.assertEqual(model.generate(prompt, 1, temperature=0, repetition_penalty=1e6)[0, -1].item(), 1)

    def test_public_task_items_follow_the_harness_formats(self):
        copa = copa_items([{"premise": "The man turned on the faucet.", "choice1": "The toilet filled with water.", "choice2": "Water flowed from the spout.", "question": "effect", "label": 1},
                           {"premise": "My body cast a shadow.", "choice1": "The sun was rising.", "choice2": "The grass was cut.", "question": "cause", "label": 0}])
        self.assertEqual(copa[0], ("The man turned on the faucet therefore", ["the toilet filled with water.", "water flowed from the spout."], 1, ""))
        self.assertEqual(copa[1][0], "My body cast a shadow because")
        (prompts, answers, gold, _), = winogrande_items([{"sentence": "Sarah was a much better surgeon than Maria so _ always got the easier cases.", "option1": "Sarah", "option2": "Maria", "answer": "2"}])
        self.assertEqual(prompts, ["Sarah was a much better surgeon than Maria so Sarah", "Sarah was a much better surgeon than Maria so Maria"])
        self.assertEqual((answers, gold), (["always got the easier cases."] * 2, 1))
        sc = story_cloze_items([{"input_sentence_1": "A.", "input_sentence_2": "B.", "input_sentence_3": "C.", "input_sentence_4": "D.", "sentence_quiz1": "x.", "sentence_quiz2": "y.", "answer_right_ending": "2"}])
        self.assertEqual(sc, [("A. B. C. D.", ["x.", "y."], 1, "")])
        self.assertEqual(cbt_clean("-LRB- 3 -RRB- She said , ` I do n't know , ' and left ."), '(3) She said, "I don\'t know," and left.')
        (story, endings, gold, _), = cbt_items([{"sentences": ["One .", "Two ."], "question": "The XXXXX ran ? '", "options": ["cat", "dog"], "answer": "dog"}])
        self.assertEqual((story, endings, gold), ("One. Two.", ['The cat ran?"', 'The dog ran?"'], 1))

    def test_lama_items_are_deduplicated_per_fact_and_keep_the_object_first(self):
        n = 30
        facts = {"sub_uri": [f"s{i % n}" for i in range(2 * n)], "predicate_id": ["P1"] * (2 * n), "obj_uri": [f"o{i % n}" for i in range(2 * n)],
                 "sub_label": [f"Sub{i % n}" for i in range(2 * n)], "obj_label": [f"Obj{i % n}" for i in range(2 * n)], "template": ["[X] is located in [Y] ."] * (2 * n)}  # every fact twice
        items = lama_items(facts)
        self.assertEqual(len(items), n)
        prompt, sentences, gold, rel = items[0]
        self.assertEqual((prompt, gold, rel, len(sentences)), ("", 0, "P1", 10))
        self.assertTrue(sentences[0].endswith(" is located in " + sentences[0].split(" is located in ")[1]) and sentences[0].endswith("."))
        self.assertEqual(len({s.split(" is located in ")[1] for s in sentences}), 10)
        self.assertEqual(lama_items(facts), items)  # seeded

    def test_task_mc_scores_a_context_per_answer_and_no_space_after_an_empty_prompt(self):
        class Fake:
            eot, bs = 0, 64
            ident = ("fake",)
            seen = []

            def encode(self, text):
                return [ord(c) % 50 + 1 for c in text]

            def score(self, ctxs, conts, label, plan_key=None):
                self.seen = list(zip(ctxs, conts))
                return np.array([-1.0, -3.0, -2.0, -2.5]), np.zeros(4, dtype=bool)

        sc = Fake()
        items = [(["ab", "cd"], ["x", "x"], 0, ""), ("", ["ef", "gh"], 1, "R")]
        with patch("evaluation.evals.load_mc", return_value=items), patch.dict(evals._CACHE, clear=True):  # the datasets and encodings are cached for the whole process
            result = task_mc(sc, "winogrande", EvalConfig(ckpts=()))
        (c0, k0), (c1, k1), (c2, k2), (c3, k3) = sc.seen
        self.assertEqual((c0, c1), ([0] + sc.encode("ab"), [0] + sc.encode("cd")))
        self.assertEqual((k0, k1), (sc.encode(" x"), sc.encode(" x")))
        self.assertEqual((c2, k2, k3), ([0], sc.encode("ef"), sc.encode("gh")))  # no leading space on a sentence that starts a document
        self.assertEqual((result["n"], result["acc"]), (2, 0.5))  # item 0: -1 beats -3; item 1: gold is the second, -2.5 < -2

    def test_lambada_scores_every_passage_whatever_the_limit(self):
        class Fake:
            eot, bs = 0, 64
            ident = ("fake",)

            def encode(self, text):
                return [ord(c) % 50 + 1 for c in text]

            def score(self, ctxs, conts, label, plan_key=None):
                return np.full(len(ctxs), -1.0), np.ones(len(ctxs), dtype=bool)

        texts = [f"a b c{i} d" for i in range(7)]
        for limit in (0, 3):  # --quick sets 500
            with patch("evaluation.evals.hf_dataset", return_value={"text": texts}), patch.dict(evals._CACHE, clear=True):
                result = evals.task_lambada(Fake(), EvalConfig(ckpts=(), limit=limit))
            self.assertEqual((result["n"], result["acc"]), (7, 1.0), limit)

    def test_the_long_fineweb_source_is_the_same_stream_as_fineweb_edu(self):
        self.assertIs(prepare.SOURCES["fineweb-edu-5b"], prepare.SOURCES["fineweb-edu"])  # same documents and validation set, stored apart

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

    def test_moe_is_off_by_default_and_a_checkpoint_from_before_it_rebuilds_the_dense_model(self):
        cfg = Config(vocab_size=32, dim=16, head_dim=8, n_layers=2, block_size=8, eot_id=1)
        legacy = {k: v for k, v in cfg.__dict__.items() if not k.startswith("moe_")}
        self.assertEqual(Config.from_dict(legacy), cfg)
        self.assertFalse(cfg.moe_layers)
        self.assertEqual(cfg.n_params_active, cfg.n_params)
        names = [n for n, _ in Llama(cfg).named_parameters()]
        self.assertFalse([n for n in names if "experts" in n or "gate" in n])
        self.assertEqual(sum(1 for n in names if n.endswith("mlp.w1.weight")), 2)
        with self.assertRaises(ValueError):
            moe_cfg(moe_top_k=9)
        with self.assertRaises(ValueError):
            moe_cfg(moe_first_dense=3)  # no layer left for the experts

    def test_moe_parameter_and_flop_counts_follow_what_a_token_uses(self):
        cfg = moe_cfg()
        net = Llama(cfg)
        self.assertEqual(cfg.moe_layers, frozenset({1, 2}))
        self.assertEqual(cfg.moe_hidden, 24)
        self.assertEqual(sum(p.numel() for p in net.parameters()), cfg.n_params)
        routed = sum(p.numel() for n, p in net.named_parameters() if ".experts." in n)
        self.assertEqual(cfg.n_params_active, cfg.n_params - routed * (8 - 2) // 8)  # a token skips 6 of the 8 routed experts
        # 6 FLOPs per parameter a token multiplies (router and shared experts included), plus the attention scores
        d, t, layers = cfg.dim, cfg.block_size, cfg.n_layers
        mlp_active = sum(p.numel() * (2 if ".experts." in n else 8) // 8 for n, p in net.named_parameters() if ".mlp." in n)
        self.assertEqual(cfg.train_flops_per_token, 6 * (layers * 4 * d * d + mlp_active + cfg.vocab_size * d) + 12 * layers * t * d)

    def test_moe_layer_sums_the_shared_experts_and_the_top_k_weighted_routed_ones(self):
        torch.manual_seed(0)
        m = mlp_layer(moe_cfg(), 1)
        with torch.no_grad():
            for p in m.parameters():
                p.normal_(std=0.5)  # the init is small enough to hide a wrong term
        for shape in ((2, 1, 16), (3, 5, 16)):  # 2 tokens use at most 4 of the 8 experts: some get no token
            x = torch.randn(shape)
            torch.testing.assert_close(m(x), moe_reference(m, x))
        bare = mlp_layer(moe_cfg(moe_shared=0), 1)
        self.assertIsNone(bare.shared)
        torch.testing.assert_close(bare(x), moe_reference(bare, x))

    def test_grouped_gemm_dispatch_gives_the_loops_values_and_gradients(self):
        torch.manual_seed(1)
        loop = Llama(moe_cfg(moe_impl="loop"))
        grouped = Llama(moe_cfg(moe_impl="grouped"))
        with torch.no_grad():
            for n, p in loop.named_parameters():
                if "mlp" in n and "norm" not in n:
                    p.mul_(8 if "gate" not in n else 4)  # the init is small enough to hide a wrong expert; a sharper router
        grouped.load_state_dict(loop.state_dict())
        idx = torch.randint(2, 32, (2, 9))
        probe = torch.randn(2, 9, 16)  # not h.pow(2).sum(): after the final RMSNorm that is constant, and its gradient only rounding noise
        outs = []
        for net in (loop, grouped):
            net.zero_grad()
            h = net(idx)
            (h * probe).sum().backward()
            outs.append((h, {n: p.grad for n, p in net.named_parameters()}))
        torch.testing.assert_close(outs[0][0], outs[1][0])
        for n, g in outs[0][1].items():
            torch.testing.assert_close(outs[1][1][n], g, rtol=1e-4, atol=1e-5 * float(g.abs().max()))  # float rounding, relative to the tensor's size: a wrong expert is off by O(1)
        self.assertTrue(all(g.abs().sum() > 0 for n, g in outs[0][1].items() if ".experts." in n))  # every stacked expert tensor is trained

    def test_moe_balance_loss_is_one_when_the_router_is_even_and_experts_over_top_k_when_it_collapses(self):
        m = mlp_layer(moe_cfg(), 1)
        with torch.no_grad():
            m.gate.weight.zero_()
        stats = []
        m(torch.randn(2, 6, 16), stats)
        self.assertAlmostEqual(float(stats[0][0]), 1.0, places=5)  # equal scores: sum_i f_i P_i = (1/E) sum_i f_i = 1 whichever experts the ties pick
        with torch.no_grad():
            m.gate.weight[:2] = 4.0  # with all-ones input every token scores experts 0 and 1 far above the rest, equally
        stats = []
        m(torch.ones(2, 6, 16), stats)
        self.assertAlmostEqual(float(stats[0][0]), 8 / 2, places=4)  # f = E/k on two experts, P = 1/2 on each
        self.assertAlmostEqual(float(stats[0][1]), 8 / 2 - 1, places=4)  # the two experts carry 12 of the 12 tokens' slots each, against a mean of 3

    def test_moe_balance_loss_trains_the_routers_and_leaves_the_cross_entropy_alone(self):
        torch.manual_seed(2)
        lit = pretrain.LitGPT(moe_cfg().__dict__ | {})
        window = torch.randint(2, 32, (2, 17))
        ce, balance, imbalance = lit.lm_loss(window, moe=True)
        torch.testing.assert_close(ce, lit.lm_loss(window))
        self.assertGreaterEqual(float(balance), len(lit.cfg.moe_layers) * 0.99)  # at least 1 per MoE layer
        self.assertGreaterEqual(float(imbalance), 0.0)
        balance.backward()
        grads = {n for n, p in lit.net.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        self.assertTrue({f"blocks.{i}.mlp.gate.weight" for i in (1, 2)} <= grads)  # every router learns from it
        # a router reads the hidden state, so what comes before the last one is trained through it too, but the last MoE layer's experts come after it
        self.assertFalse([n for n in grads if n.startswith("blocks.2.mlp.") and "gate" not in n], sorted(grads))

    def test_grouped_dispatch_is_one_static_graph_and_the_loop_does_not_recompile_per_batch(self):
        def graphs(impl: str, fullgraph: bool, batches: int) -> int:
            torch._dynamo.reset()
            count = []
            net = Llama(moe_cfg(moe_impl=impl))
            compiled = torch.compile(net, backend=lambda gm, _: (count.append(1), gm.forward)[1], fullgraph=fullgraph, dynamic=False)
            for _ in range(batches):  # new tokens, so new routing and new expert counts, in the same shape
                compiled(torch.randint(2, 32, (2, 12)), moe_stats=True)
            return len(count)

        self.assertEqual(graphs("grouped", True, 3), 1)  # no host sync, no data-dependent shape: it traces without a graph break
        self.assertEqual(graphs("loop", False, 1), graphs("loop", False, 4))  # its split sizes vary with the batch, so it stays out of the compiled graph

    def test_a_moe_model_uses_cuda_graphs_only_when_its_experts_do_not_sync_with_the_host(self):
        def cudagraphs(**kw) -> bool:
            lit = pretrain.LitGPT(moe_cfg(compile=True, **({"global_batch": 16, "batch_size": 1} | kw)).__dict__ | {})  # 16 tokens a step and a micro-batch: no accumulation
            with patch.object(pretrain, "compile_") as compile_:
                lit.setup("fit")
            return compile_.call_args.kwargs["cudagraphs"]

        self.assertTrue(cudagraphs(moe_experts=0))  # dense: graphs
        self.assertFalse(cudagraphs(moe_impl="grouped"))  # grouped_mm syncs with the host on some GPUs, which a CUDA graph cannot capture
        self.assertFalse(cudagraphs(moe_impl="loop"))  # it reads the counts on the host
        if importlib.util.find_spec("triton"):  # building a `triton` model imports the kernels
            self.assertTrue(cudagraphs(moe_impl="triton"))  # the Triton GEMM keeps the offsets on the device
        self.assertFalse(cudagraphs(moe_experts=0, global_batch=32))  # gradient accumulation, as before

    def test_moe_cache_and_full_forward_agree(self):
        torch.manual_seed(17)
        idx = torch.tensor([[1, 2, 0, 3, 4, 0, 5], [2, 0, 3, 4, 0, 5, 6]])
        model = Llama(moe_cfg(block_size=8, doc_mask=True)).eval()
        with torch.inference_mode():
            cache = [{} for _ in model.blocks]
            torch.testing.assert_close(model(idx[:, :3], cache), model(idx[:, :3]))
            for stop in range(4, idx.shape[1] + 1):
                torch.testing.assert_close(model(idx[:, stop - 1 : stop], cache)[:, 0], model(idx[:, :stop])[:, -1])

    def test_muon_leaves_the_routed_experts_and_routers_to_adamw(self):
        cfg = moe_cfg(optimizer="muon", lr=0.002)
        lit = pretrain.LitGPT(cfg.__dict__ | {})
        lit.trainer = SimpleNamespace(estimated_stepping_batches=100)
        opt = lit.configure_optimizers()["optimizer"]
        muon, adamw = opt.optimizers
        names = {id(p): n for n, p in lit.net.named_parameters()}
        in_muon = {names[id(p)] for g in muon.param_groups for p in g["params"]}
        self.assertEqual(len(in_muon), 3 * 4 + 3 + 2 * 3)  # attention of 3 blocks, the dense MLP, the shared experts of 2 blocks
        self.assertFalse([n for n in in_muon if "experts" in n or "gate" in n])
        decayed = {names[id(p)] for g in adamw.param_groups if g["weight_decay"] for p in g["params"]}
        self.assertTrue({"blocks.1.mlp.experts.w1", "blocks.1.mlp.gate.weight"} <= decayed)  # stacked experts are 3D: still weight-decayed matrices
        sum((p**2).sum() for p in lit.net.parameters()).backward()
        opt.step()

    def test_resume_treats_a_flag_the_checkpoint_predates_as_its_default(self):
        dense = Config(vocab_size=32, dim=16, head_dim=8, n_layers=3, block_size=16, eot_id=1)
        legacy = {k: v for k, v in dense.__dict__.items() if not k.startswith("moe_")}
        self.assertEqual(cli.resume_mismatches(legacy, dense), [])
        moe = moe_cfg()
        bad = cli.resume_mismatches(legacy, moe)
        self.assertIn("--moe-experts: checkpoint 0, now 8", bad)
        self.assertEqual(cli.resume_mismatches(moe.__dict__, moe), [])
        self.assertEqual(cli.resume_mismatches(moe.__dict__ | {"moe_top_k": 3}, moe), ["--moe-top-k: checkpoint 3, now 2"])

    def test_tokens_per_param_sets_the_steps(self) -> None:
        """A token budget is steps x global_batch = ratio x parameters: the total with the embedding for a dense model, the active ones for a MoE."""
        many = 10**9  # a corpus too big to cap it
        dense = Config(vocab_size=32, dim=16, head_dim=8, n_layers=2, block_size=16, eot_id=1, multiple_of=8, global_batch=256, batch_size=16, val_every=10, tokens_per_param=40.0)
        self.assertEqual(dense.n_params_active, dense.n_params)
        steps = dense.budget_steps(many)
        self.assertEqual(steps, int(40 * dense.n_params / 256) // 10 * 10)
        self.assertLess(abs(steps * 256 / dense.n_params - 40), 10 * 256 / dense.n_params + 1)  # within one validation interval of 40 tokens per parameter
        self.assertNotEqual(steps, int(40 * dense.n_params_body / 256) // 10 * 10)  # not the body count: the embedding is in
        moe = moe_cfg(global_batch=256, batch_size=16, val_every=10, tokens_per_param=40.0)
        self.assertLess(moe.n_params_active, moe.n_params)
        self.assertEqual(moe.budget_steps(many), int(40 * moe.n_params_active / 256) // 10 * 10)
        capped = Config(**(dense.__dict__ | {"tokens_per_param": 1e6}))
        self.assertEqual(capped.budget_steps(256 * 100 + 1), 100)  # one pass: 1,600 windows, 16 per step (one micro-batch of 16 x 16 tokens)
        with self.assertRaises(ValueError):
            Config(**(dense.__dict__ | {"max_flops": 1e12}))  # both budgets set


@unittest.skipUnless(torch.cuda.is_available(), "the scoring kernels are Triton")
class ScoringKernelTests(unittest.TestCase):
    def test_nll_hits_match_the_float32_reference(self):
        from nll import nll_hits, nll_hits_unfused

        g = torch.Generator(device="cuda").manual_seed(0)
        for rows, dim, vocab in ((600, 48, 1000), (129, 130, 777), (2049, 64, 4096)):  # sizes that are not multiples of the tiles, a dim of 130, several row chunks for the unfused path
            h = torch.randn(rows, dim, device="cuda", generator=g).to(torch.bfloat16)
            w = torch.randn(vocab, dim, device="cuda", generator=g).to(torch.bfloat16)
            y = torch.randint(0, vocab, (rows,), device="cuda", generator=g)
            logits = h.float() @ w.float().T
            ref_nll, ref_hit = F.cross_entropy(logits, y, reduction="none"), logits.argmax(-1) == y
            for nll, hit in (nll_hits(h, w, y), nll_hits_unfused(h, w, y, max_logits=1 << 14)):
                torch.testing.assert_close(nll, ref_nll, atol=2e-3, rtol=0)
                self.assertTrue(torch.equal(hit, ref_hit))

    def test_nll_hit_is_the_first_index_of_a_tied_maximum(self):
        from nll import nll_hits

        h = torch.ones(5, 16, device="cuda", dtype=torch.bfloat16)
        w = torch.zeros(300, 16, device="cuda", dtype=torch.bfloat16)  # every class has the same logit: the first index, 0, is the prediction, across several tiles of classes
        y = torch.tensor([0, 1, 127, 128, 299], device="cuda")
        nll, hit = nll_hits(h, w, y)
        self.assertEqual(hit.tolist(), [True, False, False, False, False])
        torch.testing.assert_close(nll, torch.full((5,), math.log(300), device="cuda"), atol=1e-5, rtol=0)

    def test_fused_rope_is_bit_identical_and_restores_the_eager_function(self):
        from nll import fused_rope, rope_bf16

        from zoo.nn import rope

        eager = rope.apply_rope
        cos, sin = (t.cuda()[:37] for t in rope.rope_tables(32, 64, 10000.0))
        x = (torch.randn(3, 37, 5, 32, device="cuda") * 3).to(torch.bfloat16).transpose(1, 2)  # the attention's layout: a transposed view
        self.assertTrue(torch.equal(rope_bf16(x, cos, sin), eager(x, cos, sin)))
        self.assertTrue(torch.equal(rope_bf16(x.contiguous(), cos, sin), eager(x.contiguous(), cos, sin)))
        x32 = x.float()  # not bf16: the eager function
        self.assertTrue(torch.equal(rope_bf16(x32, cos, sin), eager(x32, cos, sin)))
        with fused_rope():
            self.assertIs(rope.apply_rope, rope_bf16)
        self.assertIs(rope.apply_rope, eager)

    def test_fused_swiglu_matches_the_two_matmuls_and_the_product(self):
        from nll import swiglu_bf16

        g = torch.Generator(device="cuda").manual_seed(0)

        def case(rows, dim, hidden):
            x = torch.randn(rows, dim, device="cuda", generator=g).to(torch.bfloat16)
            w1 = (torch.randn(hidden, dim, device="cuda", generator=g) * 0.2).to(torch.bfloat16)
            w3 = (torch.randn(hidden, dim, device="cuda", generator=g) * 0.2).to(torch.bfloat16)
            return x, w1, w3, F.silu(F.linear(x, w1)) * F.linear(x, w3), F.silu(x.float() @ w1.float().T) * (x.float() @ w3.float().T)

        for rows, dim, hidden in ((387, 48, 128), (1000, 64, 192), (257, 128, 96)):  # a hidden size is a multiple of `multiple_of` (32); rows and dim need not fit the tiles
            x, w1, w3, ref, _ = case(rows, dim, hidden)
            self.assertTrue(torch.equal(swiglu_bf16(x, w1, w3), ref))  # the same bf16 values as the matmuls and the product give
        x, w1, w3, ref, exact = case(257, 130, 33)  # a hidden size cuBLAS does not align: it takes another kernel, so only the float32 result is the yardstick
        torch.testing.assert_close(swiglu_bf16(x, w1, w3).float(), exact, atol=0.03 * exact.abs().max().item(), rtol=0)
        self.assertEqual(swiglu_bf16(x.reshape(1, 257, 130), w1, w3).shape, (1, 257, 33))

    def test_add_rmsnorm_matches_the_eager_add_and_norm(self):
        from model import RMSNorm
        from nll import add_rmsnorm_bf16

        norm = RMSNorm(48, 1e-5).cuda()  # 48: not a power of two
        norm.weight.data.uniform_(0.5, 1.5)
        for x_dtype in (torch.float32, torch.bfloat16):  # the fp32 residual stream of autocast, and a bf16 one
            x = (torch.randn(7, 11, 48, device="cuda") * 3).to(x_dtype)
            h = torch.randn(7, 11, 48, device="cuda").to(torch.bfloat16)
            total, out = add_rmsnorm_bf16(x, h, norm.weight, norm.eps)
            ref_total = x + h
            self.assertEqual(total.dtype, ref_total.dtype)
            self.assertTrue(torch.equal(total, ref_total))  # the sum is exact: both add in float32 and round to the dtype of the result
            ref = norm(ref_total).to(torch.bfloat16)  # what an autocast linear receives
            self.assertLess((out.float() - ref.float()).abs().max().item(), 0.05 * ref.float().abs().max().item())

    def test_fused_norms_match_the_eager_ones_under_autocast(self):
        from nll import fuse_norms

        cfg = Config(vocab_size=64, dim=48, head_dim=16, n_layers=3, block_size=32, eot_id=1)  # 48: not a power of two
        net = Llama(cfg).cuda().eval()
        for norm in [net.norm] + [n for b in net.blocks for n in (b.attn_norm, b.mlp_norm)]:
            norm.weight.data.uniform_(0.5, 1.5)
        ids = torch.randint(0, 64, (4, 32), device="cuda")
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            ref = net(ids).float()
            fuse_norms(net)
            out = net(ids).float()
        self.assertEqual(out.shape, ref.shape)
        self.assertLess((out - ref).abs().max().item(), 0.1 * ref.abs().max().item())
        self.assertLess((out - ref).abs().mean().item(), 0.01 * ref.abs().mean().item())


@unittest.skipUnless(torch.cuda.is_available(), "the grouped GEMM is Triton")
class TritonExpertsTests(unittest.TestCase):
    def test_grouped_gemm_matches_a_per_expert_reference_in_values_and_gradients(self):
        from zoo.kernels.gmm import grouped_gemm

        cases = [  # (experts, n, k, rows of each expert): ragged groups, empty experts, one expert with everything, sizes that are not a tile, a token or two (decoding)
            (8, 256, 384, [5, 130, 0, 257, 33, 1, 700, 64]),
            (8, 256, 384, [0, 0, 0, 1000, 0, 0, 0, 0]),
            (8, 24, 16, [3, 0, 9, 17, 5, 0, 1, 11]),
            (6, 40, 72, [20, 0, 41, 7, 100, 3]),
            (32, 256, 384, [1, 0, 0, 1] + [0] * 27 + [1]),
            (4, 384, 256, [3072, 3071, 3073, 3072]),
        ]
        for dtype in (torch.bfloat16, torch.float16):
            for e, n, k, counts in cases:
                with self.subTest(dtype=dtype, experts=e, n=n, k=k, counts=counts[:4]):
                    g = torch.Generator(device="cuda").manual_seed(0)
                    c = torch.tensor(counts, device="cuda")
                    m = int(c.sum())
                    x = torch.randn(m, k, device="cuda", generator=g).to(dtype).requires_grad_()
                    w = (torch.randn(e, n, k, device="cuda", generator=g) * 0.1).to(dtype).requires_grad_()
                    dy = torch.randn(m, n, device="cuda", generator=g).to(dtype)
                    y = grouped_gemm(x, w, c.cumsum(0).to(torch.int32))
                    y.backward(dy)
                    xr, wr = x.detach().float().requires_grad_(), w.detach().float().requires_grad_()
                    ends = c.cumsum(0).tolist()
                    yr = torch.cat([xr[a:b] @ wr[i].T for i, (a, b) in enumerate(zip([0] + ends[:-1], ends))])
                    yr.backward(dy.float())
                    for got, want in ((y, yr), (x.grad, xr.grad), (w.grad, wr.grad)):
                        self.assertLess(float((got.float() - want).abs().max() / want.abs().max()), 1e-2)

    def test_routed_mlp_matches_a_reference_in_values_and_every_gradient(self):
        self.check_routed_mlp(lambda dtype: torch.float32)

    def test_routed_mlp_in_the_compute_dtype_matches_the_reference_too(self):  # what the model asks for: the backward then gathers half-size gradients
        self.check_routed_mlp(lambda dtype: dtype)

    def check_routed_mlp(self, out_dtype_of):
        from zoo.kernels.gmm import routed_mlp

        def routing(t, e, k, bias, generator):
            scores = (torch.randn(t, e, device="cuda", generator=generator) + bias).softmax(-1)
            weight, picked = scores.topk(k, dim=-1)
            flat = picked.reshape(-1)
            order = flat.argsort(stable=True)
            back = torch.empty_like(order).scatter_(0, order, torch.arange(len(order), device="cuda"))
            return weight.reshape(-1).contiguous(), order, back, torch.bincount(flat, minlength=e)

        def reference(x, weight, order, back, counts, w1, w3, w2, k):  # the experts one at a time on the gathered rows, then the weighted sum of each token's rows
            xs, outs, start = x[order // k], [], 0
            for i, c in enumerate(counts.tolist()):
                xe = xs[start : start + c]
                outs.append((F.silu(xe @ w1[i].T) * (xe @ w3[i].T)) @ w2[i].T)
                start += c
            return (torch.cat(outs)[back].view(-1, k, x.shape[1]) * weight.view(-1, k, 1)).sum(1)

        e_bias = lambda e, kill=(): torch.tensor([-1e9 if i in kill else 0.0 for i in range(e)], device="cuda")  # noqa: E731
        cases = [  # (tokens, experts, top_k, dim, hidden, experts that get nothing)
            (2048, 32, 3, 384, 256, ()),  # the L6 shape
            (1000, 16, 2, 384, 256, (0, 5, 6, 15)),
            (333, 8, 2, 24, 40, ()),  # sizes that are not a tile
            (257, 6, 3, 72, 48, ()),
            (700, 8, 1, 64, 64, ()),  # top 1
            (100, 4, 4, 32, 32, ()),  # every token uses every expert
            (1, 32, 3, 384, 256, ()),  # decoding: fewer rows than experts
            (2, 32, 3, 384, 256, ()),
        ]
        for dtype in (torch.bfloat16, torch.float16):
            for t, e, k, d, h, kill in cases:
                with self.subTest(dtype=dtype, tokens=t, experts=e, top_k=k, dim=d, hidden=h, empty=kill):
                    g = torch.Generator(device="cuda").manual_seed(0)
                    weight, order, back, counts = routing(t, e, k, e_bias(e, kill), g)
                    x = torch.randn(t, d, device="cuda", generator=g).to(dtype).requires_grad_()
                    w1, w3 = ((torch.randn(e, h, d, device="cuda", generator=g) * 0.1).to(dtype).requires_grad_() for _ in range(2))
                    w2 = (torch.randn(e, d, h, device="cuda", generator=g) * 0.1).to(dtype).requires_grad_()
                    weight.requires_grad_()
                    y = routed_mlp(x, order, back, weight, counts.cumsum(0).to(torch.int32), w1, w3, w2, k, out_dtype_of(dtype))
                    self.assertEqual(y.dtype, out_dtype_of(dtype))
                    dy = torch.randn(y.shape, device="cuda", generator=g)
                    y.backward(dy.to(y.dtype))
                    ref = [p.detach().float().requires_grad_() for p in (x, weight, w1, w3, w2)]
                    want_y = reference(ref[0], ref[1], order, back, counts, ref[2], ref[3], ref[4], k)
                    want_y.backward(dy.to(y.dtype).float())
                    for name, got, want in (("y", y, want_y), ("dx", x.grad, ref[0].grad), ("dweight", weight.grad, ref[1].grad), ("dw1", w1.grad, ref[2].grad), ("dw3", w3.grad, ref[3].grad), ("dw2", w2.grad, ref[4].grad)):
                        self.assertLess(float((got.float() - want).abs().max() / (want.abs().max() + 1e-8)), 2e-2, name)

    def test_a_model_with_triton_experts_matches_the_loop_in_loss_and_gradients(self):
        def run(impl: str):
            torch.manual_seed(0)
            net = Llama(moe_cfg(moe_impl=impl, block_size=32)).cuda()
            idx = torch.randint(2, 32, (6, 32), device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, balance, imbalance = net(idx, moe_stats=True)
            (h.float().pow(2).mean() + 0.001 * balance).backward()
            return h.float(), balance, {n: p.grad for n, p in net.named_parameters()}

        h_ref, balance_ref, grads_ref = run("loop")
        h, balance, grads = run("triton")
        torch.testing.assert_close(h, h_ref, atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(balance, balance_ref, atol=1e-3, rtol=1e-3)
        for name, want in grads_ref.items():
            self.assertLess(float((grads[name].float() - want.float()).abs().max() / (want.float().abs().max() + 1e-8)), 3e-2, name)

    def test_triton_experts_run_inside_a_cuda_graph_and_replay_the_same_numbers(self):
        torch.manual_seed(0)
        net = Llama(moe_cfg(moe_impl="triton", block_size=32)).cuda()
        net.compile(mode="reduce-overhead", dynamic=False)  # torch's grouped_mm fails here on sm_120: a copy of its offsets to the host during capture
        idx = torch.randint(2, 32, (6, 32), device="cuda")
        losses = []
        for _ in range(3):  # a warmup, the capture, a replay
            net.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h, balance, imbalance = net(idx, moe_stats=True)
            loss = h.float().pow(2).mean() + 0.001 * balance
            loss.backward()
            losses.append(float(loss.detach()))
        self.assertEqual(losses[0], losses[1])
        self.assertEqual(losses[1], losses[2])

    def test_decoding_one_token_at_a_time_with_triton_experts_matches_the_full_forward(self):
        torch.manual_seed(17)
        idx = torch.tensor([[1, 2, 0, 3, 4, 0, 5], [2, 0, 3, 4, 0, 5, 6]], device="cuda")
        model = Llama(moe_cfg(moe_impl="triton", block_size=8, doc_mask=True)).cuda().eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):  # a token or two per call: far fewer rows than experts
            cache = [{} for _ in model.blocks]
            torch.testing.assert_close(model(idx[:, :3], cache).float(), model(idx[:, :3]).float(), atol=5e-2, rtol=5e-2)
            for stop in range(4, idx.shape[1] + 1):
                torch.testing.assert_close(model(idx[:, stop - 1 : stop], cache)[:, 0].float(), model(idx[:, :stop])[:, -1].float(), atol=5e-2, rtol=5e-2)


class HfDatasetTests(unittest.TestCase):
    def test_a_cached_arrow_file_reads_as_the_rows_of_a_dataset_without_importing_datasets(self):
        import os

        import pyarrow as pa

        with tempfile.TemporaryDirectory() as home:
            folder = Path(home) / "org___toy" / "default" / "0.0.0" / "abc123"
            folder.mkdir(parents=True)
            table = pa.table({"text": ["a", "b", "c", "d"], "label": [0, 1, 2, 3], "nested": [{"x": [1]}, {"x": [2]}, {"x": [3]}, {"x": [4]}]})
            with pa.OSFile(str(folder / "toy-test.arrow"), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
                writer.write_table(table)
            with patch.dict(os.environ, {"HF_DATASETS_CACHE": home}), patch.dict(evals.HF_DATASETS, {"toy": ("org/toy", None, "test")}):
                ds = evals.hf_dataset("toy")
        self.assertIsInstance(ds, evals.ArrowRows)
        self.assertEqual(len(ds), 4)
        self.assertEqual(ds["text"], ["a", "b", "c", "d"])
        self.assertEqual(list(ds)[2], {"text": "c", "label": 2, "nested": {"x": [3]}})
        self.assertEqual([r["label"] for r in ds.select(range(2))], [0, 1])
        self.assertEqual([r["label"] for r in ds.select([3, 0])], [3, 0])


import importlib.util

HAS_HARNESS = importlib.util.find_spec("lm_eval") is not None


@unittest.skipUnless(HAS_HARNESS, "lm-evaluation-harness is in the gpt group: uv run --group gpt")
class OfficialHarnessTests(unittest.TestCase):
    def fake_scorer(self):
        seen = {}

        def score(ctxs, conts, label, plan_key=None):
            seen["ctxs"], seen["conts"] = ctxs, conts
            return np.arange(len(ctxs), dtype=float), np.array([True, False][: len(ctxs)] + [False] * max(0, len(ctxs) - 2))

        return SimpleNamespace(eot=0, encode=lambda text: [ord(c) for c in text], score=score), seen

    def requests(self, *pairs):
        from lm_eval.api.instance import Instance

        return [Instance(request_type="loglikelihood", doc={}, arguments=pair, idx=i) for i, pair in enumerate(pairs)]

    def test_the_adapter_splits_pairs_as_the_harness_does_and_starts_a_document_with_the_end_of_text_token_when_asked(self):
        from evaluation.harness import ScorerLM

        sc, seen = self.fake_scorer()
        out = ScorerLM(sc, add_bos=True).loglikelihood(self.requests(("ab ", "cd"), ("", "xy")), disable_tqdm=True)
        # the trailing space of the context moves to the continuation; an empty context is the end-of-text id alone; none is put twice
        self.assertEqual(seen["ctxs"], [[0, ord("a"), ord("b")], [0]])
        self.assertEqual(seen["conts"], [[ord(" "), ord("c"), ord("d")], [ord("x"), ord("y")]])
        self.assertEqual(out, [(0.0, True), (1.0, False)])
        ScorerLM(sc, add_bos=False).loglikelihood(self.requests(("ab", " cd")), disable_tqdm=True)
        self.assertEqual(seen["ctxs"], [[ord("a"), ord("b")]])  # the harness's own default: no token before the context

    def test_lambada_is_scored_in_full_in_a_call_of_its_own_when_there_is_a_limit(self):
        from evaluation import harness

        calls = []

        def evaluate(lm, tasks, limit):
            calls.append((list(tasks), limit))
            return {t: {"n": 1} for t in tasks}

        sc = SimpleNamespace(eot=0)
        with patch("evaluation.harness.evaluate_official", evaluate):
            both = harness.run_official(sc, ["sciq", "lambada", "piqa"], 500)
            full = harness.run_official(sc, ["sciq", "lambada"], 0)
            no_lambada = harness.run_official(sc, ["sciq"], 500)
            only_lambada = harness.run_official(sc, ["lambada"], 500)
        self.assertEqual(calls, [(["sciq", "piqa"], 500), (["lambada"], 0), (["sciq", "lambada"], 0), (["sciq"], 500), (["lambada"], 0)])
        self.assertEqual((set(both), set(full), set(no_lambada), set(only_lambada)), ({"sciq", "lambada", "piqa"}, {"sciq", "lambada"}, {"sciq"}, {"lambada"}))

    def test_an_official_run_has_its_own_key_and_file_and_marks_the_tasks_it_ran_itself(self):
        results = {"sciq": {"n": 500, "acc": 0.6, "acc_se": 0.02, "acc_norm": 0.5, "acc_norm_se": 0.02, "harness": "lm-eval 9.9"}}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "first.ckpt"
            path.write_bytes(b"first checkpoint")
            ours = EvalConfig(ckpts=(path,), tasks=("val", "sciq"), wandb=False)
            official = EvalConfig(ckpts=(path,), tasks=("val", "sciq"), wandb=False, harness="official")
            with patch("evaluation.harness.official_version", return_value="lm-eval 9.9"):
                key, info = eval_identity(path, ours)
                official_key, official_info = eval_identity(path, official)
                self.assertNotEqual(key, official_key)
                self.assertNotIn("harness", info["settings"])  # the keys of our own runs are the ones they were
                self.assertEqual((official_info["settings"]["harness"], official_info["settings"]["official_bos"]), ("lm-eval 9.9", False))
                self.assertNotEqual(official_key, eval_identity(path, EvalConfig(ckpts=(path,), tasks=("val", "sciq"), wandb=False, harness="official", official_bos=True))[0])
                model = SimpleNamespace(cfg=Config(), tokens_seen=100)
                with patch("evaluation.evals.get_device", return_value=torch.device("cpu")), patch("evaluation.evals.load_scoring_model", return_value=model), patch("evaluation.evals.Scorer"), \
                        patch("evaluation.evals.run_task", return_value={"bpb": 1.2, "loss": 3.7}) as ours_run, patch("evaluation.harness.run_official", return_value=results) as official_run:
                    run_eval(official)
            self.assertEqual(official_run.call_args.args[1], ["sciq"])  # the harness gets the tasks it has ...
            self.assertEqual([c.args[1] for c in ours_run.call_args_list], ["val"])  # ... and we score the rest
            saved = json.loads((root / "eval" / f"{official_key}.json").read_text())["tasks"]
            self.assertEqual(saved["sciq"]["harness"], "lm-eval 9.9")
            self.assertEqual(saved["val"], {"bpb": 1.2, "loss": 3.7, "harness": "ours"})
            self.assertTrue((root / "eval_official.json").is_file())
            self.assertFalse((root / "eval.json").exists())  # our own latest evaluation is left alone


class CachedTests(unittest.TestCase):
    def test_a_key_is_built_once_however_many_threads_ask_for_it(self):
        import time
        from concurrent.futures import ThreadPoolExecutor

        built = []

        def build():
            time.sleep(0.05)
            built.append(1)
            return object()

        key = ("test-built-once",)
        try:
            with ThreadPoolExecutor(4) as pool:
                values = list(pool.map(lambda _: evals.cached(key, build), range(4)))
        finally:
            evals._CACHE.pop(key, None)
        self.assertEqual(len(built), 1)
        self.assertTrue(all(v is values[0] for v in values))

    def test_a_bf16_residual_has_its_own_results_key_and_leaves_the_others_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.ckpt"
            path.write_bytes(b"checkpoint")
            plain, info = eval_identity(path, EvalConfig(ckpts=(path,), wandb=False))
            flagged, flagged_info = eval_identity(path, EvalConfig(ckpts=(path,), wandb=False, bf16_residual=True))
            exact, _ = eval_identity(path, EvalConfig(ckpts=(path,), wandb=False, exact=True))
            exact_flagged, _ = eval_identity(path, EvalConfig(ckpts=(path,), wandb=False, exact=True, bf16_residual=True))
        self.assertNotIn("residual", info["settings"])
        self.assertEqual(flagged_info["settings"]["residual"], "bf16")
        self.assertNotEqual(plain, flagged)
        self.assertEqual(exact, exact_flagged)  # the float32 path has no bf16 residual to flag

    def test_prepare_task_leaves_a_failure_for_the_task_to_report(self):
        cfg = EvalConfig(quick=True, wandb=False)
        with patch.object(evals, "wikitext_docs", side_effect=RuntimeError("no data")):
            evals.prepare_task(SimpleNamespace(ident="x"), "wikitext", cfg)  # raises nothing: the scoring thread meets the same error itself


class EncodeManyTests(unittest.TestCase):
    def test_encode_many_is_encode_of_each_text(self):
        class Tok:
            def encode(self, text):
                return np.array([ord(c) for c in text], dtype=np.uint32)

            def encode_batch_list(self, texts, parallel=None):
                return [[ord(c) for c in t] for t in texts]

        sc = Scorer.__new__(Scorer)
        sc.tok = Tok()
        texts = ["plain text", "", "has <|endoftext|> inside", "<|im_start|>chat<|im_end|>", "<|not special|> stays", "<|endof<|im_end|>text|>"]
        self.assertEqual(sc.encode_many(texts), [sc.encode(t) for t in texts])
        self.assertTrue(all(isinstance(i, int) for i in sc.encode_many(texts)[0]))

        class Sub(Scorer):  # a scorer with its own tokenizer (the HF models) keeps its own `encode`
            def encode(self, text):
                return [len(text)]

        self.assertEqual(Sub.__new__(Sub).encode_many(["ab", "abc"]), [[2], [3]])


class ImportCostTests(unittest.TestCase):
    def test_the_scoring_and_cli_modules_do_not_import_the_heavy_packages(self):
        """`eval` is run once per training run, so its startup counts: Lightning (seconds), and torch._dynamo with torchvision and the distributed package behind it (a second) load only when used."""
        kernels = ", nll" if importlib.util.find_spec("triton") else ""  # the Triton kernels, where Triton exists
        code = f"import sys, cli, loading{kernels}; from evaluation import evals; print(sorted(m for m in ('lightning', 'torchvision', 'torch._dynamo', 'torch.distributed.fsdp', 'torchinfo', 'wandb') if m in sys.modules))"
        out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
        self.assertEqual(out, "[]")


class ValScheduleTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "needs CUDA BF16")
    def test_fused_lightning_clips_once_per_accumulated_update(self):
        from dataclasses import asdict

        norms = []

        class Probe(pretrain.LitGPT):
            def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
                self.assert_fused = optimizer.defaults["fused"]
                super().configure_gradient_clipping(optimizer, gradient_clip_val, gradient_clip_algorithm)
                norms.append(torch.nn.utils.get_total_norm([p.grad for p in self.parameters() if p.grad is not None]).item())

        cfg = self.cfg(optimizer="fused_adamw", compile=False, fp8="off", loss="torch", precision="bf16-mixed",
                       max_steps=2, warmup=0, batch_size=2, global_batch=64, grad_clip=0.01)
        module = Probe(asdict(cfg))
        trainer = L.Trainer(accelerator="gpu", devices=1, precision=cfg.precision, max_steps=2, accumulate_grad_batches=2,
                            gradient_clip_val=cfg.grad_clip, enable_progress_bar=False, enable_model_summary=False,
                            enable_checkpointing=False, logger=False, limit_val_batches=0)
        trainer.fit(module, DataLoader(torch.randint(0, 32, (8, 17)), batch_size=2))
        self.assertTrue(module.assert_fused)
        self.assertEqual(len(norms), 2)
        for norm in norms:
            self.assertAlmostEqual(norm, cfg.grad_clip, places=5)

    def test_fused_adamw_guard_and_clipping(self):
        from dataclasses import asdict

        module = pretrain.LitGPT(asdict(self.cfg(optimizer="fused_adamw")))
        with self.assertRaisesRegex(ValueError, "one CUDA device"):
            module.configure_optimizers()
        params = list(module.parameters())
        opt = torch.optim.AdamW(params)
        for p in params:
            p.grad = torch.full_like(p, 3.0)
        module.configure_gradient_clipping(opt, 0.0, "norm")
        self.assertTrue(all(torch.all(p.grad == 3) for p in params))
        module.configure_gradient_clipping(opt, 0.75, "norm")
        self.assertAlmostEqual(torch.nn.utils.get_total_norm([p.grad for p in params]).item(), 0.75, places=5)
        with self.assertRaisesRegex(ValueError, "norm clipping"):
            module.configure_gradient_clipping(opt, 1.0, "value")

    def test_core_tasks(self):
        from config import CORE_TASKS

        self.assertEqual(set(CORE_TASKS), {"lambada", "blimp", "arc_easy", "arc_challenge", "hellaswag", "piqa", "sciq", "winogrande"})
        self.assertEqual(EvalConfig(tasks=("core", "blimp", "val")).tasks, (*CORE_TASKS, "val"))
        self.assertEqual(EvalConfig(tasks=("core",), quick=True).tasks, CORE_TASKS)

    def test_weighted_validation(self):
        from dataclasses import asdict

        module = pretrain.LitGPT(asdict(self.cfg(sample_tokens=0)))
        module.trainer = SimpleNamespace(
            strategy=SimpleNamespace(reduce=lambda value, reduce_op: value), sanity_checking=True,
        )
        x = torch.zeros(3, 17, dtype=torch.long)
        with patch.object(module, "log") as log, patch.object(module, "lm_loss", side_effect=[torch.tensor(float(v), requires_grad=True) for v in (3, 5)]):
            module.validation_step(x, 0)
            module.validation_step(x[:1], 1)
            self.assertFalse(next(iter(module.val_sums.values()))[0].requires_grad)
            module.on_validation_epoch_end()
            self.assertEqual(dict(c.args for c in log.call_args_list)["val/loss"], 3.5)
            self.assertFalse(module.val_sums)

    def cfg(self, **kw) -> Config:
        return Config(**({"vocab_size": 32, "dim": 16, "head_dim": 8, "n_layers": 2, "block_size": 16, "eot_id": 1, "multiple_of": 8, "val_every": 10, "val_growth": 0.5, "max_steps": 100} | kw))

    def test_val_steps_start_dense_then_spread_and_end_at_the_last_step(self) -> None:
        steps = self.cfg().val_steps
        self.assertEqual(steps[:3], [10, 20, 30])  # val_every apart until a val_growth step is longer
        self.assertEqual(steps[-1], 100)
        gaps = [b - a for a, b in zip([0] + steps, steps)]
        self.assertTrue(all(g >= 10 for g in gaps))
        self.assertEqual(gaps[:-1], sorted(gaps[:-1]))  # never closer again
        self.assertGreater(gaps[-2], gaps[0])
        self.assertEqual(self.cfg(val_growth=0).val_steps, list(range(10, 101, 10)))  # 0 = the old fixed interval
        self.assertEqual(self.cfg(max_steps=7).val_steps, [7])  # shorter than val_every: just the end
        self.assertEqual(self.cfg(val_growth=0, max_steps=110).val_steps, list(range(10, 111, 10)))
        self.assertEqual(self.cfg(val_growth=0, max_steps=103).val_steps, list(range(10, 91, 10)) + [103])  # 100 is within val_every of 103, so it is dropped
        self.assertEqual(self.cfg(max_steps=1000).val_steps[: len(steps) - 1], steps[:-1])  # a longer run validates at the same early steps
        self.assertLess(len(self.cfg(max_steps=100_000).val_steps), 60)  # logarithmic, not 10,000 validations
        with self.assertRaises(ValueError):
            self.cfg(val_growth=-0.1)

    def fit(self, steps: list[int], max_steps: int, ckpt_path: str | None = None, save_to: str | None = None) -> list[int]:
        """Fits a tiny module on CPU with 2 micro-batches per step and returns the optimizer steps it validated after."""
        seen: list[int] = []

        class Tiny(L.LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.w = torch.nn.Linear(2, 1)

            def training_step(self, batch, i):
                return self.w(batch[0]).pow(2).mean()

            def validation_step(self, batch, i):
                self.log("val/loss", self.w(batch[0]).pow(2).mean())

            def on_validation_epoch_end(self) -> None:
                if not self.trainer.sanity_checking:
                    seen.append(self.trainer.global_step)

            def configure_optimizers(self):
                return torch.optim.SGD(self.parameters(), lr=0.01)

        data = TensorDataset(torch.randn(200, 2))
        with tempfile.TemporaryDirectory() as d:
            best = ModelCheckpoint(dirpath=d, monitor="val/loss", mode="min", save_last=True)  # as in make_trainer: it needs val/loss at every validation it sees
            trainer = L.Trainer(
                max_steps=max_steps, accumulate_grad_batches=2, val_check_interval=2, check_val_every_n_epoch=None, limit_val_batches=0.5,
                callbacks=[ValSchedule(steps), best], logger=False, enable_progress_bar=False, enable_model_summary=False, accelerator="cpu",
            )  # fmt: skip
            trainer.fit(Tiny(), DataLoader(data, batch_size=1), DataLoader(data, batch_size=10), ckpt_path=ckpt_path)
            self.assertEqual(trainer.limit_val_batches, 0.5)  # put back for whatever runs after the fit
            self.assertTrue((Path(d) / "last.ckpt").exists())
            if save_to:
                trainer.save_checkpoint(save_to)
        return seen

    def test_validation_runs_after_exactly_the_scheduled_steps(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            ckpt = str(Path(d) / "a.ckpt")
            self.assertEqual(self.fit([3, 7, 12], max_steps=12, save_to=ckpt), [3, 7, 12])
            self.assertEqual(self.fit([15, 20], max_steps=20, ckpt_path=ckpt), [15, 20])  # a resumed run keeps counting from the checkpoint's step


class HFTaskTests(unittest.TestCase):
    def test_hf_runs_leave_out_our_token_sets_and_unbuilt_synthetic_sets(self):
        with tempfile.TemporaryDirectory() as d:
            built, empty = Path(d) / "built", Path(d) / "empty"
            built.mkdir()
            empty.mkdir()
            (built / "manifest.json").write_text("{}")
            tasks = evals.hf_tasks(EvalConfig(ckpts=(), hf=("m",), synth=built), "fineweb-edu-4k")
            self.assertIn("synth_kv", tasks)
            self.assertIn("lama", tasks)
            self.assertNotIn("synth_copy", tasks)
            self.assertNotIn("synth_loop", tasks)
            tasks = evals.hf_tasks(EvalConfig(ckpts=(), hf=("m",), synth=empty), "fineweb-edu-4k")
            self.assertFalse([t for t in tasks if t.startswith("synth")])
            with self.assertRaises(SystemExit):
                evals.hf_tasks(EvalConfig(ckpts=(), hf=("m",), tasks=("synth_copy",)), "fineweb-edu-4k")


class SynthTests(unittest.TestCase):
    META = {"vocab_size": 4096, "special_tokens": {"<|endoftext|>": 256, "<|im_start|>": 257, "<|im_end|>": 258}}  # noqa: RUF012 - read only

    class Bytes:
        """One token per UTF-8 byte, so token counts are byte counts."""

        def encode(self, text):
            return list(text.encode("utf-8"))

        def decode(self, ids):
            return bytes(ids)

    class Stub:
        """A scorer that never loads a model: `score` is a function of the contexts and continuations."""

        eot, bs, bf16, device, root = 256, 2048, False, torch.device("cpu"), None  # no corpus, so no tokenizer to check

        def __init__(self, score=None, net=None):
            self._score, self.net = score, net

        def encode(self, text):
            return list(text.encode("utf-8"))

        def score(self, ctxs, conts, label, plan_key=None):
            return self._score(ctxs, conts)

    @staticmethod
    def prose(rng, docs=40, sentences=30):
        """Sentences of 15 to 20 words that end in a noun, preceded by a varied adjective, so that few bigrams repeat."""
        nouns = ["river", "lamp", "garden", "engine", "letter", "harbour", "bridge", "kettle", "orchard", "meadow", "lantern", "cottage", "shutter"]
        adjectives = ["quiet", "cold", "red", "narrow", "ancient", "gentle", "busy", "sleepy", "tall", "pale", "old", "damp", "bright"]
        verbs = ["carried", "watched", "repaired", "crossed", "painted", "measured", "guarded"]
        places = ["the village", "the coast", "the market", "the old mill", "the north road"]
        pick = lambda xs: xs[int(rng.integers(len(xs)))]
        sentence = lambda: (f"The {pick(nouns)} {pick(verbs)} {pick(places)} beside the {pick(adjectives)} {pick(nouns)} "
                            f"while the {pick(nouns)} {pick(verbs)} near the {pick(adjectives)} {pick(nouns)}.")
        return [" ".join(sentence() for _ in range(sentences)) for _ in range(docs)]

    def build(self, root: Path, n: int = 20):
        tok = self.Bytes()
        docs = self.prose(np.random.default_rng(0))
        val_ids = np.array([t for d in docs for t in tok.encode(d) + [256]], dtype=np.int64)
        tokenizer = root / "tokenizer.json"
        tokenizer.write_text("{}")
        return synth.build(docs=docs, val_ids=val_ids, train_ids=val_ids[: len(val_ids) // 2], tok=tok, meta=self.META, n=n, seed=0,
                           block_size=2048, dataset="test", tokenizer=tokenizer)

    def test_text_and_document_helpers_keep_prose_and_split_at_end_of_text(self):
        self.assertTrue(synth.is_prose("The river carried the lamp near the garden."))
        self.assertFalse(synth.is_prose("see https://example.com for more details now."))
        self.assertFalse(synth.is_prose("Too short."))
        self.assertFalse(synth.is_prose("lowercase starts this sentence and goes on for a while."))
        self.assertEqual(synth.documents([72, 105, 256, 79, 75, 256], 256, self.Bytes()), ["Hi", "OK"])

    def test_local_model_backs_off_and_counts_trigrams_exactly(self):
        lm = synth.LocalLM([1, 2, 3, 1, 2, 4], vocab=5)
        self.assertEqual(lm.prob(1, 2, 3), 0.5)
        self.assertEqual(lm.prob(1, 2, 4), 0.5)
        self.assertLess(lm.prob(4, 4, 4), 0.5)  # unseen: backed off to the unigram, below any seen trigram

    def test_local_model_takes_numpy_token_ids_without_overflowing_its_keys(self):
        ids = np.array([1, 2, 3, 1, 2, 4], dtype=np.uint16)  # the tokenizer's ids: fixed width, so a*V+b overflows unless converted
        lm = synth.LocalLM(ids, vocab=4096)
        self.assertEqual(lm.prob(np.uint16(1), np.uint16(2), np.uint16(3)), 0.5)
        self.assertGreater(lm.prob(np.uint16(1), np.uint16(2), np.uint16(3)), lm.prob(np.uint16(3), np.uint16(3), np.uint16(3)))

    def test_repetition_statistics_count_repeated_4grams_distinct_bigrams_and_loops(self):
        rep4, distinct2 = synth.repetition_stats([1, 2, 3, 4, 1, 2, 3, 4])
        self.assertAlmostEqual(rep4, 0.2)
        self.assertAlmostEqual(distinct2, 4 / 7)
        self.assertTrue(synth.looped(list(range(100)) + list(range(50, 82))))
        self.assertFalse(synth.looped(list(range(200))))

    def test_sets_are_built_with_their_measured_properties(self):
        with tempfile.TemporaryDirectory() as d:
            sets, manifest = self.build(Path(d), n=20)
            self.assertEqual(set(sets), {"synth_kv", "synth_copy", "synth_repetition", "synth_loop", "synth_fact", "synth_lambada"})
            self.assertTrue(sets["synth_kv"] and sets["synth_copy"] and sets["synth_fact"])
            for it in sets["synth_kv"]:
                nominal = int(it["meta"]["bucket"][1:])
                self.assertTrue(nominal - 96 <= it["meta"]["distance_tokens"] <= nominal)
                self.assertEqual(len({len(c) for c in it["candidates"]}), 1)  # candidates with equal token counts
                self.assertIn(it["candidates"][it["gold"]], it["prompt"])  # the value is stated before the question
            for it in sets["synth_copy"]:
                L, k = it["meta"]["length"], it["meta"]["shown"]
                seq = it["prompt_ids"][:L]
                self.assertEqual(it["prompt_ids"][L:], seq[:k])  # the repeat shows the first k tokens again
                self.assertEqual(it["candidate_ids"][it["gold"]][0], seq[k])  # and the next one is the answer
                self.assertEqual(len({c[0] for c in it["candidate_ids"]}), 4)
            for it in sets["synth_fact"]:
                rel = it["meta"]["relation"]
                self.assertIn(it["candidates"][it["gold"]], [a for _, a in synth.FACTS[rel][1]])
                self.assertEqual(len({len(c) for c in it["candidates"]}), 1)
            self.assertEqual(len(sets["synth_loop"]), synth.LOOP_PROMPTS)
            self.assertEqual({len(it["prompt_ids"]) for it in sets["synth_loop"]}, {synth.LOOP_PROMPT_TOKENS})
            self.assertEqual(manifest["sets"]["synth_fact"]["items"], len(sets["synth_fact"]))

    def test_lambada_targets_recur_in_the_passage_and_their_distance_is_bucketed(self):
        with tempfile.TemporaryDirectory() as d, patch.object(synth, "LOCAL_MAX_P", 1.0):
            sets, _ = self.build(Path(d), n=40)
            self.assertTrue(sets["synth_lambada"])
            for it in sets["synth_lambada"]:
                target = it["candidates"][0].strip()
                self.assertRegex(it["prompt"], rf"\b{target}\b")
                self.assertEqual(synth.distance_bucket(it["meta"]["distance_words"]), it["meta"]["bucket"])
                self.assertLessEqual(it["meta"]["prompt_tokens"], synth.MAX_PASSAGE_TOKENS + synth.MAX_PASSAGE_TOKENS // 10)

    def test_sets_are_read_back_only_while_their_digests_match(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "synthetic"
            sets, manifest = self.build(Path(d), n=20)
            synth.write(root, sets, manifest)
            items, digest = synth.read(root, "synth_kv", "hint")
            self.assertEqual(len(items), len(sets["synth_kv"]))
            self.assertEqual(len(digest), 64)
            with (root / "synth_kv.jsonl").open("a") as f:
                f.write("\n")
            with self.assertRaises(SystemExit):
                synth.read(root, "synth_kv", "hint")

    def test_multiple_choice_scores_the_gold_candidate_of_every_item(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "synthetic"
            sets, manifest = self.build(Path(d), n=20)
            synth.write(root, sets, manifest)
            tok = self.Bytes()
            for name in ("synth_kv", "synth_copy"):
                gold = {}
                for it in sets[name]:
                    prompt = it["prompt_ids"] if "prompt_ids" in it else tok.encode(it["prompt"])
                    answer = it["candidate_ids"][it["gold"]] if "candidate_ids" in it else tok.encode(it["candidates"][it["gold"]])
                    gold[(256, *prompt)] = tuple(answer)

                def score(ctxs, conts, gold=gold):
                    return np.array([-1.0 if tuple(c) == gold[tuple(x)] else -5.0 for x, c in zip(ctxs, conts)]), None

                r = evals.task_synth_mc(self.Stub(score), name, EvalConfig(ckpts=(), synth=root))
                self.assertEqual((r["n"], r["skipped"], r["acc"]), (len(sets[name]), 0, 1.0))
                self.assertAlmostEqual(r["chance"], 1 / (3 if name == "synth_kv" else 4))

    def test_repetition_gain_is_bits_per_token_saved_against_the_control(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "synthetic"
            sets, manifest = self.build(Path(d), n=20)
            synth.write(root, sets, manifest)

            def score(ctxs, conts):  # the control context (every sixth) costs twice as much per token as a copy
                return np.array([-len(c) * (2.0 if i % (synth.COPIES + 1) == 0 else 1.0) for i, c in enumerate(conts)]), None

            r = evals.task_synth_repetition(self.Stub(score), EvalConfig(ckpts=(), synth=root))
            self.assertAlmostEqual(r["gain_bits"], 1 / math.log(2))
            self.assertAlmostEqual(r["base_bits"], 2 / math.log(2))
            self.assertAlmostEqual(r["copy_bits"], 1 / math.log(2))
            self.assertEqual(set(r["gain_by_copies"]), {str(k) for k in range(1, synth.COPIES + 1)})

    def test_loop_metrics_see_a_cycle_in_greedy_continuations(self):
        class Cycle:
            def generate(self, idx, n, temperature):
                return torch.cat([idx, torch.tensor([7, 8, 9, 10]).repeat(n // 4).expand(idx.shape[0], -1)], dim=1)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "synthetic"
            sets, manifest = self.build(Path(d), n=20)
            synth.write(root, sets, manifest)
            r = evals.task_synth_loop(self.Stub(net=Cycle()), EvalConfig(ckpts=(), synth=root))
            self.assertEqual((r["n"], r["looped"]), (synth.LOOP_PROMPTS, 1.0))
            self.assertGreater(r["rep4"], 0.9)
            self.assertLess(r["distinct2"], 0.1)


@unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("torchao"), "float8 needs a CUDA GPU and torchao (`uv run --group gpt`)")
class Float8Tests(unittest.TestCase):
    def test_to_float8_swaps_the_block_linears_and_keeps_the_checkpoint_keys(self) -> None:
        for moe in ({}, {"moe_experts": 4, "moe_top_k": 2, "moe_shared": 1, "moe_impl": "loop"}):
            cfg = Config(vocab_size=64, dim=64, head_dim=16, n_layers=2, block_size=16, eot_id=1, multiple_of=16, **moe)
            net = Llama(cfg).cuda()
            keys = sorted(net.state_dict())
            pretrain.to_float8(net, "tensorwise")
            kinds = {n: type(m).__name__ for n, m in net.named_modules()}
            self.assertIn("Float8Linear", kinds.values())
            self.assertEqual(sorted(net.state_dict()), keys)  # a plain Llama loads the checkpoint
            self.assertTrue(all(kind == "Linear" for n, kind in kinds.items() if n.endswith("gate")))  # the routers stay
            with torch.autocast("cuda", torch.bfloat16):
                h = net(torch.randint(0, 64, (2, 16), device="cuda"))
            self.assertTrue(torch.isfinite(h[0] if isinstance(h, tuple) else h).all())


class Float8ConfigTests(unittest.TestCase):
    def test_a_resumed_run_must_keep_the_fp8_setting_and_an_old_checkpoint_counts_as_off(self) -> None:
        bf16 = Config(vocab_size=32, dim=16, head_dim=8, n_layers=3, block_size=16, eot_id=1)
        f8 = Config(**(bf16.__dict__ | {"fp8": "tensorwise"}))
        legacy = {k: v for k, v in bf16.__dict__.items() if k != "fp8"}  # a checkpoint made before the flag existed
        self.assertEqual(cli.resume_mismatches(legacy, bf16), [])
        self.assertEqual(cli.resume_mismatches(legacy, f8), ["--fp8: checkpoint 'off', now 'tensorwise'"])
        self.assertEqual(cli.resume_mismatches(f8.__dict__, f8), [])
        self.assertEqual(cli.resume_mismatches(f8.__dict__, bf16), ["--fp8: checkpoint 'tensorwise', now 'off'"])


@unittest.skipUnless(importlib.util.find_spec("wandb_workspaces"), "the saved views are built with wandb-workspaces (`uv run --group gpt`)")
class WorkspaceTests(unittest.TestCase):
    def test_every_view_builds_offline_and_reads_only_metrics_that_exist(self) -> None:
        from typing import get_args, get_type_hints

        from tools import workspace
        from config import ALL_TASKS, WorkspaceConfig

        choices = get_args(get_args(get_type_hints(WorkspaceConfig)["views"])[0])  # tuple[Literal[...], ...]
        self.assertEqual(set(choices), set(workspace.VIEWS))  # `--views` offers exactly the views that exist
        for key in workspace.VIEWS:
            view = workspace.build("nobody", key)
            if key in ("sft", "grpo"):
                self.assertIn(f'Metric("Group") == {key!r}', view.runset_settings.filters)
            else:
                self.assertIn('Config("block_size") == 2048', view.runset_settings.filters)  # the old 256-token study is never shown
            panels = [p for section in view.sections for p in section.panels]
            self.assertTrue(panels)
            for panel in panels:
                for metric in repr(panel).split("name='")[1:]:
                    name = metric.split("'")[0]
                    if name.startswith("eval/"):
                        self.assertIn(name.split("/")[1], ALL_TASKS, name)  # a task the suite scores, so the panel is not empty

    def test_a_dry_run_saves_nothing_and_needs_no_network(self) -> None:
        from tools import workspace
        from config import WorkspaceConfig

        with patch("builtins.print"):
            workspace.run_workspace(WorkspaceConfig(dry_run=True, views=("evals",)))
