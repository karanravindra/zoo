import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from cli import prepare
from config import PrepareConfig, TrainConfig
from data import DistillData, RouteBatches
from drafters.base import Features, make_drafter
from module import LitDrafter, ScaledEmbedding
from pages import distill_shards, is_v2, page_prompt


class FastDoclingTests(unittest.TestCase):
    def test_small_rebuild_and_failed_rebuild_expose_only_committed_shards(self):
        def generate(_cmd, **_kwargs):
            cfg = json.loads(_cmd[-1])
            stage = Path(cfg["out"])
            shards = [f"shard_{i:04d}.parquet" for i in range(cfg["n_pages"])]
            for name in shards:
                (stage / name).touch()
            (stage / "manifest.json").write_text(json.dumps({
                "settings": {"target": cfg["target"], "prompt": page_prompt(cfg["target"])}, "shards": shards,
            }))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = PrepareConfig(out=root, n_pages=2)
            (root / "shard_0000.parquet").touch()
            self.assertEqual(distill_shards(str(root)), [str(root / "shard_0000.parquet")])
            with patch("cli.subprocess.run", side_effect=generate):
                prepare(cfg)
                old = distill_shards(str(root), target=cfg.target)
                self.assertEqual(len(old), 2)
                cfg.n_pages = 1
                prepare(cfg)
            new = distill_shards(str(root))
            self.assertEqual(len(new), 1)
            self.assertNotEqual(new[0], old[0])
            self.assertTrue(all(Path(path).exists() for path in old))
            with patch("cli.subprocess.run", side_effect=subprocess.CalledProcessError(1, ["uv"])):
                with self.assertRaises(subprocess.CalledProcessError):
                    prepare(cfg)
            self.assertEqual(distill_shards(str(root)), new)
            with self.assertRaisesRegex(ValueError, "different target"):
                distill_shards(str(root), target="other")

    def test_collate_discards_unusable_rows_and_empty_batches_skip_metrics(self):
        datamodule = DistillData(TrainConfig(max_len=5))
        datamodule.prompt = "prompt"
        def process(**kwargs):
            count = len(kwargs["images"])
            return {
                "input_ids": torch.tensor([[0, 5, 6], [1, 2, 3]])[:count],
                "attention_mask": torch.tensor([[0, 1, 1], [1, 1, 1]])[:count],
                "pixel_values": torch.tensor([[10], [20]])[:count],
                "pixel_attention_mask": torch.tensor([[1], [0]])[:count],
            }

        datamodule.processor = Mock(side_effect=process, tokenizer=SimpleNamespace(pad_token_id=0))
        png = io.BytesIO()
        Image.new("RGB", (1, 1)).save(png, format="PNG")
        batch = datamodule.collate([(png.getvalue(), [1], False), (png.getvalue(), [7, 8, 9], False)])
        self.assertEqual(batch["input_ids"].tolist(), [[1, 2, 3, 7, 8]])
        self.assertEqual(batch["pixel_values"].tolist(), [[20]])
        self.assertIsNone(batch["tile_fine_mask"])
        self.assertIsNone(datamodule.collate([(png.getvalue(), [1], False)]))
        lit = SimpleNamespace(trainer=SimpleNamespace(world_size=1))
        self.assertIsNone(LitDrafter._step(lit, None, "train", True))
        self.assertIsNone(LitDrafter._step(lit, None, "val", False))
        lit.trainer.world_size = 2
        lit.drafter = torch.nn.Linear(2, 2)
        loss = LitDrafter._step(lit, None, "train", True)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        for param in lit.drafter.parameters():
            torch.testing.assert_close(param.grad, torch.zeros_like(param))

    def test_prompts_follow_the_target_family(self):
        self.assertTrue(is_v2("ibm-granite/granite-docling-v2-500m"))
        self.assertFalse(is_v2("ibm-granite/granite-docling-258M"))
        self.assertEqual(page_prompt("ibm-granite/granite-docling-v2-500m"), "<doclang>")
        self.assertEqual(page_prompt("ibm-granite/granite-docling-258M"), "Convert this page to docling.")

    def test_batches_share_one_image_route_and_collate_replays_it(self):
        fine = np.array([False, True, False, True, True, False, False, True, False])
        for shuffle, drop_last in ((True, True), (False, False)):
            batches = list(RouteBatches(fine, 2, shuffle=shuffle, drop_last=drop_last))
            self.assertEqual(len(batches), len(RouteBatches(fine, 2, shuffle=shuffle, drop_last=drop_last)))
            self.assertTrue(all(len({bool(fine[i]) for i in b}) == 1 for b in batches))
            seen = sorted(i for b in batches for i in b)
            self.assertEqual(len(set(seen)), len(seen))
            self.assertEqual(len(seen), 8 if drop_last else 9)  # drop_last loses the odd coarse page (5 coarse, 4 fine)
        first, second = (list(RouteBatches(fine, 2, shuffle=True, drop_last=True, seed=1)) for _ in range(2))
        self.assertEqual(first, second)  # same seed, same first epoch

        datamodule = DistillData(TrainConfig(max_len=8))
        datamodule.prompt = "prompt"
        seen_kwargs = []

        def process(**kwargs):
            seen_kwargs.append(kwargs.get("fine_route"))
            count = len(kwargs["images"])
            return {"input_ids": torch.ones(count, 3, dtype=torch.long), "attention_mask": torch.ones(count, 3, dtype=torch.long),
                    "pixel_values": torch.zeros(count, 1), "pixel_attention_mask": torch.ones(count, 1, dtype=torch.bool),
                    "tile_fine_mask": torch.ones(count, dtype=torch.bool)}

        datamodule.processor = Mock(side_effect=process, tokenizer=SimpleNamespace(pad_token_id=0))
        png = io.BytesIO()
        Image.new("RGB", (1, 1)).save(png, format="PNG")
        row = (png.getvalue(), [5, 6, 7], True)
        batch = datamodule.collate([row, (png.getvalue(), [1], True)])  # the second row is unusable and dropped
        self.assertEqual(seen_kwargs, [True])
        self.assertEqual(batch["tile_fine_mask"].tolist(), [True])
        with self.assertRaisesRegex(ValueError, "one image route"):
            datamodule.collate([row, (png.getvalue(), [5, 6, 7], False)])

    def test_dflash_runs_at_the_500m_width_with_granite_scaling(self):
        torch.manual_seed(0)
        H, V = 1024, 64  # the 500M's hidden size: 16 heads of 64, which a naive heads // 3 key/value count does not divide
        embed = ScaledEmbedding(torch.nn.Embedding(V, H), in_scale=12.0, logit_scale=4.0)
        ids = torch.randint(0, V, (2, 40))
        h = torch.randn(1, 3, H)
        torch.testing.assert_close(h @ embed.weight.t(), (h @ embed.embedding.weight.t()) / 4)  # the target's logits
        torch.testing.assert_close(embed(ids), embed.embedding(ids) * 12)

        cfg = TrainConfig(drafter="dflash", k=4, n_layers=1, anchors=4, ce_chunk=64)
        drafter = make_drafter(cfg, H, 3)
        self.assertEqual(drafter.bb.layers[0].nh % drafter.bb.layers[0].nkv, 0)
        mask = torch.zeros(2, 40, dtype=torch.bool)
        mask[:, 10:] = True
        feats = Features(hidden=torch.randn(2, 40, 3 * H), last=torch.randn(2, 40, H), input_ids=ids, mask=mask, embed=embed)
        out = drafter(feats)
        self.assertTrue(torch.isfinite(out.loss))
        out.loss.backward()
        self.assertEqual(out.match.shape[1], 4)
        drafter.eval()
        nxt = torch.cat([ids[:, 1:], ids[:, -1:]], dim=1)
        drafts, state = drafter.propose_cached(None, feats.hidden, feats.last, nxt, embed, 4)
        self.assertEqual(drafts.shape, (2, 4))
        again = drafter.propose(feats.hidden, feats.last, nxt, embed, 4)
        self.assertEqual(drafts.tolist(), again.tolist())  # the cached path agrees with the uncached one
