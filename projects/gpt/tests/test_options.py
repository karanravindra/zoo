"""The architecture options (`config.VARIANTS`) against the code that depends on them: interp's copy of the dense model and the
scoring's swapped-in rotary kernel. A new variant needs a case in `EXAMPLES`."""

import importlib.util
import sys
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from config import VARIANTS, Config, active_variants
from model import Llama

from zoo.nn import rope

BASE = dict(vocab_size=32, eot_id=0, dim=16, head_dim=4, n_layers=3, block_size=12, multiple_of=8)
EXAMPLES = {  # flags that turn each variant on (and no other)
    "untied": {"tie_embeddings": False},
    "untie_step": {"untie_step": 10},
    "input_proj": {"input_proj": True},
    "doc_mask": {"doc_mask": True},
    "window": {"global_layers": "1", "window": 4},
    "mla": {"attention": "mla", "rope_dim": 2, "kv_rank": 8},
    "attn_gate": {"attn_gate": True},
    "qk_norm": {"qk_norm": True},
    "moe": {"moe_experts": 4, "moe_top_k": 2, "moe_impl": "loop"},
    "deltanet": {"delta_net_layers": "2"},
    "mhc": {"mhc_streams": 2},
    "registers": {"register_count": 2},
    "ngram": {"ngram_order": 2, "ngram_buckets": 64},
    "smear": {"smear": True},
    "value_residual": {"value_residual": True},
    "value_embeddings": {"value_embeddings": True},
}
IN_GPTNET = {"untied", "doc_mask"}  # what interp's model implements besides the dense base
IDX = torch.tensor([[1, 2, 0, 3, 4, 5, 6, 0, 7, 8], [0, 4, 5, 6, 0, 7, 9, 10, 11, 0]])

_path = Path(__file__).resolve().parents[2] / "interp" / "gptnet.py"  # loaded by path: interp has its own `config` and `module`
_spec = importlib.util.spec_from_file_location("interp_gptnet", _path)
gptnet = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gptnet)


def checkpoint(path: Path, options: dict, **extra) -> Llama:
    """A fabricated Lightning checkpoint of a gpt model with `options`, its weights moved off their initial values."""
    cfg = Config(**BASE, **options)
    torch.manual_seed(0)
    net = Llama(cfg)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    state = {f"net.{k}": v for k, v in net.state_dict().items()}
    torch.save({"hyper_parameters": {"cfg": asdict(cfg)}, "state_dict": state, **extra}, path)
    return net.eval()


class VariantRegistryTest(unittest.TestCase):
    def test_every_variant_has_an_example_that_turns_on_only_it(self):
        self.assertEqual(set(EXAMPLES), set(VARIANTS))
        self.assertEqual(active_variants(Config(**BASE)), {})
        for name, options in EXAMPLES.items():
            with self.subTest(name):
                self.assertEqual(set(active_variants(Config(**BASE, **options))), {name})


class GptnetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "last.ckpt"

    def test_supported_checkpoints_give_the_hidden_states_of_llama(self):
        cases = [{}, {"doc_mask": True}, {"tie_embeddings": False}, {"ff_mult": 4.0, "rope_theta": 100.0, "norm_eps": 1e-3, "doc_mask": True}]
        for options in cases:
            with self.subTest(options):
                net = checkpoint(self.path, options)
                gpt, _ = gptnet.load_gpt(self.path)
                with torch.no_grad():
                    expected = net(IDX)
                    torch.testing.assert_close(gpt(IDX), expected, atol=1e-6, rtol=1e-5)
                    torch.testing.assert_close(gpt.logits(gpt(IDX)), net.logits(expected), atol=1e-6, rtol=1e-5)

    def test_ema_weights_are_loaded(self):
        net = checkpoint(self.path, {})
        shadow = [p.detach() * 0.5 for p in net.state_dict().values()]
        checkpoint(self.path, {}, callbacks={"EMA": {"shadow": shadow}})
        gpt, _ = gptnet.load_gpt(self.path)
        torch.testing.assert_close(gpt.tok_emb.weight, net.tok_emb.weight * 0.5)

    def test_other_variants_are_refused(self):
        for name in set(VARIANTS) - IN_GPTNET:
            with self.subTest(name):
                checkpoint(self.path, EXAMPLES[name])
                with self.assertRaisesRegex(SystemExit, "dense full-attention"):
                    gptnet.load_gpt(self.path)


class FusedRopeTest(unittest.TestCase):
    def test_the_patch_reaches_the_attention_layer(self):
        net = Llama(Config(**BASE)).eval()
        stub = nullcontext()  # only when triton is missing (the kernels are only defined here, never launched): `patch.dict` also forgets every module first imported inside it
        if importlib.util.find_spec("triton") is None:
            stub = patch.dict(sys.modules, {"triton": MagicMock(), "triton.language": MagicMock()})
        with stub:
            import nll

            eager = rope.apply_rope
            with patch.object(nll, "rope_bf16", side_effect=eager) as fused, torch.no_grad():
                with nll.fused_rope():
                    net(IDX)
                self.assertEqual(fused.call_count, 2 * BASE["n_layers"])  # queries and keys of each layer
                self.assertIs(rope.apply_rope, eager)
                net(IDX)
                self.assertEqual(fused.call_count, 2 * BASE["n_layers"])


if __name__ == "__main__":
    unittest.main()
