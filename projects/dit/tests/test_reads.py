"""CPU checks for TiTok's recurrent patch reads."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from ae import TiTok
from config import AEConfig


class PatchReadTests(unittest.TestCase):
    def test_reads_preserve_the_bottleneck_and_reduce_attention(self):
        torch.manual_seed(0)
        cfg = AEConfig(width=32, heads=2, depth=6, num_reads=2, num_tokens=8, pos_grid=4, patch_size=8,
                       quantizer="fsq", rope=True, swiglu=True, rmsnorm=True, spatial_width=4)
        model = TiTok(cfg)
        x = torch.randn(2, 3, 32, 32)
        with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as attention:
            codes = model.encode(x)
            self.assertEqual(codes.shape, (2, 8, len(cfg.levels)))
            recon = model.decode(codes, x.shape[-2:])
        self.assertEqual(recon.shape, x.shape)
        # Count actual Q/K rows: masking a full 24x24 matrix would defeat the compute saving.
        pairs = [(call.args[0].size(-2), call.args[1].size(-2)) for call in attention.call_args_list]
        self.assertEqual(pairs[:6], [(8, 16), (8, 8), (8, 8)] * 2)
        self.assertEqual(pairs[6:], [(8, 8)] * 4 + [(16, 8), (16, 16)])
        F.l1_loss(recon, x).backward()
        for layer in (model.encoder.patch_embed, model.encoder.blocks[0].kv, model.encoder.blocks[3].kv, model.decoder.blocks[4].kv):
            self.assertGreater(layer.weight.grad.norm().item(), 0)

    def test_one_read_with_registers_and_different_output_grid(self):
        cfg = AEConfig(width=32, heads=2, depth=3, num_reads=1, num_tokens=8, enc_registers=2, dec_registers=3,
                       pos_grid=4, patch_size=8, rope=True, spatial_width=0)
        model = TiTok(cfg)
        codes = model.encode(torch.randn(2, 3, 24, 32))
        self.assertEqual(codes.shape, (2, 8, cfg.latent_dim))
        self.assertEqual(model.decode(codes, (32, 40)).shape, (2, 3, 32, 40))

    def test_invalid_schedule(self):
        for depth, reads in ((1, 1), (2, 3), (6, -1)):
            with self.assertRaisesRegex(ValueError, "num-reads"):
                TiTok(AEConfig(depth=depth, num_reads=reads))
