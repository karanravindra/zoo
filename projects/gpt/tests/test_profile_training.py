import json
import tempfile
import unittest
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import torch

from bench.benchmark_training import Sweep, plan, report, utilization
from config import Config
from pretrain import LitGPT
from bench.profile_training import (
    ProfileConfig, counter_delta, enable_fused_adamw, expanded_positions,
    make_ema, summarize, synthetic_batches, trace_summary, validate,
)


def small(**kwargs):
    return ProfileConfig(model=Config(vocab_size=17, eot_id=3, block_size=8, batch_size=2, global_batch=16), **kwargs)


class ProfileTrainingTests(unittest.TestCase):
    def test_l12_reference_lr_defaults(self):
        c = ProfileConfig()
        self.assertEqual(c.model.warmup, 0)
        self.assertEqual(c.model.lr, 0.0013)
        self.assertEqual(c.model.lr_width_exp, 1.0)
        self.assertEqual(c.warmup_steps, 10)

    def test_packed_batches_are_seeded_and_valid(self):
        c = small(batch_pool=3, mean_doc_tokens=2)
        a = synthetic_batches(c)
        self.assertEqual(a.shape, (3, 2, 9))
        self.assertTrue(torch.equal(a, synthetic_batches(c)))
        self.assertGreaterEqual(a.min().item(), 0)
        self.assertLess(a.max().item(), 17)
        self.assertTrue((a == 3).any())
        self.assertTrue((a != 3).any())

    def test_summary_uses_optimizer_step_tokens(self):
        result = summarize([2.0, 4.0, 6.0], 2, 100)
        self.assertEqual(result["ms_per_step_median"], 2000)
        self.assertEqual(result["tokens_per_second_median"], 50)
        self.assertEqual(result["timed_optimizer_steps"], 6)
        self.assertEqual(result["timed_tokens"], 600)

    def test_trace_merges_overlaps(self):
        events = [dict(cat="kernel", name="mm", ts=t, dur=4) for t in (6, 0, 1)]
        events.append(dict(cat="cuda_runtime", name="cudaGraphLaunch"))
        summary = trace_summary(events, 2)
        self.assertEqual(summary["kernel_busy_fraction_within_span"], 0.9)
        self.assertEqual(summary["cuda_graph_launches"], 1)
        self.assertEqual(summary["top_kernels_ms_per_step"]["mm"], 0.006)
        self.assertEqual(trace_summary([], 2)["kernel_count"], 0)

    def test_sweep_reports_and_guards(self):
        self.assertFalse(Sweep().run)
        self.assertIn(("b32", 32, []), list(plan(Sweep())))
        with self.assertRaises(ValueError):
            list(plan(Sweep(batches=(8, 8))))
        self.assertEqual(report("b8", 16, 100, "", "CUDA out of memory.", 1)["status"], "oom")
        self.assertEqual(report("b8", 16, 100, "", "invalid flag", 2)["status"], "error")
        result = dict(config={}, timing=summarize([1.0], 2, 16), peak_reserved_bytes=100, peak_allocated_bytes=60)
        log = "diagnostic\n" + json.dumps(result, indent=2)
        row = report("test", 16, 100, log, "", 0)
        self.assertEqual(row["budget_steps"], 6)
        self.assertEqual(row["timed_tokens"], 32)
        with self.assertRaises(ValueError):
            report("test", 32, 100, log, "", 0)
        c = small(fused_adamw=True)
        c.model.optimizer = "muon"
        with self.assertRaisesRegex(ValueError, "AdamW"):
            validate(c)

    def test_telemetry_excludes_compile(self):
        samples = ("timestamp, utilization.gpu\n2026/12/24 20:00:00.125, 0\n"
                   "2026/12/24 20:00:01.125, 96\n2026/12/24 20:00:01.375, N/A\n")
        start = datetime(2026, 12, 24, 20, 0, 1).timestamp()
        self.assertEqual(utilization(samples, start, start + 1),
                         dict(process_gpu_util_pct=48, timed_gpu_util_pct=96, timed_samples=1))
        self.assertIsNone(utilization(samples, start + 1, start + 2)["timed_gpu_util_pct"])

    def test_fused_adamw_clipped_update(self):
        def update(fused):
            params = [torch.nn.Parameter(torch.arange(4.0)), torch.nn.Parameter(torch.ones(2))]
            opt = torch.optim.AdamW([{"params": [params[0]]}, {"params": [params[1]], "weight_decay": 0.0}])
            if fused:
                enable_fused_adamw(opt)
            for _ in range(3):
                for p in params:
                    p.grad = p.detach().clone() + 1
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            with self.assertRaisesRegex(ValueError, "fresh"):
                enable_fused_adamw(opt)
            return params

        torch.testing.assert_close(update(True), update(False))

    def test_expanded_positions_with_and_without_registers(self):
        c = small()
        self.assertEqual(expanded_positions(c.model), 16)
        m = SimpleNamespace(block_size=8, batch_size=2, grad_accum=3, register_count=2, register_every=4)
        self.assertEqual(expanded_positions(m), 6 * 14)
        m.register_every = 0
        self.assertEqual(expanded_positions(m), 6 * 10)

    def test_counter_delta(self):
        before = {"unique_graphs": 3, "graph_breaks": {"old": 2, "same": 1}}
        after = {"unique_graphs": 5, "graph_breaks": {"old": 3, "same": 1, "new": 4}}
        self.assertEqual(counter_delta(before, after),
                         {"unique_graphs": 2, "graph_breaks": {"old": 1, "new": 4}})
        self.assertIsNone(counter_delta(None, after))

    def test_invalid_settings_and_trace(self):
        with self.assertRaises(ValueError):
            validate(small(warmup_steps=0))
        with self.assertRaises(ValueError):
            validate(small(trace_steps=1))
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace.json"
            trace.touch()
            with self.assertRaises(ValueError):
                validate(small(trace_steps=1, trace_path=trace))
        c = small()
        c.model.global_batch = 17
        with self.assertRaises(ValueError):
            validate(c)

    def test_ema_controls(self):
        c = small()
        c.model.fast_ema = True
        self.assertTrue(make_ema(c.model).fast)
        c.model.fast_ema = False
        self.assertFalse(make_ema(c.model).fast)
        c.model.ema = 0
        self.assertIsNone(make_ema(c.model))

    def test_fast_mask_is_forwarded_and_untie_is_rejected(self):
        c = small()
        c.model.fast_doc_mask = True
        validate(c)
        module = LitGPT(asdict(c.model))
        self.assertTrue(module.net.cfg.fast_doc_mask)
        c.model.untie_step = 1
        with self.assertRaisesRegex(ValueError, "untie_step"):
            validate(c)


if __name__ == "__main__":
    unittest.main()
