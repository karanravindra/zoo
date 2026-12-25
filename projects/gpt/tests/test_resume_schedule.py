"""CPU-only checks of the resumed optimizer/scheduler handoff."""

import copy
import types
import unittest
from dataclasses import asdict

import torch
from cli import resume_mismatches
from config import Config
from pretrain import LitGPT, cooldown_scheduler
from zoo.training import make_scheduler


class ResumeScheduleTest(unittest.TestCase):
    def test_cooldown_to_trunk_and_branch(self):
        cfg = Config(dim=16, head_dim=8, n_layers=1, vocab_size=32, block_size=8,
                     warmup=1, cooldown=3, max_steps=5, lr=0.01, min_lr_ratio=0)
        p = torch.nn.Parameter(torch.tensor(1.0))
        old_opt = torch.optim.AdamW([p], lr=cfg.peak_lr)
        old_sched = cooldown_scheduler(old_opt, cfg, 5)["scheduler"]
        for _ in range(5):
            p.grad = torch.ones_like(p)
            old_opt.step()
            old_sched.step()
        self.assertEqual(old_opt.param_groups[0]["lr"], 0)
        opt_state, sched_state = copy.deepcopy(old_opt.state_dict()), copy.deepcopy(old_sched.state_dict())

        for cooldown in (0, 3):
            with self.subTest(cooldown=cooldown):
                new_cfg = Config(**{**asdict(cfg), "resume": "parent.ckpt", "cooldown": cooldown, "max_steps": 8})
                q = torch.nn.Parameter(p.detach().clone())
                opt = torch.optim.AdamW([q], lr=new_cfg.peak_lr)
                sched = (cooldown_scheduler(opt, new_cfg, 8) if cooldown else make_scheduler(opt, new_cfg, 8))["scheduler"]
                opt.load_state_dict(copy.deepcopy(opt_state))
                sched.load_state_dict(copy.deepcopy(sched_state))
                module = LitGPT(asdict(new_cfg))
                module._trainer = types.SimpleNamespace(global_step=5, lr_scheduler_configs=[types.SimpleNamespace(scheduler=sched)])
                before = copy.deepcopy(opt.state[q])
                module.on_train_start()
                self.assertAlmostEqual(opt.param_groups[0]["lr"], cfg.peak_lr)
                self.assertTrue(torch.equal(before["exp_avg"], opt.state[q]["exp_avg"]))
                used = []
                for _ in range(3):
                    used.append(opt.param_groups[0]["lr"])
                    q.grad = torch.ones_like(q)
                    opt.step()
                    sched.step()
                expected = [0.01, 0.005, 0.0] if cooldown else [0.01] * 3
                for actual, target in zip(used, expected):
                    self.assertAlmostEqual(actual, target)
                self.assertEqual(opt.state[q]["step"].item(), 8)

    def test_legacy_persistent_prefix_default(self):
        cfg = Config()
        old = asdict(cfg)
        old.pop("persistent_prefix", None)
        self.assertEqual(resume_mismatches(old, cfg), [])
        if "persistent_prefix" in Config.__dataclass_fields__:
            cfg.persistent_prefix = True
            self.assertTrue(any("--persistent-prefix" in msg for msg in resume_mismatches(old, cfg)))


if __name__ == "__main__":
    unittest.main()
