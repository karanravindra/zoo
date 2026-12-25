"""On-policy reader GRPO; search completes before any gradient is accumulated."""

import copy
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import lightning as L
import torch
import torch.nn.functional as F
from config import Config
from data import IM_END, load_tokenizer
from loading import load_scoring_model
from posttrain.reader_eval import reward
from posttrain.sft_data import chat_prompt, special_id, valid_conversation
from torch.utils.data import DataLoader

from zoo.training import compile_, make_scheduler, make_trainer
from zoo.utils.device import seed_everything


def response_mask(tokens, end_id):
    """Include the first stop, exclude later padding."""
    ends = tokens.eq(end_id)
    return (ends.cumsum(-1) - ends.long()).eq(0)


def advantages(rewards):
    r = torch.as_tensor(rewards, dtype=torch.float32)
    return (r - r.mean()) / r.std(unbiased=False).clamp_min(1e-8)


def objective(logp, old, ref, mask, adv, clip_eps, beta):
    ratio = (logp - old).exp()
    surrogate = torch.minimum(ratio * adv[:, None],
                              ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv[:, None])
    delta = ref - logp
    kl = delta.exp() - delta - 1
    denom = mask.sum(-1).clamp_min(1)
    per_reply = lambda x: ((x * mask).sum(-1) / denom).mean()
    return -per_reply(surrogate) + beta * per_reply(kl), per_reply(kl)


def token_logps(net, seq, prompt_len, temperature):
    h = net(seq[:, :-1])[:, prompt_len - 1:]
    logits = F.linear(h, net.classifier_weight).float() / temperature
    return logits.log_softmax(-1).gather(-1, seq[:, prompt_len:, None]).squeeze(-1)


def collect_mixed(draw, needed, budget):
    groups = []
    for tried in range(1, budget + 1):
        group = draw()
        if 0 < sum(group["rewards"]) < len(group["rewards"]):
            groups.append(group)
            if len(groups) == needed:
                return groups, tried
    raise RuntimeError(f"GRPO search exhausted {budget} groups: found {len(groups)} of {needed} mixed groups; no update performed")


def check_data_digest(sft, raw):
    digest = hashlib.sha256(raw).hexdigest()
    if sft.get("data_sha256") and sft["data_sha256"] != digest:
        raise ValueError("Reader data SHA-256 differs from the SFT checkpoint's data")
    return digest


def check_reader_data(data):
    if (not isinstance(data, dict) or data.get("mix") not in ("reader-v1", "reader-v2")
            or not isinstance(data.get("rl_cases"), list) or not data["rl_cases"]
            or "provenance" not in data):
        raise ValueError("Expected reader-v1 or reader-v2 data with nonempty rl_cases and provenance")


class GRPOSnapshots(L.Callback):
    def __init__(self):
        self.remaining = {10, 25, 50}

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if step in self.remaining:
            self.remaining.remove(step)
            directory = Path(trainer.default_root_dir) / "checkpoints"
            directory.mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(str(directory / f"grpo-step={step}.ckpt"))


class LitGRPO(L.LightningModule):
    """Training module; use loading.load_scoring_model for checkpoint inference."""

    def __init__(self, cfg, grpo, net, reference, cases, tok, end_id):
        super().__init__()
        self.save_hyperparameters(ignore=["net", "reference", "cases", "tok"])
        self.cfg = Config.from_dict(cfg)
        self.settings = grpo
        self.net = net
        # Do not register the immutable SFT model in the checkpoint or optimizer.
        object.__setattr__(self, "_reference", reference.eval().requires_grad_(False))
        self.cases, self.tok, self.end_id = cases, tok, end_id
        self.rng = random.Random(grpo["seed"])
        self.order = []
        self.automatic_optimization = False

    def setup(self, stage):
        if stage == "fit":
            if self.settings["compile"]:
                compile_(self.net, cudagraphs=False)

    def on_train_start(self):
        # setup() can run before Lightning moves the registered policy to its device.
        self._reference.to(self.device).eval()

    def next_case(self):
        if not self.order:
            self.order = list(range(len(self.cases)))
            self.rng.shuffle(self.order)
        return self.cases[self.order.pop()]

    @torch.no_grad()
    def draw(self):
        case = self.next_case()
        prompt = case["prompt"]
        x = torch.tensor([prompt] * self.settings["group_size"], device=self.device)
        with torch.autocast(self.device.type, enabled=torch.is_autocast_enabled(self.device.type),
                            dtype=torch.get_autocast_dtype(self.device.type), cache_enabled=False):
            seq = self.net.generate(x, self.settings["max_new_tokens"],
                                    temperature=self.settings["temperature"], top_k=None, eos_id=self.end_id)
        replies = seq[:, len(prompt):]
        mask = response_mask(replies, self.end_id)
        rewards = []
        for row, valid in zip(replies.tolist(), mask.tolist()):
            tokens = [t for t, keep in zip(row, valid) if keep]
            ended = bool(tokens and tokens[-1] == self.end_id)
            answer = self.tok.decode(tokens[:-1] if ended else tokens).decode("utf-8", errors="replace")
            rewards.append(reward(answer, ended, case["answers"]))
        return dict(seq=seq, prompt_len=len(prompt), mask=mask, rewards=rewards)

    def training_step(self, batch, batch_idx):
        cfg = self.settings
        self.net.eval()  # identical policy mode for sampling, old logp and learning
        self._reference.eval()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        rollout_rewards = []

        def draw():
            group = self.draw()
            rollout_rewards.extend(group["rewards"])
            return group

        groups, tried = collect_mixed(draw, cfg["groups_per_step"], cfg["max_groups_per_step"])
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        search_time = time.perf_counter() - start
        start = time.perf_counter()
        opt = self.optimizers()
        opt.zero_grad()
        kls, losses = [], []
        for group in groups:
            seq, p, mask = group["seq"], group["prompt_len"], group["mask"]
            with torch.no_grad(), torch.autocast(
                self.device.type, enabled=torch.is_autocast_enabled(self.device.type),
                dtype=torch.get_autocast_dtype(self.device.type), cache_enabled=False
            ):
                ref = token_logps(self._reference, seq, p, cfg["temperature"])
            logp = token_logps(self.net, seq, p, cfg["temperature"])
            # One update only: the sampled policy has not changed. The detached
            # current logp is the old policy; ratio=1, so clipping is inactive.
            old = logp.detach()
            adv = advantages(group["rewards"]).to(self.device)
            loss, kl = objective(logp, old, ref, mask, adv, cfg["clip_eps"], cfg["kl_beta"])
            self.manual_backward(loss / len(groups))
            losses.append(loss.detach())
            kls.append(kl.detach())
        if cfg["grad_clip"]:
            self.clip_gradients(opt, gradient_clip_val=cfg["grad_clip"], gradient_clip_algorithm="norm")
        opt.step()
        self.lr_schedulers().step()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        metrics = {
            "loss": torch.stack(losses).mean(), "kl": torch.stack(kls).mean(),
            "reward": sum(sum(g["rewards"]) for g in groups) / (len(groups) * cfg["group_size"]),
            "reward_all": sum(rollout_rewards) / len(rollout_rewards),
            "search_groups": tried, "search_samples": tried * cfg["group_size"],
            "learning_groups": len(groups), "learning_samples": len(groups) * cfg["group_size"],
            "mixed_rate": len(groups) / tried, "search_seconds": search_time,
            "learning_seconds": time.perf_counter() - start, "updates": self.global_step,
        }
        self.log_dict({f"train/{k}": v for k, v in metrics.items()}, on_step=True, on_epoch=False)

    def configure_optimizers(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(**self.settings)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, betas=(0.9, 0.95))
        return {"optimizer": optimizer, "lr_scheduler": make_scheduler(optimizer, cfg, cfg.max_steps)}


def train_grpo(cfg):
    if (cfg.max_steps < 1 or cfg.epochs != 1 or cfg.group_size < 2 or cfg.groups_per_step < 1
            or cfg.max_groups_per_step < cfg.groups_per_step or cfg.max_new_tokens < 1
            or not math.isfinite(cfg.temperature) or cfg.temperature <= 0
            or not math.isfinite(cfg.lr) or cfg.lr <= 0 or not 0 <= cfg.clip_eps < 1
            or not math.isfinite(cfg.kl_beta) or cfg.kl_beta < 0 or cfg.ema
            or cfg.num_workers != 0 or cfg.grad_clip < 0):
        raise ValueError("Invalid GRPO settings (requires one epoch, zero EMA and zero workers)")
    path = Path(cfg.sft_ckpt)
    if path.suffix != ".ckpt" or not path.is_file():
        raise ValueError("sft_ckpt must name an existing selected .ckpt file")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not checkpoint.get("hyper_parameters", {}).get("sft", {}).get("reader"):
        raise ValueError("GRPO requires a reader SFT checkpoint")
    sft = checkpoint["hyper_parameters"]["sft"]
    del checkpoint
    raw = Path(cfg.data).read_bytes()
    digest = check_data_digest(sft, raw)
    data = json.loads(raw)
    check_reader_data(data)
    seed_everything(cfg.seed, cfg.deterministic)
    base = load_scoring_model(path, "cpu")
    if (data.get("tokenizer"), data.get("vocab_size")) != (base.cfg.tokenizer, base.cfg.vocab_size):
        raise ValueError("Reader data and SFT checkpoint tokenizer/vocabulary mismatch")
    tok = load_tokenizer(base.cfg)
    end_id = special_id(tok, IM_END)
    cases = []
    for case in data["rl_cases"]:
        messages, answers = case.get("messages"), case.get("answers")
        if (not isinstance(messages, list) or not messages or messages[-1].get("role") != "user"
                or not valid_conversation(messages + [{"role": "assistant", "content": "x"}])
                or not isinstance(answers, list) or not answers
                or any(not isinstance(a, str) or not a.strip() for a in answers)):
            raise ValueError(f"Malformed reader case {case.get('id')}")
        prompt = chat_prompt(tok, messages)
        if not prompt or len(prompt) + cfg.max_new_tokens > base.cfg.block_size:
            raise ValueError(f"Case {case.get('id')}: prompt and response exceed context length")
        cases.append({"prompt": prompt, "answers": answers})
    reference = copy.deepcopy(base.net)
    module = LitGRPO(asdict(base.cfg), asdict(cfg), base.net, reference, cases, tok, end_id)
    trainer = make_trainer(cfg, "gpt", stage="grpo", monitor=None, devices=1,
                           callbacks=[] if cfg.dev else [GRPOSnapshots()])
    # Lightning rejects trainer-managed clipping with manual optimization. We clip
    # explicitly once, after all groups have contributed their gradients.
    trainer.gradient_clip_val = None
    for logger in trainer.loggers:
        logger.log_hyperparams({"data_sha256": digest, "rl_cases": len(cases)})
    trainer.fit(module, DataLoader(range(cfg.max_steps), batch_size=1, num_workers=0))
