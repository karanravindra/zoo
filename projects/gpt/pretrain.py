"""Pretraining: the next-token LightningModule over `model.Llama`."""

from __future__ import annotations

import lightning as L
import torch
import torch.nn.functional as F
from config import Config
from cut_cross_entropy import linear_cross_entropy
from data import load_tokenizer
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import WandbLogger
from model import Llama

from zoo.metrics.text import bits_per_byte
from zoo.training import compile_, make_scheduler


def to_float8(net: Llama, recipe: str) -> None:
    """Swaps the Linears of the transformer blocks for torchao's `Float8Linear` in place: dynamic per-tensor scaling, float8 matmuls in the forward
    and backward pass, the weights kept in their own precision (the parameter names do not change, so a plain `Llama` loads the checkpoint).
    The routers, and any Linear whose sizes are not a multiple of 16, stay as they are."""
    from torch import nn
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    def eligible(mod: nn.Module, fqn: str) -> bool:
        return isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0 and not fqn.endswith("gate")

    convert_to_float8_training(net.blocks, config=Float8LinearConfig.from_recipe_name(recipe), module_filter_fn=eligible)


class ValSchedule(Callback):
    """Validates after the given optimizer steps and no others. Lightning asks at the end of every batch whether to validate (the trainer is
    built with `val_check_interval` of one optimizer step) and skips it while `limit_val_batches` is 0, so this sets that after each batch."""

    def __init__(self, steps: list[int]):
        self.steps = frozenset(steps)
        self.limit: int | float = 1.0

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.limit = trainer.limit_val_batches  # what the run asked for, put back at the end

    def on_train_batch_end(self, trainer: L.Trainer, pl_module: L.LightningModule, outputs, batch, batch_idx: int) -> None:
        trainer.limit_val_batches = self.limit if trainer.global_step in self.steps else 0

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        trainer.limit_val_batches = self.limit


class LitGPT(L.LightningModule):
    """Training wrapper. Built from the config as a plain dict, so `load_from_checkpoint(path)` rebuilds it.

    Logs `train/loss`, `train/tokens_seen` and `train/flops` (cumulative, over all devices; see
    `Config.train_flops_per_token` for what a FLOP counts), and `val/loss`, `val/bpb` on the validation windows."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = Config.from_dict(cfg)
        self.net = Llama(self.cfg)
        self.tokens_seen = 0
        self.prev_stages: list[dict] = []  # the data order of the run this one continues (set by cli.py with --resume)
        self.n_windows = 0  # training windows of the corpus (set by cli.py)
        self.loss_impl = "torch"
        self.val_names = self.cfg.val_names
        self.val_sums: dict[str, list[float]] = {}  # per validation source: summed loss and window count of the running validation

    def setup(self, stage: str) -> None:
        on_cuda_bf16 = self.device.type == "cuda" and "bf16" in self.cfg.precision
        self.loss_impl = ("cce" if on_cuda_bf16 else "torch_compile") if self.cfg.loss == "auto" else self.cfg.loss
        if self.cfg.fp8 != "off" and stage == "fit":
            if self.device.type != "cuda":
                raise SystemExit("--fp8 needs a CUDA GPU")
            to_float8(self.net, self.cfg.fp8)  # before the compile
        if self.cfg.compile and stage == "fit":
            # CUDA graphs cannot accumulate gradients over micro-batches, nor capture experts that sync with the host: torch's grouped_mm copies its group offsets to the host on some GPUs (an RTX 5070 Ti, sm_120), the loop reads its counts
            sync_free = not self.cfg.moe_experts or self.cfg.moe_impl == "triton" or (self.cfg.moe_impl == "auto" and on_cuda_bf16)  # a dense model, or experts on the Triton GEMM
            compile_(self.net, cudagraphs=self.cfg.grad_accum == 1 and sync_free)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.net.logits(self.net(idx))

    def lm_loss(self, window: torch.Tensor, moe: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mean next-token cross-entropy over a batch of (B, block_size + 1) windows. The tied embedding is the
        classifier, so with a cut cross-entropy the (B, block_size, vocab) logits never exist. With `moe` (training a
        mixture of experts) it returns `(cross-entropy, balance loss, load imbalance)` of the routers, see `Llama.forward`."""
        x, y = window[:, :-1], window[:, 1:]
        balance = imbalance = None
        if moe:
            h, balance, imbalance = self.net(x, moe_stats=True)
        else:
            h = self.net(x)
        w = self.net.classifier_weight
        if self.loss_impl == "torch":
            loss = F.cross_entropy(F.linear(h, w).float().flatten(0, 1), y.flatten())
        else:
            if "bf16" in self.cfg.precision:
                h, w = h.bfloat16(), w.bfloat16()  # the kernel wants 16-bit inputs; the residual stream under autocast is fp32
            loss = linear_cross_entropy(h, w, y, impl=self.loss_impl)
        return (loss, balance, imbalance) if moe else loss

    def token_losses(self, window: torch.Tensor) -> torch.Tensor:
        """The next-token cross-entropy of every position, (B, block_size): `lm_loss` without the mean."""
        x, y = window[:, :-1], window[:, 1:]
        h, w = self.net(x), self.net.classifier_weight
        if self.loss_impl == "torch":
            return F.cross_entropy(F.linear(h, w).float().flatten(0, 1), y.flatten(), reduction="none").view_as(y)
        if "bf16" in self.cfg.precision:
            h, w = h.bfloat16(), w.bfloat16()
        return linear_cross_entropy(h, w, y, impl=self.loss_impl, reduction="none")

    def position_buckets(self) -> list[tuple[int, int]]:
        return self.cfg.position_buckets()

    def training_step(self, window: torch.Tensor, batch_idx: int) -> torch.Tensor:
        cfg = self.cfg
        if cfg.moe_experts:  # the balance loss trains the routers; train/loss and val/loss stay plain cross-entropy
            loss, balance, imbalance = self.lm_loss(window, moe=True)
            self.log("train/moe_balance", balance / len(cfg.moe_layers), on_step=True, on_epoch=False, batch_size=len(window))  # 1 = every expert gets its share, up to moe_experts / moe_top_k when a few take everything
            self.log("train/moe_imbalance", imbalance, on_step=True, on_epoch=False, batch_size=len(window))  # (busiest expert's load - mean) / mean, 0 = even
            total = loss + cfg.moe_aux * balance
        else:
            loss = total = self.lm_loss(window)
        self.tokens_seen += (window.shape[1] - 1) * window.shape[0] * self.trainer.world_size
        self.log("train/loss", loss, on_step=True, on_epoch=False, batch_size=len(window))
        self.log("train/tokens_seen", float(self.tokens_seen), on_step=True, on_epoch=False)
        self.log("train/flops", self.tokens_seen * self.cfg.train_flops_per_token, on_step=True, on_epoch=False)
        return total

    def validation_step(self, window: torch.Tensor, batch_idx: int, dataloader_idx: int = 0) -> None:
        name = self.val_names[dataloader_idx]
        if self.cfg.val_by_pos:  # the same mean as lm_loss, plus the mean over each range of positions (of the first source only: the keys carry no source)
            per_token = self.token_losses(window)
            loss = per_token.mean()
            if dataloader_idx == 0:
                for a, b in self.position_buckets():
                    self.log(f"val/loss_pos_{a}_{b}", per_token[:, a:b].mean(), on_step=False, on_epoch=True, batch_size=len(window), sync_dist=True, add_dataloader_idx=False)
        else:
            loss = self.lm_loss(window)
        self.log(f"val/loss/{name}", loss, on_step=False, on_epoch=True, batch_size=len(window), sync_dist=True, add_dataloader_idx=False)
        tpb = self.cfg.tokens_per_byte.get(name)
        if tpb:
            self.log(f"val/bpb/{name}", bits_per_byte(loss, tpb, 1), on_step=False, on_epoch=True, batch_size=len(window), sync_dist=True, add_dataloader_idx=False)  # tokens per byte, so one byte's worth of tokens
        sums = self.val_sums.setdefault(name, [0.0, 0.0])
        sums[0] += float(loss) * len(window)
        sums[1] += len(window)

    def on_validation_epoch_end(self) -> None:
        """Logs `val/loss` and `val/bpb` (the means over the validation sources, weighted by the mix: a source that is not in it counts for nothing,
        and with one source they are that source's), `val/bpb_mean` (the plain mean, the same texts weigh the same in every mix) and the running totals
        with them, so W&B has `val/loss` and its x-axis in one row (a validation step is not a multiple of `log_every`, so the `train/` totals are never
        logged with it), then a text sample."""
        cfg = self.cfg
        mean = {}
        for n in self.val_names:  # the same order on every device: the sums are added up over them
            if n in self.val_sums:
                total_n = self.trainer.strategy.reduce(torch.tensor(self.val_sums[n], device=self.device, dtype=torch.float64), reduce_op="sum")
                mean[n] = float(total_n[0] / total_n[1])
        self.val_sums = {}
        if mean:
            w = {n: cfg.mix_weights.get(n, 0.0) for n in mean}
            w = w if sum(w.values()) > 0 else {n: 1.0 for n in mean}
            total = sum(w.values())
            self.log("val/loss", sum(mean[n] * w[n] for n in mean) / total)
            bpb = {n: float(bits_per_byte(mean[n], cfg.tokens_per_byte[n], 1)) for n in mean if cfg.tokens_per_byte.get(n)}
            if bpb:
                self.log("val/bpb", sum(bpb[n] * w[n] for n in bpb) / sum(w[n] for n in bpb))
                self.log("val/bpb_mean", sum(bpb.values()) / len(bpb))
        self.log("val/tokens_seen", float(self.tokens_seen))
        self.log("val/flops", self.tokens_seen * cfg.train_flops_per_token)
        if self.trainer.sanity_checking or not cfg.sample_tokens or not self.trainer.is_global_zero:
            return
        loggers = [lg for lg in self.trainer.loggers if isinstance(lg, WandbLogger)]
        if not loggers:
            return
        tok = load_tokenizer(cfg)
        text = cfg.sample_prompt
        prompt = torch.tensor([[int(t) for t in tok.encode(text)]], device=self.device)
        g = torch.Generator(device=self.device).manual_seed(1234)  # the same seed at every validation, so samples are comparable
        with torch.autocast(self.device.type, torch.bfloat16, enabled="bf16" in cfg.precision):
            out = self.net.generate(prompt, cfg.sample_tokens, cfg.sample_temperature, cfg.sample_top_k, eos_id=cfg.eot_id, generator=g)
        decoded = tok.decode(out[0].tolist()).decode("utf-8", errors="replace")
        for lg in loggers:
            lg.log_text("samples", columns=["step", "text"], data=[[self.global_step, decoded]])

    def on_fit_start(self) -> None:
        """Adds what the config implies (and a W&B chart cannot compute) to the logged config: model size, FLOPs per token, peak LR."""
        cfg = self.cfg
        derived = {"n_params": cfg.n_params, "n_params_active": cfg.n_params_active, "n_params_body": cfg.n_params_body, "flops_per_token": cfg.train_flops_per_token, "peak_lr": cfg.peak_lr}
        for lg in self.loggers:
            lg.log_hyperparams(derived)

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["tokens_seen"] = self.tokens_seen
        # the training order is `data.PermSampler`; `data.consumed(stages)` says which windows were consumed, so `--resume` can skip them
        seen = self.tokens_seen // self.cfg.block_size
        stages = [*self.prev_stages, {"n": self.n_windows, "seed": self.cfg.seed, "count": seen - sum(st["count"] for st in self.prev_stages)}]
        checkpoint["data_order"] = {"sampler": "perm-v2", "seed": self.cfg.seed, "block_size": self.cfg.block_size, "windows_seen": seen, "stages": stages}

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        self.tokens_seen = checkpoint.get("tokens_seen", 0)

    def configure_optimizers(self):
        cfg = self.cfg
        named = list(self.net.named_parameters())
        muon = [p for n, p in named if cfg.optimizer == "muon" and p.ndim == 2 and n.startswith("blocks.") and not n.endswith("mlp.gate.weight")]  # torch's Muon takes 2D matrices only: the routed experts (stacked, 3D) and the routers stay on AdamW
        taken = {id(p) for p in muon}
        rest = [p for _, p in named if id(p) not in taken]
        groups = [{"params": [p for p in rest if p.ndim >= 2], "weight_decay": cfg.weight_decay}, {"params": [p for p in rest if p.ndim < 2], "weight_decay": 0.0}]
        adamw = torch.optim.AdamW([g for g in groups if g["params"]], lr=cfg.peak_lr, betas=(0.9, cfg.beta2))  # not fused: Lightning's AMP plugin cannot clip the gradients of a fused optimizer
        opt = adamw
        if muon:
            matrices = torch.optim.Muon(muon, lr=cfg.muon_lr or cfg.peak_lr, weight_decay=cfg.weight_decay, momentum=cfg.muon_momentum, adjust_lr_fn="match_rms_adamw")
            opt = JointOptimizer([matrices, adamw])
            print(f"Muon: {sum(p.numel() for p in muon) / 1e6:.2f}M parameters in {len(muon)} matrices; AdamW: {sum(p.numel() for p in rest) / 1e6:.2f}M")
        total = int(self.trainer.estimated_stepping_batches)
        return {"optimizer": opt, "lr_scheduler": cooldown_scheduler(opt, cfg, total) if cfg.cooldown else make_scheduler(opt, cfg, total)}


def cooldown_scheduler(optimizer: torch.optim.Optimizer, cfg: Config, total_steps: int) -> dict:
    """Warmup, the peak LR, then a linear decay to `min_lr_ratio` x peak over the last `cfg.cooldown` steps (a warmup-stable-decay schedule).
    The decay's start is counted back from the end, so a run resumed from a constant-LR checkpoint at that step takes up exactly where the constant run left off."""
    start, floor = total_steps - cfg.cooldown, cfg.min_lr_ratio

    def scale(step: int) -> float:
        if step < cfg.warmup:
            return (step + 1) / cfg.warmup
        if step < start:
            return 1.0
        t = min(1.0, (step - start) / max(1, cfg.cooldown - 1))  # the last update (step total - 1) uses the floor
        return floor + (1 - floor) * (1 - t)

    return {"scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, scale), "interval": "step"}


class JointOptimizer(torch.optim.Optimizer):
    """Several optimizers behind one, because Lightning's automatic optimization takes a single optimizer. The parameter
    groups are the sub-optimizers' own dicts, so a scheduler that sets `lr` on them reaches every one."""

    def __init__(self, optimizers: list[torch.optim.Optimizer]) -> None:
        super().__init__([torch.zeros(1, requires_grad=True)], {})  # a placeholder group, replaced below
        self.optimizers = optimizers
        self.param_groups = [g for o in optimizers for g in o.param_groups]

    @property
    def state(self):  # the sub-optimizers keep the state (momentum buffers, Adam moments)
        return {k: v for o in self.optimizers for k, v in o.state.items()}

    @state.setter
    def state(self, _) -> None:  # Optimizer.__init__ assigns it
        pass

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for o in self.optimizers:
            o.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state_dict: dict) -> None:
        for o, sd in zip(self.optimizers, state_dict["optimizers"]):
            o.load_state_dict(sd)
        self.param_groups = [g for o in self.optimizers for g in o.param_groups]  # load_state_dict replaces the dicts
