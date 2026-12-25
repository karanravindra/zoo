"""Pretraining: the next-token LightningModule over `model.Llama`."""

from __future__ import annotations

from pathlib import Path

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
from zoo.training import EMA, JointOptimizer, compile_, make_scheduler


# Architecture and token identities, including fields that change behavior without
# changing tensor shapes. Training/data/schedule settings deliberately may differ.
MIDTRAIN_MUST_MATCH = (
    "tokenizer vocab_size eot_id dim n_layers head_dim attention kv_rank rope_dim attn_gate qk_norm "
    "block_size multiple_of ff_mult tie_embeddings untie_step input_proj rope_theta norm_eps doc_mask fast_doc_mask "
    "delta_net_layers mhc_streams mhc_iters register_count register_every ngram_order ngram_buckets smear value_residual value_embeddings "
    "global_layers window moe_experts moe_top_k moe_shared moe_expert_mult moe_first_dense"
).split()


def init_midtrain(module: "LitGPT", path: Path) -> None:
    """Initialize a fresh stage from a parent checkpoint's live network only.

    Call before attaching the module to a trainer. Optimizer, scheduler, EMA,
    progress and data-order state belong to the new stage, not the parent.
    """
    if module._trainer is not None or module.tokens_seen or module.prev_stages:
        raise ValueError("midtrain requires a fresh module before trainer.fit")
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    old = Config.from_dict(ckpt["hyper_parameters"]["cfg"])
    bad = [f"{name}: checkpoint {getattr(old, name)!r}, now {getattr(module.cfg, name)!r}"
           for name in MIDTRAIN_MUST_MATCH if getattr(old, name) != getattr(module.cfg, name)]
    if bad:
        raise ValueError("midtrain configuration mismatch:\n  " + "\n  ".join(bad))
    if old.untie_step and "classifier_untied" not in ckpt:
        raise ValueError("midtrain parent lacks an explicit embedding split phase")
    state = {k.removeprefix("net."): v for k, v in ckpt["state_dict"].items() if k.startswith("net.")}
    module.net.load_state_dict(state, strict=True)
    if old.untie_step:
        module.net.classifier_untied = bool(ckpt["classifier_untied"])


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
        self.val_sums: dict[str, tuple[torch.Tensor, int]] = {}

    def setup(self, stage: str) -> None:
        on_cuda_bf16 = self.device.type == "cuda" and "bf16" in self.cfg.precision
        self.loss_impl = ("cce" if on_cuda_bf16 else "torch_compile") if self.cfg.loss == "auto" else self.cfg.loss
        if self.cfg.fp8 != "off" and stage == "fit":
            if self.device.type != "cuda":
                raise SystemExit("--fp8 needs a CUDA GPU")
            length = self.cfg.block_size
            if self.cfg.register_count:
                from registers import expanded_length
                length = expanded_length(self.cfg, length)
            if self.cfg.batch_size * length % 16:
                raise ValueError("FP8 requires batch_size * expanded sequence length to be divisible by 16")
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
        if cfg.untie_step and not self.net.classifier_untied and self.trainer.world_size > 1:
            # DDP expects every preallocated parameter to participate on every rank.
            # This creates a zero gradient; its Adam state is discarded at the split.
            total = total + self.net.lm_head.weight.sum() * 0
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
        # Keep the weighted sum on device until the end of validation.
        dtype = torch.float32 if loss.device.type == "mps" else torch.float64
        weighted = loss.detach().to(dtype) * len(window)
        previous, count = self.val_sums.get(name, (0, 0))
        self.val_sums[name] = (previous + weighted, count + len(window))

    def on_validation_epoch_end(self) -> None:
        """Logs `val/loss` and `val/bpb` (the means over the validation sources, weighted by the mix: a source that is not in it counts for nothing,
        and with one source they are that source's), `val/bpb_mean` (the plain mean, the same texts weigh the same in every mix) and the running totals
        with them, so W&B has `val/loss` and its x-axis in one row (a validation step is not a multiple of `log_every`, so the `train/` totals are never
        logged with it), then a text sample."""
        cfg = self.cfg
        mean = {}
        for n in self.val_names:  # the same order on every device: the sums are added up over them
            if n in self.val_sums:
                summed, count = self.val_sums[n]
                total_n = self.trainer.strategy.reduce(torch.stack((summed, summed.new_tensor(count))), reduce_op="sum")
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

    def on_train_start(self) -> None:
        if not self.cfg.resume:
            return
        # Lightning has now restored the optimizer and scheduler. The restored
        # optimizer LR belongs to the old schedule (possibly a completed
        # cooldown); the next update must instead use the new schedule at this
        # global step, before Lightning's first scheduler.step().
        for entry in self.trainer.lr_scheduler_configs:
            scheduler = entry.scheduler
            if not isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
                raise RuntimeError("resume requires a LambdaLR scheduler")
            scheduler.last_epoch = self.global_step
            lrs = [base * fn(self.global_step) for base, fn in zip(scheduler.base_lrs, scheduler.lr_lambdas, strict=True)]
            for group, lr in zip(scheduler.optimizer.param_groups, lrs, strict=True):
                group["lr"] = lr
            scheduler._last_lr = lrs

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        checkpoint["tokens_seen"] = self.tokens_seen
        if self.cfg.untie_step:
            checkpoint["classifier_untied"] = self.net.classifier_untied
        # the training order is `data.PermSampler`; `data.consumed(stages)` says which windows were consumed, so `--resume` can skip them
        seen = self.tokens_seen // self.cfg.block_size
        stages = [*self.prev_stages, {"n": self.n_windows, "seed": self.cfg.seed, "count": seen - sum(st["count"] for st in self.prev_stages)}]
        checkpoint["data_order"] = {"sampler": "perm-v2", "seed": self.cfg.seed, "block_size": self.cfg.block_size, "windows_seen": seen, "stages": stages}

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        self.tokens_seen = checkpoint.get("tokens_seen", 0)
        if self.cfg.untie_step:
            if "classifier_untied" not in checkpoint:
                raise ValueError("checkpoint lacks an explicit embedding split phase")
            self.net.classifier_untied = bool(checkpoint["classifier_untied"])

    @torch.no_grad()
    def on_train_batch_start(self, batch, batch_idx: int) -> None:
        if not self.cfg.untie_step or self.net.classifier_untied or self.global_step < self.cfg.untie_step:
            return
        head, emb = self.net.lm_head.weight, self.net.tok_emb.weight
        head.copy_(emb)
        # In DDP the zero dependency can have created Adam state for the reserved head.
        for opt in self.trainer.optimizers:
            for inner in opt.optimizers if isinstance(opt, JointOptimizer) else [opt]:
                inner.state.pop(head, None)
        params = list(self.parameters())
        indices = {id(p): i for i, p in enumerate(params)}
        for callback in self.trainer.callbacks:
            if isinstance(callback, EMA) and callback.shadow is not None:
                callback.shadow[indices[id(head)]].copy_(callback.shadow[indices[id(emb)]])
        self.net.classifier_untied = True

    def configure_gradient_clipping(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        if self.cfg.optimizer != "fused_adamw":
            return super().configure_gradient_clipping(optimizer, gradient_clip_val, gradient_clip_algorithm)
        # Lightning's AMP plugin rejects clipping for optimizers that can
        # unscale internally. BF16 has no GradScaler: gradients are already
        # unscaled here, after accumulation and before the optimizer update.
        if gradient_clip_algorithm not in (None, "norm"):
            raise ValueError("fused_adamw supports norm clipping only")
        if gradient_clip_val:
            params = [p for group in optimizer.param_groups for p in group["params"]]
            torch.nn.utils.clip_grad_norm_(params, gradient_clip_val)

    def configure_optimizers(self):
        cfg = self.cfg
        fused = cfg.optimizer == "fused_adamw"
        if fused and (
            self.device.type != "cuda" or cfg.precision != "bf16-mixed"
            or getattr(self.trainer, "world_size", cfg.devices) != 1
            or getattr(self.trainer, "precision", cfg.precision) != "bf16-mixed"
        ):
            raise ValueError("fused_adamw requires one CUDA device with bf16-mixed precision")
        named = list(self.net.named_parameters())
        muon = [p for n, p in named if cfg.optimizer == "muon" and p.ndim == 2 and n.startswith("blocks.") and not n.endswith("mlp.gate.weight")]  # torch's Muon takes 2D matrices only: the routed experts (stacked, 3D) and the routers stay on AdamW
        taken = {id(p) for p in muon}
        rest = [p for _, p in named if id(p) not in taken]
        groups = [{"params": [p for p in rest if p.ndim >= 2], "weight_decay": cfg.weight_decay}, {"params": [p for p in rest if p.ndim < 2], "weight_decay": 0.0}]
        adamw = torch.optim.AdamW([g for g in groups if g["params"]], lr=cfg.peak_lr, betas=(0.9, cfg.beta2), fused=True if fused else None)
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
