"""Cross-layer transcoder (CLT) over a frozen gpt model, and its LightningModule.

Layer l's CLT features read the MLP input h_l (the normed residual) and write to the MLP *outputs* of layers l..L-1:

    z_l      = TopK(ReLU(h_l W_enc[l] + b_enc[l]), k)                     # k active features per token per layer
    mlp_hat_j = b_dec[j] + sum_{l <= j} z_l W_dec[l][:, j - l]             # layer j's MLP output, summed over the layers below

so a feature that matters from layer 3 to layer 9 is one feature, not seven (Ameisen et al. 2025, "Circuit tracing").
Inputs and targets are standardised per layer (`in_scale`, `out_mean`, `out_scale`, set from the first batch). The frozen
GPT is held outside the module's parameters, so checkpoints and EMA only hold the CLT.
"""

from __future__ import annotations

import lightning as L
import torch
import torch.nn.functional as F
from config import Config
from gptnet import GPT, load_gpt
from torch import nn

from zoo.training import make_scheduler


class CLT(nn.Module):
    def __init__(self, n_layers: int, d: int, n_latents: int, k: int):
        super().__init__()
        self.n_layers, self.d, self.n_latents, self.k = n_layers, d, n_latents, k
        dec = [torch.randn(n_latents, n_layers - l, d) for l in range(n_layers)]
        dec = [w / w.norm(dim=-1, keepdim=True) for w in dec]
        self.W_dec = nn.ParameterList(nn.Parameter(w) for w in dec)
        self.W_enc = nn.Parameter(torch.stack([w[:, 0].T for w in dec]).clone())  # (L, d, F), tied init to the own-layer decoder
        self.b_enc = nn.Parameter(torch.zeros(n_layers, n_latents))
        self.b_dec = nn.Parameter(torch.zeros(n_layers, d))
        self.register_buffer("in_scale", torch.ones(n_layers))
        self.register_buffer("out_mean", torch.zeros(n_layers, d))
        self.register_buffer("out_scale", torch.ones(n_layers))
        self.register_buffer("ready", torch.zeros(()))
        self.register_buffer("since_fired", torch.zeros(n_layers, n_latents))  # tokens since each feature last fired

    def encode(self, h: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(dense code z, top-k indices, pre-activations) for scaled inputs h (N, d)."""
        pre = h @ self.W_enc[layer] + self.b_enc[layer]
        vals, idx = F.relu(pre).topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, vals), idx, pre

    def write(self, z: torch.Tensor, layer: int, idx: torch.Tensor | None = None) -> torch.Tensor:
        """What layer `layer`'s features add to the outputs of layers layer..L-1: (L - layer, N, d). With the top-k `idx` on CUDA
        it gathers the active decoder rows (embedding_bag) instead of multiplying the dense code (slower on MPS, so only CUDA)."""
        w = self.W_dec[layer].reshape(self.n_latents, -1)
        if idx is not None and z.is_cuda:
            out = F.embedding_bag(idx, w, per_sample_weights=z.gather(-1, idx), mode="sum")
        else:
            out = z @ w
        return out.view(len(z), -1, self.d).transpose(0, 1)

    def forward(self, ins: torch.Tensor) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Scaled MLP inputs (L, N, d) -> predicted scaled MLP outputs (L, N, d), and per layer (indices, pre-activations)."""
        recon = self.b_dec[:, None, :].expand(-1, ins.shape[1], -1).clone()
        enc = []
        for l in range(self.n_layers):
            z, idx, pre = self.encode(ins[l], l)
            recon[l:] = recon[l:] + self.write(z, l, idx)
            enc.append((idx, pre))
        return recon, enc

    @torch.no_grad()
    def set_scales(self, ins: torch.Tensor, outs: torch.Tensor) -> None:
        self.in_scale.copy_(ins.pow(2).mean((1, 2)).sqrt())
        self.out_mean.copy_(outs.mean(1))
        self.out_scale.copy_((outs - self.out_mean[:, None]).pow(2).mean((1, 2)).sqrt())
        self.ready.fill_(1)


class LitCLT(L.LightningModule):
    """Trains a CLT on a gpt checkpoint's MLPs. Logs `train/fvu` (mean over layers of the fraction of the MLP output's
    variance left unexplained), and on validation `val/fvu`, `val/fvu_L<i>`, `val/dead_frac` and the replacement-model scores:
    next-token loss with the CLT in place of every MLP (`val/ce_clt`) against the clean model (`val/ce_clean`) and with every MLP
    replaced by its mean (`val/ce_mean`); `val/loss_recovered` = (ce_mean - ce_clt) / (ce_mean - ce_clean)."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = Config.from_dict(cfg)
        gpt, self.gpt_cfg = load_gpt(self.cfg.ckpt, self.cfg.use_ema)
        self._lm: list[GPT] = [gpt]  # in a list: not a submodule, so not in the state_dict, the EMA or the stats
        self.clt = CLT(gpt.n_layers, gpt.dim, self.cfg.n_latents, self.cfg.k)
        self.tokens_seen = 0

    @property
    def lm(self) -> GPT:
        return self._lm[0]

    def setup(self, stage: str) -> None:
        self.lm.to(self.device)

    @torch.no_grad()
    def activations(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(MLP inputs, MLP outputs) of every layer for token ids x (B, T): each (L, B*T, d)."""
        col: list = []
        self.lm(x, collect=col)
        return torch.stack([h.flatten(0, 1) for h, _ in col]).float(), torch.stack([y.flatten(0, 1) for _, y in col]).float()

    def scaled(self, ins: torch.Tensor, outs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.clt
        if not c.ready:
            c.set_scales(ins, outs)
        return ins / c.in_scale[:, None, None], (outs - c.out_mean[:, None]) / c.out_scale[:, None, None]

    def losses(self, ins: torch.Tensor, outs: torch.Tensor):
        ins, outs = self.scaled(ins, outs)
        recon, enc = self.clt(ins)
        fvu = (recon - outs).pow(2).mean((1, 2))  # per layer; the targets have unit variance
        return recon, outs, enc, fvu

    def aux_loss(self, recon: torch.Tensor, outs: torch.Tensor, enc: list) -> torch.Tensor:
        """AuxK: the dead features of a layer reconstruct that layer's residual (so they get a gradient and come back to life)."""
        c, total = self.clt, recon.new_zeros(())
        for l, (idx, pre) in enumerate(enc):
            dead = c.since_fired[l] > self.cfg.dead_tokens
            if not dead.any():
                continue
            vals, top = F.relu(pre).masked_fill(~dead, 0).topk(min(self.cfg.k_aux, c.n_latents), dim=-1)
            aux = (vals[..., None] * c.W_dec[l][:, 0][top]).sum(1)
            resid = (outs[l] - recon[l]).detach()
            total = total + (aux - resid).pow(2).mean() / resid.pow(2).mean().clamp_min(1e-8)
        return total

    @torch.no_grad()
    def track_fired(self, enc: list, n: int) -> None:
        for l, (idx, _) in enumerate(enc):
            fired = torch.zeros(self.clt.n_latents, dtype=torch.bool, device=idx.device)
            fired[idx.flatten()] = True
            sf = self.clt.since_fired[l]
            sf += n
            sf[fired] = 0

    def training_step(self, window: torch.Tensor, batch_idx: int) -> torch.Tensor:
        ins, outs = self.activations(window[:, :-1])
        recon, outs, enc, fvu = self.losses(ins, outs)
        loss = fvu.mean() + self.aux_loss(recon, outs, enc) / 32
        self.track_fired(enc, ins.shape[1])
        self.tokens_seen += ins.shape[1]
        b = len(window)
        self.log("train/loss", loss, on_step=True, on_epoch=False, batch_size=b)
        self.log("train/fvu", fvu.mean(), on_step=True, on_epoch=False, batch_size=b)
        self.log("train/dead_frac", (self.clt.since_fired > self.cfg.dead_tokens).float().mean(), on_step=True, on_epoch=False, batch_size=b)
        self.log("train/tokens_seen", float(self.tokens_seen), on_step=True, on_epoch=False)
        return loss

    def replacement_logits(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """Logits (B, T, vocab) with every MLP replaced by the CLT (`clt`) or by its mean (`mean`). The CLT reads the replacement
        model's own MLP inputs, layer by layer, as in a replacement-model forward pass."""
        c, writes = self.clt, []

        def fn(i: int, h: torch.Tensor) -> torch.Tensor:
            if mode == "mean":
                return c.out_mean[i].to(h.dtype).expand_as(h)
            z, top, _ = c.encode(h.flatten(0, 1).float() / c.in_scale[i], i)
            writes.append(c.write(z, i, top))  # (L - i, N, d): entry j - i goes to layer j
            out = c.b_dec[i] + sum(writes[l][i - l] for l in range(i + 1))
            return (out * c.out_scale[i] + c.out_mean[i]).view_as(h).to(h.dtype)

        return self.lm.logits(self.lm(x, mlp_fn=fn)).float()

    def replacement_ce(self, x: torch.Tensor, y: torch.Tensor, mode: str) -> torch.Tensor:
        return F.cross_entropy(self.replacement_logits(x, mode).flatten(0, 1), y.flatten())

    def validation_step(self, window: torch.Tensor, batch_idx: int) -> None:
        x, y = window[:, :-1], window[:, 1:]
        b = len(window)
        ins, outs = self.activations(x)
        _, _, enc, fvu = self.losses(ins, outs)
        clean = self.lm.logits(self.lm(x)).float()
        clt = self.replacement_logits(x, "clt")
        ce_clean, ce_clt = (F.cross_entropy(v.flatten(0, 1), y.flatten()) for v in (clean, clt))
        ce_mean = self.replacement_ce(x, y, "mean")
        log = dict(zip(("val/fvu", "val/ce_clean", "val/ce_clt", "val/ce_mean"), (fvu.mean(), ce_clean, ce_clt, ce_mean)))
        lp, lq = clean.log_softmax(-1), clt.log_softmax(-1)
        log["val/kl"] = (lp.exp() * (lp - lq)).sum(-1).mean()  # KL(real || replacement), nats per token
        log["val/top1_agree"] = (clean.argmax(-1) == clt.argmax(-1)).float().mean()  # same next-token prediction as the real model
        log["val/loss_recovered"] = (ce_mean - ce_clt) / (ce_mean - ce_clean)
        log["val/dead_frac"] = (self.clt.since_fired > self.cfg.dead_tokens).float().mean()
        log.update({f"val/fvu_L{i}": f for i, f in enumerate(fvu)})
        self.log_dict(log, on_step=False, on_epoch=True, batch_size=b)

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.clt.parameters(), lr=self.cfg.lr)
        return {"optimizer": opt, "lr_scheduler": make_scheduler(opt, self.cfg, int(self.trainer.estimated_stepping_batches))}
