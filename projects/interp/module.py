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
from sparse_decode import sparse_decode
from sparse_encode import topk_encode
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

    def encode(self, h: torch.Tensor, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(top-k activations (N, k), their feature indices (N, k)) for scaled inputs h (N, d); the order within a row is arbitrary."""
        vals, idx, _, _ = topk_encode(h, self.W_enc[layer], self.b_enc[layer], self.k)
        return vals, idx

    @staticmethod
    def sparse_sum(vals: torch.Tensor, idx: torch.Tensor, w: torch.Tensor, relu_code: bool = False) -> torch.Tensor:
        """sum_j vals[n, j] * w[idx[n, j]] -> (N, D) for a decoder table w (F, D). On CUDA it gathers the active rows with the
        Triton kernel in `sparse_decode.py` (falls back to embedding_bag without Triton); elsewhere it multiplies the dense code
        (the gather is slower on MPS). `relu_code`: vals are ReLU outputs, so zero entries get no gradient (exact, and faster)."""
        if w.is_cuda:
            return sparse_decode(vals, idx, w, skip_zero_grad=relu_code)
        return CLT.dense(vals.to(w.dtype), idx, len(w)) @ w

    @staticmethod
    def dense(vals: torch.Tensor, idx: torch.Tensor, n_latents: int) -> torch.Tensor:
        """The dense code (N, F): zero except the active features."""
        return vals.new_zeros(len(vals), n_latents).scatter_(-1, idx, vals)

    def write(self, vals: torch.Tensor, idx: torch.Tensor, layer: int) -> torch.Tensor:
        """What layer `layer`'s features add to the outputs of layers layer..L-1: (L - layer, N, d)."""
        out = self.sparse_sum(vals, idx, self.W_dec[layer].reshape(self.n_latents, -1))
        return out.view(len(vals), -1, self.d).transpose(0, 1)

    def forward(self, ins: torch.Tensor, dead: torch.Tensor | None = None, n_dead: list[int] | None = None, k_aux: int = 0):
        """Scaled MLP inputs (L, N, d) -> predicted scaled MLP outputs (L, N, d), and per layer (active indices, AuxK values, AuxK indices).
        `dead` (L, F) bool with its per-layer counts `n_dead` (python ints) select the AuxK features: the top `k_aux` activations among the
        dead ones, for layers that have any (else None)."""
        parts: list[list[torch.Tensor]] = [[] for _ in range(self.n_layers)]  # per output layer, what each layer below writes to it
        enc = []
        W_enc, b_enc = self.W_enc.unbind(0), self.b_enc.unbind(0)  # unbind: a cheap backward (indexing would zero-fill a full (L, d, F) gradient each)
        for l in range(self.n_layers):
            nd = n_dead[l] if dead is not None else 0
            vals, idx, aux_vals, aux_idx = topk_encode(ins[l], W_enc[l], b_enc[l], self.k, dead[l] if nd else None, k_aux if nd else 0, nd or None)
            for j, w in enumerate(self.write(vals, idx, l).unbind(0)):  # unbind: a cheap backward (select would zero-fill a full tensor each)
                parts[l + j].append(w)
            enc.append((idx, aux_vals, aux_idx) if nd else (idx, None, None))
        recon = torch.stack([self.b_dec[j] + sum(parts[j][1:], parts[j][0]) for j in range(self.n_layers)])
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
        self._scaled = False  # the CLT's standardisation is set (a python flag, so no device sync per step)

    @property
    def lm(self) -> GPT:
        return self._lm[0]

    def setup(self, stage: str) -> None:
        self.lm.to(self.device)

    def lm_autocast(self):
        """The frozen GPT in bf16 on CUDA (how it was trained) when `lm_bf16`, whatever the trainer's precision."""
        return torch.autocast(self.device.type, torch.bfloat16, enabled=self.cfg.lm_bf16 and self.device.type == "cuda")

    @torch.no_grad()
    def activations(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(MLP inputs, MLP outputs) of every layer for token ids x (B, T): each (L, B*T, d)."""
        col: list = []
        with self.lm_autocast():
            self.lm(x, collect=col)
        return torch.stack([h.flatten(0, 1) for h, _ in col]).float(), torch.stack([y.flatten(0, 1) for _, y in col]).float()

    def scaled(self, ins: torch.Tensor, outs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.clt
        if not self._scaled:
            if not c.ready:
                c.set_scales(ins, outs)
            self._scaled = True
        return ins / c.in_scale[:, None, None], (outs - c.out_mean[:, None]) / c.out_scale[:, None, None]

    def losses(self, ins: torch.Tensor, outs: torch.Tensor, dead: torch.Tensor | None = None, n_dead: list[int] | None = None):
        ins, outs = self.scaled(ins, outs)
        recon, enc = self.clt(ins, dead, n_dead, self.cfg.k_aux)
        fvu = (recon - outs).pow(2).mean((1, 2))  # per layer; the targets have unit variance
        return recon, outs, enc, fvu

    def aux_loss(self, recon: torch.Tensor, outs: torch.Tensor, enc: list) -> torch.Tensor:
        """AuxK: the dead features of a layer reconstruct that layer's residual (so they get a gradient and come back to life)."""
        c, total = self.clt, recon.new_zeros(())
        for l, (_, vals, top) in enumerate(enc):
            if vals is None:  # no dead feature in this layer
                continue
            aux = c.sparse_sum(vals, top, c.W_dec[l][:, 0].contiguous(), relu_code=True)  # gathers the rows: never builds (N, k_aux, d)
            resid = (outs[l] - recon[l]).detach()
            total = total + (aux - resid).pow(2).mean() / resid.pow(2).mean().clamp_min(1e-8)
        return total

    @torch.no_grad()
    def track_fired(self, enc: list, n: int) -> None:
        for l, (idx, _, _) in enumerate(enc):
            fired = torch.zeros(self.clt.n_latents, dtype=torch.bool, device=idx.device)
            fired[idx.flatten()] = True
            sf = self.clt.since_fired[l]
            sf += n
            sf.masked_fill_(fired, 0)

    def training_step(self, window: torch.Tensor, batch_idx: int) -> torch.Tensor:
        ins, outs = self.activations(window[:, :-1])
        dead = self.clt.since_fired > self.cfg.dead_tokens  # (L, F): the AuxK set, before this step's firing is counted
        n_dead = dead.sum(-1).tolist()  # one device sync for all layers
        recon, outs, enc, fvu = self.losses(ins, outs, dead, n_dead)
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
        outer = torch.is_autocast_enabled(self.device.type)  # the trainer's own autocast: the CLT follows it, not the GPT's bf16

        def fn(i: int, h: torch.Tensor) -> torch.Tensor:
            if mode == "mean":
                return c.out_mean[i].to(h.dtype).expand_as(h)
            with torch.autocast(h.device.type, torch.bfloat16, enabled=outer):
                vals, top = c.encode(h.flatten(0, 1).float() / c.in_scale[i], i)
                writes.append(c.write(vals, top, i))  # (L - i, N, d): entry j - i goes to layer j
                out = c.b_dec[i] + sum(writes[l][i - l] for l in range(i + 1))
                return (out * c.out_scale[i] + c.out_mean[i]).view_as(h).to(h.dtype)

        with self.lm_autocast():
            hidden = self.lm(x, mlp_fn=fn)
        return self.lm.logits(hidden.float()).float()

    def replacement_ce(self, x: torch.Tensor, y: torch.Tensor, mode: str) -> torch.Tensor:
        return F.cross_entropy(self.replacement_logits(x, mode).flatten(0, 1), y.flatten())

    def validation_step(self, window: torch.Tensor, batch_idx: int) -> None:
        x, y = window[:, :-1], window[:, 1:]
        b = len(window)
        ins, outs = self.activations(x)
        _, _, enc, fvu = self.losses(ins, outs)
        with self.lm_autocast():
            hidden = self.lm(x)
        clean = self.lm.logits(hidden.float()).float()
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
        opt = torch.optim.Adam(self.clt.parameters(), lr=self.cfg.lr, fused=self.device.type == "cuda")
        return {"optimizer": opt, "lr_scheduler": make_scheduler(opt, self.cfg, int(self.trainer.estimated_stepping_batches))}
