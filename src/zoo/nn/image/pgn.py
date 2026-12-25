"""A perceptual gradient network (Nikulin et al., arXiv:2105.01957) as a stand-in for the LPIPS loss on most training steps.

The student takes the reconstruction and the target (6 channels) and predicts the gradient of the LPIPS loss with respect to the reconstruction (3 channels). The generator (an autoencoder, a tokenizer) is then trained on that
prediction instead of backpropagating through the LPIPS network. The student is trained online on the true gradients, which are computed on every `pgn_every`-th step (and on every step of the warmup), so it
follows the reconstructions as they change. The paper trains it on every step and amortises that over many generators; with one generator, computing the true gradient only some of the time is where the saving is.

As in the paper the student outputs a proxy target P (an image within `bound` of the pixel range, `bound * tanh(x)`), and the gradient it injects is `kappa * (reconstruction - P)`, the gradient of an MSE to P.
Without this a bad prediction is a push that does not depend on where the reconstruction is, and the reconstruction can be driven off to infinity (a first version, with a bounded gradient instead, did: L1 in
the millions within 100 steps of the end of the warmup); with it, a reconstruction outside the pixel range is always pulled back. Differences from the paper: the student's loss is the MSE to the true gradient plus
(1 - cosine) (the gradients are heavy-tailed, and MSE alone barely moved the cosine), with no VGG or L1 term; and the student is only used while its running cosine with the true gradient is above `min_cos`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Res(nn.Module):
    """GroupNorm-SiLU-conv twice, residual."""

    def __init__(self, ch: int):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, ch), nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.c2(F.silu(self.n2(self.c1(F.silu(self.n1(x))))))


class Up(nn.Module):
    """Nearest upsampling, concatenation with the skip, a convolution and a residual block."""

    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv, self.res = nn.Conv2d(cin + cskip, cout, 3, padding=1), Res(cout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.res(self.conv(torch.cat([F.interpolate(x, scale_factor=2.0, mode="nearest"), skip], dim=1)))


class PGNStudent(nn.Module):
    """A small UNet, (images, targets) -> a proxy target image P (see `PGNLoss`). The input size must be a multiple of 16: a stride-2 stem, three more halvings and a pixel shuffle back."""

    def __init__(self, width: int = 32, bound: float = 1.1):
        super().__init__()
        c0, c1, c2 = width, 2 * width, 4 * width
        self.bound = bound
        self.stem, self.res0 = nn.Conv2d(6, c0, 4, 2, 1), Res(c0)
        self.down1, self.res1 = nn.Conv2d(c0, c1, 3, 2, 1), Res(c1)
        self.down2, self.res2 = nn.Conv2d(c1, c2, 3, 2, 1), Res(c2)
        self.down3, self.res3 = nn.Conv2d(c2, c2, 3, 2, 1), Res(c2)
        self.up2, self.up1, self.up0 = Up(c2, c2, c2), Up(c2, c1, c1), Up(c1, c0, c0)
        self.out = nn.Conv2d(c0, 12, 3, padding=1)
        nn.init.zeros_(self.out.weight)  # starts with P = 0, a pull towards mid-gray
        nn.init.zeros_(self.out.bias)

    def forward(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if recon.shape[-1] % 16 or recon.shape[-2] % 16:
            raise ValueError(f"the PGN student needs a size that is a multiple of 16, got {tuple(recon.shape[-2:])}")
        h0 = self.res0(self.stem(torch.cat([recon, target], dim=1)))
        h1 = self.res1(self.down1(h0))
        h2 = self.res2(self.down2(h1))
        h3 = self.res3(self.down3(h2))
        y = self.up0(self.up1(self.up2(h3, h2), h1), h0)
        return self.bound * torch.tanh(F.pixel_shuffle(self.out(y), 2))


class PGNLoss(nn.Module):
    """The student and the bookkeeping around it. `term` returns the perceptual part of the generator's loss; its gradient with respect to the reconstruction is `weight * g / B`, where g is the gradient of the sum
    of the per-image LPIPS values: the true one on a refresh step (exactly what backpropagating `weight * lpips.mean()` gives), the student's on the others. The value is that of `weight * lpips.mean()` on a refresh
    step (a straight-through term) and 0 otherwise. The student's own loss is the mean squared error to the true gradient, divided by a running RMS of that gradient so that it is O(1)."""

    def __init__(self, width: int = 32, bound: float = 1.1, momentum: float = 0.99, kappa: float = 2.0):
        super().__init__()
        self.student = PGNStudent(width, bound)
        self.momentum, self.kappa = momentum, kappa  # kappa: the injected gradient, in units of the running RMS of the true one, is kappa * (reconstruction - P): up to about 4 inside the pixel range
        self.cos_ema = 0.0  # running mean of the cosine measured on the refresh steps (not saved: after a resume the true gradient is used until it is measured again)
        self.register_buffer("scale", torch.zeros(()))  # running RMS of the true gradient; 0 = none seen yet
        self.last: dict[str, torch.Tensor] = {}  # the latest values measured on a refresh step, logged on every step

    def term(self, lpips_fn, recon: torch.Tensor, x: torch.Tensor, weight: float, refresh: bool, student_fn=None, chunk: int = 0) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """`(generator term, student loss, logs)`. `lpips_fn(recon, x)` is the per-image LPIPS, shape (B, 1, 1, 1); `student_fn` the (compiled) student, default the module itself. `chunk` > 0 runs the LPIPS
        network on that many images at a time (VGG at a batch of 128 at 256 px does not fit in 16 GB): the gradient of each image depends on that image alone, so the result is the same."""
        if student_fn is None:
            student_fn = self.student
        batch = len(x)
        if refresh:
            lps, gs = [], []
            with torch.enable_grad():
                for r, t in zip(recon.detach().split(chunk or batch), x.split(chunk or batch)):
                    d = r.requires_grad_(True)
                    lp = lpips_fn(d, t)
                    gs.append(torch.autograd.grad(lp.sum(), d)[0].float())
                    lps.append(lp.detach())
            lp, g = torch.cat(lps), torch.cat(gs)
            with torch.no_grad():
                rms = g.pow(2).mean().sqrt().clamp_min(1e-12)
                self.scale.copy_(torch.where(self.scale == 0, rms, self.momentum * self.scale + (1 - self.momentum) * rms))
            target = g / self.scale
            u = self.kappa * (recon.detach() - student_fn(recon.detach(), x).float())
            cos = F.cosine_similarity(u.flatten(1), target.flatten(1), dim=1).mean()
            mse = F.mse_loss(u, target)
            student_loss = mse + (1 - cos)
            c = cos.item()  # one sync, on the steps that run the LPIPS network anyway
            self.cos_ema = c if self.cos_ema == 0.0 else 0.9 * self.cos_ema + 0.1 * c
            self.last = {"train/lpips": lp.mean(), "pgn/cos": cos.detach(), "pgn/mse": mse.detach(), "pgn/scale": self.scale.detach().clone(), "pgn/cos_ema": torch.tensor(self.cos_ema, device=recon.device)}
            inject = g
            value = weight * lp.mean()
        else:
            with torch.no_grad():
                inject = self.kappa * (recon.detach() - student_fn(recon.detach(), x).float()) * self.scale
            student_loss = recon.new_zeros(())
            value = recon.new_zeros(())
        surrogate = (recon * (weight / batch * inject).detach()).sum()
        return value + surrogate - surrogate.detach(), student_loss, dict(self.last)
