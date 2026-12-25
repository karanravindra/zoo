"""Image reconstruction losses on (B, C, H, W) tensors: gradient (edge), spectrum and Laplacian-pyramid losses, and the fine-detail power ratio.

The spectrum losses work on the luminance of RGB images and run in float32 whatever the autocast; `FREQ_LOSSES` picks one by name."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def edge_loss(a: torch.Tensor, b: torch.Tensor, scales: int = 3) -> torch.Tensor:
    """L1 between the finite-difference image gradients of `a` and `b`, at `scales` resolutions (halved by average pooling)."""
    total = 0.0
    for _ in range(scales):
        total = total + (a[..., :, 1:] - a[..., :, :-1] - (b[..., :, 1:] - b[..., :, :-1])).abs().mean() \
                      + (a[..., 1:, :] - a[..., :-1, :] - (b[..., 1:, :] - b[..., :-1, :])).abs().mean()
        a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
    return total / scales


def luminance(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]


def radial_frequency(h: int, w: int, device) -> torch.Tensor:
    """The distance from the origin of each (rfft2) frequency of an h x w image, in cycles per pixel: 0.5 is the Nyquist frequency along an axis."""
    return (torch.fft.fftfreq(h, device=device)[:, None] ** 2 + torch.fft.rfftfreq(w, device=device)[None, :] ** 2).sqrt()


def fft_amp_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """L1 between the log amplitude spectra of the luminance of `a` and `b`, weighted up with the frequency (0 at DC, 1 at 0.5 cycles per pixel): it asks for the right amount of detail at each frequency
    and not for its exact phase, which a 2 kbit code cannot carry. Runs in float32 whatever the autocast."""
    with torch.autocast(a.device.type, enabled=False):
        fa, fb = (torch.fft.rfft2(luminance(t.float()), norm="ortho") for t in (a, b))
        weight = (radial_frequency(a.shape[-2], a.shape[-1], a.device) / 0.5).clamp(max=1.0)
        return ((torch.log1p(fa.abs()) - torch.log1p(fb.abs())).abs() * weight).mean()


def fft_window_amp_loss(a: torch.Tensor, b: torch.Tensor, window: int = 32, stride: int = 16) -> torch.Tensor:
    """`fft_amp_loss` per local window: the log amplitude spectra of the luminance in overlapping `window` x `window` tiles (Hann-tapered, every `stride` pixels) are compared and weighted up with the frequency, so each
    region of the image has to have the detail energy of that region of the target. The global version is satisfied by one fixed burst of noise anywhere (it adds amplitude at every frequency and the phase is free), which
    is what `amp` did (a speckle blob at the same patch in every image); here a burst helps only the tiles it falls in, and the other tiles still lack their energy."""
    with torch.autocast(a.device.type, enabled=False):
        taper = torch.hann_window(window, device=a.device, dtype=torch.float32)
        taper = taper[:, None] * taper[None, :]
        tiles = [F.unfold(luminance(t.float())[:, None], window, stride=stride).transpose(1, 2).reshape(-1, window, window) * taper for t in (a, b)]
        fa, fb = (torch.fft.rfft2(t, norm="ortho") for t in tiles)
        weight = (radial_frequency(window, window, a.device) / 0.5).clamp(max=1.0)
        return ((torch.log1p(fa.abs()) - torch.log1p(fb.abs())).abs() * weight).mean()


def fft_focal_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The focal frequency loss (Jiang et al., 2021) on the RGB complex spectra: the squared spectrum error, each frequency weighted by its own error (normalised per image channel, no gradient through the weight), so the
    frequencies the model gets most wrong count most. It asks for the phase too. About 4 times the cost of `fft_amp_loss`."""
    with torch.autocast(a.device.type, enabled=False):
        fa, fb = (torch.fft.fft2(t.float(), norm="ortho") for t in (a, b))
        err = (fa - fb).abs() ** 2
        weight = err.sqrt().detach()
        weight = weight / weight.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
        return (weight * err).mean()


def laplacian_loss(a: torch.Tensor, b: torch.Tensor, levels: int = 4) -> torch.Tensor:
    """L1 between the Laplacian pyramid bands of `a` and `b` (each band is an image minus its blurred, halved and upsampled self; band 0 is the finest, periods of 2 to 4 px), each band weighted by 2 for every
    level finer than the coarsest: 8, 4, 2, 1 with 4 levels. The same idea as the spectrum losses in pixel space, with a band per octave, so it constrains where the detail is (phase) too."""
    total = 0.0
    for i in range(levels):
        la, lb = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
        total = total + 2.0 ** (levels - 1 - i) * ((a - F.interpolate(la, scale_factor=2)) - (b - F.interpolate(lb, scale_factor=2))).abs().mean()
        a, b = la, lb
    return total


FREQ_LOSSES = {"amp": fft_amp_loss, "wamp": fft_window_amp_loss, "lap": laplacian_loss, "focal": fft_focal_loss}


def hf_power(recon: torch.Tensor, target: torch.Tensor, cutoff: float = 0.125) -> torch.Tensor:
    """The power of the luminance above `cutoff` cycles per pixel (periods under 8 px) in `recon`, over that of `target`: 1 = as much fine detail as the image, below 1 = smoother (an L1 optimum
    averages what it cannot predict). Over the whole batch."""
    with torch.autocast(recon.device.type, enabled=False):
        fr, ft = (torch.fft.rfft2(luminance(t.float()), norm="ortho") for t in (recon, target))
        high = radial_frequency(recon.shape[-2], recon.shape[-1], recon.device) >= cutoff
        return (fr.abs() ** 2)[:, high].sum() / (ft.abs() ** 2)[:, high].sum().clamp_min(1e-12)
