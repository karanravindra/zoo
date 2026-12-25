"""Image layers and losses with explicit arguments, for any project: reconstruction losses, LPIPS, a perceptual gradient network, a PatchGAN and decoder heads."""

from zoo.nn.image.gan import PatchDiscriminator, hinge_gan_losses
from zoo.nn.image.heads import refine_head, spatial_head
from zoo.nn.image.losses import FREQ_LOSSES, edge_loss, fft_amp_loss, fft_focal_loss, fft_window_amp_loss, hf_power, laplacian_loss, luminance, radial_frequency
from zoo.nn.image.perceptual import build_lpips
from zoo.nn.image.pgn import PGNLoss, PGNStudent

__all__ = [
    "FREQ_LOSSES", "PGNLoss", "PGNStudent", "PatchDiscriminator", "build_lpips", "edge_loss", "fft_amp_loss", "fft_focal_loss", "fft_window_amp_loss", "hf_power", "hinge_gan_losses",
    "laplacian_loss", "luminance", "radial_frequency", "refine_head", "spatial_head",
]  # fmt: skip
