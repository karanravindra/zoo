"""Metal kernels any project on Apple Silicon can use: short-sequence attention and Muon's orthogonalisation."""

from zoo.kernels.mps._common import APPLE_SILICON, compile_metal
from zoo.kernels.mps.muon import MetalMuon
from zoo.kernels.mps.sdpa import attention

__all__ = ["APPLE_SILICON", "MetalMuon", "attention", "compile_metal"]
