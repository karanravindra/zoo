"""Hand-written GPU kernels, one module each; a module imports its backend (Triton, ...) when it is imported, so import only the one you use.

- `gmm`: the routed experts of a mixture of experts (grouped GEMM and the fused routed SwiGLU MLP), used by `zoo.nn.moe`.
- `rmsnorm`: an experimental fp32 training RMSNorm, installed over `zoo.nn.norm.RMSNorm` by `enable_training_norms`.
- `mps`: Metal kernels for Apple Silicon: short-sequence `attention` and `MetalMuon`.
"""
