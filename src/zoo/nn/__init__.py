"""Network layers shared by the projects, one module each. Import a layer from its module (`from zoo.nn.attention import Attention`):
this package imports nothing, so a model only loads the layers it uses, and Triton only when a mixture of experts asks for it.

- `norm`: `RMSNorm`, and the parameter-free `normalize`.
- `rope`: rotary embedding tables and their application.
- `attention`: `Attention` (causal multi-head attention, with optional QK norm, output gate and value residual) and `attend`.
- `mla`: `MLA`, multi-head latent attention with a compressed generation cache.
- `deltanet`: `GatedDeltaNet`, a gated delta-rule recurrence in place of attention.
- `mhc`: `HyperConnection`, manifold-constrained hyperconnections over several residual streams.
- `ngram`: `NgramEmbedding`, hashed n-gram features and token smearing for the input embedding.
- `registers`: `Registers`, learned register tokens inserted into the sequence.
- `value_embeddings`: `ValueEmbeddings`, token-conditioned values added to attention.
- `masks`: `causal_mask` and `build_masks`, causal attention masks with document and window limits.
- `mlp`: `SwiGLU`.
- `moe`: `MoE` (a DeepSeekMoE layer: router, shared and routed experts) and `Experts`.
- `image`: a subpackage of image losses (edge, Laplacian, FFT amplitude), LPIPS, the perceptual gradient network, a PatchGAN and decoder heads.
"""
