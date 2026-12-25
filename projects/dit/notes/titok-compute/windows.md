# TiTok attention on Apple Silicon

## How much can patch windows save?

### Takeaway
Keep global SDPA as the baseline. With 128 global latents, even 4×4 patch windows save only 13.9% of a dense block’s forward matrix arithmetic at width 128.

### Cited Findings
- TiTok represents images with a 1D latent sequence. Here the encoder reads out latent slots and the decoder reads out spatial positions after joint attention. — [TiTok](https://arxiv.org/abs/2406.07550), [local model](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L259-L397)
- Sliding neighborhoods move with each query; Swin shares a nonoverlapping tile across queries and shifts partitions between layers. Longformer provides a precedent for combining local and global connectivity. — [Neighborhood Attention](https://arxiv.org/abs/2204.07143), [Swin](https://arxiv.org/abs/2103.14030), [Longformer](https://arxiv.org/abs/2004.05150)

### Inferences
- Assume no registers, 16×16 patches, full latent↔patch and latent↔latent connectivity. Directed pairs/head = `128×384 + 256×(128+w)` for `w` patch keys per patch. Global: 147,456; 8×8 tiles: 98,304 (−33.3%); 4×4: 86,016 (−41.7%); even zero patch keys leaves 81,920. A fixed 7×7 sliding neighborhood gives 94,464 pairs. Avoid sliding over the concatenated sequence: raster seams and latent order do not encode spatial proximity.
- From the [block](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L259-L284), dense 4× GELU forward MACs/image ≈ `12ND² + 2D×pairs`, N=384, D=128. Global = 75.50M projections/MLP + 37.75M attention products. Thus 8×8 saves 11.1% overall, 4×4 saves 13.9%. Excludes softmax, copies, backward and other stages; these are not timing predictions.

### Gaps
- No matched reconstruction or throughput result for this shape. Global latents can relay information between tiles over two blocks; whether that preserves detail is unknown.

## What implementation is worth testing on MPS?

### Takeaway
First consider pruning unused final-block queries, which preserves global context. For a locality experiment, use physically packed tiles and two rectangular SDPA calls.

### Cited Findings
- The [lockfile](https://github.com/karanravindra/zoo/blob/904f73e/uv.lock#L4614-L4615) pins torch 2.15.0. In its [SDPA math dispatch](https://github.com/pytorch/pytorch/blob/v2.15.0/aten/src/ATen/native/transformers/attention.cpp#L865-L985), the specialized MPS forward is gated off when grad mode is enabled and Q/K/V require gradients. Composite math forms dense QKᵀ **before** adding a mask, then softmax and AV. A sparse-looking boolean mask does not skip those products.
- [NAT](https://arxiv.org/abs/2204.07143) reports C++/CUDA kernels. [torch.mps.synchronize](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/mps/__init__.py) waits for outstanding MPS kernels.

### Inferences
- In each [final dense block](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L277-L397), retain all 384 K/V but only 128 encoder latent queries or 256 decoder patch queries, slicing residuals and running output projection/MLP only on retained rows. Keep original positional indices. This is mathematically equivalent for tokenwise dense MLPs; even keeping fused QKV and slicing Q afterward saves work.
- For 8×8 tiles, project once and apply positional transforms before packing. Latent Q attends all K/V (128×384); batch four patch tiles per image, each attending its own patches **and** all latent K/V (64×192). Concatenate keys/values before softmax; summing separately normalized outputs changes the result. Restore raster order. Replicating latent K/V, especially over sixteen 4×4 tiles, and extra launches can erase savings. True sliding via explicit per-query gathers risks much larger intermediates.
- Compare warmed forward **and backward** at matched batch, precision and compile settings, synchronizing around timed groups. Check packed outputs and gradients against dense masked SDPA; separately compare reconstruction against full attention.

### Gaps
- No verified fused sliding-window MPS training kernel or measured speedup for this configuration. Inference timings cannot establish training performance.
