# TiTok training compute at fixed 128-code capacity

## Which prior art actually shortens tokenizer training sequences?

### Takeaway
Move most transformer blocks onto the 128 latent slots. Use cross-attention at the boundaries to read and reconstruct all 256 patches.

### Cited Findings
- TiTok jointly processes patches and latents, then masks and quantized codes. Its reported 12.8× training speedup compares **generators** at 32 vs 256 codes, not tokenizer training. [TiTok §3.2, Table 1](https://arxiv.org/html/2406.07550)
- The closest tokenizer precedent is **QTok**: patch-only backbone → learned queries over multilevel features → quantization → mask queries over codes → spatial decoder. Its linear scaling concerns the query cost versus code count; the patch backbone still costs compute. [QTok, Eqs. 8–10](https://doi.org/10.1145/3767308.3835921)
- SweetTokenizer repeatedly reads intermediate patch features into latent queries while running self-attention on both streams. Perceiver instead revisits the same input between latent-only blocks; Perceiver IO decodes with position queries. [SweetTokenizer §3.2.2](https://arxiv.org/html/2412.10443v2) · [Perceiver §3.1](https://arxiv.org/html/2103.03206v2) · [Perceiver IO §2](https://arxiv.org/html/2107.14795v2)
- FlexTok masks suffixes of FSQ registers for variable-rate reconstruction. Masking alone does not shorten dense tensor shapes. [FlexTok §§3.1–3.2](https://arxiv.org/html/2502.13967)

### Inferences
- Prefer physical sequence shortening over separate full-depth patch and latent towers: the latter still run the feed-forward layers on 384 positions in total. [Local blocks](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L259-L283)

### Gaps
- No matched Mac/MPS training measurement or fixed-128 FSQ quality comparison found for these architectures.

## What should we test first on Mac?

### Takeaway
Start with a two-slice control using existing self-attention blocks, then test a second patch read to recover detail. Both keep 256² RGB, 16×16 patches, 128 FSQ codes and the existing RGB head.

### Cited Findings
- The local encoder retains only latent outputs and the decoder only patch outputs after joint processing. Width 384, six blocks per side, MLP ratio 4 and zero extra registers are defaults; 128 codes overrides the default 256. [Encoder/decoder](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L306-L395) · [Config](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/config.py#L126-L138)

### Inferences
- **Control:** one joint encoder block → slice to 128 latents → five latent blocks → FSQ → five code blocks → append the 256 positioned masks in the existing patch-first order → one joint block → RGB head. Disable patch RoPE in latent-only blocks. One read may lose texture.
- **Two-read variant:** encoder `read → self → self → read → self → self`; each read replaces a block, with 128 latent queries over the same 256 positioned patch embeddings and an MLP on queries only. Decoder `4 × latent self → write → spatial self`; write uses 256 positioned mask queries over 128 processed codes. The last spatial block lets neighboring outputs coordinate. No encoder features bypass FSQ. [Design basis](https://arxiv.org/html/2107.14795v2)
- **Derived forward MACs/image**, dense blocks only: `(10q + 2k)d² + 2qkd` for query length `q`, memory length `k`, width `d`, 4× MLP. At `d=384`: joint baseline **9.51 G**, control **3.98 G**, two-read **3.44 G** (64% less). Excludes heads, losses, backward and optimizer; no wall-clock multiplier implied. [Block basis](https://github.com/karanravindra/zoo/blob/904f73e/projects/dit/ae.py#L259-L283)
- Compare warmed-up, MPS-synchronized full training windows at fixed batch, precision, seed and losses. Rank by time to baseline validation PSNR with LPIPS as a guardrail. Replace the second read with latent self-attention to isolate its contribution; inspect hair, fur and patch seams.

### Gaps
- Rectangular attention throughput and how much a single read loses are empirical questions. No training or benchmarks run.
