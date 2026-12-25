"""GPT settings: the project's fields on top of the shared `RunConfig` (precision, W&B, ...), one config per command.

`VARIANTS` is the one list of the architecture options: what a resumed or midtraining run must share with its checkpoint,
what the fused scoring handles and what the FLOP count leaves out are all read from it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args

from tyro.conf import Positional

from zoo.training import RunConfig

Task = Literal["val", "wikitext", "pg19", "blimp", "arc_easy", "arc_challenge", "mmlu", "hellaswag", "piqa", "sciq", "lambada", "copa", "winogrande", "story_cloze", "cbt_cn", "cbt_ne", "lama", "synth_kv", "synth_copy", "synth_repetition", "synth_loop", "synth_fact", "synth_lambada"]
ALL_TASKS: tuple[str, ...] = get_args(Task)  # the evaluation suite (`evals.py`)
CORE_TASKS: tuple[Task, ...] = ("lambada", "blimp", "arc_easy", "arc_challenge", "hellaswag", "piqa", "sciq", "winogrande")
QUICK_TASKS: tuple[str, ...] = ("val", "wikitext", "pg19", "blimp", "hellaswag", "piqa", "sciq", "lambada")  # what `eval --quick` scores: the tasks that move for a 100M model
LR_REF_DIM = 256  # the width that `lr` is the peak for when `lr_width_exp` is set
VAL_ALIGN = 64  # the validation set is a multiple of this many windows, so every micro-batch size up to it divides it


def parse_weights(spec: str) -> dict[str, float]:
    """"a=0.6,b=0.4" -> {"a": 0.6, "b": 0.4}; a bare name has weight 1."""
    out: dict[str, float] = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        name, _, w = part.partition("=")
        out[name] = float(w) if w else 1.0
        if out[name] <= 0:
            raise ValueError(f"the weight of {name} must be positive, not {out[name]}")
    return out


@dataclass
class Config(RunConfig):
    """Pretraining. The model fields rebuild the network from a checkpoint, so later stages reuse this class."""

    tokenizer: str = "base"  # a tokenizer set written by `tokenizer` (<data>/gpt/tokenizers/<name>)
    mix: str = "fineweb-edu=1"  # the training sources and their weights, e.g. fineweb-edu=0.6,wiki=0.1,code=0.1,math=0.1,books=0.1 (each downloaded, and encoded at this tokenizer and vocab_size); the weights are shares of the windows in a batch
    val_sources: str = ""  # sources whose validation split is scored (val/loss/<source>, val/bpb/<source>); "" = the mix's own. Name the same ones in every run of a mix sweep, so the runs are scored on the same texts
    # model (about 5.9M parameters with the defaults)
    vocab_size: int = 4096  # the tokenizer's size: one of the sizes `tokenizer` wrote
    eot_id: int = 256  # end-of-text id, set from the corpus by cli.py
    tokens_per_byte: dict[str, float] = field(default_factory=dict)  # of each validation source, set from the corpus by cli.py; turns the loss into bits per byte
    dim: int = 256  # width
    n_layers: int = 6
    aspect: int = 0  # > 0: dim = aspect * n_layers (overrides dim), so n_layers alone sizes the model: a ladder for scaling-law sweeps
    head_dim: int = 64  # attention heads = dim / head_dim
    attention: Literal["mha", "mla"] = "mha"  # standard multi-head or low-rank latent attention
    kv_rank: int = 128  # MLA compressed KV width
    rope_dim: int = 32  # MLA rotary dimensions within each head
    attn_gate: bool = False  # per-head attention output gate
    qk_norm: bool = False  # normalize queries and keys
    delta_net_layers: str = ""  # comma-separated 1-indexed layers using DeltaNet instead of attention
    mhc_streams: int = 0  # residual streams for mHC; 0 disables it
    mhc_iters: int = 10  # Sinkhorn iterations for mHC
    register_count: int = 0  # learned register tokens
    register_every: int = 0  # 0: prefix only; > 0: also insert after every N tokens
    persistent_prefix: bool = False  # keep prefix registers visible beyond local attention windows, within their document
    ngram_order: int = 0  # 0 disables n-grams; otherwise 2, 3 or 4
    ngram_buckets: int = 4096  # hashed n-gram embedding buckets
    smear: bool = False  # mix in the preceding token embedding
    value_residual: bool = False  # mix first-layer values into later MHA layers
    value_embeddings: bool = False  # add learned token-dependent values to MHA
    block_size: int = 256  # context length
    multiple_of: int = 32  # the SwiGLU hidden size (about 8/3 * dim) is rounded up to a multiple of this
    ff_mult: float = 0.0  # > 0: the SwiGLU hidden size is ff_mult * dim (before rounding) instead of Llama's 8/3 * dim; 4 = a 4x MLP
    tie_embeddings: bool = True  # the output projection shares the input embedding; off = its own vocab x dim matrix (one more embedding's worth of parameters)
    input_proj: bool = False  # a bias-free dim x dim linear after the embedding lookup, so a tied matrix serves the input and output sides through different spaces (dim^2 more parameters)
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    doc_mask: bool = False  # attention stays inside a document (FlexAttention); off = plain causal attention (flash)
    fast_doc_mask: bool = False  # use the fast document masking implementation
    global_layers: str = ""  # comma-separated 1-indexed layers that keep full attention, e.g. "1,2,3,4": every other layer attends to the last `window` tokens only (FlexAttention); "" = every layer is global
    window: int = 512  # sliding-window length of the layers not in `global_layers` (a window of block_size or more is full attention)
    # DeepSeekMoE (Dai et al. 2024), a mixture of experts in place of the MLP
    moe_experts: int = 0  # > 0: routed experts per MoE layer (64 in DeepSeekMoE 16B); 0 = a dense model
    moe_top_k: int = 6  # routed experts each token uses, the top softmax scores of the router
    moe_shared: int = 2  # shared experts every token passes through, computed as one MLP that many experts wide
    moe_expert_mult: float = 0.25  # an expert's hidden size as a fraction of the dense MLP's (the paper's 1/m)
    moe_first_dense: int = 1  # leading layers that keep a dense MLP (the paper's load balance converges slowest there)
    moe_aux: float = 0.001  # expert balance-loss weight, added to the training loss only; 0 = none, the router may collapse
    moe_impl: Literal["auto", "triton", "grouped", "loop"] = "auto"  # triton = the Triton grouped GEMM of zoo.kernels.gmm (CUDA, bf16 or fp16; no host sync, so CUDA graphs work), grouped = torch's grouped_mm (CUDA, bf16), loop = a matmul per expert (any device, slow); auto = triton on CUDA with bf16, else loop
    # optimization (steps, not epochs: a pretraining run is usually less than one pass over the corpus)
    epochs: int = -1  # no epoch limit, `max_steps` ends the run
    max_steps: int = 5000  # optimizer steps (set from max_flops or tokens_per_param when one is)
    max_flops: float = 0.0  # > 0: train to this many FLOPs: max_steps = max_flops / (flops per token * global_batch), at most one pass over the corpus, so every size of a scaling-law sweep gets the same compute
    tokens_per_param: float = 0.0  # > 0: train to this many tokens per parameter (active ones, embedding included), at most one pass; not with max_flops
    global_batch: int = 16_384  # tokens per optimizer step, over all devices; gradient accumulation fills what batch_size does not
    batch_size: int = 64  # sequences per device in one micro-batch (lower it if the GPU runs out of memory)
    micro_tokens: int = 0  # > 0: sets batch_size so that a micro-batch is this many tokens (at most global_batch / devices), whatever block_size is: a sweep over block_size or global_batch then needs no gradient accumulation
    lr: float = 1e-3  # peak of the schedule (the peak at dim 256 when lr_width_exp is set)
    lr_width_exp: float = 0.0  # the peak is lr * (256 / dim) ** lr_width_exp: one learning-rate rule for a ladder of widths; 0 = lr as given
    weight_decay: float = 0.1  # AdamW, 2D parameters only
    beta2: float = 0.95  # AdamW
    optimizer: Literal["adamw", "fused_adamw", "muon"] = "adamw"  # fused_adamw: single CUDA device with bf16-mixed; muon: Muon on block matrices and AdamW on the rest
    muon_lr: float = 0.0  # peak LR of the Muon matrices, in AdamW units (torch's match_rms_adamw scaling); 0 = same as `lr`. Not scaled by lr_width_exp
    muon_momentum: float = 0.95  # Muon momentum (Nesterov)
    lr_schedule: Literal["constant", "cosine", "linear", "onecycle"] = "constant"  # no decay
    ema: float = 0.999  # validation, checkpoints and samples use the weight average
    fast_ema: bool = False  # use the fast EMA implementation
    untie_step: int = 0  # split tied embeddings after this many optimizer steps; 0 disables
    warmup: int = 200
    grad_clip: float = 1.0
    log_every: int = 20  # steps between logged train metrics
    # evaluation
    val_every: int = 250  # fewest steps between validations (and text samples); the token budget (--max-flops, --tokens-per-param) rounds down to a multiple of it
    val_growth: float = 0.2  # validate again once the step count has grown by this fraction (but at least val_every steps later): a long run validates less often as it goes, and a short one keeps the dense early points; 0 = every val_every steps
    val_tokens: int = 2_000_000  # tokens in the validation set: the same evenly spaced windows in every run, whatever the micro-batch, so runs are comparable
    val_by_pos: bool = False  # also log the validation loss by position in the window (val/loss_pos_<from>_<to>), to compare context lengths
    sample_prompt: str = "Once upon a time"  # continued at every validation and logged to W&B as text
    sample_tokens: int = 128  # 0 = no samples
    sample_temperature: float = 0.8
    sample_top_k: int = 40
    # resuming
    resume: str = ""  # continue from this checkpoint: its weights, EMA, optimizer and step, on windows the run has not seen (the data order is a fixed permutation of the corpus, seeded by --seed). max_flops / max_steps are then the run's TOTAL, so raise them; model and optimizer flags must match the checkpoint (a mismatch is an error naming them); a constant LR only
    midtrain: str = ""  # parent checkpoint for a new weights-only training stage
    corpus_manifest: str = ""  # verified corpus manifest; required for midtraining
    corpus_sha256: str = ""  # manifest digest, populated and checked before training
    allow_repeat_data: bool = False  # resume from a checkpoint that does not record its data order (made before this flag existed): its seen windows are unknown, so about steps*global_batch/corpus of the new ones repeat it
    cooldown: int = 0  # > 0: the run's last this-many steps decay the LR linearly from the peak to min_lr_ratio x peak (constant before that; --lr-schedule stays constant). With --resume it branches a decayed copy off a constant-LR run: set max_flops so that max_steps - cooldown is the checkpoint's step. Such a run cannot be extended
    # runtime
    loss: Literal["auto", "cce", "torch_compile", "torch"] = "auto"  # auto = Apple's cut cross-entropy on CUDA with bf16, else its torch.compile version; torch = plain F.cross_entropy
    fp8: Literal["off", "tensorwise"] = "off"  # tensorwise: the Linears of the transformer blocks multiply in float8 (torchao, dynamic per-tensor scaling; CUDA only, `uv run --group gpt`); the embedding, the output projection and the attention scores stay bf16
    devices: int = 1  # GPUs; more than one trains with DDP (supported, not yet exercised)

    def __post_init__(self) -> None:
        if self.aspect:
            self.dim = self.aspect * self.n_layers
        if self.dim <= 0 or self.head_dim <= 0 or self.dim % self.head_dim:
            raise ValueError("dim and head_dim must be positive and dim must be divisible by head_dim")
        if self.attention not in ("mha", "mla"):
            raise ValueError("attention must be mha or mla")
        if self.kv_rank <= 0:
            raise ValueError("kv_rank must be positive")
        if self.attention == "mla" and (self.rope_dim <= 0 or self.rope_dim > self.head_dim or self.rope_dim % 2):
            raise ValueError("MLA rope_dim must be positive, even and no larger than head_dim")
        if self.value_residual and (self.attention != "mha" or self.delta_layers):
            raise ValueError("value_residual requires MHA and no DeltaNet layers")
        if self.value_embeddings and (self.attention != "mha" or self.delta_layers or self.register_count):
            raise ValueError("value_embeddings requires MHA without DeltaNet or registers")
        _ = self.delta_layers
        if self.mhc_streams < 0 or self.mhc_iters < 1:
            raise ValueError("mhc_streams must be nonnegative and mhc_iters must be positive")
        if self.register_count < 0 or self.register_every < 0:
            raise ValueError("register_count and register_every must be nonnegative")
        if self.persistent_prefix and (not self.register_count or self.register_every):
            raise ValueError("persistent_prefix requires prefix-only registers (register_count > 0 and register_every = 0)")
        if self.ngram_order not in (0, 2, 3, 4) or self.ngram_buckets < 1:
            raise ValueError("ngram_order must be 0, 2, 3 or 4 and ngram_buckets must be positive")
        if self.untie_step < 0 or (self.untie_step and not self.tie_embeddings):
            raise ValueError("untie_step must be nonnegative and requires tied embeddings")
        if self.midtrain and not self.corpus_manifest:
            raise ValueError("midtrain requires corpus_manifest")
        if self.corpus_sha256 and not self.corpus_manifest:
            raise ValueError("corpus_sha256 requires corpus_manifest")
        self.window_layers  # validates global_layers and window
        _ = self.moe_layers  # validates the moe_* fields
        if self.max_flops and self.tokens_per_param:
            raise ValueError("set max_flops or tokens_per_param, not both: each decides max_steps")
        if self.val_every < 1 or self.val_growth < 0:
            raise ValueError(f"val_every must be at least 1 and val_growth at least 0 (got {self.val_every}, {self.val_growth})")
        if self.micro_tokens:
            self.batch_size = max(min(self.micro_tokens, self.global_batch // self.devices) // self.block_size, 1)

    @property
    def mix_weights(self) -> dict[str, float]:
        """The `mix` sources with weights that sum to 1."""
        w = parse_weights(self.mix)
        if not w:
            raise ValueError("--mix is empty")
        return {k: v / sum(w.values()) for k, v in w.items()}

    @property
    def val_names(self) -> list[str]:
        """The sources whose validation split is scored."""
        return list(parse_weights(self.val_sources) or self.mix_weights)

    @property
    def delta_layers(self) -> frozenset[int]:
        """Zero-indexed DeltaNet layers, parsed from 1-indexed layer numbers."""
        if not self.delta_net_layers.strip():
            return frozenset()
        try:
            parts = self.delta_net_layers.split(",")
            if any(not p.strip() for p in parts):
                raise ValueError
            layers = {int(p.strip()) for p in parts}
        except ValueError:
            raise ValueError("delta_net_layers must be comma-separated 1-indexed layer numbers") from None
        if not layers <= set(range(1, self.n_layers + 1)):
            raise ValueError(f"delta_net_layers must be within 1..{self.n_layers}")
        return frozenset(i - 1 for i in layers)

    @property
    def window_layers(self) -> frozenset[int]:
        """The 0-indexed layers that use sliding-window attention: those not in `global_layers` (1-indexed), once any is
        named. Empty when `global_layers` is empty or the window covers the whole context."""
        if not self.global_layers.strip():
            return frozenset()
        if self.window < 1:
            raise ValueError(f"window must be at least 1, got {self.window}")
        keep = {int(part) for part in self.global_layers.split(",") if part.strip()}
        if not keep <= set(range(1, self.n_layers + 1)):
            raise ValueError(f"global_layers {self.global_layers!r} must be 1-indexed layers within 1..{self.n_layers}")
        return frozenset() if self.window >= self.block_size else frozenset(range(self.n_layers)) - {i - 1 for i in keep}

    @property
    def moe_layers(self) -> frozenset[int]:
        """The 0-indexed layers whose MLP is a mixture of experts: all but the first `moe_first_dense`. Empty for a dense model (`moe_experts` 0)."""
        if not self.moe_experts:
            return frozenset()
        if not 1 <= self.moe_top_k <= self.moe_experts:
            raise ValueError(f"moe_top_k must be between 1 and moe_experts ({self.moe_experts}), got {self.moe_top_k}")
        if self.moe_shared < 0 or self.moe_expert_mult <= 0 or self.moe_aux < 0:
            raise ValueError("moe_shared and moe_aux cannot be negative and moe_expert_mult must be positive")
        if not 0 <= self.moe_first_dense < self.n_layers:
            raise ValueError(f"moe_first_dense must leave at least one MoE layer: 0 <= moe_first_dense < n_layers ({self.n_layers}), got {self.moe_first_dense}")
        return frozenset(range(self.moe_first_dense, self.n_layers))

    @property
    def hidden_dim(self) -> int:
        h = int(self.ff_mult * self.dim) if self.ff_mult else int(2 * (4 * self.dim) / 3)
        return self.multiple_of * ((h + self.multiple_of - 1) // self.multiple_of)

    @property
    def moe_hidden(self) -> int:
        """The hidden size of one expert: `moe_expert_mult` of the dense MLP's, rounded up to a multiple of `multiple_of`."""
        h = int(self.moe_expert_mult * self.hidden_dim)
        return self.multiple_of * max((h + self.multiple_of - 1) // self.multiple_of, 1)

    @property
    def peak_lr(self) -> float:
        """The learning rate the optimizer starts from: `lr`, scaled to this width when `lr_width_exp` is set."""
        return self.lr * (LR_REF_DIM / self.dim) ** self.lr_width_exp

    @property
    def n_params_body(self) -> int:
        """Parameters outside the token embedding (and the untied output matrix): the blocks, the final norm and the input projection."""
        d, h, he, e = self.dim, self.hidden_dim, self.moe_hidden, self.moe_experts
        n_moe = len(self.moe_layers)
        dense_mlp = 3 * d * h
        moe_mlp = d * e + 3 * d * he * (self.moe_shared + e)  # the router, the shared experts and the routed ones
        n_delta = len(self.delta_layers)
        extra = 0
        if n_delta:
            from zoo.nn.deltanet import param_count
            extra += n_delta * (param_count(d, self.n_heads) - self.attn_params)
        if self.mhc_streams:
            from zoo.nn.mhc import param_count
            extra += 2 * self.n_layers * param_count(d, self.mhc_streams)
        if self.ngram_order or self.smear:
            from zoo.nn.ngram import param_count
            extra += param_count(d, self.ngram_order, self.ngram_buckets, self.smear)
        if self.value_embeddings:
            from zoo.nn.value_embeddings import param_count
            extra += param_count(d, self.n_layers, self.n_heads, self.vocab_size)
        extra += self.register_count * d
        extra += (self.n_layers - 1) * self.n_heads if self.value_residual else 0
        return self.n_layers * (self.attn_params + 2 * d) + (self.n_layers - n_moe) * dense_mlp + n_moe * moe_mlp + d + (d * d if self.input_proj else 0) + extra

    @property
    def attn_params(self) -> int:
        d = self.dim
        projections = 4 * d * d if self.attention == "mha" else 2 * d * d + d * (self.kv_rank + self.rope_dim) + self.kv_rank * self.n_heads * (2 * self.head_dim - self.rope_dim)
        return projections + (d * self.n_heads if self.attn_gate else 0)

    @property
    def n_params(self) -> int:
        """All allocated parameters, including a head reserved for scheduled untying."""
        return self.n_params_body + (2 if not self.tie_embeddings or self.untie_step else 1) * self.vocab_size * self.dim

    @property
    def n_params_active(self) -> int:
        """The parameters one token uses: `n_params`, less the routed experts it is not sent to. Equal to `n_params` for a dense model."""
        return self.n_params - len(self.moe_layers) * 3 * self.dim * self.moe_hidden * (self.moe_experts - self.moe_top_k)

    @property
    def n_heads(self) -> int:
        if self.dim % self.head_dim:
            raise ValueError(f"dim {self.dim} is not a multiple of head_dim {self.head_dim}")
        return self.dim // self.head_dim

    @property
    def grad_accum(self) -> int:
        """Micro-batches per optimizer step: `global_batch` tokens split over the devices and `batch_size` sequences each."""
        micro = self.batch_size * self.devices * self.block_size  # tokens in one micro-batch across devices
        if self.global_batch % micro:
            raise ValueError(f"global_batch {self.global_batch} is not a multiple of batch_size * devices * block_size = {micro}")
        return self.global_batch // micro

    @property
    def train_flops_per_token(self) -> float:
        """Forward + backward FLOPs per token at the full context: matmuls only, 2 FLOPs per multiply-add, the
        backward pass costing two forwards (the "6 * params * tokens" rule, plus attention). Norms, RoPE and
        activations are left out; causal masking is not credited, so attention counts every position (a windowed layer, `window` of them).
        A mixture-of-experts layer counts what a token uses. Registers increase the block sequence length.
        DeltaNet counts its parameters as projection matmuls but omits recurrence; mHC, n-gram, smear and
        value-residual and value-embedding operations are omitted. This is an approximation, not a measured FLOP count."""
        d, t = self.dim, self.block_size
        if self.register_count:
            from zoo.nn.registers import expanded_length
            t = expanded_length(t, self.register_count, self.register_every)
        delta = self.delta_layers
        n_local, n_moe = len(self.window_layers - delta), len(self.moe_layers)
        attn = lambda span: 2 * self.attn_params + 4 * span * d  # projections; QK^T and weighted sum  # noqa: E731
        mlp = 6 * d * self.hidden_dim  # the three SwiGLU matrices
        moe = 2 * d * self.moe_experts + 6 * d * self.moe_hidden * (self.moe_shared + self.moe_top_k)  # router, then three matrices per active expert
        local_span = min(self.window + (self.register_count if self.persistent_prefix else 0), t)
        block_forward = (self.n_layers - n_local - len(delta)) * attn(t) + n_local * attn(local_span) + (self.n_layers - n_moe) * mlp + n_moe * moe
        if delta:
            from zoo.nn.deltanet import param_count
            block_forward += len(delta) * 2 * param_count(d, self.n_heads)
        forward = block_forward * t / self.block_size + 2 * self.vocab_size * d + (2 * d * d if self.input_proj else 0)
        return 3 * forward

    @property
    def budget_wanted(self) -> int:
        """The steps `max_flops` or `tokens_per_param` ask for, before the one-pass cap and the rounding to `val_every`.
        `tokens_per_param` counts `n_params_active`: the total with the embedding for a dense model, and what a token uses for a MoE."""
        if self.max_flops:
            return int(self.max_flops / (self.train_flops_per_token * self.global_batch))
        return int(self.tokens_per_param * self.n_params_active / self.global_batch)

    def budget_steps(self, train_tokens: int) -> int:
        """`max_steps` for the `max_flops` or `tokens_per_param` budget: the steps that spend it, at most one pass over
        `train_tokens` (so no window repeats), rounded down to a multiple of `val_every`."""
        windows = (train_tokens - 1) // self.block_size
        per_epoch = windows // (self.batch_size * self.devices) // self.grad_accum
        steps = min(self.budget_wanted, per_epoch) // self.val_every * self.val_every
        if steps < 1:
            raise ValueError(f"the budget (max_flops {self.max_flops:.1e}, tokens_per_param {self.tokens_per_param:g}) is less than one validation interval ({self.val_every} steps) of this model")
        return steps

    def position_buckets(self) -> list[tuple[int, int]]:
        """Position ranges (from, to) of a window that `val_by_pos` reports separately: 0-32, 32-64, 64-128, ... up to block_size."""
        edges = [0] + [e for e in (32, 64, 128, 256, 512, 1024, 2048, 4096, 8192) if e < self.block_size] + [self.block_size]
        return list(zip(edges[:-1], edges[1:]))

    @property
    def val_steps(self) -> list[int]:
        """The optimizer steps that are validated, and always the last: `val_every` apart at first, then each a `val_growth` fraction
        after the one before. A point depends only on the ones before it, so it is the same in a run of any length."""
        steps, s = [], 0
        while (s := s + max(self.val_every, round(s * self.val_growth))) < self.max_steps:
            steps.append(s)
        while steps and self.max_steps - steps[-1] < self.val_every:  # no second validation within val_every steps of the last
            steps.pop()
        return steps + [self.max_steps]


@dataclass(frozen=True)
class Variant:
    """One optional part of the architecture, as the code around the network needs to know it."""

    fields: tuple[str, ...]  # the config fields that turn it on and size it: a resumed run and a midtraining stage must keep them
    enabled: Callable[[Config], bool]  # whether a config uses it
    fused_scoring: bool = False  # `nll.fuse_norms`, which replaces the blocks' forward passes, handles a network that has it
    flops_omitted: str = ""  # what `Config.train_flops_per_token` leaves out of it


BASE_ARCH_FIELDS = ("vocab_size", "eot_id", "dim", "n_layers", "head_dim", "block_size", "multiple_of", "ff_mult", "rope_theta", "norm_eps")  # what every model has

VARIANTS: dict[str, Variant] = {
    "untied": Variant(("tie_embeddings",), lambda c: not c.tie_embeddings, fused_scoring=True),
    "untie_step": Variant(("untie_step",), lambda c: bool(c.untie_step), fused_scoring=True),
    "input_proj": Variant(("input_proj",), lambda c: c.input_proj, fused_scoring=True),
    "doc_mask": Variant(("doc_mask", "fast_doc_mask"), lambda c: c.doc_mask, fused_scoring=True),
    "window": Variant(("global_layers", "window"), lambda c: bool(c.window_layers), fused_scoring=True),
    "mla": Variant(("attention", "kv_rank", "rope_dim"), lambda c: c.attention == "mla", fused_scoring=True),
    "attn_gate": Variant(("attn_gate",), lambda c: c.attn_gate, fused_scoring=True),
    "qk_norm": Variant(("qk_norm",), lambda c: c.qk_norm, fused_scoring=True),
    "moe": Variant(("moe_experts", "moe_top_k", "moe_shared", "moe_expert_mult", "moe_first_dense"), lambda c: bool(c.moe_experts), fused_scoring=True),
    "deltanet": Variant(("delta_net_layers",), lambda c: bool(c.delta_layers), flops_omitted="DeltaNet recurrence"),
    "mhc": Variant(("mhc_streams", "mhc_iters"), lambda c: bool(c.mhc_streams), flops_omitted="mHC"),
    "registers": Variant(("register_count", "register_every", "persistent_prefix"), lambda c: bool(c.register_count)),
    "ngram": Variant(("ngram_order", "ngram_buckets"), lambda c: bool(c.ngram_order), flops_omitted="n-gram"),
    "smear": Variant(("smear",), lambda c: c.smear, flops_omitted="smear"),
    "value_residual": Variant(("value_residual",), lambda c: c.value_residual, flops_omitted="value-residual"),
    "value_embeddings": Variant(("value_embeddings",), lambda c: c.value_embeddings, flops_omitted="value-embedding"),
}

ARCH_FIELDS: tuple[str, ...] = (*BASE_ARCH_FIELDS, *(f for v in VARIANTS.values() for f in v.fields))  # everything that decides what the network computes


def active_variants(cfg: Config) -> dict[str, Variant]:
    return {name: v for name, v in VARIANTS.items() if v.enabled(cfg)}


def flops_note(cfg: Config) -> str:
    """A warning naming what `train_flops_per_token` leaves out of this model, or "" when nothing is."""
    omitted = [v.flops_omitted for v in active_variants(cfg).values() if v.flops_omitted]
    return f"FLOPs are approximate: these are not counted: {', '.join(omitted)}." if omitted else ""


@dataclass
class DownloadConfig:
    """Download one source's raw text into <data>/gpt/raw/<source>: enough for `tokens` tokens at a 4,096 vocabulary (a larger vocabulary makes fewer tokens of the same text), plus a fixed validation set."""

    source: str = "fineweb-edu"  # a key of SOURCES in prepare.py
    tokens: int = 500_000_000  # training tokens at vocab 4096 (the text is the same for every vocabulary)
    sample_mb: int = 16  # megabytes of the first documents the throwaway 4,096 BPE (the tokens per byte of the source) is trained on
    slack: float = 1.08  # extra text over the estimate, since the rate is measured on the sample the BPE was trained on
    shard_mb: int = 256  # megabytes of text per file
    seed: int = 0  # the shuffle of a source stored in sorted order (wiki)
    force: bool = False  # download again even if the source exists


@dataclass
class TokenizerConfig:
    """Train one BPE of the largest size on a byte-balanced sample of the downloaded sources, and write every size as its prefix (<data>/gpt/tokenizers/<name>/tokenizer-<V>.json, with each source's tokens per byte on its validation documents)."""

    name: str = "base"  # the tokenizer set; `pretrain --tokenizer` names it
    sources: str = "fineweb-edu=1,wiki=1,code=1,math=1,books=1,chat=1"  # the sample's sources and their shares of its bytes
    sizes: tuple[int, ...] = (4096, 8192, 16384, 24576, 32768)  # vocabulary sizes, special tokens included
    sample_mb: int = 1200  # megabytes of text the BPE is trained on
    shard_mb: int = 256  # megabytes of text per sample file
    force: bool = False  # train again even if the set exists


@dataclass
class EncodeConfig:
    """Encode downloaded sources with a tokenizer set into token shards (<data>/gpt/tokens/<tokenizer>-<V>/<source>)."""

    tokenizer: str = "base"
    vocab: tuple[int, ...] = ()  # the sizes to encode (() = every size of the set)
    sources: tuple[str, ...] = ()  # (() = every downloaded source)
    shard_tokens: int = 1 << 28  # tokens per token shard on disk
    force: bool = False  # encode again even if a source is already encoded


@dataclass
class PrepareEvalsConfig:
    """Download the evaluation sets (the ones already in the HF cache are skipped) and save the validation documents' metadata, so `eval` runs from local files."""

    source: str = "fineweb-edu"  # the source whose validation documents get their URL and edu score saved (raw/<source>/validation/docs.json), for the per-slice losses; "" = skip


@dataclass
class EvalConfig:
    """Score checkpoints on the evaluation suite (`evals.py`): loss sets in bits per byte, and zero-shot multiple choice by log-likelihood. Saves each task by checkpoint and evaluation settings."""

    ckpts: Positional[tuple[Path, ...]] = ()  # checkpoints, or run directories (their checkpoints/last.ckpt)
    hf: tuple[str, ...] = ()  # Hugging Face causal LMs to score on the same suite, e.g. HuggingFaceTB/SmolLM2-135M openai-community/gpt2: the same texts in bits per byte, whatever the tokenizer; saved in <runs>/gpt/hf/<model>/ and, as a full evaluation, logged to W&B as one run per model in the group hf-reference
    hf_tokenizer: str = "base"  # the encoded corpus whose validation text and synthetic sets the --hf models are scored on: this tokenizer set,
    hf_vocab: int = 4096  # ... at this size,
    hf_source: str = "fineweb-edu"  # ... of this source
    hf_block: int = 2048  # context window the --hf models are scored with (capped at the model's own)
    tasks: tuple[Task | Literal["core"], ...] = ()  # core = eight standard benchmarks including LAMBADA and BLiMP; () = all available tasks
    limit: int = 0  # > 0: only this many items per task (per paradigm for blimp), for a quick check; lambada always scores all of its passages
    limit_tokens: int = 0  # > 0: the loss sets (val, wikitext, pg19) score only this many tokens
    pg19_chars: int = 40_000  # characters of each of the 100 test books (from the middle) in the pg19 set: about 1M tokens
    batch_tokens: int = 32_768  # tokens per forward pass (lower it if the GPU runs out of memory)
    synth: Path | None = None  # the directory of the synthetic sets for the synth_* tasks (`cli.py synth` writes them; default <data>/gpt/tokens/<tokenizer>-<V>/<source>/synthetic)
    wandb: bool = True  # also write the numbers to the run's W&B summary, as eval/<task>/<metric>, for a full evaluation only (WANDB_MODE=offline when unreachable)
    exact: bool = False  # score with the classifier in float32, as before (4x slower on a large vocabulary). Off, the hidden states and the classifier are rounded to bf16 as training's autocast does, one fused pass takes the loss and top-1, and the norms, the rotary embedding and each SwiGLU's gate and up projections run as one kernel each: the mean losses agree to about 1e-5 (a token's loss moves by ~0.003), but near-tie items of an accuracy flip, a few of 500; saved under its own key
    bf16_residual: bool = False  # keep the residual stream in bf16 instead of float32 while scoring (about 3% faster on a large model, the scores shift slightly: saved under its own key; no effect with --exact)
    harness: Literal["ours", "official"] = "ours"  # ours: our scoring and task formats, the fast path for tracking runs. official: EleutherAI's lm-evaluation-harness (`uv run --group gpt ...`) runs the tasks it has (hellaswag, piqa, sciq, lambada, arc_easy, arc_challenge, winogrande, blimp) on the same model: slower, and the formats and numbers others publish; the other tasks (val, wikitext, pg19, ...) have no official version and run ours, marked so. Saved under its own key and in eval_official.json, logged to W&B as eval_official/...
    official_bos: bool = False  # --harness official: put the end-of-text token before every context (HFLM's add_bos_token), as each document starts in our corpora. Off is the harness's own default, the numbers other models are published with
    skip_saved: bool = False  # tasks already saved for this checkpoint and these settings are loaded instead of scored again (a change to the scoring code is not noticed: leave it off to re-score)
    compile: bool = False  # compile the network for the scoring (kernel fusion, and the fused FlexAttention instead of its unfused eager version); passes are padded to a few widths so that it compiles a handful of times. Results agree with the eager ones to float rounding. Not for --hf
    quick: bool = False  # a fast check: 500 items per task (--limit; lambada in full), 2M tokens of each loss set (--limit-tokens), and val, wikitext, pg19, blimp, hellaswag, piqa, sciq, lambada (--tasks), each only where not given. Saved apart from a full evaluation, never logged to W&B

    def __post_init__(self) -> None:
        if "core" in self.tasks:
            self.tasks = tuple(dict.fromkeys(t for task in self.tasks for t in (CORE_TASKS if task == "core" else (task,))))
        if self.quick:
            self.limit = self.limit or 500
            self.limit_tokens = self.limit_tokens or 2_000_000
            self.tasks = self.tasks or QUICK_TASKS


@dataclass
class SynthConfig:
    """Build the synthetic evaluation sets (`synth.py`) from the validation split: JSONL files, shuffled, with a manifest of their SHA-256s. Prints the first items of each set, to read them."""

    tokenizer: str = "base"
    vocab_size: int = 4096
    source: str = "fineweb-edu"  # the encoded source whose validation split supplies the filler, passages and prompts
    n: int = 500  # items in each of kv, copy and repetition; lambada gets n / 4 per distance bucket (the fact and loop sets have fixed sizes)
    seed: int = 0
    block_size: int = 2048  # the context window the items must fit: a model with a shorter window skips the longer ones, and reports how many
    show: int = 5  # items of each set to print
    out: Path | None = None  # the directory of the sets (default <data>/gpt/tokens/<tokenizer>-<V>/<source>/synthetic)


@dataclass
class PrepareSFTConfig:
    """Build reproducible SFT splits."""

    mix: Literal["smol-smoltalk", "short-instructions", "grounded-instructions", "reader-v1", "reader-v2"] = "smol-smoltalk"
    tokenizer: str = "base"
    vocab_size: int = 16384
    max_length: int = 1024  # discard complete conversations longer than this many tokens
    train_examples: int = 0  # 0 uses the preset's default count
    val_examples: int = 500
    seed: int = 0
    out: str = ""  # default: <data>/gpt/sft/<mix>.json


@dataclass(kw_only=True)
class SFTConfig(RunConfig):
    """Fine-tune a base checkpoint on assistant turns, starting from its EMA weights."""

    base_ckpt: str
    data: str = ""  # default: <data>/gpt/sft/smol-smoltalk.json
    epochs: int = 1
    batch_size: int = 8
    lr: float = 1e-4
    grad_clip: float = 1.0
    warmup: int = 50


@dataclass(kw_only=True)
class ReaderSFTConfig(SFTConfig):
    """Reader SFT: one pass, equal weight per conversation, and step snapshots."""

    base_ckpt: str = "runs/gpt/b81a9c21/checkpoints/last.ckpt"
    data: str = "data/gpt/sft/reader-v1.json"
    batch_size: int = 16
    lr: float = 5e-5
    warmup: int = 100


@dataclass(kw_only=True)
class GRPOConfig(RunConfig):
    """Optimize a selected reader SFT checkpoint with group-relative policy optimization."""

    sft_ckpt: str  # selected SFT checkpoint file, not a run directory
    data: str = "data/gpt/sft/reader-v1.json"  # reader dataset containing RL prompts
    max_steps: int = 50  # optimizer steps
    epochs: int = 1  # maximum passes over the prompts
    grad_clip: float = 1.0  # maximum gradient norm
    lr: float = 1e-6  # AdamW learning rate
    lr_schedule: Literal["constant", "cosine", "linear", "onecycle"] = "constant"  # learning-rate schedule
    warmup: int = 0  # warmup optimizer steps
    ema: float = 0.0  # EMA decay; 0 disables averaging
    num_workers: int = 0  # data-loading workers
    log_every: int = 1  # logging interval in steps
    compile: bool = False  # compile the policy network
    group_size: int = 8  # completions sampled per prompt
    groups_per_step: int = 8  # informative prompt groups per optimizer step
    max_groups_per_step: int = 80  # maximum sampled prompt groups per optimizer step
    max_new_tokens: int = 32  # maximum tokens in each completion
    temperature: float = 1.0  # sampling temperature
    kl_beta: float = 0.02  # reference-policy KL penalty coefficient
    clip_eps: float = 0.2  # policy-ratio clipping threshold


@dataclass
class ReaderEvalConfig:
    """Evaluate reader checkpoints or run directories."""

    ckpts: Positional[tuple[Path, ...]]
    data: Path = Path("data/gpt/sft/reader-v1.json")
    split: Literal["dev", "test", "rl"] = "dev"
    limit: int = 0
    samples: int = 32
    sample_top: int = 2
    group_size: int = 8
    max_new_tokens: int = 96
    seed: int = 0
    wandb: bool = True


@dataclass
class DiagnosticConfig:
    """Run the offline diagnostic development suite on one checkpoint."""

    ckpt: Path  # checkpoint file
    mode: Literal["base", "chat"] = "chat"  # prompt formatting
    tier: Literal["smoke", "quick", "full"] = "quick"
    seed: int = 0
    batch_size: int = 8
    max_new_tokens: int = 96
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    reference: Path | None = None  # completed diagnostic results directory
    output: Path | None = None  # new results directory; default is a unique directory under the run


@dataclass
class ChatConfig:
    """Chat with a GPT checkpoint in the terminal."""

    ckpt: Path  # checkpoint file or a run directory (its checkpoints/last.ckpt)
    max_new_tokens: int = 128
    temperature: float = 0.7  # 0 for greedy decoding
    top_k: int = 40  # 0 to sample from the full vocabulary
    repetition_penalty: float = 1.0  # > 1 discourages repeating tokens, including words from the prompt


@dataclass
class ChatEvalConfig:
    """Score greedy generations on the fixed instruction suite."""

    ckpts: Positional[tuple[Path, ...]]  # checkpoint files, or run directories (their checkpoints/last.ckpt)
    suite: Literal["instruction", "grounded", "squad32"] = "instruction"  # fixed instruction, grounded QA and rewrites, or SQuAD short-answer checks
    max_new_tokens: int = 96
    wandb: bool = True  # log last.ckpt scores to the run's W&B summary


@dataclass
class WorkspaceConfig:
    """Build the project's W&B saved views (`workspace.py`): training curves, the evaluation suite, the learning-rate sweep, the token budget and MoE against dense. Needs `uv run --group gpt`."""

    entity: str = ""  # the W&B entity that holds the gpt project (default: the logged-in account)
    views: tuple[Literal["training", "evals", "lr", "tokens", "moe", "sft", "grpo"], ...] = ()  # which views to build, () = all of them
    new: bool = False  # make new saved views even where an earlier run of this command recorded one (otherwise that view is rebuilt in place)
    dry_run: bool = False  # build the views and print their run filters and panels, save nothing (no network)


@dataclass
class BaselineConfig:
    """Score a GPT-2-style Hugging Face causal LM (GPT-2 by default) on the evaluation suite's text tasks, for comparison with our checkpoints (`baseline.py`). Skips `val`, `synth_copy` and `synth_loop`, whose data are in our tokenizer or corpus."""

    model: str = "openai-community/gpt2"  # a causal LM on the Hub, its weights in the HF cache
    tasks: tuple[Task, ...] = ()  # () = every task that the model can run
    limit: int = 0  # > 0: only this many items per task, as `eval`
    limit_tokens: int = 200_000  # > 0: the loss sets score only this many tokens
    pg19_chars: int = 40_000  # characters of each PG-19 book, as `eval`
    batch_tokens: int = 32_768  # tokens per forward pass (lower it if the GPU runs out of memory)
    synth: Path | None = None  # the synthetic sets (`cli.py synth` writes them), e.g. data/gpt/fineweb-edu-4k/synthetic
    out: Path = Path("baseline.json")  # the results, saved after each task


@dataclass
class DescribeConfig(Config):
    """Print torch's environment, the model of the flags given (its configuration, torchinfo's summary and one forward pass on CPU). Reads no corpus and trains nothing: the vocabulary is `--vocab-size`, 4096 by default. Training flags are accepted and ignored."""


@dataclass
class SampleConfig:
    """Continue a prompt with a trained model."""

    ckpt: Path  # a pretrain checkpoint
    prompt: str = "Once upon a time"  # "" starts a new document from the end-of-text token
    max_tokens: int = 200  # stops early at end-of-text
    temperature: float = 0.8  # 0 = greedy
    top_k: int | None = 40
    repetition_penalty: float = 1.0  # > 1 discourages tokens already in the text (prompt included); 1 = off
    num_samples: int = 1  # generated as one batch
    seed: int = 0
