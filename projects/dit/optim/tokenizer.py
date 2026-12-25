"""The tokenizer's optimizers: what is trained (`--train`), which parameters decay, and AdamW or Muon + AdamW (`--optimizer`, `--muon-*`)."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import AEConfig
from kernels import titok as metal
from layers.moe import MoE

from zoo.kernels.mps import MetalMuon
from zoo.training import JointOptimizer, muon_class


def trainable_prefixes(selectors: list[str], depth: int, edge_blocks: int = 2) -> list[str]:
    """Selectors -> parameter-name prefixes: `all`; `middle` (the last encoder blocks, encoder.norm/proj, decoder.proj/pos and the
    first decoder blocks: what sits next to the latent); `decoder-head` (the last decoder blocks, norm, out and the refine head if there is one); or a literal prefix."""
    d = max(0, min(edge_blocks, depth))
    presets = {
        "all": [""],
        "middle": [*(f"encoder.blocks.{i}" for i in range(depth - d, depth)), "encoder.norm", "encoder.proj", "decoder.proj", "decoder.pos",
                   *(f"decoder.blocks.{j}" for j in range(d))],
        "decoder-head": [*(f"decoder.blocks.{j}" for j in range(depth - d, depth)), "decoder.norm", "decoder.out", "decoder.refine"],
    }  # fmt: skip
    return [p for s in selectors for p in presets.get(s, [s])]


def set_trainable(model: nn.Module, selectors: list[str], depth: int) -> None:
    """Freeze every parameter outside the selection. A prefix that matches nothing raises, so a typo cannot freeze everything."""
    prefixes = trainable_prefixes(selectors, depth)
    names = [n for n, _ in model.named_parameters()]
    hit = lambda name, p: p == "" or name == p or name.startswith(p + ".")  # noqa: E731
    for p in prefixes:
        if p != "decoder.refine" and not any(hit(n, p) for n in names):  # the refine head is optional: no head, nothing to train
            raise ValueError(f"--train {p!r} matches no parameter; names look like {sorted({'.'.join(n.split('.')[:2]) for n in names})[:8]}")
    for n, param in model.named_parameters():
        param.requires_grad_(any(hit(n, p) for p in prefixes))


def param_groups(net: nn.Module, weight_decay: float, skip: set[int] = frozenset()) -> list[dict]:
    """The AdamW groups of the tokenizer, without the parameters in `skip` (ids; the Muon matrices): the matrices decay, everything else does not. A matrix is a 2D weight or an expert's (experts, out, in) tensor;
    the position embeddings and latents are 3D too, but are not matrices."""
    params = [p for p in net.parameters() if p.requires_grad and id(p) not in skip]
    experts = {id(p) for m in net.modules() if isinstance(m, MoE) for p in (m.w1, m.w3, m.w2)}
    decay = [p for p in params if p.ndim == 2 or id(p) in experts]
    plain = [p for p in params if not any(p is q for q in decay)]
    return [g for g in ({"params": decay, "weight_decay": weight_decay}, {"params": plain, "weight_decay": 0.0}) if g["params"]]


def muon_matrices(net: nn.Module) -> list[nn.Parameter]:
    """What `--optimizer muon` gives to Muon (torch's takes 2D matrices only): the 2D weights of the transformer blocks, encoder and decoder. Not the embeddings, latents, norms, biases, refine convolutions and
    output layers (AdamW), nor an MoE router (a (experts, width) matrix: orthogonalising two rows means nothing) and the experts' 3D tensors."""
    return [p for n, p in net.named_parameters() if p.requires_grad and p.ndim == 2 and n.startswith(("encoder.blocks.", "decoder.blocks.")) and ".mlp.gate." not in n]


def build_optimizer(net: nn.Module, c: AEConfig, extra: list[nn.Parameter] = ()) -> torch.optim.Optimizer:
    """AdamW (betas 0.9, 0.99) on the groups of `param_groups`, or with `--optimizer muon` Muon on `muon_matrices` and AdamW on the rest, behind one `JointOptimizer`. `extra` (the discriminator, the perceptual gradient network) trains with AdamW, undecayed."""
    muon = muon_matrices(net) if c.optimizer == "muon" else []
    groups = param_groups(net, c.weight_decay, {id(p) for p in muon})
    if extra:
        groups.append({"params": list(extra), "weight_decay": 0.0})
    adamw = torch.optim.AdamW(groups, lr=c.lr, betas=(0.9, 0.99))
    if not muon:
        return adamw
    muon_cls, impl = muon_class(c.muon_impl)
    if impl == "batched" and metal.enabled(c.mps_kernels, muon[0]):
        muon_cls, impl = MetalMuon, "metal"
    matrices = muon_cls(muon, lr=c.muon_lr or c.lr, weight_decay=c.weight_decay, momentum=c.muon_momentum, adjust_lr_fn="match_rms_adamw")
    print(f"Muon ({impl}): {sum(p.numel() for p in muon) / 1e6:.2f}M parameters in {len(muon)} matrices; AdamW: {sum(p.numel() for g in groups for p in g['params']) / 1e6:.2f}M")
    return JointOptimizer([matrices, adamw])
