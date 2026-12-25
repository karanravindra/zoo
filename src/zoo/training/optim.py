"""Optimizer helpers shared by projects."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import Tensor


class JointOptimizer(torch.optim.Optimizer):
    """Several optimizers behind one, because Lightning's automatic optimization takes a single optimizer. The parameter
    groups are the sub-optimizers' own dicts, so a scheduler that sets `lr` on them reaches every one."""

    def __init__(self, optimizers: list[torch.optim.Optimizer]) -> None:
        super().__init__([torch.zeros(1, requires_grad=True)], {})  # a placeholder group, replaced below
        self.optimizers = optimizers
        self.param_groups = [g for o in optimizers for g in o.param_groups]

    @property
    def state(self):  # the sub-optimizers keep the state (momentum buffers, Adam moments)
        return {k: v for o in self.optimizers for k, v in o.state.items()}

    @state.setter
    def state(self, _) -> None:  # Optimizer.__init__ assigns it
        pass

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for o in self.optimizers:
            o.step()
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self.optimizers:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, state_dict: dict) -> None:
        for o, sd in zip(self.optimizers, state_dict["optimizers"]):
            o.load_state_dict(sd)
        self.param_groups = [g for o in self.optimizers for g in o.param_groups]  # load_state_dict replaces the dicts


_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)  # Keller Jordan's quintic, as in torch.optim.Muon
_NS_DTYPE = torch.bfloat16  # what the iteration runs in, as in torch.optim.Muon (the tests swap in float32 to compare everything else exactly)


def _adjust_lr(lr: float, adjust_lr_fn: str | None, shape: torch.Size) -> float:
    """torch.optim.Muon's per-shape learning-rate scale."""
    a, b = shape
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        return lr * math.sqrt(max(1, a / b))
    if adjust_lr_fn == "match_rms_adamw":
        return lr * (0.2 * math.sqrt(max(a, b)))
    if adjust_lr_fn == "spectral_unclamped":
        return lr * math.sqrt(a / b)
    return lr


def newton_schulz_(x: Tensor, ns_coefficients: tuple[float, float, float] = _NS_COEFFICIENTS, ns_steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Orthogonalise a contiguous stack of matrices `x` (k, rows, cols) with torch.optim.Muon's quintic Newton-Schulz iteration, in `x`'s dtype (bf16 in the optimizer), and
    return the result in the same layout. `x` is overwritten (normalised in place).

    The operations are torch's, one batched call for the k matrices: each is normalised by its Frobenius norm (the norm and its clamp in `x`'s dtype), a tall matrix is
    iterated as its transpose (so that the Gram matrix is the small one), and every iteration is `X <- a X + (b G + c G^2) X` with `G = X X^T`. A transposed operand
    is read in place by `bmm`; only the result of a tall matrix is copied back to the parameter's layout."""
    a, b, c = ns_coefficients
    tall = x.size(-2) > x.size(-1)
    x.div_(torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True).clamp_(min=eps))
    if tall:
        x = x.mT
    for _ in range(ns_steps):
        gram = torch.bmm(x, x.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)  # b G + c G^2
        x = torch.baddbmm(x, poly, x, beta=a)  # a X + (b G + c G^2) X
    return x.mT.contiguous() if tall else x


class BatchedMuon(torch.optim.Optimizer):
    """`torch.optim.Muon` (same arguments, defaults and update rule) with the Newton-Schulz iteration batched over the parameters of one shape.

    torch's loops over the matrices in Python, about 23 aten ops each (momentum, a copy to bf16, the norm, five iterations of three small matmuls, the update), so a model
    with 60 matrices issues about 1,400 ops per step and a GPU idles while the CPU launches them. Here the matrices of one shape (every `qkv`, every `proj`, ... of the
    network) are stacked and orthogonalised by `bmm` / `baddbmm` together, and the momentum, the weight decay and the update are `torch._foreach_*` calls over the
    stack's parameters: about 26 ops per distinct shape (4 for a transformer with SwiGLU MLPs: 104 per step, whatever the depth).

    Per step and per parameter group, the parameters with a gradient are bucketed by (shape, dtype, gradient dtype, device). A parameter with `grad is None` is
    skipped (its momentum buffer is untouched, as in torch). `lr` is read from the group on every step (a scheduler may change it) and, like the other
    hyperparameters, may differ between groups. Parameters must be 2D, as in torch.

    State is exactly torch's: `state[p]["momentum_buffer"]`, one tensor per parameter and nothing about the stacking, so `state_dict()` / `load_state_dict()` are
    the base class's: keyed by the parameter's position in the groups like any torch optimizer, never by the shape stacks, so a resume does not depend on how the
    parameters are bucketed and a checkpoint is interchangeable with `torch.optim.Muon`'s. The buffers are kept per parameter on purpose: stacking the gradients costs one copy
    kernel per shape, against bookkeeping on every load for a persistent stacked buffer, and a step where only some parameters have gradients needs no special case.

    The operations are torch's, in torch's order, so the result is torch's up to how a stacked `bmm` sums compared with a single `mm` (the iteration runs in bf16 in both): on the CPU
    it was tested on it is bit-identical, on a GPU it may differ in the last bf16 bits of the update. `projects/dit/test_optim.py` has the checks."""

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict],
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = _NS_COEFFICIENTS,
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: str | None = None,
    ) -> None:
        if isinstance(lr, Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        if not 0.0 <= lr:
            raise ValueError(f"Learning rate should be >= 0 but is: {lr}")
        if not 0.0 <= momentum:
            raise ValueError(f"momentum should be >= 0 but is: {momentum}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"weight decay should be >= 0 but is: {weight_decay}")
        if adjust_lr_fn is not None and adjust_lr_fn not in ("original", "match_rms_adamw", "spectral_unclamped"):
            raise ValueError(f"Adjust learning rate function {adjust_lr_fn} is not supported")
        if ns_steps >= 100:
            raise ValueError("Number of steps must be less than 100 for computational efficiency")
        if len(ns_coefficients) != 3:
            raise ValueError("Coefficients must be a tuple of exactly 3 values")
        defaults = {"lr": lr, "weight_decay": weight_decay, "momentum": momentum, "nesterov": nesterov, "ns_coefficients": ns_coefficients, "eps": eps, "ns_steps": ns_steps, "adjust_lr_fn": adjust_lr_fn}
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(f"Muon only supports 2D parameters whereas we found a parameter with size: {p.size()}")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            buckets: dict[tuple, list[Tensor]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                if torch.is_complex(p):
                    raise RuntimeError("Muon does not support complex parameters")
                if p.grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")
                buckets.setdefault((p.shape, p.dtype, p.grad.dtype, p.device), []).append(p)
            for params in buckets.values():
                self._step_bucket(group, params)
        return loss

    _orthogonalize = staticmethod(newton_schulz_)  # a subclass can swap in its own kernel

    def _step_bucket(self, group: dict, params: list[Tensor]) -> None:
        lr, weight_decay, momentum = float(group["lr"]), group["weight_decay"], group["momentum"]
        grads = [p.grad for p in params]
        bufs = []
        for p, g in zip(params, grads):
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g, memory_format=torch.preserve_format)
            bufs.append(state["momentum_buffer"])
        torch._foreach_lerp_(bufs, grads, 1 - momentum)  # buf += (1 - momentum) (grad - buf)
        updates = torch._foreach_lerp(grads, bufs, momentum) if group["nesterov"] else bufs  # Nesterov: grad + momentum (buf - grad)
        ortho = self._orthogonalize(torch.stack(updates).to(_NS_DTYPE), group["ns_coefficients"], group["ns_steps"], group["eps"])  # (k, rows, cols), always a fresh tensor
        if weight_decay:
            if params[0].dtype == torch.float32:
                torch._foreach_mul_(params, 1 - lr * weight_decay)
            else:  # on the CPU a foreach multiply rounds the scalar to a bf16 or fp16 parameter's dtype (0.998 becomes 0.996), which `mul_` does not
                for p in params:
                    p.mul_(1 - lr * weight_decay)
        torch._foreach_add_(params, ortho.to(params[0].dtype).unbind(0), alpha=-_adjust_lr(lr, group["adjust_lr_fn"], params[0].shape))


def muon_class(impl: str) -> tuple[type[torch.optim.Optimizer], str]:
    """The Muon class for a `muon_impl` setting and the name it resolved to: `auto` is `BatchedMuon` (it takes everything torch's takes, keeps its state, matched it bit for bit on the CPU and was never slower where measured),
    `batched` and `torch` force one. A change to what `auto` picks (say, the GPU numbers show torch's winning for few matrices) goes here, for every project."""
    if impl not in ("auto", "batched", "torch"):
        raise ValueError(f"muon_impl must be auto, batched or torch, got {impl!r}")
    return (torch.optim.Muon, "torch") if impl == "torch" else (BatchedMuon, "batched")
