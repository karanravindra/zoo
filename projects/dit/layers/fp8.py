"""The DiT's `--fp8`: float8 matmuls in the blocks (torchao, CUDA only)."""

from __future__ import annotations

import torch.nn as nn


def to_float8(dit: nn.Module, recipe: str) -> None:
    """Swaps the attention and MLP Linears of the blocks for torchao's `Float8Linear` in place: float8 matmuls in the forward and
    backward pass, the weights kept in their own precision (parameter names do not change, so a plain `DiT` loads the checkpoint).
    The adaLN modulation Linears stay bf16: they see one row per image (the batch size), too few to gain from float8."""
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    def eligible(mod: nn.Module, fqn: str) -> bool:
        return isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0 and ".ada" not in f".{fqn}"

    convert_to_float8_training(dit.blocks, config=Float8LinearConfig.from_recipe_name(recipe), module_filter_fn=eligible)
