"""What the Metal kernels share: the platform check and the shader loader."""

from functools import cache
from pathlib import Path
from platform import machine

import torch

APPLE_SILICON = machine() == "arm64"


@cache
def compile_metal(path: Path, prelude: str = ""):
    """The library of the `.metal` file at `path` (with `prelude`, e.g. `#define`s, before it), compiled once per process. Pass a path built from the calling module's `__file__`."""
    return torch.mps.compile_shader(prelude + Path(path).read_text())
