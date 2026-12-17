"""Shared code for the experiments in `projects/`.

Process-wide defaults, set before anything touches the GPU (the CUDA allocator reads its config at the first allocation); an exported value wins:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   fewer fragmentation OOMs, no speed cost. Not tried with CUDA graphs on every project: unset it with
                                                     `PYTORCH_CUDA_ALLOC_CONF=` (empty) for a run that misbehaves.
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
