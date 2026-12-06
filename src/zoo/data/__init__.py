"""Datasets shared by the projects.

The names load on first use: `zoo.data.text` (token shards) must not pull in torchvision, which `zoo.data.image` imports and which costs a
second, for a script that never touches an image."""

import importlib

_EXPORTS = {
    "ImageDataset": "image",
    "MNIST": "mnist", "QMNIST": "mnist",
    "Shards": "text", "TokenDataset": "text", "write_token_corpus": "text",
}  # fmt: skip

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    globals()[name] = value
    return value
