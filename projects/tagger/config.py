"""Settings for each step. Not training configs: this project has no model to train, so no `RunConfig`."""

from dataclasses import dataclass
from typing import Literal


@dataclass
class EmbedConfig:
    name: str  # dataset name: everything is written to <DATA_ROOT>/tagger/<name>/
    source: tuple[str, ...]  # one or more: a folder of images (or of parquet files), a .jsonl/.json/.csv/.parquet file, or a Hugging Face dataset id; several make one corpus
    modality: Literal["image", "text"] = "image"  # what the items are
    model: str = ""  # a key of embedders.IMAGE_MODELS / TEXT_MODELS / OLLAMA_TEXT_MODELS, `ollama:<tag>`, or any Hugging Face id ("" = the modality default)
    column: str = ""  # the column holding the image path or the text, in a table or HF source ("" = "image" / "text")
    turns: Literal["all", "first"] = "all"  # a column of chat messages (`role`, `content`) becomes one text: "all" = the whole conversation as `role: content` blocks, "first" = the first user message
    split: str = "train"  # split to load from a Hugging Face dataset ("all" = every split, joined)
    caption: tuple[str, ...] = ()  # images: text column(s) describing each one (Flickr8k has five); makes a second embedding, the image vector beside the vector of its captions
    caption_weight: float = 0.5  # how much of that second embedding's similarity comes from the captions (0 = only the images, 1 = only the captions)
    caption_model: str = ""  # the text embedding of the captions, as `model` ("" = the text default)
    limit: int = 0  # embed a random sample of N items of each source (0 = all)
    seed: int = 0  # seed of that sample
    batch_size: int = 64  # items per forward pass
    num_workers: int = 4  # DataLoader workers decoding images
    overwrite: bool = False  # recompute an embedding that already exists (and rewrite items.parquet)


@dataclass
class ProjectConfig:
    name: str  # dataset name, as given to `embed`
    model: str = ""  # which embedding to project ("" = the only one; required if there are several)
    n_neighbors: int = 30  # UMAP neighbourhood size
    min_dist: float = 0.1  # UMAP minimum distance between points
    seed: int = 0  # UMAP seed
    overwrite: bool = False  # recompute a projection that already exists


@dataclass
class ServeConfig:
    host: str = "127.0.0.1"  # interface to listen on
    port: int = 8000  # port to listen on
