"""Embedders: a list of image paths or texts in, an (N, D) float32 array of unit-norm vectors out.

One class per modality, each loaded from a Hugging Face id, plus one that asks an Ollama server for text embeddings.
`resolve` maps a `--model` flag (a registry key or any Hugging Face id) to its id and, for text, its pooling; a key of
OLLAMA_TEXT_MODELS, or `ollama:<tag>`, goes to Ollama instead. Add a modality by adding a class with `embed(values, ...)`
and a branch in `make_embedder`.
"""

from functools import partial

import httpx
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor, AutoTokenizer

from decide import ollama_host
from zoo.utils.device import get_device

# key -> Hugging Face id. Image models expose get_image_features (SigLIP / CLIP style).
IMAGE_MODELS = {
    "siglip2-base-256": "google/siglip2-base-patch32-256",
    "siglip2-base": "google/siglip2-base-patch16-224",
    "siglip2-so400m": "google/siglip2-so400m-patch14-384",
    "clip-l": "openai/clip-vit-large-patch14",
    # open_clip models (`hf-hub:<id>`, needs the `tagger` group's open_clip_torch). BioCLIP 2 is trained on species photos (TreeOfLife), so
    # it separates close species (jaguar / leopard) that SigLIP and CLIP blur.
    "bioclip-2": "hf-hub:imageomics/bioclip-2",
    # No text tower: the image vector is the pooled CLS token (appearance and layout, rather than concepts).
    "dinov2-small": "facebook/dinov2-small",
    "dinov2-base": "facebook/dinov2-base",
    # Gated on the Hub: accept the license on the model page with the account behind HF_TOKEN.
    "dinov3-small": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3-base": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3-large": "facebook/dinov3-vitl16-pretrain-lvd1689m",
}
# key -> (Hugging Face id, pooling). "cls" takes the first token, "mean" averages the tokens under the attention mask.
TEXT_MODELS = {
    "bge-small": ("BAAI/bge-small-en-v1.5", "cls"),
    "bge-base": ("BAAI/bge-base-en-v1.5", "cls"),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "mean"),
}
# key -> (Ollama tag, the text put before every item). Run by an Ollama server (OLLAMA_HOST), so `ollama pull <tag>` first.
# EmbeddingGemma wants a task prefix; Google's "clustering" one is for grouping and exploring texts, the same for all of them.
OLLAMA_TEXT_MODELS = {
    "embeddinggemma-2": ("embeddinggemma-2:270m", "task: clustering | query: "),
}
OLLAMA_PREFIX = "ollama:"  # `--model ollama:<tag>` takes any Ollama embedding model, with no prefix on the texts
DEFAULTS = {"image": "siglip2-base-256", "text": "embeddinggemma-2"}


def resolve(modality: str, model: str) -> tuple[str, str, str]:
    """(file-name key, Hugging Face id, pooling) for a `--model` flag. An unknown key is taken as a Hugging Face id."""
    key = model or DEFAULTS[modality]
    if modality == "image":
        return key, IMAGE_MODELS.get(key, key), ""
    hf_id, pooling = TEXT_MODELS.get(key, (key, "mean"))
    return key, hf_id, pooling


OPEN_CLIP_PREFIX = "hf-hub:"  # a model id with this prefix is loaded by open_clip instead of transformers


class _Preprocessed(Dataset):
    """Images through an open_clip preprocessing transform. Module-level so DataLoader workers can pickle it."""

    def __init__(self, paths: list[str], preprocess):
        self.paths, self.preprocess = paths, preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.preprocess(Image.open(self.paths[i]).convert("RGB"))


class _Images(Dataset):
    """Module-level so DataLoader workers can pickle it."""

    def __init__(self, paths: list[str]):
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> Image.Image:
        return Image.open(self.paths[i]).convert("RGB")


def _collate(batch: list[Image.Image], processor):
    return processor(images=batch, return_tensors="pt")


def _features(out) -> torch.Tensor:
    """get_*_features returns a tensor in some transformers versions and a ModelOutput in others."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class ImageEmbedder:
    def __init__(self, hf_id: str):
        self.device = get_device()
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(hf_id, dtype=self.dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(hf_id)

    @torch.no_grad()
    def embed(self, paths: list[str], batch_size: int = 64, num_workers: int = 4) -> np.ndarray:
        dl = DataLoader(
            _Images(paths), batch_size=batch_size, num_workers=num_workers,
            collate_fn=partial(_collate, processor=self.processor), pin_memory=self.device.type == "cuda",
        )  # fmt: skip
        feats = []
        for inputs in tqdm(dl, desc="embedding images"):
            inputs = {
                k: v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device)
                for k, v in inputs.items()
            }
            if hasattr(self.model, "get_image_features"):
                out = _features(self.model.get_image_features(**inputs))
            else:  # a vision-only model (DINO): the pooled CLS token
                out = self.model(**inputs).pooler_output
            feats.append(F.normalize(out.float(), dim=-1).cpu())
        return torch.cat(feats).numpy()


class OpenCLIPImageEmbedder:
    """An open_clip image tower (BioCLIP 2): the same interface as `ImageEmbedder`."""

    def __init__(self, hub_id: str):
        import open_clip

        self.device = get_device()
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        model, _, self.preprocess = open_clip.create_model_and_transforms(hub_id)
        self.model = model.to(self.device, self.dtype).eval()

    @torch.no_grad()
    def embed(self, paths: list[str], batch_size: int = 64, num_workers: int = 4) -> np.ndarray:
        dl = DataLoader(_Preprocessed(paths, self.preprocess), batch_size=batch_size, num_workers=num_workers, pin_memory=self.device.type == "cuda")
        feats = []
        for x in tqdm(dl, desc="embedding images"):
            feats.append(F.normalize(self.model.encode_image(x.to(self.device, self.dtype)).float(), dim=-1).cpu())
        return torch.cat(feats).numpy()


class TextEmbedder:
    def __init__(self, hf_id: str, pooling: str, max_length: int = 512):
        self.device = get_device()
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(hf_id, dtype=self.dtype).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
        self.pooling, self.max_length = pooling, max_length

    @torch.no_grad()
    def embed(self, texts: list[str], batch_size: int = 64, num_workers: int = 0) -> np.ndarray:
        # Longest first wastes the least padding; `inverse` restores the input order.
        order = np.argsort([-len(t) for t in texts], kind="stable")
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        for start in tqdm(range(0, len(texts), batch_size), desc="embedding text"):
            idx = order[start : start + batch_size]
            enc = self.tokenizer(
                [texts[i] for i in idx], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            ).to(self.device)
            hidden = self.model(**enc).last_hidden_state.float()
            if self.pooling == "cls":
                pooled = hidden[:, 0]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            out[idx] = F.normalize(pooled, dim=-1).cpu().numpy()
        return out


class OllamaTextEmbedder:
    """Texts embedded by an Ollama server's `/api/embed`, a batch per request. Ollama cuts a text longer than the model's
    context; the vectors are unit-normed here again, so every embedder returns the same kind of array."""

    def __init__(self, tag: str, prefix: str = "", client: httpx.Client | None = None):
        self.tag, self.prefix = tag, prefix
        self.client = client or httpx.Client(base_url=ollama_host(), timeout=600)
        self.dim = len(self._post(["warm-up"])[0])  # fails now, not after a long wait, if Ollama or the model is missing

    def _post(self, texts: list[str]) -> list[list[float]]:
        try:
            r = self.client.post("/api/embed", json={"model": self.tag, "input": [self.prefix + t for t in texts]})
        except httpx.ConnectError as e:
            raise RuntimeError(f"cannot reach Ollama at {self.client.base_url}: is `ollama serve` running?") from e
        if r.status_code == 404:
            raise RuntimeError(f"Ollama has no model {self.tag!r}: run `ollama pull {self.tag}`")
        if r.status_code != 200:
            raise RuntimeError(f"ollama {r.status_code}: {r.text[:300]}")
        vectors = r.json()["embeddings"]
        if len(vectors) != len(texts):
            raise RuntimeError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
        return vectors

    def embed(self, texts: list[str], batch_size: int = 64, num_workers: int = 0) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for start in tqdm(range(0, len(texts), batch_size), desc=f"embedding text with {self.tag}"):
            out[start : start + batch_size] = self._post(texts[start : start + batch_size])
        if not np.isfinite(out).all():
            raise RuntimeError(f"{self.tag} returned NaN or infinite values")
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


# --- text queries against an image embedding ---------------------------------------------------------------------------
# Checked against transformers 5.24.1 (siglip2/processing_siglip2.py: padding="max_length", max_length=64; the
# get_text_features docstring: "make sure to set padding=max_length as that's how the model was trained"; the SigLIP
# tokenizer's do_lower_case) and open_clip 4.3.0.

SIGLIP_MAX_LENGTH = 64


def has_text_tower(key: str) -> bool:
    """Whether an embedding's file-name key is an `IMAGE_MODELS` key whose text tower shares the image space. DINO has
    none, and neither do the other files (a `-caption` blend, a text dataset's embedding, a slugged Hugging Face id)."""
    return key in IMAGE_MODELS and "dino" not in IMAGE_MODELS[key].lower()


class TextQueryEncoder:
    """Text queries into the image space of a CLIP-style model, on the CPU in float32 (a training job may own the GPU).
    `encode(queries)` returns the queries' unit-norm vectors, (len(queries), D) float32."""

    def __init__(self, key: str):
        if not has_text_tower(key):
            raise ValueError(f"{key} has no text tower, so it cannot embed a text query: use a CLIP, SigLIP or BioCLIP embedding")
        self.hf_id = IMAGE_MODELS[key]
        self.siglip = "siglip" in self.hf_id.lower()
        if self.hf_id.startswith(OPEN_CLIP_PREFIX):
            import open_clip

            self.model = open_clip.create_model(self.hf_id, device="cpu").eval()
            self.tokenizer = open_clip.get_tokenizer(self.hf_id)
        else:
            self.model = AutoModel.from_pretrained(self.hf_id, dtype=torch.float32).eval()
            if not hasattr(self.model, "get_text_features"):
                raise ValueError(f"{key} has no text tower, so it cannot embed a text query")
            self.tokenizer = AutoTokenizer.from_pretrained(self.hf_id)
            if hasattr(self.model, "vision_model"):
                del self.model.vision_model  # not needed here: saves memory

    def tokenize(self, queries: list[str]):
        """SigLIP / SigLIP2 were trained on lower-cased text padded to 64 tokens; CLIP pads to the longest."""
        if self.siglip:
            return self.tokenizer(
                [q.lower() for q in queries], padding="max_length", truncation=True, max_length=SIGLIP_MAX_LENGTH, return_tensors="pt"
            )
        return self.tokenizer(queries, padding=True, truncation=True, return_tensors="pt")

    @torch.no_grad()
    def encode(self, queries: list[str]) -> np.ndarray:
        if self.hf_id.startswith(OPEN_CLIP_PREFIX):
            out = self.model.encode_text(self.tokenizer(queries))
        else:
            out = _features(self.model.get_text_features(**self.tokenize(queries)))
        return F.normalize(out.float(), dim=-1).numpy().astype(np.float32)


def make_embedder(modality: str, model: str):
    """(file-name key, embedder) for a modality and `--model` flag."""
    key = model or DEFAULTS[modality]
    if modality == "text" and (key in OLLAMA_TEXT_MODELS or key.startswith(OLLAMA_PREFIX)):
        tag, prefix = OLLAMA_TEXT_MODELS.get(key, (key.removeprefix(OLLAMA_PREFIX), ""))
        return key, OllamaTextEmbedder(tag, prefix)
    key, hf_id, pooling = resolve(modality, model)
    if modality == "image" and hf_id.startswith(OPEN_CLIP_PREFIX):
        return key, OpenCLIPImageEmbedder(hf_id)
    return key, (ImageEmbedder(hf_id) if modality == "image" else TextEmbedder(hf_id, pooling))
